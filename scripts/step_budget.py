#!/usr/bin/env python3
"""Per-decode-step kernel budget of a vLLM torch-profiler trace, plus the kernel
sequence in front of the MoE router (the ``_split_sigmoid_sum_kernel`` entry).
A decode step has 45 MoE kernels (42 target + 3 draft); the first window also
holds the prefill and is skipped. For the post-backbone order (lm_head, sampler,
draft, Markov) use tail_budget.py.

Usage: python3 step_budget.py TRACE.json.gz
"""
from __future__ import annotations

import collections
import gzip
import json
import re
import sys

MOE_PER_STEP = 45  # 42 target MoE layers + the DSpark draft's 3 (it reuses full decoder layers)


def short(name: str) -> str:
    name = re.sub(r"<[^>]*>", "", name)
    return re.sub(r"\(.*$", "", name).strip()[:46]


def main(path: str) -> None:
    events = json.load(gzip.open(path))["traceEvents"]
    kernels = sorted(
        (e for e in events if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")),
        key=lambda e: e["ts"],
    )
    moe = [e for e in kernels if "MoEDynamicKernelSitu" in e["name"]]
    forwards = round(len(moe) / MOE_PER_STEP)
    bounds = [moe[i * MOE_PER_STEP]["ts"] for i in range(forwards)] + [kernels[-1]["ts"] + kernels[-1]["dur"]]
    per_step = collections.defaultdict(lambda: [0, 0.0])
    variants = collections.defaultdict(lambda: [0, 0.0])
    for s in range(1, forwards):
        a, b = bounds[s], bounds[s + 1]
        for e in kernels:
            if a <= e["ts"] < b:
                p = per_step[short(e["name"])]
                p[0] += 1
                p[1] += e["dur"]
                if "cutlass::Kernel2" in e["name"] or "nvjet" in e["name"]:
                    q = variants[e["name"][:130]]
                    q[0] += 1
                    q[1] += e["dur"]
    n = forwards - 1
    total = sum(v[1] for v in per_step.values()) / n
    print(f"{n} decode steps | GPU busy {total / 1e3:.1f} ms/step | wall {(bounds[-1] - bounds[1]) / n / 1e3:.1f} ms/step")
    for name, (count, dur) in sorted(per_step.items(), key=lambda x: -x[1][1])[:12]:
        print(f"  {dur / n / 1e3:6.2f} ms {100 * dur / n / total:5.1f}%  n/step {count / n:6.1f}  avg {dur / count:6.1f} us  {name}")
    print("-- cutlass::Kernel2 / nvjet variants --")
    for name, (count, dur) in sorted(variants.items(), key=lambda x: -x[1][1])[:8]:
        print(f"  n/step {count / n:5.1f}  avg {dur / count:6.1f} us  {name.replace('cutlass_80_', '')[:120]}")
    a, b = bounds[min(10, forwards - 1)], bounds[min(11, forwards - 1)]
    seq = [e for e in kernels if a <= e["ts"] < b]
    for i, e in enumerate(seq):
        if "_split_sigmoid_sum_kernel" in e["name"]:
            print("-- kernels before _split_sigmoid_sum_kernel (router) --")
            for j in range(max(0, i - 7), i + 1):
                x = seq[j]
                print(f"   tid {x.get('tid'):5d}  dur {x['dur']:6.1f} us  {short(x['name'])}")
            break


if __name__ == "__main__":
    main(sys.argv[1])
