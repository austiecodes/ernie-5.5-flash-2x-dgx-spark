#!/usr/bin/env python3
"""Prefill budget of a vLLM torch-profiler trace: GPU time by kernel and
category over the first forward (the prompt chunk), with the chunk's wall time.

Usage: python3 prefill_budget.py TRACE.json.gz [prompt_tokens]
"""
from __future__ import annotations

import collections
import gzip
import json
import re
import sys

MOE_LAYERS = 42


def category(name: str) -> str:
    s = name.lower()
    for key, label in (
        ("nccl", "nccl"), ("dspark", "draft"), ("draft", "draft"), ("markov", "draft"),
        ("moe", "moe"), ("situ", "moe"), ("expert", "moe"), ("routing", "moe"), ("gemmsn", "moe-router"),
        ("indexer", "indexer"), ("topk", "indexer"), ("mqa_logits", "indexer"), ("paged_mqa", "indexer"),
        ("sparse_mla", "attn"), ("mla", "attn"), ("fmha", "attn"), ("attn", "attn"), ("compressor", "attn"),
        ("gemm", "dense-gemm"), ("cutlass", "dense-gemm"), ("nvjet", "dense-gemm"), ("matmul", "dense-gemm"),
        ("norm", "norm/quant"), ("quant", "norm/quant"), ("scaled", "norm/quant"), ("cast", "norm/quant"),
        ("rope", "rope"), ("elementwise", "elementwise"), ("vectorized", "elementwise"), ("reduce", "elementwise"),
        ("mul", "elementwise"), ("sigmoid", "elementwise"), ("cat", "copy"), ("copy", "copy"), ("memcpy", "copy"), ("memset", "copy"),
        ("embedding", "embed"), ("sample", "sample"), ("sort", "sample"),
    ):
        if key in s:
            return label
    return "other"


def short(name: str) -> str:
    n = re.sub(r"<[^>]*>", "", name)
    n = re.sub(r"\(.*$", "", n)
    return n.strip()[:70]


def main(path: str, tokens: int | None) -> None:
    events = json.load(gzip.open(path))["traceEvents"]
    kernels = sorted(
        (e for e in events if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")),
        key=lambda e: e["ts"],
    )
    moe = [e for e in kernels if "MoEDynamicKernelSitu" in e["name"]]
    # The prefill forward is everything up to the end of its 42nd MoE call
    # (each forward runs one MoE kernel per MoE layer).
    prefill_end = moe[MOE_LAYERS - 1]["ts"] + moe[MOE_LAYERS - 1]["dur"] if len(moe) >= MOE_LAYERS else kernels[-1]["ts"] + kernels[-1]["dur"]
    # The prefill starts at the first kernel after the profiler start that is not a warmup:
    # take the first MoE call and back up to the previous gap > 2 ms.
    first_moe = moe[0]["ts"]
    start = kernels[0]["ts"]
    for e in reversed(kernels):
        if e["ts"] < first_moe and first_moe - (e["ts"] + e["dur"]) > 2000:
            start = e["ts"] + e["dur"]
            break
    pre = [e for e in kernels if start <= e["ts"] < prefill_end]
    wall = (prefill_end - start) / 1e3
    busy = sum(e["dur"] for e in pre) / 1e3
    print(f"prefill window: {wall:.0f} ms wall, {busy:.0f} ms GPU busy ({100 * busy / wall:.0f}% of wall)"
          + (f", {tokens} prompt tokens -> {1000 * tokens / wall:.0f} tok/s" if tokens else ""))
    by_cat: dict[str, float] = collections.defaultdict(float)
    by_name: dict[str, list] = collections.defaultdict(list)
    for e in pre:
        by_cat[category(e["name"])] += e["dur"]
        by_name[short(e["name"])].append(e["dur"])
    print("-- by category --")
    for c, d in sorted(by_cat.items(), key=lambda x: -x[1]):
        print(f"  {c:12s} {d / 1e3:8.1f} ms {100 * d / busy:5.1f}%")
    print("-- top 24 kernels --")
    for n, d in sorted(by_name.items(), key=lambda x: -sum(x[1]))[:24]:
        d.sort()
        print(f"  {sum(d) / 1e3:8.1f} ms {100 * sum(d) / busy:5.1f}%  n={len(d):5d}  p50 {d[len(d) // 2]:8.1f} us  max {d[-1]:9.1f} us  [{category(n)}] {n}")
    # timeline gaps on the main stream (tid with the most kernels): where the GPU is idle
    tids = collections.Counter(e.get("tid") for e in pre)
    main_tid = tids.most_common(1)[0][0]
    main = [e for e in pre if e.get("tid") == main_tid]
    print(f"-- main stream tid {main_tid}: {len(main)} kernels, {sum(e['dur'] for e in main) / 1e3:.0f} ms busy of {wall:.0f} ms wall --")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
