#!/usr/bin/env python3
"""Post-backbone tail of a decode step: lm_head reads, DSpark draft forward,
Markov loop, with the stream (tid) each kernel runs on.

Usage: python3 tail_budget.py TRACE.json.gz [step_index]
Step boundaries are the verify lm_head GEMVs (the first of each pair of
>1.5 ms cutlass GEMVs). A step window holds, in order: the DSpark draft (3 MoE
layers, its own lm_head read, the Markov loop, sampling), the next backbone's
42 MoE layers, and the final norm. Segment A = lm_head -> next embedding
(draft), segment B = last target MoE -> next lm_head (end of backbone).
"""
import collections
import gzip
import json
import re
import sys

ev = json.load(gzip.open(sys.argv[1]))["traceEvents"]
K = sorted((e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")), key=lambda e: e["ts"])


def short(n):
    n = re.sub(r"<[^>]*>", "", n)
    return re.sub(r"\(.*$", "", n).strip()[:50]


is_moe = lambda e: "MoEDynamicKernelSitu" in e["name"]  # noqa: E731
is_lm = lambda e: "cutlass::Kernel2" in e["name"] and e["dur"] > 1500  # noqa: E731
lm = [e for e in K if is_lm(e)]
starts = [lm[i]["ts"] for i in range(0, len(lm) - 2, 2)]
print(f"lm_head GEMVs {len(lm)} -> {len(starts)} steps; MoE calls per step {sum(is_moe(e) for e in K) / len(starts):.1f}")

walls, backs, tails, tails2 = [], [], [], []
for i in range(2, len(starts) - 1):
    a, b = starts[i], starts[i + 1]
    moes = [e for e in K if a <= e["ts"] < b and is_moe(e)]
    embs = [e for e in K if a <= e["ts"] < b and "embedding" in e["name"].lower()]
    if len(moes) < 45 or not embs:
        continue
    t_end = max(e["ts"] + e["dur"] for e in moes[3:45])
    next_emb = max(e["ts"] for e in embs)
    walls.append(b - a)
    backs.append(t_end - next_emb)
    tails.append(next_emb - a)
    tails2.append(b - t_end)
n = len(walls)
print(f"avg over {n} steps: wall {sum(walls) / n / 1e3:.1f} ms | backbone (next embedding -> last target MoE) {sum(backs) / n / 1e3:.1f} ms | A: lm_head -> next embedding (draft) {sum(tails) / n / 1e3:.1f} ms | B: last MoE -> lm_head {sum(tails2) / n / 1e3:.1f} ms")

s = int(sys.argv[2]) if len(sys.argv) > 2 else 6
i = 2 + s
a, b = starts[i], starts[i + 1]
seq = [e for e in K if a <= e["ts"] < b]
moes = [e for e in seq if is_moe(e)]
t_end = max(e["ts"] + e["dur"] for e in moes[3:45])
embs = [e for e in seq if "embedding" in e["name"].lower()]
nb = max(e["ts"] for e in embs)
tail = [e for e in seq if a <= e["ts"] < nb]
busy = collections.defaultdict(float)
for e in tail:
    busy[e.get("tid")] += e["dur"]
print(f"-- segment A of step {s} (lm_head -> next embedding): {len(tail)} kernels, {(nb - a) / 1e3:.2f} ms; busy per tid (ms):",
      {k: round(v / 1e3, 2) for k, v in sorted(busy.items(), key=lambda x: -x[1])[:6]})
prev = {}
for e in tail:
    tid = e.get("tid")
    gap = e["ts"] - prev.get(tid, e["ts"])
    prev[tid] = e["ts"] + e["dur"]
    if e["dur"] > 120 or gap > 300:
        print(f"   +{(e['ts'] - a) / 1e3:6.2f} ms  tid {tid:5d}  {e['dur']:7.1f} us  {'(gap %.2f ms) ' % (gap / 1e3) if gap > 300 else ''}{short(e['name'])}")
