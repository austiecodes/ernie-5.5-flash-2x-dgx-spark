#!/usr/bin/env python3
"""Summarise a vLLM torch-profiler trace (scripts/profile-ernie.sh output).

Prints GPU time by category, the top kernels, their duration spread, and a
per-decode-step budget. The step count is derived from the b12x MoE kernel:
one call per MoE layer per forward, 42 MoE layers for ERNIE-5.5-Flash
(43 hidden layers, first_k_dense_replace=1). The first forward is the prefill.

Usage: python3 trace_summary.py TRACE.json.gz [...]      (one block per trace)
"""
from __future__ import annotations

import gzip
import json
import re
import statistics
import sys

MOE_LAYERS = 42

RULES = (
    ("nccl", "nccl"), ("dspark", "dspark"), ("draft", "dspark"), ("markov", "dspark"),
    ("indexer", "indexer"), ("topk", "indexer"), ("top_k", "indexer"),
    ("moe", "moe"), ("situ", "moe"), ("tinydecode", "moe"), ("expert", "moe"), ("routing", "moe"),
    ("sparse_mla", "attn"), ("mla", "attn"), ("fmha", "attn"), ("attn", "attn"), ("attention", "attn"),
    ("gemm", "gemm"), ("cutlass", "gemm"), ("nvjet", "gemm"), ("matmul", "gemm"), ("cublas", "gemm"),
    ("norm", "norm/quant"), ("quant", "norm/quant"), ("scaled", "norm/quant"), ("cast", "norm/quant"),
    ("rope", "rope"), ("elementwise", "elementwise"), ("vectorized", "elementwise"), ("reduce", "elementwise"),
    ("sigmoid", "elementwise"), ("mul", "elementwise"), ("sample", "sample"), ("softmax", "sample"),
    ("argmax", "sample"), ("sort", "sample"), ("embedding", "embed"),
    ("memcpy", "memcpy/memset"), ("memset", "memcpy/memset"), ("copy", "copy"), ("cat", "copy"), ("fill", "copy"),
)
STEP_KERNELS = (
    ("MoE expert GEMM", "MoEDynamicKernelSitu"),
    ("dense FP8 GEMM", "sm120_fp8_fp4_gemm"),
    ("cutlass Kernel2", "cutlass::Kernel2"),
    ("draft GEMV (cuBLAS)", "gemmSN_TN_kernel"),
    ("NCCL all-reduce", "AllReduce_Sum_bf16_RING_LL"),
    ("sparse MLA decode", "sparse_mla_decode"),
    ("DSpark Markov draft", "markov_multimax"),
)


def category(name: str) -> str:
    s = name.lower()
    for key, label in RULES:
        if key in s:
            return label
    return "other"


def short(name: str) -> str:
    n = re.sub(r"<[^>]*>", "", name)
    n = re.sub(r"\(.*$", "", n)
    return n.strip()[:72]


def summarize(path: str) -> None:
    events = json.load(gzip.open(path))["traceEvents"]
    kernels = [e for e in events if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    if not kernels:
        print(f"{path}: no kernels")
        return
    t0 = min(e["ts"] for e in kernels)
    t1 = max(e["ts"] + e["dur"] for e in kernels)
    span, busy = t1 - t0, sum(e["dur"] for e in kernels)
    print(f"==== {path.rsplit('/', 1)[-1]}")
    print(f"kernels {len(kernels)} | span {span / 1e3:.0f} ms | GPU busy {busy / 1e3:.0f} ms "
          f"({100 * busy / span:.0f}% of span; >100% means concurrent streams)")

    by_cat: dict[str, float] = {}
    by_name: dict[str, float] = {}
    count: dict[str, int] = {}
    for e in kernels:
        c = category(e["name"])
        by_cat[c] = by_cat.get(c, 0.0) + e["dur"]
        n = short(e["name"])
        by_name[n] = by_name.get(n, 0.0) + e["dur"]
        count[n] = count.get(n, 0) + 1
    print("-- GPU time by category --")
    for c, d in sorted(by_cat.items(), key=lambda x: -x[1]):
        print(f"  {c:14s} {d / 1e3:8.1f} ms {100 * d / busy:5.1f}%")
    print("-- top 20 kernels --")
    for n, d in sorted(by_name.items(), key=lambda x: -x[1])[:20]:
        print(f"  {d / 1e3:7.1f} ms {100 * d / busy:5.1f}%  n={count[n]:5d}  avg {d / count[n]:7.1f} us  [{category(n)}] {n}")

    moe = sorted((e for e in kernels if STEP_KERNELS[0][1] in e["name"]), key=lambda e: e["ts"])
    steps = round(len(moe) / MOE_LAYERS) or 1
    print(f"-- per decode step ({steps} forwards, {len(moe) / steps:.1f} MoE calls each; prefill included in totals) --")
    for label, sub in STEP_KERNELS:
        d = [e["dur"] for e in kernels if sub in e["name"]]
        if d:
            print(f"  {label:22s} n/step {len(d) / steps:6.1f}  p50 {statistics.median(d):7.1f} us  "
                  f"p90 {sorted(d)[int(len(d) * 0.9)]:7.1f}  sum/step {sum(d) / steps / 1e3:6.1f} ms")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        summarize(p)
