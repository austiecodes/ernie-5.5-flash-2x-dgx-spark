#!/usr/bin/env python3
"""Triton split-K FP8 block-scaled GEMV: config sweep on the decode shapes that
DeepGEMM runs slowly (wo_a einsum 92 us, wo_b 79 us for 16.8 MB; its best
config does the same bytes in 59 us = 285 GB/s).

DRAM-streaming timing: 8 distinct weights cycled inside one CUDA graph (the
GB10 has 24 MB of L2). Result 2026-12-12: best 72 us (233 GB/s) for 16.8 MB
with any tile shape, 37 us for 8.4 MB, 21 us for 4.2 MB.

Run inside the serving container (vLLM and Triton live there):
    scp scripts/kernels/splitk_fp8_gemm.py scripts/sweep_gemv.py HOST:/tmp/
    ssh HOST 'docker cp /tmp/splitk_fp8_gemm.py CONTAINER:/tmp/ && docker cp /tmp/sweep_gemv.py CONTAINER:/tmp/
              && docker exec -e TRITON_CACHE_DIR=/root/.cache/ernie55/triton CONTAINER python3 /tmp/sweep_gemv.py'
"""
import pathlib
import sys
import time

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "kernels"))
from splitk_fp8_gemm import _splitk_block_fp8_gemm_kernel  # noqa: E402
from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8  # noqa: E402


def run(xq, xs, w, ws, BN, BK, split, warps, stages, M=6):
    N, K = w.shape
    out = torch.zeros(M, N, dtype=torch.float32, device=w.device)
    grid = (triton.cdiv(N, BN), split)
    _splitk_block_fp8_gemm_kernel[grid](
        xq, xs, w, ws, out, M, N, K, xq.stride(0), xs.stride(0), w.stride(0), ws.stride(0), out.stride(0),
        BLOCK_M=16, BLOCK_N=BN, BLOCK_K=BK, K_PER_SPLIT=K // split, num_warps=warps, num_stages=stages)
    return out


def timeit(fns):
    for f in fns[:2]:
        f()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for f in fns:
            f()
    torch.cuda.synchronize()
    s0 = torch.cuda.Event(enable_timing=True)
    s1 = torch.cuda.Event(enable_timing=True)
    s0.record()
    g.replay()
    s1.record()
    torch.cuda.synchronize()
    return s0.elapsed_time(s1) * 1e3 / len(fns)


dev = "cuda"
torch.manual_seed(0)
M = 6
for N, K, dg in [(4096, 4096, 79), (16384, 1024, 59), (2048, 4096, 39), (4096, 1024, 39)]:
    nc = 8  # 8 x 16.8 MB defeats the 24 MB L2 for the big shape
    ws_l = [(torch.randn(N, K, device=dev) * 0.02).to(torch.float8_e4m3fn) for _ in range(nc)]
    wss = [torch.rand((N + 127) // 128, K // 128, device=dev) + 0.5 for _ in range(nc)]
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    xq, xs = per_token_group_quant_fp8(x, 128)
    res = []
    for BN in (16, 32, 64, 128):
        if N % BN:
            continue
        for BK in (128, 256, 512):
            if K % BK:
                continue
            for split in (1, 2, 4, 8):
                if (K // split) % BK:
                    continue
                for warps in (2, 4, 8):
                    for stages in (2, 3, 4, 6):
                        try:
                            t = timeit([lambda i=i: run(xq, xs, ws_l[i], wss[i], BN, BK, split, warps, stages) for i in range(nc)])
                            res.append((t, BN, BK, split, warps, stages))
                        except Exception:
                            pass
    res.sort()
    print(f"N={N} K={K} ({N * K / 1e6:.1f} MB, deep_gemm {dg} us): " + " | ".join(
        f"{t:.1f}us BN={BN} BK={BK} sp={sp} w={w} st={st} ({N * K / t / 1e3:.0f} GB/s)" for t, BN, BK, sp, w, st in res[:4]))
    del ws_l, wss
