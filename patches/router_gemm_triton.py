# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Router GEMV for MoE gates on Blackwell family 120 (GB10 / DGX Spark).

`GateLinear` with a bf16 weight and `out_dtype=float32` has no specialized
router kernel on family 120 and falls to a fp32 `F.linear` whose cuBLAS Gemv
takes ~120 us for 17 MB at M <= 8, on the critical path of every MoE layer.
The cuBLAS `torch.mm(..., out_dtype=float32)` tier is faster (65 us) but
segfaults inside `cudaGraphLaunch` for batches under 16 tokens replayed through
piecewise CUDA graphs on this stack. This kernel is a plain Triton launch:
bf16 x bf16 -> fp32 with per-K-block split and fp32 atomics, exact products,
fp32 accumulation. Batches above 16 tokens (prefill) use the fp32 GEMM.
"""

from __future__ import annotations

import torch

try:
    from vllm.triton_utils import tl, triton

    HAS_TRITON = True
except ImportError:  # pragma: no cover
    HAS_TRITON = False

BLOCK_M = 16
BLOCK_N = 32
BLOCK_K = 128
MAX_M = 16

if HAS_TRITON:

    @triton.jit
    def _router_gemm_kernel(
        x_ptr,
        w_ptr,
        out_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_wn,
        stride_om,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        K_PER_SPLIT: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_m = tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        m_mask = offs_m < M
        n_mask = offs_n < N
        k_base = pid_k * K_PER_SPLIT
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for kk in tl.range(0, K_PER_SPLIT, BLOCK_K):
            k = k_base + kk
            x = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + (k + offs_k)[None, :],
                mask=m_mask[:, None],
                other=0.0,
            )
            w = tl.load(
                w_ptr + offs_n[:, None] * stride_wn + (k + offs_k)[None, :],
                mask=n_mask[:, None],
                other=0.0,
            )
            acc += tl.dot(x, tl.trans(w), out_dtype=tl.float32)
        tl.atomic_add(
            out_ptr + offs_m[:, None] * stride_om + offs_n[None, :],
            acc,
            mask=m_mask[:, None] & n_mask[None, :],
        )


def _split_k(n: int, k: int) -> int:
    split = min(16, k // BLOCK_K)
    while split > 1 and (n // BLOCK_N) * split > 256:
        split //= 2
    return split


def router_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """x [M, K] bf16, weight [N, K] bf16 -> [M, N] float32 (M <= 16)."""
    m, k = x.shape
    n = weight.shape[0]
    out = torch.zeros((m, n), dtype=torch.float32, device=x.device)
    split = _split_k(n, k)
    _router_gemm_kernel[(triton.cdiv(n, BLOCK_N), split)](
        x,
        weight,
        out,
        m,
        n,
        k,
        x.stride(0),
        weight.stride(0),
        out.stride(0),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        K_PER_SPLIT=k // split,
        num_warps=4,
        num_stages=4,
    )
    return out
