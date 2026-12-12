# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Research kernel: decode-time split-K GEMV for block-FP8 linears (M<=16).

Not installed in the image. Two measurements with it (2026-12-07 and 12-12,
HANDOFF.md): on the projections it was written for (fused q/kv N=1600,
attention gate N=4096/K=1024) it is 2.6-3x faster than DeepGEMM in isolation,
but those overlap longer kernels, so the step did not change; on the 16.8 MB
projections on the critical path (wo_a, wo_b) Triton tops out at ~233 GB/s
over every tile shape in scripts/sweep_gemv.py, against DeepGEMM's 285 GB/s
for the same bytes with its best config (59 us). DeepGEMM's 79/92 us there
is a config choice (sm120_dispatch.hpp), not a gap Triton closes. Kept for
the sweep and as an fp64-checked reference block-FP8 GEMV (exact to 1e-7).

The kernel splits K so a few hundred CTAs each stream one or more 128-wide K
blocks, accumulate in fp32, apply the (1,128) activation and (128,128) weight
scales per K block like DeepGEMM's 1D1D promotion, and atomically add their
partial sums. The class below is a DeepGEMM linear that routes M<=16 through
it and keeps a private copy of the original fp8 bytes and fp32 scales
(DeepGEMM requantizes its own copy in place).
"""

from __future__ import annotations

import torch

from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
)
from vllm.model_executor.kernels.linear.scaled_mm.deep_gemm import (
    DeepGemmFp8BlockScaledMMKernel,
)
from vllm.model_executor.kernels.linear.scaled_mm.ScaledMMLinearKernel import (
    FP8ScaledMMLinearLayerConfig,
)
from vllm.utils.deep_gemm import is_deep_gemm_e8m0_used
from vllm.logger import init_logger

logger = init_logger(__name__)

BLOCK_M = 16
BLOCK_N = 64
BLOCK_K = 128
MAX_WEIGHTS = 2**23  # 8.4M weights: the latency-bound projections at decode

try:
    from vllm.triton_utils import tl, triton

    HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only builds
    HAS_TRITON = False

if HAS_TRITON:

    @triton.jit
    def _splitk_block_fp8_gemm_kernel(
        x_ptr,
        xs_ptr,
        w_ptr,
        ws_ptr,
        out_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_xsm,
        stride_wn,
        stride_wsn,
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
        # BLOCK_N divides the 128-wide scale block, so one weight scale serves the tile.
        ws_row = (pid_n * BLOCK_N) // 128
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
            xs = tl.load(xs_ptr + offs_m * stride_xsm + k // 128, mask=m_mask, other=0.0)
            ws = tl.load(ws_ptr + ws_row * stride_wsn + k // 128)
            part = tl.dot(x, tl.trans(w), out_dtype=tl.float32)
            acc += part * (xs * ws)[:, None]
        tl.atomic_add(
            out_ptr + offs_m[:, None] * stride_om + offs_n[None, :],
            acc,
            mask=m_mask[:, None] & n_mask[None, :],
        )


def _split_k(n: int, k: int) -> int:
    """Largest power of two up to 8 that keeps K_PER_SPLIT a multiple of 128 and
    gives at least ~256 CTAs when N allows it."""
    split = min(8, k // BLOCK_K)
    while split > 1 and (n // BLOCK_N) * split > 512:
        split //= 2
    return split


def splitk_block_fp8_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
) -> torch.Tensor:
    """x [M, K] bf16, weight [N, K] fp8 e4m3, weight_scale [N/128, K/128] fp32 -> [M, N] bf16."""
    m, k = x.shape
    n = weight.shape[0]
    xq, xs = per_token_group_quant_fp8(x, 128)
    out = torch.zeros((m, n), dtype=torch.float32, device=x.device)
    split = _split_k(n, k)
    grid = (triton.cdiv(n, BLOCK_N), split)
    _splitk_block_fp8_gemm_kernel[grid](
        xq,
        xs,
        weight,
        weight_scale,
        out,
        m,
        n,
        k,
        xq.stride(0),
        xs.stride(0),
        weight.stride(0),
        weight_scale.stride(0),
        out.stride(0),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        K_PER_SPLIT=k // split,
        num_warps=4,
        num_stages=3,
    )
    return out.to(torch.bfloat16)


class SplitKFp8BlockScaledMMKernel(DeepGemmFp8BlockScaledMMKernel):
    """DeepGEMM block-FP8 linear whose M<=16 batches run the split-K GEMV above."""

    @classmethod
    def can_implement(
        cls,
        config: FP8ScaledMMLinearLayerConfig,
    ) -> tuple[bool, str | None]:
        can, reason = super().can_implement(config)
        if not can:
            return can, reason
        if not HAS_TRITON:
            return False, "Triton not available"
        if is_deep_gemm_e8m0_used():
            # UE8M0 requantizes the weight bytes; the split-K kernel reads the original scales.
            return False, "UE8M0 scales"
        n, k = config.weight_shape
        if n % BLOCK_N != 0 or k % BLOCK_K != 0:
            return False, f"needs N % {BLOCK_N} == 0 and K % {BLOCK_K} == 0"
        if n * k > MAX_WEIGHTS:
            return False, "large projection stays on DeepGEMM"
        return True, None

    def process_weights_after_loading(self, layer: torch.Module) -> None:
        params = self._get_layer_params(layer)
        scale = params.block_scale
        if scale.dtype != torch.float32:
            scale = scale.to(torch.float32)
        layer._splitk_weight_scale = scale.contiguous()
        super().process_weights_after_loading(layer)
        # Compile and load the kernel before CUDA-graph capture.
        n, k = layer._splitk_weight_scale.shape[0] * 128, layer._splitk_weight_scale.shape[1] * 128
        w = self._get_layer_params(layer).weight
        splitk_block_fp8_gemm(torch.zeros((BLOCK_M, k), dtype=torch.bfloat16, device=w.device), w, layer._splitk_weight_scale)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if x.numel() // x.shape[-1] > BLOCK_M:
            return super().apply_weights(layer, x, bias, **kwargs)
        params = self._get_layer_params(layer)
        out = splitk_block_fp8_gemm(
            x.reshape(-1, x.shape[-1]),
            params.weight,
            layer._splitk_weight_scale,
        )
        if bias is not None:
            out = out + bias
        return out.view(*x.shape[:-1], out.shape[-1])
