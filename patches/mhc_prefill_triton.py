# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill Triton kernels for mHC (hc_mult=4) on Blackwell family 120 (GB10).

For prefill batches where ``residual_cur`` exceeds GB10's 24 MiB L2 cache
(``M >= 768`` at ``H=4096, hc_mult=4`` -> >= 24 MiB), the unfused prefill path
runs three kernels that traffic ``residual_cur`` across DRAM three times:
  1. ``mhc_post_tilelang`` (writes ``residual_cur``)
  2. ``deep_gemm::sm120_tf32_hc_prenorm_gemm`` (re-reads ``residual_cur``)
  3. ``mhc_pre_big_fuse_with_norm_tilelang`` (re-reads ``residual_cur``, low
     occupancy at 96 threads / 29 KB smem)

This module fuses (1) + (2) into one register/TMA-friendly Triton kernel using
``tf32x3`` tensor-core accumulation (full FP32 precision, eliminating the 134 MB
re-read at M=4096 and the DeepGEMM TF32 latency spikes), replaces (3) with a
register-resident Triton kernel for ERNIE 5.5's ``1 / (sqrt(mean) + eps)`` RMS
factor, and provides a standalone ``mhc_post_triton`` at GB10's copy ceiling.
"""

from __future__ import annotations

import torch

from vllm.platforms import current_platform

try:
    from vllm.triton_utils import tl, triton

    HAS_TRITON = True
except ImportError:  # pragma: no cover
    HAS_TRITON = False

# Below 768 tokens (24 MiB at H=4096, hc_mult=4), residual_cur fits in GB10's
# 24 MiB L2 cache and the existing TileLang + DeepGEMM path stays L2-resident.
MIN_M = 768
_HC_MULT = 4
_HC_MULT3 = 24
_FUSED_BLOCK_M = 16
_FUSED_BLOCK_H = 128

if HAS_TRITON:

    @triton.jit
    def _mhc_post_hc4_kernel(
        comb_ptr,
        res_ptr,
        post_ptr,
        x_ptr,
        out_ptr,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1)
        offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)

        p_base = post_ptr + pid_m * 4
        pm0 = tl.load(p_base + 0)
        pm1 = tl.load(p_base + 1)
        pm2 = tl.load(p_base + 2)
        pm3 = tl.load(p_base + 3)

        c_base = comb_ptr + pid_m * 16
        c00 = tl.load(c_base + 0)
        c01 = tl.load(c_base + 1)
        c02 = tl.load(c_base + 2)
        c03 = tl.load(c_base + 3)
        c10 = tl.load(c_base + 4)
        c11 = tl.load(c_base + 5)
        c12 = tl.load(c_base + 6)
        c13 = tl.load(c_base + 7)
        c20 = tl.load(c_base + 8)
        c21 = tl.load(c_base + 9)
        c22 = tl.load(c_base + 10)
        c23 = tl.load(c_base + 11)
        c30 = tl.load(c_base + 12)
        c31 = tl.load(c_base + 13)
        c32 = tl.load(c_base + 14)
        c33 = tl.load(c_base + 15)

        x_val = tl.load(
            x_ptr + pid_m * H + offs_h, eviction_policy="evict_first"
        ).to(tl.float32)
        r_base = res_ptr + pid_m * (4 * H) + offs_h
        r0 = tl.load(r_base + 0 * H, eviction_policy="evict_first").to(tl.float32)
        r1 = tl.load(r_base + 1 * H, eviction_policy="evict_first").to(tl.float32)
        r2 = tl.load(r_base + 2 * H, eviction_policy="evict_first").to(tl.float32)
        r3 = tl.load(r_base + 3 * H, eviction_policy="evict_first").to(tl.float32)

        o_base = out_ptr + pid_m * (4 * H) + offs_h
        o0 = pm0 * x_val + c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3
        tl.store(o_base + 0 * H, o0.to(tl.bfloat16), eviction_policy="evict_first")
        o1 = pm1 * x_val + c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3
        tl.store(o_base + 1 * H, o1.to(tl.bfloat16), eviction_policy="evict_first")
        o2 = pm2 * x_val + c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3
        tl.store(o_base + 2 * H, o2.to(tl.bfloat16), eviction_policy="evict_first")
        o3 = pm3 * x_val + c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3
        tl.store(o_base + 3 * H, o3.to(tl.bfloat16), eviction_policy="evict_first")

    @triton.jit
    def _mhc_post_prenorm_gemm_hc4_kernel(
        comb_ptr,
        res_ptr,
        post_ptr,
        x_ptr,
        fn_ptr,
        res_out_ptr,
        gemm_out_ptr,
        sqrsum_ptr,
        M,
        H: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = offs_m < M
        offs_m64 = offs_m.to(tl.int64)

        acc = tl.zeros((BLOCK_M, 32), dtype=tl.float32)
        sqr_tile = tl.zeros((BLOCK_M, BLOCK_H), dtype=tl.float32)

        offs_n = tl.arange(0, 32)
        n_mask = offs_n < 24

        for h_step in range(0, H, BLOCK_H):
            offs_h = h_step + tl.arange(0, BLOCK_H)
            mh_mask = m_mask[:, None]

            x_b = tl.load(
                x_ptr + offs_m64[:, None] * H + offs_h[None, :],
                mask=mh_mask,
                other=0.0,
                eviction_policy="evict_first",
            )
            r_base = res_ptr + offs_m64[:, None] * (4 * H) + offs_h[None, :]
            r0_b = tl.load(
                r_base + 0 * H,
                mask=mh_mask,
                other=0.0,
                eviction_policy="evict_first",
            )
            r1_b = tl.load(
                r_base + 1 * H,
                mask=mh_mask,
                other=0.0,
                eviction_policy="evict_first",
            )
            r2_b = tl.load(
                r_base + 2 * H,
                mask=mh_mask,
                other=0.0,
                eviction_policy="evict_first",
            )
            r3_b = tl.load(
                r_base + 3 * H,
                mask=mh_mask,
                other=0.0,
                eviction_policy="evict_first",
            )

            o_base = res_out_ptr + offs_m64[:, None] * (4 * H) + offs_h[None, :]
            fn_base = fn_ptr + offs_n[:, None] * (4 * H) + offs_h[None, :]

            # Runtime loop over j keeps one fn tile in shared memory instead of four.
            for j in range(4):
                pm_j = tl.load(
                    post_ptr + offs_m64 * 4 + j, mask=m_mask, other=0.0
                )[:, None]
                c_base = comb_ptr + offs_m64 * 16 + j
                c0j = tl.load(c_base + 0, mask=m_mask, other=0.0)[:, None]
                c1j = tl.load(c_base + 4, mask=m_mask, other=0.0)[:, None]
                c2j = tl.load(c_base + 8, mask=m_mask, other=0.0)[:, None]
                c3j = tl.load(c_base + 12, mask=m_mask, other=0.0)[:, None]

                oj_f = pm_j * x_b.to(tl.float32)
                oj_f = oj_f + c0j * r0_b.to(tl.float32)
                oj_f = oj_f + c1j * r1_b.to(tl.float32)
                oj_f = oj_f + c2j * r2_b.to(tl.float32)
                oj_f = oj_f + c3j * r3_b.to(tl.float32)
                oj_b = oj_f.to(tl.bfloat16)
                tl.store(
                    o_base + j * H,
                    oj_b,
                    mask=mh_mask,
                    eviction_policy="evict_first",
                )

                oj = oj_b.to(tl.float32)
                sqr_tile += oj * oj
                fn_j = tl.load(
                    fn_base + j * H,
                    mask=n_mask[:, None],
                    other=0.0,
                    eviction_policy="evict_last",
                )
                acc = tl.dot(oj, tl.trans(fn_j), acc, input_precision="tf32x3")

        sqr = tl.sum(sqr_tile, axis=1)
        g_base = gemm_out_ptr + offs_m64[:, None] * 24 + offs_n[None, :]
        tl.store(g_base, acc, mask=m_mask[:, None] & n_mask[None, :])
        tl.store(sqrsum_ptr + offs_m64, sqr, mask=m_mask)

    @triton.jit
    def _mhc_pre_big_fuse_norm_hc4_kernel(
        gemm_out_ptr,
        sqrsum_ptr,
        hc_scale_ptr,
        hc_base_ptr,
        res_ptr,
        post_out_ptr,
        comb_out_ptr,
        layer_in_ptr,
        norm_w_ptr,
        H: tl.constexpr,
        RMS_EPS: tl.constexpr,
        HC_PRE_EPS: tl.constexpr,
        HC_SINKHORN_EPS: tl.constexpr,
        HC_POST_MULT: tl.constexpr,
        SINKHORN_REPEAT: tl.constexpr,
        NORM_EPS: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)

        s_acc = tl.load(sqrsum_ptr + pid)
        rms_inv = 1.0 / (tl.sqrt(s_acc / (4.0 * H)) + RMS_EPS)

        scale0 = tl.load(hc_scale_ptr + 0)
        scale1 = tl.load(hc_scale_ptr + 1)
        scale2 = tl.load(hc_scale_ptr + 2)

        bg = gemm_out_ptr + pid * 24
        p0 = (
            tl.sigmoid(tl.load(bg + 0) * rms_inv * scale0 + tl.load(hc_base_ptr + 0))
            + HC_PRE_EPS
        )
        p1 = (
            tl.sigmoid(tl.load(bg + 1) * rms_inv * scale0 + tl.load(hc_base_ptr + 1))
            + HC_PRE_EPS
        )
        p2 = (
            tl.sigmoid(tl.load(bg + 2) * rms_inv * scale0 + tl.load(hc_base_ptr + 2))
            + HC_PRE_EPS
        )
        p3 = (
            tl.sigmoid(tl.load(bg + 3) * rms_inv * scale0 + tl.load(hc_base_ptr + 3))
            + HC_PRE_EPS
        )

        offs4 = tl.arange(0, 4)
        post_mix = (
            tl.sigmoid(
                tl.load(bg + 4 + offs4) * rms_inv * scale1
                + tl.load(hc_base_ptr + 4 + offs4)
            )
            * HC_POST_MULT
        )
        tl.store(post_out_ptr + pid * 4 + offs4, post_mix)

        offs_16 = tl.arange(0, 4)[:, None] * 4 + tl.arange(0, 4)[None, :]
        cm = (
            tl.load(bg + 8 + offs_16) * rms_inv * scale2
            + tl.load(hc_base_ptr + 8 + offs_16)
        )

        row_max = tl.max(cm, axis=1)[:, None]
        cm = tl.exp(cm - row_max)
        row_sum = tl.sum(cm, axis=1)[:, None]
        cm = cm / row_sum + HC_SINKHORN_EPS
        col_sum = tl.sum(cm, axis=0)[None, :]
        cm = cm / (col_sum + HC_SINKHORN_EPS)

        for _ in range(SINKHORN_REPEAT - 1):
            row_sum = tl.sum(cm, axis=1)[:, None]
            cm = cm / (row_sum + HC_SINKHORN_EPS)
            col_sum = tl.sum(cm, axis=0)[None, :]
            cm = cm / (col_sum + HC_SINKHORN_EPS)

        tl.store(comb_out_ptr + pid * 16 + offs_16, cm)

        offs_h = tl.arange(0, BLOCK_H)
        h_mask = offs_h < H
        r_base = res_ptr + pid * (4 * H) + offs_h
        r0 = tl.load(
            r_base + 0 * H, mask=h_mask, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
        r1 = tl.load(
            r_base + 1 * H, mask=h_mask, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
        r2 = tl.load(
            r_base + 2 * H, mask=h_mask, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
        r3 = tl.load(
            r_base + 3 * H, mask=h_mask, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)

        ol = p0 * r0 + p1 * r1 + p2 * r2 + p3 * r3
        sumsq = tl.sum(ol * ol, axis=0)
        rsqrt_norm = tl.rsqrt(sumsq / H + NORM_EPS)
        ol_bf16 = ol.to(tl.bfloat16).to(tl.float32)
        w = tl.load(
            norm_w_ptr + offs_h, mask=h_mask, other=0.0, eviction_policy="evict_last"
        ).to(tl.float32)
        out = (ol_bf16 * rsqrt_norm * w).to(tl.bfloat16)
        tl.store(
            layer_in_ptr + pid * H + offs_h,
            out,
            mask=h_mask,
            eviction_policy="evict_first",
        )


def can_use_post_triton(
    num_tokens: int, hc_mult: int, hidden_size: int, device: torch.device
) -> bool:
    return (
        HAS_TRITON
        and device.type == "cuda"
        and current_platform.is_device_capability_family(120)
        and num_tokens >= MIN_M
        and hc_mult == _HC_MULT
        and hidden_size % _FUSED_BLOCK_H == 0
    )


def can_use_prefill_triton(
    num_tokens: int, hc_mult: int, hidden_size: int, device: torch.device
) -> bool:
    return (
        can_use_post_triton(num_tokens, hc_mult, hidden_size, device)
        and hidden_size <= 4096
    )


def mhc_post_triton(
    comb_res_mix: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    x: torch.Tensor,
    out: torch.Tensor,
) -> None:
    num_tokens, _, hidden_size = residual.shape
    block_h = 2048 if hidden_size % 2048 == 0 else (
        1024 if hidden_size % 1024 == 0 else _FUSED_BLOCK_H
    )
    _mhc_post_hc4_kernel[(num_tokens, hidden_size // block_h)](
        comb_res_mix.contiguous(),
        residual.contiguous(),
        post_layer_mix.contiguous(),
        x.contiguous(),
        out,
        H=hidden_size,
        BLOCK_H=block_h,
        num_warps=8 if block_h >= 1024 else 4,
    )


def mhc_post_prenorm_gemm_triton(
    comb_res_mix: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    x: torch.Tensor,
    fn: torch.Tensor,
    residual_cur: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_tokens, _, hidden_size = residual.shape
    gemm_out = torch.empty(
        1, num_tokens, _HC_MULT3, dtype=torch.float32, device=residual.device
    )
    sqrsum = torch.empty(
        1, num_tokens, dtype=torch.float32, device=residual.device
    )
    _mhc_post_prenorm_gemm_hc4_kernel[(triton.cdiv(num_tokens, _FUSED_BLOCK_M),)](
        comb_res_mix.contiguous(),
        residual.contiguous(),
        post_layer_mix.contiguous(),
        x.contiguous(),
        fn.contiguous(),
        residual_cur,
        gemm_out.view(num_tokens, _HC_MULT3),
        sqrsum.view(num_tokens),
        num_tokens,
        H=hidden_size,
        BLOCK_M=_FUSED_BLOCK_M,
        BLOCK_H=_FUSED_BLOCK_H,
        num_warps=4,
        num_stages=2,
    )
    return gemm_out, sqrsum


def mhc_pre_big_fuse_with_norm_triton(
    gemm_out_mul: torch.Tensor,
    gemm_out_sqrsum: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    layer_input: torch.Tensor,
    norm_weight: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    norm_eps: float,
) -> None:
    num_tokens, _, hidden_size = residual.shape
    assert gemm_out_mul.shape == (1, num_tokens, _HC_MULT3)
    assert gemm_out_sqrsum.shape == (1, num_tokens)
    _mhc_pre_big_fuse_norm_hc4_kernel[(num_tokens,)](
        gemm_out_mul.view(num_tokens, _HC_MULT3),
        gemm_out_sqrsum.view(num_tokens),
        hc_scale.contiguous(),
        hc_base.contiguous(),
        residual,
        post_mix,
        comb_mix,
        layer_input,
        norm_weight,
        H=hidden_size,
        RMS_EPS=rms_eps,
        HC_PRE_EPS=hc_pre_eps,
        HC_SINKHORN_EPS=hc_sinkhorn_eps,
        HC_POST_MULT=hc_post_mult_value,
        SINKHORN_REPEAT=sinkhorn_repeat,
        NORM_EPS=norm_eps,
        BLOCK_H=triton.next_power_of_2(hidden_size),
        num_warps=8,
    )
