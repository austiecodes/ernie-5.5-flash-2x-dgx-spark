# Handoff: ERNIE-5.5-Flash-Preview on two DGX Sparks

Date: 2026-12-01. Repo state: see `git log` on `main`; the deployment subset
(compose, env, scripts, patches) is on dgx0 in `~/ernie-5.5-flash-2x-dgx-spark/`.
Service runs image `ernie55-dual-spark:v0.3.2-gb10` (v0.3.0 plus patch 10, inactive by default) with `NUM_SPEC_TOKENS=5`
on `http://127.0.0.1:8898/v1`, model `baidu/ERNIE-5.5-Flash-Preview`,
thinking in the `reasoning` field.

## Goal

Phase 1 (done): make the deployment correct, observable and reproducible.
Phase 2 (in progress): decode performance for single-stream code and chat.

## What the system is

- dgx0 (head, rank 0, `10.0.0.1`, also the desktop node) + dgx1 (worker, rank 1,
  `10.0.0.2`), GB10 / SM121, 121 GiB unified memory each, ConnectX-7 RoCEv2.
- vLLM 0.32.0 + Baidu `vLLM-ERNIE` plugin (`ba322a5`) + Xdd-xund v0.3.0 SM121
  patch set plus one `--linear-backend` fix, ten patches (`patches/patch_gb10_ernie55.py`).
- DSpark speculative decoding (3-layer block draft, trained block size 7),
  k=5, FlashIndexer on, TP=2 over NCCL (RING_LL).
- Model: 43 layers (36 HCA + 6 DSA sparse-attention, layer 0 dense), 512
  experts, top-10, hidden 4096, FP8 dense + MXFP4 experts (3.55 MB per expert
  per rank), 80.51 GiB weights per node, bf16 `lm_head` (824 MB per rank).

## Done in this session (2026-11-30 evening to 12-01)

1. **k sweep with a cost model.** Bench `step_ms` now includes the bonus token
   (`TPOT x (1 + accepted/step)`; the old value understated the step by
   25-40%) and the bench prints the per-position acceptance
   `P(>=i drafts accepted)` from `/metrics`, which gives E[tokens/step] for
   every k from one run. Findings (`results/bench-*-k3b.md`, `-k5.md`,
   `-k7b.md`):
   - Step time depends on k only: `~54 + 3.1 k` ms at C=1 (k=3: 62, k=5: 70,
     k=7: 75 ms); at C=4 roughly 1.6x that.
   - Per-position acceptance does not depend on k (k=3 and k=7 runs agree on
     positions 1-3 within noise), so tok/s(k) = E_k / step(k).
   - Greedy code keeps accepting at position 7 (0.90, 0.76, 0.66, 0.55, 0.41,
     0.34, 0.30); prose and thinking collapse after position 3 (0.71, 0.43,
     0.23, 0.11, 0.04, 0.01, 0.01). Code wants k=7 (+4% over k=5), prose and
     chat want k=3 (+4-10% over k=5), k=5 is the geometric-mean compromise for
     "code + chat" and is now the default. The earlier "34 tok/s on prose at
     k=7" was a hard text sample, not a k effect.
   - Accepted-per-step numbers from single runs swing +-30% with the text;
   compare step times and per-position rates, not one run's tok/s.
2. **Router gate GEMM: diagnosed, fix reverted.** The plugin builds the MoE
   `GateLinear` with `params_dtype=float32`, an upcast of the bf16 checkpoint
   tensors. On GB10 every specialized router kernel in vLLM 0.32's `GateLinear`
   is gated out, so the gate falls to a fp32 `F.linear` whose `gemmSN` Gemv
   takes 120 us for 17 MB and sits on the critical path of every MoE layer
   (gate and `fc1_latent_proj` run in parallel; the gate is the longer one).
   A patch that kept the weight bf16 (enabling the cuBLAS
   `torch.mm(..., out_dtype=float32)` tier, 65 us) cut step time 2-9% at k=5
   and passed the smoke test and a whole quick bench, but **image
   `v0.3.1-gb10` is broken**: any batch below 16 tokens replayed through the
   piecewise CUDA graphs segfaults in `cudaGraphLaunch` on both ranks (a
   3-token prompt; the 9-token prefill tail chunk of a 16K prompt; 24- and
   40-token prompts are fine). Reproduced at k=7 and k=5, never on v0.3.0.
   Patch removed, image tag back to `v0.3.0-gb10`; do not use the v0.3.1 image
   still present on both nodes. The safe route to the same gain is a Triton
   bf16 x bf16 -> fp32 GEMV for the router (M<=16, N=1024, K=4096).
   vLLM's crash dump (`dump_input.py` line in the engine log) gives the exact
   `SchedulerOutput` of the dying step.
3. **Trace re-analysis** (`scripts/step_budget.py`, new; budget in DEPLOY.md):
   the "cutlass::Kernel2 68 us p90 tail" was two 3.3 ms `lm_head` GEMVs per
   step (6.6 ms, 9%), not the indexer; the dense GEMM family is at the
   bandwidth ceiling only for the 16.8 MB projections, the N=2048 ones
   (`fc1/fc2_latent_proj`, shared expert) run at ~155 GB/s (11 ms/step of
   headroom); TinyDecode is selected for M<=3 by design (patch 7), so it never
   runs at k>=3; `draft_sample_method` is moot for T=0 traffic (the gumbel
   kernel does a plain argmax at temperature 0).
4. **Adaptive verification (per-request k) is blocked on GB10.** vLLM 0.32 has
   `speculative_config.enable_adaptive_verification` for dspark (confidence
   head is in the checkpoint: `model.mtp.confidence_head.projection`), but
   `DeepseekV32IndexerBackend.supports_device_cpu_query_lens_mismatch` gates
   on capability family 100 or 90 and the SM120 sparse-MLA metadata builder
   reports no varlen cudagraph bound, so the manager raises at startup. A
   kernel/builder port, not a flag.
5. **Dense GEMM backends A/B'd, no gain.** vLLM 0.32 has a native SM120
   block-FP8 GEMM (`B12xFp8BlockScaledMMKernel`, exact 128x128 scales) four
   places below DeepGEMM in the `auto` order. Patch 10 (`--linear-backend`
   falls back to the automatic order per layer; grouped-BMM `wo_a` stays on
   DeepGEMM whose `fp8_einsum` layout it needs) made `LINEAR_BACKEND=b12x`
   startable on image `v0.3.2-gb10`. Result at k=5: dense family 26.2 ms/step
   (b12x 23.0 + DeepGEMM 3.2) vs 25.1 with DeepGEMM alone; code C=1 step
   69.8 vs 70-73 ms. Both libraries run the small-N projections at 60-110 us
   for 4-8 MB, latency-bound (too few CTAs, long K loop), so the 11 ms/step
   of headroom needs a split-K GEMV written for M<=8, not a backend swap.
   **Written and measured, no end-to-end gain, removed.** A split-K Triton
   GEMV for M<=16 (exact to fp32 rounding against an fp64 block-promotion
   reference; DRAM-streaming 34.7 us for the 6.5 MB fused q/kv projection vs
   91 on DeepGEMM, 24.4 us for the 4.2 MB attention gate vs 74) ran on image
   `v0.3.3-gb10` and left the step at 66 ms: those projections overlap longer
   kernels (`wq_b`, attention) on aux streams, so they are not on the
   critical path, and the kernel's extra memory-level parallelism slowed the
   concurrent DeepGEMM calls (59 -> 91 us, 40 -> 60 us). Two facts for the
   next kernel attempt: (a) the per-HCA-layer critical path is the q-proj
   pair (91 us) -> `wo_a` einsum (92) -> `wo_b` (79) -> router gate (120; the
   parallel `fc1_latent_proj` is only 40) -> MoE expert kernel (530); (b) the
   SM120 DeepGEMM dispatch accepts only packed UE8M0 scales and requantizes
   weights in place with per-row power-of-two scales, so nothing can share
   its weight tensor without reading that layout. Generic Triton block-FP8
   (`LINEAR_BACKEND=triton`) is 5-7% slower than DeepGEMM.
   `results/bench-20261207-051*-k5-splitk.md`, `-k5-triton.md`, `-k5-b12x.md`.
6. Tooling: SSH key for `user@head-node` installed (the sweep script
   works as designed); `IMAGE` added to `FORWARDED_VARS` so an image override
   reaches the worker; `.env.ernie.example` carries the new defaults and the
   k rationale.

## Verified numbers (2026-12-01, image v0.3.0 = v0.3.2 at runtime, k=5, full matrix)

| Metric | Value |
| --- | --- |
| Warm start to `/v1/models` | 13.0-13.5 min (unchanged) |
| KV cache per node on the 12-07 engines | 439,698 tokens (19.92 GiB); 391,552 on 11-30/12-01. vLLM reports 47.8 KB per token now against 52.7 before; cause not investigated, needle tests pass |
| Greedy code prompt, C=1 | 65.0 tok/s, 4.7 tokens/step, 72 ms/step (quick runs 58-65) |
| Greedy code prompt, C=4 | 132 tok/s aggregate |
| Greedy corpus text, C=1 / C=2 / C=4 / C=8 | 39.2 / 53.0 / 82.2 / 119.7 tok/s aggregate; 2.8 tokens/step, 71 ms/step at C=1 |
| Chat (thinking on), C=4 / C=8 | 76.1 / 116.0 tok/s aggregate; first `reasoning` 1.5-1.9 s, first `content` after ~300 thinking tokens |
| Prefill, C=1, 1K..130K | 1,330-2,050 tok/s; 130K TTFT 70 s |
| Needle, 3 pass phrases, 32K / 64K / 130K | 3/3 at every depth (first recorded 130K pass) |
| Step time at C=1, k=3 / 5 / 7 | 62 / 70 / 75 ms |

Raw table: `results/bench-20261201-020701-k5-v030-full.md`; the 2026-12-07
backend A/B on the same engine is `results/bench-20261207-023601-k5-dg-base.md`
(DeepGEMM, 70.6 / 115.8 / 73.3 ms) against `-k5-b12x`, `-k5-triton`, `-k5-splitk`.
Earlier matrices: k=7
on v0.3.0 in `results/bench-20261129-214538.md`; the k sweep quick runs are
tagged `k7b`, `k5`, `k3b` (v0.3.0) and `k5-gatebf16` (the reverted v0.3.1 image);
the v0.3.1 prefill crash is in `results/bench-20261201-011058-k5-v031-prefill.md`
(the k=7 crash on the 3-token prompt happened before the bench started; its
scheduler dump is in the engine log of that container).

## Open question: the head loads 3.5x slower than the worker

Unchanged; see DEPLOY.md ("Known follow-up"). Every restart costs ~13.3 min
(581 s of it the head's shard load). Experiments, one restart each: role swap
(swap `HEAD_IP`, `WORKER_IP`, `WORKER_SSH`, `MASTER_ADDR` in `.env.ernie`),
`MBX_LOAD_DROP_CACHE=0`, `SAFETENSORS_PREFETCH_THREADS=8` with
`--safetensors-load-strategy prefetch`.

## How to operate

- All scripts run on the head node from the repo directory: `scripts/start-ernie.sh`
  (pre-flight, sync, worker first, poll, smoke), `stop-ernie.sh`, `status-ernie.sh`,
  `logs-ernie.sh [head|worker|both]`, `smoke-ernie.sh`, `check-prereqs.sh`,
  `build-image.sh`, `profile-ernie.sh [max_tokens] [prompt]`.
- Shell overrides of the `FORWARDED_VARS` in `scripts/lib.sh` (now including
  `IMAGE`) reach both ranks: `NUM_SPEC_TOKENS=7 scripts/start-ernie.sh --skip-check --no-smoke`.
  Launch long remote jobs detached: `ssh -n host 'cd dir && VAR=x nohup scripts/start-ernie.sh ... > /tmp/x.log 2>&1 < /dev/null & disown'`.
- Bench runs on the workstation: `cd bench && uv run python bench_ernie.py --quick
  --tag <tag> [decode code prefill chat needle]`. Use `PYTHONUNBUFFERED=1` when
  redirecting to a file. The `step` column is the bonus-inclusive step time.
- k sweep: `scripts/sweep-spec-tokens.sh 3 5 7` from the workstation.
- Profiler: `scripts/profile-ernie.sh 128` prints the per-step budget for both
  ranks; `scripts/step_budget.py TRACE` adds the router-gate kernel sequence.
- Access from the workstation: key-based SSH to `user@head-node` works;
  dgx0 -> dgx1 is key-based. `ssh ... 'bash -s' < script` breaks when the script
  calls `stop-ernie.sh` (its inner `ssh` eats stdin): copy the script first.
- Rebuilds are cached on dgx0 (`scripts/build-image.sh`, ~1 min build + ~5 min
  stream to dgx1 for a patch-only change).

## Next (phase 2, ordered by expected gain per restart)

Only kernels on the per-layer critical path matter (see item 5); everything
that overlaps a longer kernel is free. On that path, per HCA layer: q-proj
pair 91 us, `wo_a` einsum 92, `wo_b` 79, router gate 120, MoE 530.

1. **Router gate GEMV** (~2.5 ms/step, 4%): a Triton bf16 x bf16 -> fp32
   GEMV (M<=16, N=1024, K=4096, 8.4 MB, target ~40 us instead of the 120 us
   fp32 `F.linear` Gemv) for `GateLinear` on family 120. The cuBLAS
   `out_dtype` route segfaults under the piecewise graphs (see item 2), a
   Triton kernel is a plain kernel. Gate and `fc1_latent_proj` run in
   parallel, so the MoE block's wall drops from 120 to ~60 us. Check with a
   3-token, a 9-token and a 16K prompt after any kernel change.
2. **FP8 `lm_head`** (~2.5-3.3 ms/step, 4-5%): quantize at load (per-channel
   e4m3), A/B greedy outputs and the needle tests; revert on quality loss.
3. **`wo_a` einsum and `wo_b`** (16.8 MB each at 67-78% of the ceiling, ~1.7
   ms/step headroom): need a kernel that beats DeepGEMM at 16.8 MB; the
   split-K GEMV did not (78 vs 79 us), b12x and Triton did not either.
4. **torch.compile** for the ~12 ms long tail: `compilation_config.mode` is
   `NONE` because the plugin model does not opt in; `fuse_allreduce_rms` and
   `fuse_norm_quant` need `support_torch_compile` on the plugin model and a
   careful A/B.
5. Loader experiments above (every restart costs 13 min).
6. `MAX_NUM_BATCHED_TOKENS` 16384 for prefill (peak activation grows; KV shrinks).
7. Per-request k on GB10: port varlen support to the SM120 sparse-MLA builder
   and the FlashIndexer, then `enable_adaptive_verification`.
8. Low priority: `NCCL_PROTO=LL` only or a single HCA for the 32 us all-reduces.

## Risks

- The gate-bf16 image `v0.3.1-gb10` (piecewise-graph segfault) and the
  split-K image `v0.3.3-gb10` (no gain) are deleted; env files point at
  `v0.3.2-gb10`.
- A kernel change can pass every decode test and still die on the piecewise
  CUDA graphs that only small batches replay (prompts under ~96 tokens, prefill
  tail chunks); the quick bench never sends one. The engine log's
  `dump_input.py` line shows the dying step's `SchedulerOutput`.
- Any change to `vllm`, `b12x` or the plugin version needs an image rebuild;
  the patch script aborts when an anchor no longer matches exactly once.
- `GPU_MEMORY_UTILIZATION=0.8776` leaves ~6 GiB free at startup on the head; the
  desktop on dgx0 shares the same memory. Lower to 0.86 on OOM.
- Step-time measurements at C=4 vary +-10% between runs (123 vs 143 ms at
  k=7); compare same-concurrency runs and prefer C=1 for kernel A/Bs.
- The 130K needle and prefill cases failed with 400 once (21:45 on 2026-11-29) and
  passed on replay; the bench now prints the response body.
- `TORCH_PROFILER_DIR` is on by default, which logs a "ONLY for local development"
  warning; it costs nothing until `/start_profile` is called. Leave it empty to
  disable.
