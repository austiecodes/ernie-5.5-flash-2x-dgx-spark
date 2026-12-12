# Handoff: ERNIE-5.5-Flash-Preview on two DGX Sparks

Date: 2026-12-01. Repo state: see `git log` on `main`; the deployment subset
(compose, env, scripts, patches) is on dgx0 in `~/ernie-5.5-flash-2x-dgx-spark/`.
Service runs image `ernie55-dual-spark:v0.3.6-gb10` with `NUM_SPEC_TOKENS=5` and
`VLLM_USE_BREAKABLE_CUDAGRAPH=0`
on `http://127.0.0.1:8898/v1`, model `baidu/ERNIE-5.5-Flash-Preview`,
thinking in the `reasoning` field.

## Goal

Phase 1 (done): make the deployment correct, observable and reproducible.
Phase 2 (in progress): decode performance for single-stream code and chat.

## What the system is

- dgx0 (head, rank 0, `10.0.0.1`, also the desktop node) + dgx1 (worker, rank 1,
  `10.0.0.2`), GB10 / SM121, 121 GiB unified memory each, ConnectX-7 RoCEv2.
- vLLM 0.32.0 + Baidu `vLLM-ERNIE` plugin (`ba322a5`) + Xdd-xund v0.3.0 SM121
  patch set plus four of ours (#10 `--linear-backend` fallbacks, #11 router gate,
  #12 fused MoE all-reduce, #13 mHC prefill kernels), thirteen patches
  (`patches/patch_gb10_ernie55.py`).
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
2. **Router gate: fixed (patch 11), and the old segfault explained.** The plugin
   built the MoE `GateLinear` with `params_dtype=float32` (an upcast of the
   bf16 checkpoint tensors); on GB10 every specialized router kernel in vLLM
   0.32 is gated out, so the gate ran a fp32 `F.linear` whose cuBLAS Gemv
   took 120 us for 17 MB at M<=8 (and 3 ms at M=4096, a `magma_sgemmEx`),
   on the critical path of every MoE layer. Patch 11 keeps the bf16 weight,
   runs M<=16 through a split-K Triton GEMV (`patches/router_gemm_triton.py`,
   39 us DRAM-streaming, exact to 5e-7 against fp64) and larger batches
   through cuBLAS `torch.mm(out_dtype=float32)`. The first attempt (image
   v0.3.1, cuBLAS only) died in `cudaGraphLaunch` for sub-16 batches; the
   same happened with the Triton kernel on the 9-token prefill tail chunk,
   so the kernel was never the cause: **vLLM 0.32's auto-enabled "breakable"
   piecewise CUDA graphs are** (`VLLM_USE_BREAKABLE_CUDAGRAPH`, on by default
   without torch.compile). With them off (now the compose default) v0.3.4
   passes the 3-, 9-, 15- and 24-token prompts, the 16K-130K prefills and the
   32K/64K/130K needles; cost ~8 ms TTFT on a 24-token prompt, which now
   runs eager. Decode step vs v0.3.2 at k=5: 70.2 -> 68.0 ms (prose C=1),
   116.0 -> 113.7 (C=4), 73.3 -> 71.7 (code C=1); prefill +1-2% (cuBLAS's
   bf16->fp32 GEMM at M=4096 uses slow wmma kernels). Results
   `results/bench-20261210-*k5-router*`.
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
6. **Prefill and lm_head A/Bs (2026-12-11), all negative or opt-in:**
   - `NCCL_PROTO=Simple` (now a compose knob): prefill identical (1,496 /
     1,951 / 2,045 / 2,049 / 1,992 / 1,885 tok/s), decode within noise. The
     link is the limit, not the protocol; `LL,Simple` stays.
   - `MAX_NUM_BATCHED_TOKENS=16384`: prefill **slower** (16K 2,052 -> 1,866,
     130K 1,879 -> 1,731 tok/s) and KV 445K -> 234K tokens. Rejected; 8192 is
     near the optimum.
   - The 164 small bf16 projections at prefill (compressor, indexer) are not a
     kernel-choice problem: isolated cuBLAS runs them at 50-80 TFLOPS; the
     890 us in the trace is contention with concurrent streams.
   - **FP8 `lm_head`**: measured 4.0 -> 2.0 ms per read (cuBLASLt row-wise
     `_scaled_mm`, bf16 out) or 2.0-2.2 via deep_gemm block / per-tensor fp32
     out; two reads per step, so ~3.6-4 ms/step (5-6%). Not enabled: e4m3
     weights carry ~3% rms noise, which over a 4096-long dot product is ~2.5
     rms absolute logit noise, the size of real top-k gaps; FP8 recipes keep
     lm_head in bf16 for that reason. Implementation if wanted: a
     `UnquantizedLinearMethod` subclass on `lm_head` that quantizes in
     `process_weights_after_loading` and applies `torch._scaled_mm`, plus
     `logits_processor.head_dtype = None` so `_apply_head` calls it (today
     it takes the `head_dtype=float32` branch, `torch.mm(out_dtype=fp32)`).
   - The draft's top-k mode (`dspark_draft_topk`) still runs the full-vocab
     `compute_draft_logits`; it narrows only the Markov head.
   Results: `results/bench-20261210-2345*-simple-*`, `results/bench-20261210-*-mnbt16k-prefill.md`.
7. **Kernel-level survey (2026-12-12), with the step's real order.** The
   decode step runs: backbone (42 MoE layers, ~1.35 ms each) -> verify
   lm_head GEMV (3.9 ms) -> logits all-gather -> rejection sampler -> draft
   embedding + 3 draft MoE layers (3.4 ms, ~290 GB/s) -> draft lm_head GEMV
   (4.0 ms) -> all-gather -> Markov loop (5 x 250 us) -> next step. The two
   lm_head reads cannot be fused: the draft takes the freshly sampled token
   as input, so it runs after the sampler, which needs the verify logits.
   Every tail kernel is at the bandwidth ceiling; only the lm_head dtype
   moves it. Note: the step has **45 MoE kernels** (42 + 3 draft), so the
   per-step numbers in `step_budget.py` tables are ~7% low (`scripts/
   tail_budget.py` uses the lm_head GEMVs as step boundaries).
   - Triton split-K GEMV (`scripts/kernels/`, `scripts/sweep_gemv.py`):
     ceiling ~233 GB/s at 16.8 MB over every tile shape (72 us), 37 us at
     8.4 MB, 21 us at 4.2 MB. DeepGEMM's 59 us (285 GB/s) for the same
     bytes uses TMA pipelining Triton does not match; its 79 us (wo_b) and
     92 us (wo_a einsum) are config choices in `sm120_dispatch.hpp`. Wiring
     the Triton kernel into those two would gain ~1 ms/step and need private
     weight copies (DeepGEMM requantizes in place). Not done.
   - All-reduce backends on GB10: `NCCL_SYMM_MEM` needs capability >= 9.0/
     10.0, FlashInfer all-reduce needs world_size >= 4, custom collectives
     need MNNVL; PYNCCL is the only option. A one-shot verbs all-reduce for
     2 ranks would be a C++ extension (~2.5 ms/step potential).
   - Prefill mHC stack (`mhc_post` 1.38 ms, `mhc_pre` 0.87 ms, TF32
     `hc_prenorm_gemm` 0.64 ms per layer at M=4096): ~100 ms per 4K chunk
     of headroom (4%), TileLang/Triton work in the plugin (`mhc_kernels.py`).
8. **All-reduce diagnosis (2026-12-12, subagent, paired rank traces +
   standalone NCCL 2.30.7 on the same link).** 185 all-reduces per decode
   step = 7.5 ms (rank 0) / 8.2 ms (rank 1) of a 68 ms step. Per HCA layer
   there are four: VHA post-mix (96 KB, `attention.py` VHAPostMix), `wo_b`
   (48 KB), MoE routed latent (24 KB) and MoE shared expert (48 KB)
   (`vllm/.../fused_moe/runner/moe_runner.py`), plus one each for the target
   and draft embeddings and layer 0's dense MLP. Findings:
   - Steady state is at the NCCL floor: in-engine `min(d0, d1)` per call is
     22.6 us at 48 KB; standalone NCCL in a CUDA graph is 25 us back-to-back
     and 25 us isolated. The protocol is not the problem; no NCCL knob helps
     48 KB without hurting the 32 MiB prefill all-reduces (swept: channels,
     HCAs, QPs, proto, algo, buffers).
   - The 40 us average is: rank-0 compute skew (rank 0 is ~1.4 ms/step
     slower in every kernel category; rank 1 waits ~1.8 ms), two ~9 ms
     rank-0 stalls per 40 steps that trigger burst waves (the second MoE
     all-reduce 22 -> 105 us), and a 0.5-0.75 ms stall at the first NCCL
     kernel of every CUDA-graph launch (2 graphs per step; NCCL uses
     host-staged proxy threads here because GPUDirect RDMA is disabled).
     Idle GPU clocks are identical on both nodes (2405/2411 MHz); dgx0
     also runs the GNOME desktop, which takes GPU time slices.
   - GB10 has no GDR / peermem / dmabuf (`GPU_DIRECT_RDMA_SUPPORTED=0`),
     but its unified memory is ATS-mapped: `cudaHostAllocMapped` memory
     registers with `ibv_reg_mr` and is GPU-coherent, and the ConnectX-7
     UAR maps into the GPU via `cudaHostRegister`. A GPU-polled one-shot
     2-rank all-reduce (~10-14 us) is plausible as a DevX C++ extension;
     not built. First gate: a 2-rank DevX loopback of GPU MMIO to the UAR.
   - Actionable now: the routed-latent and shared-expert all-reduces are
     back-to-back; one 72 KB all-reduce costs 28 us against 46 us for the
     pair. Patch 12 fuses them. Verified on v0.3.6: all-reduces per step
   185 -> 140, NCCL 7.5 -> 5.5 ms/step (the merged one absorbed the bursts),
   decode step 69.0 -> 67.7 ms (prose C=1), 70.7 -> 69.7 (code C=1), chat C=4
   121.6 -> 116.0. `results/bench-20261212-140158-v036.md`.
9. **mHC prefill kernels (2026-12-12, subagent).** Patch 13
   (`patches/mhc_prefill_triton.py`, installed into
   `vllm/model_executor/kernels/mhc/`, dispatched from `mhc_post_tilelang` and
   the plugin's `mhc_fused_post_pre_tilelang` for M >= 768, hc_mult 4, family
   120). The old prefill path wrote `residual_cur` (134 MB at 4K) and re-read
   it twice: `mhc_post_tilelang` (207-223 GB/s), DeepGEMM's
   `sm120_tf32_hc_prenorm_gemm` (33 CTAs, 5.7 TFLOP/s, 4-8 ms spikes in the
   live trace) and `mhc_pre_big_fuse_with_norm_tilelang` (96 threads, 3
   CTAs/SM, 195 GB/s). New: one Triton kernel fuses post-mix and the prenorm
   GEMM (`tf32x3`, one pass over `residual_cur`), and a register-resident
   kernel for the pre-norm RMS (ERNIE's `1/(sqrt(mean)+eps)` form kept).
   Isolated on dgx1 at M=4096: post+prenorm 1.90 -> 1.41 ms, pre-norm 0.87 ->
   0.72 ms, combined 2.79 -> 2.13 ms (1.31x, 214-219 GB/s against the chip's
   229 GB/s copy ceiling); M=8192 5.49 -> 4.23 ms. Numerics vs the old path
   at M=4096: `res_cur` bit-identical, GEMM output 5.5e-6 vs FP64 (old
   2.2e-3), mixes 1e-7 (old 1e-4), layer input 99.997% exact bf16 (old
   99.29%). Expected ~56-60 ms per 4K chunk (2.5%), up to 6% with the spikes
   gone; M <= 512 paths untouched. Verified on v0.3.6: the two new kernels
   run 82 x 1.50 + 82 x 0.72 ms per 4K chunk in the engine (186 ms against
   ~290 ms for the three old ones); prefill TTFT 4K 2,058 -> 2,025 ms, 16K
   7,986 -> 7,934, 130K 69.2 -> 68.5 s, 1K 690 -> 646 ms, i.e. 1-2% (the
   per-layer saving is ~0.7 ms x 43). Needles 3/3 at 32K/64K/130K.
   `results/bench-20261212-*-v036-prefill.md`.
   The subagent also left `docs/optimization-report.md` (Chinese, untracked)
   and `.artideck/` in the working tree; HANDOFF.md remains the source of truth.
10. Tooling: SSH key for `user@head-node` installed (the sweep script
   works as designed); `IMAGE` added to `FORWARDED_VARS` so an image override
   reaches the worker; `.env.ernie.example` carries the new defaults and the
   k rationale.

## Verified numbers (k=5; full matrix 2026-12-01 on v0.3.0, quick A/Bs on v0.3.4 / v0.3.6)

| Metric | v0.3.0 full matrix | v0.3.4 quick | v0.3.6 quick (serving) |
| --- | --- | --- | --- |
| Warm start to `/v1/models` | 13.0-13.5 min | 13.3 min | 13.3 min |
| KV cache per node | 391,552 tokens (11-30) / 440-445K (12-07+) | 445,352 tokens | 445K tokens |
| Greedy code prompt, C=1 | 65.0 tok/s, 72 ms/step | 66-68 tok/s, 71.7 ms/step | 62-68 tok/s, 69.7 ms/step |
| Greedy corpus text, C=1 / C=4 | 39.2 / 82.2 tok/s; 71 / 116 ms/step | 35-37 / 87 tok/s; 68.0 / 113.7 ms/step | 35-44 / 87 tok/s; 67.7 / 116.6 ms/step |
| Chat (thinking on), C=4 | 76.1 tok/s aggregate | 78.5 tok/s aggregate | 81.1 tok/s aggregate (116 ms/step) |
| Prefill, C=1, 1K / 4K / 16K / 32K / 64K / 130K | 1,330 / 1,950 / 2,050 / 2,040 / 1,970 / 1,860 tok/s | 1,485 / 1,990 / 2,052 / 2,053 / 1,992 / 1,879 tok/s | 1,586 / 2,024 / 2,065 / 2,060 / 1,981 / 1,897 tok/s |
| Needle, 3 pass phrases, 32K / 64K / 130K | 3/3 | 3/3 | 3/3 |
| All-reduces per decode step | 185 | 185 | 140 (NCCL 5.5 ms/step) |

Raw tables: `results/bench-20261201-020701-k5-v030-full.md` (full matrix),
`results/bench-20261212-140158-v036.md` and `results/bench-20261212-*-v036-prefill.md`
(v0.3.6), `results/bench-20261210-*-k5-router*` (v0.3.4), the backend A/B
`results/bench-20261207-*`, the k sweep `results/bench-2026*-*k7b/k5/k3b.md`, the
full k=7 matrix on v0.3.0 `results/bench-20261129-214538.md`.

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
  For prefill: `scripts/profile-ernie.sh 8 "$(cat prompt4k.txt)"` with a long
  prompt, then `scripts/prefill_budget.py TRACE 4096`.
- Access from the workstation: key-based SSH to `user@head-node` works;
  dgx0 -> dgx1 is key-based. `ssh ... 'bash -s' < script` breaks when the script
  calls `stop-ernie.sh` (its inner `ssh` eats stdin): copy the script first.
- Rebuilds are cached on dgx0 (`scripts/build-image.sh`, ~1 min build + ~5 min
  stream to dgx1 for a patch-only change).

## Next (phase 2), decode and prefill

Decode: 67.7 ms per step at C=1 (v0.3.6). Backbone ~53 ms, tail ~13 ms
(verify lm_head 3.9, draft 3.4, draft lm_head 4.0, Markov 1.3).

1. **Rank-0 skew** (~1.0-1.5 ms/step of peer wait): dgx0 is ~1.4 ms/step
   slower in every kernel category and stalls ~9 ms twice per 40 steps.
   Try dgx0 headless (stop gdm) and re-profile both ranks.
2. **Graph-launch stalls** (~1.1 ms/step on rank 0): the first NCCL kernel
   of each CUDA graph waits 0.5-0.75 ms (host-staged proxy wake-up).
3. **FP8 `lm_head`** (5-6%, quality risk, recipe in item 6 of "Done").
4. **Custom one-shot all-reduce** (DevX/ATS C++ extension, ~2 ms/step on
   the remaining 140 all-reduces): start with the 2-rank DevX loopback gate.
5. **`wo_a`/`wo_b`** (~1.7 ms headroom): a DeepGEMM config issue
   (`sm120_dispatch.hpp`); Triton tops out 20% below its best config.
6. Per-request k on GB10: port varlen support to the SM120 sparse-MLA
   builder and the FlashIndexer, then `enable_adaptive_verification`.

Prefill (`scripts/prefill_budget.py`; 2,065 tok/s at 16K, 1,897 at 130K):

7. **Cable the second QSFP port**: 16% of the chunk is the all-reduce on
   one 200 Gbit/s link; protocol and chunk size are settled.
8. MoE W4A8 at prefill runs at ~24% of FP4 peak (370 ms per 4K chunk);
   b12x kernel work.
9. Loader experiments (DEPLOY.md "Known follow-up"); every restart costs 13 min.

## Risks

- Images on both nodes: `v0.3.6-gb10` (patches 12 + 13), `v0.3.4-gb10`,
  `v0.3.2-gb10` and `v0.3.0-gb10` (fallbacks). `v0.3.1`, `v0.3.3`, `v0.3.5`
  are deleted.
- Do not re-enable `VLLM_USE_BREAKABLE_CUDAGRAPH` with image v0.3.4 or later: the
  piecewise graphs die in `cudaGraphLaunch` on the 9-token prefill tail with
  the bf16 router gate (and did so with the cuBLAS kernel too). Any kernel
  change must be tested with a 3-token, a 9-token and a 16K prompt; the
  engine log's `dump_input.py` line shows the dying step's `SchedulerOutput`.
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
