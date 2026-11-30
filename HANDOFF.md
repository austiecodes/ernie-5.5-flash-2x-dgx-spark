# Handoff: ERNIE-5.5-Flash-Preview on two DGX Sparks

Date: 2026-11-30. Repo state: commit `c02bf4e` on `main`; the same files are on
dgx0 in `~/ernie-5.5-flash-2x-dgx-spark/` (deployment subset, no `bench/`).
Service is up since 15:02 on `http://127.0.0.1:8898/v1`, model
`baidu/ERNIE-5.5-Flash-Preview`, thinking in the `reasoning` field.

## Goal

Phase 1 (done): make the deployment correct, observable and reproducible.
Phase 2 (next): decode performance. Target is single-stream speed on code and
chat; today 60-79 tok/s on code, 34 tok/s on prose, ~100 tok/s aggregate at C=8.

## What the system is

- dgx0 (head, rank 0, `10.0.0.1`, also the desktop node) + dgx1 (worker, rank 1,
  `10.0.0.2`), GB10 / SM121, 121 GiB unified memory each, ConnectX-7 RoCEv2.
- vLLM 0.32.0 + Baidu `vLLM-ERNIE` plugin (`ba322a5`) + Xdd-xund v0.3.0 SM121
  patch set (`patches/patch_gb10_ernie55.py`), image `ernie55-dual-spark:v0.3.0-gb10`
  built from `nvcr.io/nvidia/pytorch:26.07-py3`.
- DSpark speculative decoding, k=7, FlashIndexer on, TP=2 over NCCL (RING_LL).
- Model: 43 layers (42 MoE), 512 experts, top-10, hidden 4096, MLA (kv_lora 512,
  q_lora 1024), FP8 + MXFP4 experts, 80.51 GiB weights per node.

## Done this session (three commits)

1. `c944621` baseline import (the directory was not under git before).
2. `ec40372` fixes and tooling:
   - vLLM 0.32 renamed `reasoning_content` to `reasoning` in messages and stream
     deltas. The bench and the smoke script read only the old name, so thinking
     looked buffered until `</ernie:think>`. Fixed (old name kept as fallback).
   - `GPU_MEMORY_UTILIZATION` 0.86 -> 0.8776 (vLLM 0.32 profiles CUDA-graph memory
     before sizing the KV cache, so 0.86 behaved like 0.8424).
   - `TORCH_PROFILER_DIR` (default on) -> `--profiler-config`; `MBX_LOAD_DROP_CACHE`
     and `SAFETENSORS_PREFETCH_THREADS` pass through compose; all three are in
     `FORWARDED_VARS` so shell overrides reach the worker.
   - bench: HTTP error bodies printed, new `code` section, `step ms` column
     (TPOT x accepted/step), `--tag`.
   - New `scripts/profile-ernie.sh`, `scripts/sweep-spec-tokens.sh`.
   - Removed `shm_size` (ignored under `ipc: host`), a dead Dockerfile ENV and the
     `--cudagraph-capture-sizes` candidate (default sizes already cover 8..64).
3. `c02bf4e` validation and analysis:
   - Restart verified: KV 19.45 GiB / 391,552 tokens per node (was 15.02 GiB /
     341,418), no OOM during capture.
   - `scripts/trace_summary.py` + profiler run on both ranks: the decode-step budget
     below.
   - `check-prereqs.sh`: capture `docker info` before grepping (a transient non-zero
     exit under `pipefail` produced a false FAIL once).
   - DEPLOY.md rewritten where it was wrong (loader, KV numbers, start times).

## Verified numbers (2026-11-30)

| Metric | Value |
| --- | --- |
| Warm start to `/v1/models` | 13.3 min: head loads 128 shards in 581 s, worker in 167 s, CUDA graphs 28 s, profile + KV + warmup 64 s |
| Cold start (empty JIT cache) | ~20 min |
| KV cache per node at 0.8776 | 19.45 GiB, 391,552 tokens, 2.99x at 131K context |
| Greedy code prompt, C=1 | 59.6-78.8 tok/s, acceptance 52-91% (3.6-7.4 tokens/step), step 60-93 ms |
| Greedy corpus text, C=1 | 34 tok/s, acceptance 22% (2.55 tokens/step), step ~75 ms |
| Greedy code, C=2 / C=4 / C=8 | 135 / 207 / 290 tok/s aggregate |
| Corpus text, C=2 / C=4 / C=8 | 60 / 75 / 100 tok/s aggregate |
| Chat (thinking on), C=4 / C=8 | 68 / 100 tok/s aggregate; first `reasoning` delta ~0.3 s, first `content` after ~360 thinking tokens |
| Prefill, C=1 | 1,800-2,000 tok/s from 1K to 128K; 130K prompt TTFT 72 s |
| Needle, 3 pass phrases | 3/3 at 32K and 64K; the 21:45 run's 400s at 130K did not reproduce |
| ITL p99 at C=8 | ~1.1 s: new requests' 2048-token prefill blocks decode (chunked prefill) |

Bench results live in `results/` (`bench-<stamp>[-tag].md|json`).

## Decode step budget (k=7, code prompt, ~70 ms, GPU-bound, ranks symmetric)

| Kernel | calls/step | p50 | per step | share |
| --- | ---: | ---: | ---: | ---: |
| MoE expert GEMM `b12x MoEDynamicKernelSitu` (MXFP4) | 42 | 625 us | 27.0 ms | 38% |
| dense FP8 GEMM `deep_gemm sm120_fp8_fp4` (MLA projections, shared expert) | 390 | 46 us | 23.9 ms | 34% |
| `cutlass::Kernel2` (indexer GEMMs; 2 us p50, 68 us p90 tail) | 140 | 2 us | 9.2 ms | 13% |
| NCCL all-reduce RING_LL (2 per layer + 6 per draft step) | 174 | 27 us | 6.9 ms | 10% |
| DSpark draft GEMV (cuBLAS; 3 layers x 7 draft steps x 2) | 41 | 119 us | 4.9 ms | 7% |
| sparse MLA, Markov draft, norm/quant, routing, elementwise | | | ~8 ms | 11% |

GPU busy is 114% of the span, so the step is not CPU- or network-bound. The two
GEMM families run near the LPDDR5X ceiling (625 us is ~27 distinct experts x
6.3 MB at ~270 GB/s; 61 us is ~16 MB of FP8 at the same rate). Step cost is
therefore the bytes read per step: ~13 GB per rank for an 8-token verify (10 of
512 experts per token, so 8 tokens touch 2-3x the experts of one token) against
~7 GB for a 1-token step. Hyperflare's 22 ms/step (no draft) is not reachable at
k=7; spec decoding still wins on code (3.7 tokens per 65 ms) and loses on prose.

## Open question: the head loads 3.5x slower than the worker

Same loader path on both ranks: `--load-format auto` -> `hf` -> `safe_open` mmap +
`get_tensor` -> `param.copy_()` -> `cuMemcpyHtoDAsync_v2`. No prefetch runs
(`lazy` never prefetches; auto-prefetch is off on EXT4). `py-spy --native` on the
head: main thread 97% CPU inside `cuMemcpyHtoDAsync_v2`, utime 462 s / stime 50 s,
351 major faults/s (the driver spin-waits while mmap pages fault from NVMe). The
worker: utime 161 s / stime 74 s. Ruled out: core type (thread on an X925 core),
desktop (both nodes run gdm), kernel/disk settings (identical), raw cold read
speed (0.5-0.8 GB/s on both), single-core memory bandwidth (22 GiB/s on both).
Loaded shards are not resident after the load on either node
(`MBX_LOAD_DROP_CACHE=1` is effective), so every start is cold.

Experiments, one restart each, in this order:
1. Role swap: run the launcher from dgx1 (copy the repo there, swap `HEAD_IP`,
   `WORKER_IP`, `WORKER_SSH`, `MASTER_ADDR` in `.env.ernie`). Tells whether the
   slow copy path follows the node or the rank.
2. `MBX_LOAD_DROP_CACHE=0 scripts/start-ernie.sh` (pages stay cached for the
   next start; watch `free -g` during the load).
3. Expose `--safetensors-load-strategy` (`eager` reads with `read()`, `prefetch`
   reads with 8 threads first) and compare the head's 581 s.

## How to operate

- All scripts run on the head node from the repo directory: `scripts/start-ernie.sh`
  (pre-flight, sync, worker first, poll, smoke), `stop-ernie.sh`, `status-ernie.sh`,
  `logs-ernie.sh [head|worker|both]`, `smoke-ernie.sh`, `check-prereqs.sh`,
  `build-image.sh`, `profile-ernie.sh [max_tokens] [prompt]`.
- Shell overrides of the `FORWARDED_VARS` in `scripts/lib.sh` reach both ranks:
  `NUM_SPEC_TOKENS=5 scripts/start-ernie.sh --skip-check --no-smoke`.
- Bench runs on the workstation: `cd bench && uv run python bench_ernie.py --quick
  --tag <tag> [decode code prefill chat needle]`. `--tag k5` style for sweeps.
- k sweep: `scripts/sweep-spec-tokens.sh 3 5 7` from the workstation (needs SSH to
  the head without a password, or run the steps by hand).
- Profiler: `scripts/profile-ernie.sh 128` prints the per-step budget for both
  ranks; traces stay in `$CACHE_DIR/profile` on each node.
- Access from the workstation: no SSH key is installed for `user@head-node`;
  `sshpass` with the password in `~/.agents/mems/machines.md` works. dgx0 -> dgx1
  is key-based. `ssh ... 'bash -s' < script` breaks when the script calls
  `stop-ernie.sh` (its inner `ssh` eats stdin): copy the script with `scp` first.
- `py-spy` was pip-installed into the running container for the loader diagnosis
  (`docker exec -i --privileged "$CONTAINER_NAME" bash -s < script`, needs
  `--privileged` because `ptrace_scope=1`); it is gone after the next `--force-recreate`.
- Pi reads `reasoning` from this endpoint (verified).

## Next (phase 2, ordered by expected gain)

1. k sweep 3 / 5 / 7 with the bench's `step` column. Prediction: k=3 cuts the MoE
   expert reads and removes 4 draft steps, step ~45-50 ms; prose and chat gain
   most, code about even. Pick per-workload defaults if the plugin allows, else
   the best single k.
2. Decode-step follow-ups from the trace: identify the 68 us p90 tail of
   `cutlass::Kernel2` (indexer GEMM?), check whether b12x `TinyDecode` is ever
   selected for decode batches of 8 (`MoEDynamicKernelSitu` is the only MoE kernel
   in the trace), and measure `--linear-backend` alternatives for M<=8.
3. torch.compile: `compilation_config.mode` is `NONE` because the plugin model
   does not opt in. `fuse_allreduce_rms` and `fuse_norm_quant` would cut the 10%
   NCCL share and the small-kernel tail; needs the plugin model marked
   `support_torch_compile` and a careful A/B (risk: silent numeric drift).
4. Loader experiments above (every restart costs 13 min today).
5. `MAX_NUM_BATCHED_TOKENS` 16384 for prefill (peak activation grows; KV shrinks).
6. Low priority: `NCCL_PROTO=LL` only, `draft_sample_method` greedy for T=0 traffic.

## Risks

- Any change to `vllm`, `b12x` or the plugin version needs an image rebuild; the
  patch script aborts when an anchor no longer matches exactly once.
- `GPU_MEMORY_UTILIZATION=0.8776` leaves ~6 GiB free at startup on the head; the
  desktop on dgx0 shares the same memory. Lower to 0.86 on OOM.
- The 130K needle and prefill cases failed with 400 once (21:45 on 2026-11-29) and
  passed on replay; the bench now prints the response body.
- `TORCH_PROFILER_DIR` is on by default, which logs a "ONLY for local development"
  warning; it costs nothing until `/start_profile` is called. Leave it empty to
  disable.
