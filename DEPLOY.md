# Deploying ERNIE-5.5-Flash-Preview on two DGX Sparks with vLLM

Target: `baidu/ERNIE-5.5-Flash-Preview` (FP8 + MXFP4 experts, 155 GB) on dgx0 + dgx1
(GB10, SM121, 121 GiB unified memory each), tensor parallel 2 over the ConnectX-7
RoCEv2 link, vLLM 0.32.0 with the Baidu plugin and SM121 patches. Research notes
are in `README.md`; the current state, open questions and the next-phase plan are in
`HANDOFF.md`.

## Where the pieces come from

| Piece | Source | Why |
| --- | --- | --- |
| Dockerfile, `patches/patch_gb10_ernie55.py`, serve flags, NCCL profile | [Xdd-xund/ERNIE-5.5-Flash-2x-DGX-Spark](https://github.com/Xdd-xund/ERNIE-5.5-Flash-2x-DGX-Spark) v0.3.0 (`71a66d4`, Apache-2.0) | The nine SM121 patches: FlashInfer SM120 sparse MLA with sinks for the HCA and DSA layers, SiTU and TinyDecode for b12x MXFP4 experts, DeepGEMM `sm121_*` header aliases, FlashIndexer pad-16, page-cache drop after each shard, TP=2 GatedDeepGemm, fused FP8 Markov for DSpark. 62-67 tok/s greedy at concurrency 1 on two Sparks. |
| Base image `nvcr.io/nvidia/pytorch:26.07-py3` | [tedngai/ernie55-2x-dgx-spark](https://github.com/tedngai/ernie55-2x-dgx-spark) | Docker Hub is not reachable from dgx0; NGC is. Same vLLM / b12x / FlashInfer pins. |
| Compose skeleton, NCCL block, launcher flow, stop / status / logs scripts | [MiaAI-Lab/DeepSeek-v4-Flash-DSpark-2x-DGX-Spark](https://github.com/MiaAI-Lab/DeepSeek-v4-Flash-DSpark-2x-DGX-Spark) | Proven two-Spark operations: host network, IPC, `memlock`, `/dev/infiniband`, worker-first start, JIT cache persistence, NCCL flight recorder. |

## Layout

```
Dockerfile                 image: NGC PyTorch + vllm[b12x]==0.32.0 + vLLM-ERNIE@ba322a5 + patches
patches/patch_gb10_ernie55.py   verbatim from Xdd-xund v0.3.0
docker-compose.ernie.yml   one file for both ranks; per-node values come from the launcher
.env.ernie.example         copy to .env.ernie (head node only; the launcher syncs it)
scripts/build-image.sh     build on the head, stream the image to the worker
scripts/check-prereqs.sh   SSH, fabric, GPU, memory, RoCEv2 GIDs, Docker, image, weights
scripts/start-ernie.sh     worker rank 1 up -> head rank 0 up -> poll /v1/models -> smoke
scripts/stop-ernie.sh      both ranks down (--purge also clears the JIT cache)
scripts/status-ernie.sh    rank states, API, NCCL transport lines
scripts/logs-ernie.sh      tail head / worker / both
scripts/smoke-ernie.sh     one chat completion and one timed greedy decode
scripts/profile-ernie.sh    torch-profiler trace of one greedy request on both ranks, then the per-step budget (trace_summary.py)
scripts/sweep-spec-tokens.sh  restart per NUM_SPEC_TOKENS value and bench each (runs on the workstation)
```

## Procedure

All commands run on the head node (dgx0), from this directory.

1. Copy this directory to dgx0: `~/ernie-5.5-flash-2x-dgx-spark/`. Copy `.env.ernie.example`
   to `.env.ernie`; it already carries the dgx0 / dgx1 addresses, fabric names and paths.
2. Weights must sit at `MODEL_DIR` (`~/ernie-5.5-flash-preview-dgx`, 128 shards +
   `flashindexer/` + `config.json`) on **both** nodes.
3. Build the image once (about 20-40 min; pip downloads about 10 GB):

   ```bash
   scripts/build-image.sh            # builds on dgx0 and streams to dgx1
   scripts/build-image.sh --no-sync  # skip the worker stream
   ```

   Docker Hub is reached through domestic mirrors configured in `/etc/docker/daemon.json`
   on both nodes (`docker.1ms.run`, `docker.m.daocloud.io`, ...), never through a proxy.
   Direct `registry-1.docker.io` times out from these hosts. The base image comes from
   NGC, which is reachable directly. PyPI goes through `PIP_INDEX_URL` from `.env.ernie`
   (Tsinghua mirror); direct pypi.org stalls at 20 KB/s. `download.pytorch.org` is
   reachable but slow (0.4 MB/s), so the image takes torch from PyPI's aarch64 wheel.

4. Check everything:

   ```bash
   scripts/check-prereqs.sh
   ```

5. Start (warm JIT cache: 12-14 min to `/v1/models`, 10 of them weight loading; cold JIT: ~20 min):

   ```bash
   scripts/start-ernie.sh
   ```

6. Use it.

## Use it

`http://127.0.0.1:8898/v1` from the LAN (`http://10.0.0.1:8898/v1` on the fabric),
model name `baidu/ERNIE-5.5-Flash-Preview`, no API key. Thinking is returned in
`reasoning` (`reasoning_content` is the pre-vLLM-0.32 name; 0.32 renamed the field
in both the final message and the stream deltas). Pass
`"chat_template_kwargs": {"enable_thinking": false}` to turn thinking off, or
`"reasoning_effort": "low|medium|high"` to set the effort. In streaming mode the
first `delta.reasoning` arrives with the first generated token (~0.2 s) and
`delta.content` starts after `</ernie:think>`; a client that reads only
`reasoning_content` sees nothing until the answer begins.

The endpoint is registered as a custom provider in the magpie app (`~/.config/magpie/providers.json`)
and reaches Pi through magpie's `magpie` provider in `~/.pi/agent/models.json`
(id `http-head-node-8898-v1/baidu/ERNIE-5.5-Flash-Preview`, synced by magpie).
Magpie's model capabilities are set with its CLI, not inferred for custom upstreams:

```bash
/Applications/magpie.app/Contents/MacOS/magpie model spec \
  http-head-node-8898-v1/baidu/ERNIE-5.5-Flash-Preview \
  --context 131072 --output 32768 --vision off --reasoning-override low,medium,high
```

`none` is left out of the override on purpose: magpie sends the level as a top-level
`reasoning_effort`, and the ERNIE chat template rejects `none` (only low/medium/high).
`--enable-prompt-tokens-details` makes vLLM report `prompt_tokens_details.cached_tokens`,
which magpie needs for its cache-read column; without it cache reads show as 0 even
though prefix caching hits. In Pi: `pi --model magpie/ERNIE`, `/thinking` offers low,
medium and high.

## Knobs (`.env.ernie`)

| Variable | Default | Notes |
| --- | --- | --- |
| `GPU_MEMORY_UTILIZATION` | `0.8776` | Verified 2026-11-30: 19.45 GiB KV per node (391,552 tokens, 2.99x at 131K) with no OOM during CUDA-graph capture. vLLM 0.32 profiles CUDA-graph memory before sizing the KV cache, so 0.86 now behaves like 0.8424 on older releases (15.02 GiB, 341,418 tokens). Lower to 0.86 or 0.85 on OOM. |
| `MAX_MODEL_LEN` | `131072` | tedngai reached 400000 at 0.85 with `MAX_NUM_SEQS=3`. |
| `MAX_NUM_SEQS` / `MAX_NUM_BATCHED_TOKENS` | `8` / `8192` | 16384 measured **slower** for prefill (16K 2,052 -> 1,866 tok/s, 130K 1,879 -> 1,731) and cut the KV cache from 445K to 234K tokens per node (2026-12-11); 8192 is near the optimum. |
| `NUM_SPEC_TOKENS` | `5` | DSpark draft block (the draft was trained with block size 7). One verify step costs about `54 + 3.1 k` ms at C=1 whatever the acceptance is (k=3: 62, k=5: 70, k=7: 75 ms). The per-position acceptance does not depend on k (measured 2026-12-01, `results/bench-*-k3b/k5/k7b.md`): greedy code keeps ~0.30 at position 7, prose and thinking fall to ~0.02 after position 4. So code wants k=7 (+4% over k=5), prose and chat want k=3 (+4-10% over k=5), and k=5 is the single compromise (also tedngai's finding). Change it per deployment; there is no per-request k on GB10 (see HANDOFF.md). |
| `ENABLE_DSPARK` / `ENABLE_FLASHINDEXER` | `1` / `1` | Set to `0` to disable. |
| `LINEAR_BACKEND` | empty | `--linear-backend` for the FP8 dense projections. Empty = vLLM auto, which picks DeepGEMM on GB10. `b12x` (native SM120 block-FP8 GEMM) measured equal to DeepGEMM at k=5: dense family 26.2 vs 25.1 ms/step, code C=1 step 69.8 vs 70-73 ms (`results/bench-20261207-033200-k5-b12x.md`). Both are latency-bound at M<=8 on the small-N projections. Patch 10 makes vLLM fall back to the automatic order per layer (the N=1600 fused q/kv projection is not 128-aligned) and keeps the grouped-BMM `wo_a` on DeepGEMM. |
| `MBX_LOAD_DROP_CACHE` | `1` | The SM121 patch drops each shard from the page cache after the safetensors iterator consumes it. `0` keeps shards cached (the kernel reclaims them under pressure). |
| `SAFETENSORS_PREFETCH_THREADS` | empty | `--safetensors-prefetch-num-threads`; empty = vLLM default (1). Loader experiment for the slow head, see below. |
| `TORCH_PROFILER_DIR` | `/root/.cache/ernie55/profile` | Enables `POST /start_profile` and `/stop_profile` (`scripts/profile-ernie.sh`); no cost until a session starts. Must sit inside `CACHE_DIR`; empty disables the endpoints. |
| `NCCL_DEBUG` | `WARN` | Set to `INFO` once and confirm `via NET/IB` in `scripts/logs-ernie.sh`. |
| `NCCL_PROTO` | `LL,Simple` | All-reduce protocol set. `Simple` measured identical prefill and noise-level decode differences (2026-12-11): the 200 Gbit/s link is the limit, not the protocol. |
| `READY_TIMEOUT_S` | `1800` | Launcher wait for `/v1/models`. |
| `VLLM_USE_BREAKABLE_CUDAGRAPH` | `0` | vLLM 0.32 auto-enables its "breakable" piecewise CUDA graphs unless this is set; with the bf16 router gate of image v0.3.4 they segfault in `cudaGraphLaunch` on the small prefill-tail batches (the 9-token tail of a 16K prompt), with the cuBLAS kernel and with the Triton kernel alike. 0 keeps FULL decode graphs and runs prefill batches under ~96 tokens eager (+8 ms TTFT on a 24-token prompt). |

Tuning candidates from tedngai, not enabled by default: `NCCL_IB_HCA` on both
controllers (already the default here). The default CUDA-graph capture sizes
(`[1, 2, 4, 8, 16, 24, ... 128]` in the startup log) already cover every decode
batch of the k=7 speculator (multiples of 8 up to `MAX_NUM_SEQS * 8`), so
`--cudagraph-capture-sizes` buys nothing here. `compilation_config.mode` is `NONE`:
the plugin model does not opt into torch.compile, so the engine runs eager kernels
under CUDA graphs.

## Measured on dgx0 + dgx1 (2026-12-12, image v0.3.6-gb10, vLLM 0.32.0, k=5)

Quick matrix on v0.3.6; the 2026-12-01 full matrix on v0.3.0 is in HANDOFF.md
side by side with the v0.3.4 and v0.3.6 quick runs.

| Metric | Value |
| --- | --- |
| Cold start to `/v1/models` (empty JIT cache) | ~20 min (TileLang + FlashInfer SM120 JIT ~10 min) |
| Warm start to `/v1/models` (JIT cache present) | 13.3 min: head loads 128 shards in ~580 s, worker in ~170 s; CUDA graphs ~30 s; profile, KV cache and warmup ~40 s |
| Weights per node | 80.51 GiB (main model, then the DSpark draft in a second pass) |
| KV cache per node at `0.8776` | 19.45 GiB = 391,552 tokens (2.99x at 131K context); at `0.86`: 15.02 GiB = 341,418 tokens |
| NCCL transport | `Using network IB`, `via NET/IB/0` and `NET/IB/1`, 4 channels, 2 HCAs |
| Greedy decode, 1024 tokens, code prompt, C=1 | 62-68 tok/s, 4.7 tokens/step (74% draft acceptance), 72 ms/step; quick runs range 58-65 |
| Greedy decode, code prompt, C=4 | 132 tok/s aggregate (34.5 per stream), 4.6 tokens/step, 132 ms/step (2026-12-01) |
| Greedy decode, 2048 in / 1024 out, corpus text, C=1 / C=2 / C=4 / C=8 | 39.2 / 53.0 / 82.2 / 119.7 tok/s aggregate (40.7 / 27.6 / 23.8 / 16.4 per stream); 2.8 tokens/step at C=1, 71 ms/step |
| Sampled (T=0.6, top_p 0.95), corpus text, C=1 / C=2 / C=4 / C=8 | 35.7 / 58.1 / 77.2 / 119.4 tok/s aggregate |
| Prefill, corpus text, C=1, 1K / 4K / 16K / 32K / 64K / 130K | 1,586 / 2,024 / 2,065 / 2,060 / 1,981 / 1,897 tok/s; 130K prompt TTFT 68.5 s |
| Chat, thinking on, 2048 in / 512 out, C=4 / C=8 | 81.1 / 116.0 tok/s aggregate; first `reasoning` delta 1.9 s (C=4) or 1.5 s (C=8), first `content` after ~300 thinking tokens (12-14 s) |
| Needle, 3 pass phrases at 32K / 64K / 130K | 3/3 found at every depth; TTFT 16.4 / 33.7 / 70.4 s |
| Chat smoke test | correct, `reasoning` populated |

Single-stream speed is `tokens per step / step time`. Step time is a function
of k only (`54 + 3.1 k` ms at C=1); the tokens per step depend on the text:
greedy code accepts ~0.93 / 0.84 / 0.74 / 0.64 / 0.58 at draft positions 1-5,
corpus text and thinking ~0.72 / 0.45 / 0.25 / 0.14 / 0.08. The 2026-11-29
matrix at k=7 (`results/bench-20261129-214538.md`) showed 34.2 tok/s on corpus
text at C=1 and 289.7 tok/s aggregate on code at C=8; those were acceptance
outliers (22% and 84%), not k effects: the k sweep (`results/bench-*-k3b.md`,
`-k5.md`, `-k7b.md`) puts k=7 about 4% ahead of k=5 on code and 4-10% behind
on prose and chat.

The bench numbers come from `results/bench-20261212-140158-v036.md` and
`results/bench-20261212-*-v036-prefill.md` (full matrix on v0.3.0:
`results/bench-20261201-020701-k5-v030-full.md`).
Xdd's reference on the same patch set at k=7: 66.75 tok/s C=1 greedy, 17.14 GiB KV.

### Where a decode step goes (torch profiler, 2026-12-01, k=5, code prompt)

`scripts/profile-ernie.sh 128` traces one greedy request on both ranks and
`scripts/step_budget.py TRACE.json.gz` (or `scripts/trace_summary.py`) prints
the budget. Ranks are symmetric; per decode step at k=5 on v0.3.0 (67 ms
wall, 79 ms of GPU time because of concurrent streams):

| Kernel | calls/step | avg | per step | share | note |
| --- | ---: | ---: | ---: | ---: | --- |
| dense FP8 GEMM `deep_gemm sm120_fp8_fp4_gemm_1d1d` (attention projections, `fc1/fc2_latent_proj`, shared expert) | 388 | 65 us | 25.1 ms | 32% | ~3.6 GB of weights per step per rank. The 16.8 MB projections run at ~287 GB/s (LPDDR5X ceiling); the 4-8 MB ones with N=2048 run at 39 us, ~110-215 GB/s, too few CTAs to hide latency. At the ceiling the family would take ~13 ms. |
| MoE expert GEMM `b12x MoEDynamicKernelSitu` (MXFP4) | 42 | 528 us | 22.3 ms | 28% | Scales with the distinct experts touched (k=7: 635 us); at the ceiling. TinyDecode is used only for M<=3 (patch 7). |
| `lm_head` GEMV `cutlass::Kernel2` bf16 wmma, 3.3 ms each | 2 | | 6.6 ms | 8% | 824 MB of bf16 `lm_head` per rank read twice per step: once for the verify rows, once for the draft rows. This is the "cutlass tail" of the earlier budget, not the indexer. |
| NCCL all-reduce RING_LL over RoCE | 140 | 39 us | 5.5 ms | 7% | Per HCA layer: VHA post-mix (96 KB), `wo_b` (48 KB), one merged MoE routed+shared (72 KB, patch 12); plus the draft layers and embeddings. Steady state 22-25 us for 48 KB is the NCCL floor on this link; the 39 us average is rank-0 skew, periodic stalls and graph-launch wake-ups (HANDOFF.md item 8). |
| indexer `wq_b` GEMM (bf16 wmma, [8192x1024], aux stream) | 42 | 65 us | 2.7 ms | 4% | ~260 GB/s; overlaps the attention path. |
| router gate GEMM (bf16 split-K Triton GEMV since v0.3.4; was a 118 us fp32 cuBLAS Gemv) | 45 | 55 us | 2.5 ms | 3% | Runs in parallel with `fc1_latent_proj` (66 us) and is the longer one, so ~2.5 ms/step is exposed. A bf16 weight (65 us cuBLAS `out_dtype` GEMM) segfaults under the piecewise graphs for batches under 16 tokens; a Triton GEMV is the safe route (HANDOFF.md). |
| per-token FP8 quant, sparse MLA, mHC mixers, `situ_and_mul`, Markov head, elementwise, embedding | | | ~11 ms | 14% | many 2-25 us kernels |

Step time is a function of k alone (`54 + 3.1 k` ms at C=1); acceptance is a
property of the text. Only kernels on the per-layer critical path can shorten
the step; the rest overlaps longer kernels on aux streams. Per HCA layer the
path is the q-projection pair (91 us: fused q/kv alongside `wq_b`), `wo_a`
einsum (92), `wo_b` (79), router gate (120; the parallel `fc1_latent_proj`
takes 40), MoE expert kernel (530). The router gate fix (patch 11, bf16 weight
+ Triton GEMV for M<=16, 120 -> 39 us) cuts the step 2-3% with the breakable
piecewise graphs off (4-7% with them on, which crash; see the
`VLLM_USE_BREAKABLE_CUDAGRAPH` knob). A split-K Triton GEMV that cut the fused
q/kv projection from 91 to 35 us and the attention gate from 74 to 24 us left
the step unchanged (2026-12-07, `results/bench-20261207-051*-k5-splitk.md`):
both are hidden by overlap and the extra memory parallelism slowed the
concurrent DeepGEMM calls. `b12x` (`LINEAR_BACKEND=b12x`) and Triton
(`LINEAR_BACKEND=triton`) dense backends are equal to and 5-7% slower than
DeepGEMM. Levers on the critical path, in order: a Triton bf16 router GEMV
(~2.5 ms/step), an FP8 `lm_head` (~2.5-3.3 ms, quality check needed), a
kernel that beats DeepGEMM at 16.8 MB for `wo_a`/`wo_b` (~1.7 ms),
torch.compile fusions for the long tail (`compilation_config.mode` is `NONE`
today), and per-request k, which vLLM 0.32 has (`enable_adaptive_verification`,
dspark only) but which gates on capability family 100/90 in the FlashIndexer
and the SM120 sparse-MLA builder, so it is a kernel port on GB10.

### Where a prefill chunk goes (torch profiler, 2026-12-10, v0.3.2, 4096-token prompt)

`scripts/profile-ernie.sh 8 "$(cat prompt.txt)"` with a long prompt and
`scripts/prefill_budget.py TRACE.json.gz 4096` print the budget of the first
forward. A 4096-token prompt takes 2.34 s (1,753 tok/s), GPU busy 99% of the
wall, so prefill is GPU- and wire-bound, not CPU-bound:

| Kernel family | per 4096-token chunk | share | note |
| --- | ---: | ---: | --- |
| dense GEMMs (deep_gemm FP8, cuBLAS bf16, MAGMA fp32 gate) | 844 ms | 36% | The router gate runs as a fp32 `magma_sgemmEx` at 3 ms per layer (155 ms, 6.6%) because the plugin keeps a fp32 gate weight; 164 small bf16 projections (compressor, indexer) at ~0.9 ms each. |
| MoE (b12x W4A8 phase 1 + 2) | 407 ms | 18% | ~68% of it is reading the 76 GB of expert weights once per chunk (every expert is touched at this M); `MAX_NUM_BATCHED_TOKENS=16384` halves that share per token. |
| NCCL all-reduce (`RING_LL`, 164 calls, p50 1.75 ms) | 366 ms | 16% | 32 MiB per call over the 200 Gbit/s RoCE link, ~75% of line rate, all on the LL protocol; `NCCL_PROTO=Simple` is the A/B to run, and the second QSFP port is uncabled. |
| attention (sparse MLA prefill) | 213 ms | 9% | |
| norm / quant / RoPE | 202 ms | 9% | |
| mHC mixers (`mhc_post` 120 ms, `mhc_pre` 72 ms, TF32 `mapping_proj` GEMMs 127 ms) | ~320 ms | 14% | the `sm120_tf32_hc_prenorm_gemm` for the [16384x24] projections runs 644 us for 3 GFLOP |
| other (elementwise, embedding, copies) | ~180 ms | 8% | |

The first prefill of a process carries ~100 ms of first-call anomalies in
one DSA layer (79 ms `cutlass::Kernel2`, 25 ms `sparse_mla_prefill_mg`);
steady state is ~2.23 s. The 130K prompt at 1,860 tok/s (70 s) is 9% slower
per token than 16K, so attention is not yet dominant at that depth.

**Known follow-up: the head loads 3.5x slower than the worker** (581 s vs 167 s
for the same 128 shards). Both ranks run the same loader path (`--load-format
auto` resolves to `hf`: `safe_open` mmap + `get_tensor`, then `param.copy_()` ->
`cuMemcpyHtoDAsync_v2`; no prefetch, because `--safetensors-load-strategy lazy`
never prefetches and auto-prefetch is off on EXT4). `py-spy --native` on the head
shows the main thread at 97% CPU inside `cuMemcpyHtoDAsync_v2` (utime 462 s /
stime 50 s, i.e. the driver spin-waits while the mmap'd shard pages fault in
from NVMe: 351 major faults/s). The worker does the same work in utime 161 s /
stime 74 s. Ruled out: core type (the thread runs on an X925 core), display
desktop (both nodes run gdm), kernel and disk settings (readahead 128 KB,
`sched none`, ext4, identical), raw cold read speed (0.5-0.8 GB/s on both) and
single-core memory bandwidth (22 GiB/s on both). Loaded shards are not resident
after the load on either node (`MBX_LOAD_DROP_CACHE=1` is effective), so every
start is cold. Remaining experiments, one restart each: `MBX_LOAD_DROP_CACHE=0
scripts/start-ernie.sh` (keeps shards cached), `SAFETENSORS_PREFETCH_THREADS=8`
(no effect unless the strategy becomes `prefetch`), and a role swap (run the
launcher from dgx1 with the addresses exchanged) to see whether the slow copy
path follows the node or the rank.

## Troubleshooting

- `Model architectures ['Ernie5_5_MoeForCausalLM'] are not supported`: the plugin
  is not installed in the image, or `VLLM_PLUGINS` excludes it.
- Rank 1 dies with `collective_rpc should not be called on follower node`: it was
  started without `HEADLESS=1`. Use the launcher.
- NCCL shows `via NET/Socket`: `/dev/infiniband` is not in the container or the HCA
  names differ. `rdma link` on each node shows the real names.
- OOM during load or during CUDA-graph capture: lower `GPU_MEMORY_UTILIZATION`
  (0.86, then 0.85) and stop other GPU workloads. The loader already drops each
  shard from the page cache after it is consumed (`MBX_LOAD_DROP_CACHE=1`), so the
  page cache is not what grows during a load.
- Rebuilds are required after any change to `vllm`, `b12x` or the plugin version:
  the patch script asserts each anchor matches exactly once and aborts otherwise.
