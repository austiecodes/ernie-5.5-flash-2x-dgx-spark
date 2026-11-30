# Deploying ERNIE-5.5-Flash-Preview on two DGX Sparks with vLLM

Target: `baidu/ERNIE-5.5-Flash-Preview` (FP8 + MXFP4 experts, 155 GB) on dgx0 + dgx1
(GB10, SM121, 121 GiB unified memory each), tensor parallel 2 over the ConnectX-7
RoCEv2 link, vLLM 0.32.0 with the Baidu plugin and SM121 patches. Research notes
are in `README.md`.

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
scripts/profile-ernie.sh    torch-profiler trace of one greedy request on both ranks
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
| `GPU_MEMORY_UTILIZATION` | `0.8776` | vLLM 0.32 profiles CUDA-graph memory before sizing the KV cache, so 0.86 now behaves like 0.8424 on older releases; 0.8776 restores the effective 0.86 (~80.5 GiB weights + ~17 GiB FP8 KV per node). Lower to 0.86 or 0.85 on OOM during CUDA-graph capture. |
| `MAX_MODEL_LEN` | `131072` | tedngai reached 400000 at 0.85 with `MAX_NUM_SEQS=3`. |
| `MAX_NUM_SEQS` / `MAX_NUM_BATCHED_TOKENS` | `8` / `8192` | Peak activation memory scales with the batched-token budget; 16384 roughly doubles the 5.4 GiB profiling peak. |
| `NUM_SPEC_TOKENS` | `7` | DSpark draft block. One verify step costs 60-95 ms and does not shrink when fewer drafts are accepted; k=7 accepts 91% (7.4 tokens/step) on greedy code but only 1.5-2.0 tokens/step on prose and chat. tedngai measured 5 as best for sampled chat. Sweep with `scripts/sweep-spec-tokens.sh`. |
| `ENABLE_DSPARK` / `ENABLE_FLASHINDEXER` | `1` / `1` | Set to `0` to disable. |
| `MBX_LOAD_DROP_CACHE` | `1` | The SM121 patch drops each shard from the page cache after the safetensors iterator consumes it. `0` keeps shards cached (the kernel reclaims them under pressure). |
| `SAFETENSORS_PREFETCH_THREADS` | empty | `--safetensors-prefetch-num-threads`; empty = vLLM default (1). Loader experiment for the slow head, see below. |
| `TORCH_PROFILER_DIR` | `/root/.cache/ernie55/profile` | Enables `POST /start_profile` and `/stop_profile` (`scripts/profile-ernie.sh`); no cost until a session starts. Must sit inside `CACHE_DIR`; empty disables the endpoints. |
| `NCCL_DEBUG` | `WARN` | Set to `INFO` once and confirm `via NET/IB` in `scripts/logs-ernie.sh`. |
| `READY_TIMEOUT_S` | `1800` | Launcher wait for `/v1/models`. |

Tuning candidates from tedngai, not enabled by default: `NCCL_IB_HCA` on both
controllers (already the default here). The default CUDA-graph capture sizes
(`[1, 2, 4, 8, 16, 24, ... 128]` in the startup log) already cover every decode
batch of the k=7 speculator (multiples of 8 up to `MAX_NUM_SEQS * 8`), so
`--cudagraph-capture-sizes` buys nothing here. `compilation_config.mode` is `NONE`:
the plugin model does not opt into torch.compile, so the engine runs eager kernels
under CUDA graphs.

## Measured on dgx0 + dgx1 (2026-11-29, Xdd v0.3.0 patch set, vLLM 0.32.0)

| Metric | Value |
| --- | --- |
| Cold start to `/v1/models` (empty JIT cache) | ~20 min (TileLang + FlashInfer SM120 JIT ~10 min) |
| Warm start to `/v1/models` (JIT cache present) | 12.4 min: head loads 128 shards in 582 s, worker in 185 s; CUDA graphs 28 s; profile, KV cache and warmup 68 s |
| Weights per node | 80.51 GiB (main model, then the DSpark draft in a second pass) |
| KV cache per node at `0.86` | 15.02 GiB = 341,418 tokens (2.60x at 131K context); vLLM reports 0.86 as effectively 0.8424 |
| NCCL transport | `Using network IB`, `via NET/IB/0` and `NET/IB/1`, 4 channels, 2 HCAs |
| Greedy decode, 1024 tokens, code prompt, C=1 | 78.8 tok/s, DSpark acceptance 91% (7.4 tokens/step, ~93 ms/step) |
| Greedy decode, code prompt, C=2 / C=4 / C=8 | 135.5 / 207.5 / 289.7 tok/s aggregate (67.7 / 51.9 / 36.2 per stream) |
| Greedy decode, 2048 in / 1024 out, corpus text, C=1 | 34.2 tok/s, acceptance 22% (2.55 tokens/step, ~75 ms/step) |
| Greedy decode, corpus text, C=2 / C=4 / C=8 | 60.3 / 75.2 / 100.4 tok/s aggregate (32.4 / 22.0 / 14.6 per stream) |
| Prefill, corpus text, C=1 | ~1,800-2,000 tok/s from 1K to 128K; 130K prompt TTFT 72 s |
| Chat, thinking on, 2048 in / 512 out, C=4 / C=8 | 68.0 / 100.3 tok/s aggregate; first `reasoning` delta ~0.3 s, first `content` after ~360 thinking tokens |
| Needle, 3 pass phrases at 32K / 64K | 3/3 found; TTFT 16.6 s / 34.5 s |
| Chat smoke test | correct, `reasoning` populated |

The bench numbers come from `results/bench-20261129-214538.md` (full matrix, before
the `code` section existed). Single-stream speed is `accepted tokens per step /
step time`; at a fixed k=7 the step time stays within 60-95 ms while acceptance
ranges from 1.96 to 7.4 tokens per step, so spec decoding only pays when the
draft accepts well. Hyperflare's runtime decodes one token per 22 ms step
without a draft (44.7 tok/s); vLLM here needs 75-95 ms per step. Closing that gap
is the main performance lever; `scripts/profile-ernie.sh` shows where a step
spends its time (DSpark draft loop, FlashIndexer, MoE kernels, or RoCE all-reduce).
Xdd's reference on the same patch set: 66.75 tok/s C=1 greedy, 17.14 GiB KV.

**Known follow-up: the head loads 3.2x slower than the worker** (582 s vs 185 s for
the same 128 shards, same files, same fragmentation, no CPU throttling, no desktop
contention). Rank 0 reads at ~250 MB/s in one thread at 100% CPU with `UVM GPU1 BH`
at ~14%; rank 1 averages ~720 MB/s. Disk is not the limit: a cold single-thread
`cat` of a 1.2 GiB shard runs at 2.3 GB/s on dgx0, so the loader is CPU-bound. The
active loader is vLLM's own `safetensors_weights_iterator` (`--load-format auto`
resolves to `hf`, `safe_open` + `get_tensor`), not fastsafetensors, and the SM121
patch's `_mbx_fadvise_dontneed` runs after every shard (`MBX_LOAD_DROP_CACHE`,
default 1). Experiments, one restart each: `MBX_LOAD_DROP_CACHE=0 scripts/start-ernie.sh`
(keeps shards cached for the prefetch thread), `SAFETENSORS_PREFETCH_THREADS=8`,
and a role swap (run the launcher from dgx1 with the addresses exchanged) to see
whether the slowness follows the node or the rank. During a load, `pidstat -t -p
$(pgrep -f VLLM::Worker_TP0) 5` on both nodes shows which thread is hot and on
which core type (Cortex-X925 = cpus 5-9 and 15-19, Cortex-A725 = 0-4 and 10-14).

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
