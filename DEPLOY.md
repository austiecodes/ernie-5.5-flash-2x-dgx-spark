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

5. Start (cold JIT cache: 10-15 min to `/v1/models`; warm: 1-2 min):

   ```bash
   scripts/start-ernie.sh
   ```

6. Use it.

## Use it

`http://127.0.0.1:8898/v1` from the LAN (`http://10.0.0.1:8898/v1` on the fabric),
model name `baidu/ERNIE-5.5-Flash-Preview`, no API key. Thinking is returned in
`reasoning_content`; pass `"chat_template_kwargs": {"enable_thinking": false}` to turn
it off, or `"reasoning_effort": "low|medium|high"` to set the effort. In streaming
mode the ernie5 reasoning parser holds `reasoning_content` until `</think>` and then
sends it in one burst; `content` streams normally after that.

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
| `GPU_MEMORY_UTILIZATION` | `0.86` | ~77 GiB weights + ~17 GiB FP8 KV per node. Lower to 0.84 or 0.82 on OOM during CUDA-graph capture. |
| `MAX_MODEL_LEN` | `131072` | tedngai reached 400000 at 0.85 with `MAX_NUM_SEQS=3`. |
| `MAX_NUM_SEQS` / `MAX_NUM_BATCHED_TOKENS` | `8` / `8192` | |
| `NUM_SPEC_TOKENS` | `7` | DSpark draft block. tedngai measured 5 as best for sampled chat; Xdd used 7 for greedy. |
| `ENABLE_DSPARK` / `ENABLE_FLASHINDEXER` | `1` / `1` | Set to `0` to disable. |
| `NCCL_DEBUG` | `WARN` | Set to `INFO` once and confirm `via NET/IB` in `scripts/logs-ernie.sh`. |
| `READY_TIMEOUT_S` | `1800` | Launcher wait for `/v1/models`. |

Tuning candidates from tedngai, not enabled by default: `--cudagraph-capture-sizes`
covering multiples of `NUM_SPEC_TOKENS + 1` up to `MAX_NUM_SEQS * (NUM_SPEC_TOKENS + 1)`,
and `NCCL_IB_HCA` on both controllers (already the default here).

## Measured on dgx0 + dgx1 (2026-11-29, Xdd v0.3.0 patch set, vLLM 0.32.0)

| Metric | Value |
| --- | --- |
| Cold start to `/v1/models` (empty JIT cache) | ~20 min (load 80.5 GiB/node 4-11 min, TileLang + FlashInfer SM120 JIT ~10 min) |
| Warm start to `/v1/models` (JIT cache present) | 13-14 min (head loads 128 shards in ~9 min; worker in ~4 min, see note) |
| Weights per node | 80.51 GiB |
| KV cache per node at `0.86` | 11.69 GiB = 268,379 tokens (2.05x at 131K context) |
| NCCL transport | `Using network IB`, `via NET/IB/0` and `NET/IB/1`, 4 channels, 2 HCAs |
| Greedy decode, 1024 tokens, C=1 | 78.8 tok/s |
| Greedy decode, C=2 / C=4 / C=8 | 135.5 / 207.5 / 289.7 tok/s aggregate (67.7 / 51.9 / 36.2 per stream) |
| DSpark acceptance (greedy) | 91% (13594 / 14945) |
| Chat smoke test | correct, `reasoning_content` populated |

Xdd's reference on the same patch set: 66.75 tok/s C=1 greedy, 17.14 GiB KV. The KV
cache here is smaller; raise `GPU_MEMORY_UTILIZATION` toward 0.88 with care (the head
had 6.5 GiB free at 0.86 in Xdd's runs; watch for OOM during CUDA-graph capture).

**Known follow-up: the head loads 3x slower than the worker.** Rank 0 on dgx0 reads the
128 shards at ~250 MB/s (5 s/shard, single thread at 100% CPU, 92% idle overall);
rank 1 on dgx1 reads at ~720 MB/s (1.8 s/shard). Same files, same fragmentation
(2-3 extents per shard), no CPU throttling, no desktop contention. `UVM GPU1 BH`
runs at ~14% on the head. The page-cache-drop patch in `weight_utils.py` does not
apply here because `fastsafetensors` is the active loader (`--load-format auto`);
the worker's page cache grew to 37 GiB during loading. Candidates: fastsafetensors
thread pool or io_uring behaviour inside the two containers, UVM fault handling on
rank 0. Fixing this would cut warm starts to ~7 min.

## Troubleshooting

- `Model architectures ['Ernie5_5_MoeForCausalLM'] are not supported`: the plugin
  is not installed in the image, or `VLLM_PLUGINS` excludes it.
- Rank 1 dies with `collective_rpc should not be called on follower node`: it was
  started without `HEADLESS=1`. Use the launcher.
- NCCL shows `via NET/Socket`: `/dev/infiniband` is not in the container or the HCA
  names differ. `rdma link` on each node shows the real names.
- OOM during load: the loader drops the page cache after each shard (`MBX_LOAD_DROP_CACHE=1`).
  If it still happens, lower `GPU_MEMORY_UTILIZATION` and stop other GPU workloads.
- Rebuilds are required after any change to `vllm`, `b12x` or the plugin version:
  the patch script asserts each anchor matches exactly once and aborts otherwise.
