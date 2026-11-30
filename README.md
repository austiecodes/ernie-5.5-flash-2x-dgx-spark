# ERNIE 5.5 Flash Preview on two DGX Sparks

**Status on 2026-11-29.** SSH and RoCE work between dgx0 and dgx1. Patched vLLM and Hyperflare both have published TP2 runs with Baidu's original weights. For a vLLM deployment, start with the SM121 recipe below. The publisher demonstrated a chat completion and released both rank shards. The Hyperflare figures below come from the publisher's two ASUS GX10 systems. [Forum discussion, posts 1–15](https://forums.developer.nvidia.com/t/ernie-5-5-flash-preview/390250) · [GB10 package and serving instructions](https://huggingface.co/hiroshiya/ERNIE-5.5-Flash-Preview-HYPERFLARE-GB10-TP2)

## What the community tried

| Runtime | Experiment | Result and limits |
| --- | --- | --- |
| vLLM with the ERNIE plugin | The documented plugin targeted vLLM 0.32.0. Hiroshiya tried a nightly image and installed the plugin without its dependencies. | Startup failed. The author suspected that the sparse FlashMLA backend excluded SM121. The thread gives no isolated test of that hypothesis. [Post 2](https://forums.developer.nvidia.com/t/ernie-5-5-flash-preview/390250/2) |
| vLLM 0.34.0 | PILCOTHINK reported about 35 tokens/s. | The post omits the GPU configuration, workload and launch command. It leaves open whether two Sparks can reproduce the result. [Post 6](https://forums.developer.nvidia.com/t/ernie-5-5-flash-preview/390250/6) |
| SGLang nightly | Two ranks, 131,072-token context, four requests, DSpark, Triton attention and Marlin FP4/MoE kernels. Hiroshiya reduced the static memory fraction from 0.85 to 0.45. | The Linux OOM killer ran during initialization. The log establishes host memory pressure. The author also questioned FP4 indexer support on SM121, but did not establish the cause of the OOM. [Post 2](https://forums.developer.nvidia.com/t/ernie-5-5-flash-preview/390250/2) |
| Hyperflare | An early export targeted GB202. Hiroshiya combined pending changes with local export fixes for GB10, then served a two-rank package. | A chat request returned text. The author later published the GB10 runtime core and serving procedure. The instructions for repeating the export from the original checkpoint were still incomplete. [Chat result](https://forums.developer.nvidia.com/t/ernie-5-5-flash-preview/390250/4) · [Release](https://forums.developer.nvidia.com/t/ernie-5-5-flash-preview/390250/15) |

**Model and task quality.** Baidu identifies Preview as a post-trained checkpoint of its own ERNIE 5.5 Flash Base, with 280B total parameters and 14B active per token. The default download combines FP8 with MXFP4 routed experts. Input and output are text. In one debugging task, ERNIE answered quickly but repeatedly misidentified the Spark GPU architecture until prompted to inspect more files. Other participants discussed visual verification and compared Blender and coding results with DeepSeek and GLM. These are individual task reports. [Baidu model card](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview) · [Debugging comparison and replies](https://forums.developer.nvidia.com/t/ernie-5-5-flash-preview/390250/11)

## vLLM and SGLang on GB10

For vLLM, Xdd-xund published a Dockerfile, a two-rank launcher and raw measurements for the original Baidu checkpoint. The build pins vLLM 0.32.0 and the Baidu plugin, then patches the attention, indexer, expert kernels and shard loader for SM121. In one run, single-stream sampled chat decoded at 29.32 tokens/s and a greedy code prompt decoded at 62.28 tokens/s. Tedngai separately reported 38.7 tokens/s on prose and 49.0 tokens/s on code. Prompt and sampling settings affect these figures. [Pinned build and launcher](https://github.com/Xdd-xund/ERNIE-5.5-Flash-2x-DGX-Spark/tree/71a66d445cb6ec7b459947064caee8f58699364a) · [Raw run data](https://github.com/Xdd-xund/ERNIE-5.5-Flash-2x-DGX-Spark/blob/71a66d445cb6ec7b459947064caee8f58699364a/benchmarks/results/r2_v030_run1.json) · [Second TP2 run](https://github.com/tedngai/ernie55-2x-dgx-spark)

On dgx0, the cached DeepSeek image identified the GB10 correctly but reported vLLM 0.25.2.dev0 and listed only the two LoRA resolver plugins. Use a separate image for ERNIE. The 0.32.0 base image has a Linux ARM64 manifest. The official ModelScope repository was reachable from dgx0 and listed 129 safetensors files (154.5 GiB total). With local disks, download once to dgx0 and copy the checkpoint to dgx1. For the launcher, set the rank addresses to `10.0.0.1` and `10.0.0.2`, the worker SSH target to `user@10.0.0.2`, and the fabric interface to `enp1s0f0np0`. [ModelScope checkpoint](https://modelscope.cn/models/baidu/ERNIE-5.5-Flash-Preview) · [Base image tag](https://hub.docker.com/r/vllm/vllm-openai/tags?name=v0.32.0)

SGLang supports ERNIE at the model level. Its ERNIE configuration selects the `ernie55` attention backend and requires `flashmla_sparse` for the DSA layers. Reducing context or concurrency can reduce memory pressure, but a successful SM121 run also requires a working sparse kernel. The forum attempt stopped during initialization. A successful two-GB10 SGLang chat response remains unverified here. [SGLang configuration checks](https://github.com/sgl-project/sglang/blob/ee36913c18c8c1ec5c2e57858cce38de82896c14/python/sglang/srt/arg_groups/model_overrides/ernie55.py) · [Baidu deployment guide](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview#deployment)

## Published speed and long-context results

Hiroshiya used `llama-benchy`. The table gives means for the 2,048-token prompt and 1,024-token generation tests at the initial context depth. Time to first token (TTFT) includes prompt processing. [Full benchmark table](https://github.com/hiroshi-ya/ERNIE-5.5-Flash-Preview-HYPERFLARE-GB10-TP2/blob/main/BENCH.md)

| Concurrent requests | Prompt processing, total tokens/s | Generation, total tokens/s | Generation, tokens/s per request | End-to-end TTFT |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1,708 | 44.68 | 44.68 | 1.23 s |
| 2 | 1,830 | 65.53 | 37.24 | 2.10 s |
| 4 | 1,834 | 89.20 | 29.85 | 4.07 s |

At a depth of 100,000 tokens, one request generated 41.21 tokens/s with a 51.39 s TTFT. In a separate 920,557-token retrieval test, the model found all three inserted strings and gave the wrong location for one. The response took about 13 minutes. The author estimated prefill at 1,250 tokens/s. [Benchmark and retrieval test](https://forums.developer.nvidia.com/t/ernie-5-5-flash-preview/390250/7)

## Local checks

| Node | Hostname | GPU and driver | Linux memory, total / available | Free disk on home volume |
| --- | --- | --- | --- | --- |
| dgx0 | spark-head | GB10, SM121, 580.173.02 | 121 / 116 GiB | 3.3 TiB |
| dgx1 | spark-worker | GB10, SM121, 580.173.02 | 121 / 117 GiB | 3.5 TiB |

On 2026-11-29, an SSH command from the workstation reached dgx0, then a second SSH client on dgx0 logged into dgx1. Both direct interfaces passed ICMP and RoCE tests. In separate dgx1-to-dgx0 runs, `ib_write_bw` averaged 109.06 Gbit/s on `enp1s0f0np0` and 109.15 Gbit/s on `enP2p1s0f0np0`. Each run used host memory, one queue pair and 2,000 writes of 65,536 bytes. Both interfaces reported a 200 Gbit/s link speed. The machine inventory contains the SSH route.

## Hyperflare deployment and speed measurements

1. Use the published SM121 TP2 export on dgx0. The model files are on the `gb10-preview` branch, revision `48574b424ee4781bd7239e327a40636d33673115`. Allow about 168 GiB for the package and 10 GiB for the build. The publisher built the serving CLI from Hyperflare commit `d0adb95` plus PR 500. The PR was open on 2026-11-29. [Package files at the checked revision](https://huggingface.co/hiroshiya/ERNIE-5.5-Flash-Preview-HYPERFLARE-GB10-TP2/tree/48574b424ee4781bd7239e327a40636d33673115) · [Hyperflare PR 500](https://github.com/NVIDIA/hyperflare-inference/pull/500)
2. Use the same `flare` build on both nodes. Inspect the package, place `publisher.json` on both nodes, and start dgx0 as rank 0 and dgx1 as rank 1. Use a direct-link address for rendezvous. The worker can fetch its shard from the head. First success requires both ranks to load and a short request to `/v1/chat/completions` to return the expected answer. [Publisher's two-node procedure](https://github.com/hiroshi-ya/ERNIE-5.5-Flash-Preview-HYPERFLARE-GB10-TP2#how-to-serve)
3. Warm the service and repeat the publisher's prompt and generation tests at concurrency 1, 2 and 4. Record aggregate and per-request generation speed, TTFT, context depth and repeated-run variation. Compare single-request decode first, then throughput under load. Keep prompt, cache state and sampling settings fixed while changing one setting at a time.
4. The export supports up to eight concurrent requests, a 4,096-token prefill chunk and up to seven MTP draft tokens. Changes beyond the exported limits require a new export. Establish a speed and correctness baseline with the published package before investing in a custom build of the exporter. [Package properties](https://huggingface.co/hiroshiya/ERNIE-5.5-Flash-Preview-HYPERFLARE-GB10-TP2#package-properties)
