# ERNIE 5.5 Flash Preview 双 DGX Spark (GB10) 部署与性能优化总报告

- **更新日期：** 2026-12-12（同步至线上镜像 `ernie55-dual-spark:v0.3.6-gb10`）
- **目标模型：** `baidu/ERNIE-5.5-Flash-Preview`（280B 总参 / 14B 激活，FP8 稠密 + MXFP4 512 专家 Top-10）
- **硬件平台：** 2× NVIDIA DGX Spark（GB10 / SM121，单机 121 GiB 统一内存，TP=2 over ConnectX-7 200 Gbit/s RoCEv2）
- **推理栈：** `vLLM 0.32.0 + Baidu vLLM-ERNIE@ba322a5 + b12x 1.5.1 + FlashInfer 0.7.0.post1 + TileLang 0.1.12 + NCCL 2.30.7`

> **当前生产基线（`v0.3.6-gb10`，13 项 SM121 补丁，`NUM_SPEC_TOKENS=5`，`VLLM_USE_BREAKABLE_CUDAGRAPH=0`）：**
> - **Decode：** 每步集合通信从 **185 次降至 140 次**（NCCL 耗时 **7.5 → 5.5 ms/step**）；单流通用语料步时收敛至 **67.7 ms**，贪心代码步时突破 70 ms 大关至 **69.7 ms**（62–68 tok/s），思考模式对话（C=4）步时从 121.6 降至 **116.0 ms**、聚合吞吐升至 **81.1 tok/s**；8 并发聚合吞吐达 **116.0–119.7 tok/s**。
> - **Prefill：** mHC 预填充算子融合后，4K Chunk 内核耗时从 **~290 ms 压至 186 ms**（单算子组合提速 1.31× 且精度逼近 FP64 达旧方案的 400 倍）；1K / 4K / 16K / 32K / 64K / 130K 吞吐分别达 **1,586 / 2,024 / 2,065 / 2,060 / 1,981 / 1,897 tok/s**（130K TTFT **68.5 s**），32K / 64K / 130K 大海捞针 **3/3 全通过**。

---

## 1. 执行摘要与核心性能总览

本项目围绕双台桌面级统一内存主机 NVIDIA DGX Spark（GB10，SM121 架构）部署百度 `ERNIE-5.5-Flash-Preview` 稀疏 MoE 大模型，完整走完了 **Phase 1（可用性、正确性、可观测性筑基）** 并深入推进了 **Phase 2（单流与高并发 Decode/Prefill 内核级性能优化）**。整个过程累计沉淀了 **13 项锚点校验的 SM121 适配与提速补丁**（Xdd-xund v0.3.0 的 9 项 + 自研 4 项）、一套基于 PyTorch Profiler 的逐层关键路径分析工具链，以及 25 组对照基准测试数据。

| 核心指标 | 初期基线（v0.3.0 / k=7, 11-29） | v0.3.0 稳定基线（k=5, 12-01） | v0.3.4（+Router Triton, 12-10） | **v0.3.6 线上版本（+AR融合 +mHC Triton, 12-12）** | 累计演进 |
| --- | --- | --- | --- | --- | --- |
| 单节点 KV Cache 容量 | 15.02 GiB（341K tokens @0.86） | 19.45 GiB（391K tokens @0.8776） | ~22 GiB（445K tokens） | **~22 GiB（445K tokens）** | **+30%**（~3.4× 131K 上下文） |
| Decode All-Reduce 次数 / 耗时 | 185 次 / ~7.5 ms | 185 次 / ~7.5 ms | 185 次 / 7.5 ms | **140 次 / 5.5 ms** | **-24.3% 次数 / -2.0 ms/step** |
| Greedy Code Decode（C=1） | 59.8 tok/s（77.5 ms/step） | 65.0 tok/s（71.8 ms/step） | 65.9–67.9 tok/s（70.7–71.7 ms） | **62–68 tok/s（69.7 ms/step）** | 单步缩短 **-7.8 ms（-10.1%）** |
| Greedy Prose Decode（C=1） | 34.2–37.6 tok/s（74.3 ms/step） | 39.2 tok/s（70.7 ms/step） | 35.4–44.4 tok/s（68.0–69.0 ms） | **35.5–44.4 tok/s（67.7 ms/step）** | 单步缩短 **-6.6 ms（-8.9%）** |
| Greedy Prose Decode（C=4 / C=8） | 75.2 / 100.4 tok/s（142.9 ms @C4） | 82.2 / **119.7 tok/s**（115.9 ms @C4） | 86.7–91.5 tok/s（113.4–113.7 ms） | **87.3 tok/s（116.6 ms @C4）** | C=4 单步缩短 **~18–20%** |
| Thinking Chat（C=4 / C=8） | 68.0 / 100.3 tok/s（140.1 ms @C4） | 76.1 / **116.0 tok/s**（130.0 ms @C4） | 78.5 tok/s（121.6 ms @C4） | **81.1 tok/s（116.0 ms @C4）** | C=4 步时 **-17.2%**，吞吐 **+19.3%** |
| Prefill 1K / 4K（C=1） | 1,548 / 1,931 tok/s | 1,327 / 1,947 tok/s | 1,485 / 1,990 tok/s | **1,586 / 2,024 tok/s**（646 / 2,025 ms） | 4K 首次突破 **2,000 tok/s** |
| Prefill 峰值（16K / 32K） | 2,017 / 2,023 tok/s | 2,046 / 2,035 tok/s | 2,052 / 2,053 tok/s | **2,065 / 2,060 tok/s**（7.93 / 15.91 s） | 逼近 200 Gbit/s 单口通信与算力稳态上限 |
| 长上下文 Prefill（130K） | 首次 400 失败（已修复） | 1,859 tok/s（TTFT 69.9 s） | 1,879 tok/s（TTFT 69.2 s） | **1,897 tok/s（TTFT 68.5 s）** | 较 16K 仅衰减 8.1%，注意力未主导 |
| 大海捞针（32K / 64K / 130K） | 32K/64K 3/3；130K 失败 | **3/3、3/3、3/3** | **3/3、3/3、3/3** | **3/3、3/3、3/3**（16.04 / 33.01 / 68.81 s） | 全长度检索 100% 准确 |
| 热启动耗时（至 `/v1/models`） | ~13.5 min（冷 JIT ~20 min） | 13.0–13.5 min | 13.3 min | **13.3 min**（Head 581 s vs Worker 167 s） | Head 慢 3.5× 为运维待解重点 |

---

## 2. 系统架构、模型特征与硬件基线

### 2.1 硬件拓扑与直连网络实测

部署环境由两台 NVIDIA DGX Spark 组成，采用 ConnectX-7 200 Gbit/s QSFP 直连（目前仅插接 Port 0 单条线缆，Port 1 尚未接线）。每块 GB10 芯片基于 Grace ARM64 CPU + Blackwell SM121 GPU 构成 **121 GiB LPDDR5X 统一内存**架构，GPU 显存带宽天花板实测约 **285–290 GB/s**（纯拷贝天花板约 229 GB/s），L2 Cache 为 **24 MiB**，这决定了 Decode 高度受限于访存带宽，而 Prefill 在大 batch 下对 L2 溢出极为敏感。

| 节点 | 主机名 / Fabric IP | GPU / 架构 / 驱动 | 统一内存（总 / 可用） | 磁盘剩余 | RoCEv2 实测带宽（`ib_write_bw`） |
| --- | --- | --- | --- | --- | --- |
| `dgx0`（Head, Rank 0） | `spark-head` / `10.0.0.1` | GB10 / SM121 / 580.173.02 | 121 / 116 GiB | 3.3 TiB | `enp1s0f0np0`：109.06 Gbit/s（单 QP，64 KiB） |
| `dgx1`（Worker, Rank 1） | `spark-worker` / `10.0.0.2` | GB10 / SM121 / 580.173.02 | 121 / 117 GiB | 3.5 TiB | `enP2p1s0f0np0`：109.15 Gbit/s（物理口 200 Gbit/s，RoCEv2 GID 3，MTU 9000） |

**软件栈拼装原则：** 融合了三个社区上游方案的优势——采用 `tedngai` 验证的 NGC 基础镜像（`nvcr.io/nvidia/pytorch:26.07-py3`，规避国内主机直连 Docker Hub 超时问题）、`Xdd-xund` v0.3.0 的 9 项 SM121 内核补丁与服务参数，以及 `MiaAI-Lab` 成熟的 `docker-compose` 双机运维骨架（host 网络与 IPC、`memlock=-1`、worker 先行启动、持久化 JIT 缓存及 NCCL Flight Recorder），并在此基础上自主研发了补丁 #10、#11、#12、#13 与全套性能剖析脚本。

### 2.2 模型拓扑与 Decode 单步真实执行序

`ERNIE-5.5-Flash-Preview` 拥有 43 层主干（第 0 层为稠密 MLP，其余 42 层为 MoE，包含 36 层 HCA 混合上下文注意力与 6 层 DSA 稀疏注意力），采用 `hc_mult=4` 的 Hyper-Connection（mHC）多流残差架构，配备 512 个 MXFP4 路由专家（Top-10 激活，单专家单卡 3.55 MB）+ 共享专家 + FP8 稠密投影 + `bf16` 词表头（`lm_head` 单卡 824 MB，词表大小 201,216），并内嵌 3 层 DSpark 投机解码草稿模型（训练块长 7）与 FlashIndexer 稀疏头路由器。每节点加载权重 **80.51 GiB**（共 128 个 safetensors 分片 + FlashIndexer）。

通过 `scripts/tail_budget.py` 对 Profiler 轨迹进行逐核对齐，还原出了 Decode 单步的**真实执行顺序**（总计触发 **45 次 MoE 内核**：主干 42 层 + DSpark 草稿 3 层，而非早期粗估的 42 次）：

```mermaid
flowchart LR
    A["Backbone 42 MoE Layers<br/>(~53 ms on v0.3.6)"] --> B["Verify lm_head GEMV<br/>(3.9 ms, 824 MB bf16)"]
    B --> C["Logits All-Gather<br/>& Rejection Sampler"]
    C --> D["Draft Embed + 3 MoE Layers<br/>(3.4 ms, ~290 GB/s)"]
    D --> E["Draft lm_head GEMV<br/>(4.0 ms, 824 MB bf16)"]
    E --> F["All-Gather + Markov Loop<br/>(5 x 250 us = 1.3 ms)"]
    F -. "Next Decode Step" .-> A
```

> **架构约束结论：** Verify 与 Draft 的两次 `lm_head` 读取（共 ~7.9 ms，占步时 ~11.5%）**无法融合**，因为草稿模型必须依赖拒绝采样器刚刚产出的新 token 作为输入，而采样器依赖 Verify 阶段的完整 logits。因此压缩尾段耗时的唯一物理杠杆是降低 `lm_head` 访存位宽（如 FP8 量化）。

---

## 3. 完整优化演进过程（2026-11-29 → 2026-12-12）

整个优化周期严格遵循**“先建立可信度量 → 定位硬件与关键路径瓶颈 → 提出假设与代码验证 → 严格 A/B 验收与负向归档”**的工程闭环，共迭代 7 个镜像版本（`v0.3.0` → `v0.3.6`）。

### Stage 1：双机适配、正确性修复与可观测性筑基（11-29 ~ 11-30，`v0.3.0`）
完成 `vLLM 0.32.0 + vLLM-ERNIE@ba322a5` 在双 GB10 上的镜像构建与 TP=2 RoCEv2 拉通，落地 Xdd-xund v0.3.0 的 9 项 SM121 补丁。同步修复三个关键基础问题：
- **思考流字段适配：** vLLM 0.32 将 `reasoning_content` 重命名为 `reasoning`，导致早期压测脚本在思考阶段误判“首字卡死”；修复后实测首条思考 delta 仅 1.5–1.9 s。
- **KV Cache 显存精算：** vLLM 0.32 改为在划分 KV Cache 前先采样 CUDA Graph 显存，原 `0.86` 实际退化为旧版 `0.8424`（仅 15.02 GiB）；调优至 `0.8776` 后稳定释放 19.45–22 GiB（391K–445K tokens），且 CUDA Graph 捕获零 OOM。
- **可观测性闭环：** 新增 `scripts/profile-ernie.sh` 与 `scripts/trace_summary.py`，通过 `/start_profile` 动态抓取双 Rank Torch Trace，首次看清 Decode 步时分布。

### Stage 2：DSpark 投机长度 k 扫描与成本模型（11-30 ~ 12-01，`v0.3.0`）
修正了 `bench/bench_ernie.py` 中 `step_ms` 的统计错误——旧公式漏算了每步必出的 bonus token，导致步时被低估 25–40%；新公式改为：

$$\text{step\_ms} = \text{TPOT} \times (1 + \text{accepted/step})$$

并从 `/metrics` 采集逐位置接受概率 $P(\ge i)$。执行 `k = 3, 5, 7` 系统性扫描后发现：**步时仅取决于 $k$**（$\approx 54 + 3.1k\text{ ms}$ @C1），而**逐位置接受率仅取决于文本类型，与 $k$ 无关**。代码在位置 7 仍保持 ~0.30 接受率（偏爱 $k=7$），散文与思考在第 4 位后骤降至 ~0.01–0.04（偏爱 $k=3$）。将默认 `NUM_SPEC_TOKENS` 从 7 收敛为折中点 **5**，并完成全矩阵与 130K 大海捞针验证（3/3 通过）。

### Stage 3：关键路径深度剖析与 Dense GEMM 后端/Split-K 探索（12-01 ~ 12-07，`v0.3.1` → `v0.3.3`）
编写 `scripts/step_budget.py` 重新剖析轨迹，纠正了初版归因误判——所谓的“68 μs cutlass p90 长尾”实为每步 2 次各 3.3–4.0 ms 的 `lm_head` GEMV，而非 Indexer；同时发现 `N=2048` 的小稠密投影仅跑在 ~155 GB/s，看似有 11 ms/step 空间。

先在 `v0.3.1` 尝试将 Router Gate 权重保留 bf16（cuBLAS 路径），虽提速 2–9% 但在 16K Prefill 上触发双节点段错误，遂回退。随后在 `v0.3.2` 新增补丁 #10（支持 `--linear-backend` 按层回退），对比了 DeepGEMM、`b12x` 与 Triton，并在 `v0.3.3` 编写了针对 $M \le 16$ 的 Split-K FP8 Triton GEMV（单算子将 `q/kv` 投影从 91 μs 压至 35 μs、注意力门控从 74 μs 压至 24 μs）。**端到端测试却发现步时纹丝不动（~70 ms）**——因为这些小投影运行在辅助流上被长算子掩盖，且过高的内存并行度反而拖慢了并发的 DeepGEMM 调用。此役精确绘制出单 HCA 层的真实关键路径。

### Stage 4：Router Gate 彻底修复与段错误破案（12-10，`v0.3.4`）
针对真正位于关键路径上的 MoE Router Gate（原插件将 bf16 权重上转为 fp32，导致每层耗时 120 μs @Decode / 3 ms @Prefill），编写了 `patches/router_gemm_triton.py`（补丁 #11，bf16 权重 + $M \le 16$ Split-K Triton GEMV，单算子降至 39 μs、引擎内实测 55 μs，精度对齐 fp64 达 `5e-7`）。

**重大破案：** 即使换成 Triton 算子，16K Prefill 的 9-token 尾块依然触发 `cudaGraphLaunch` 段错误！由此证明算子无罪，真正元凶是 vLLM 0.32 在非 `torch.compile` 模式下默认开启的“可打断分段 CUDA 图”（`VLLM_USE_BREAKABLE_CUDAGRAPH`）。将其默认置 `0`（保留完整 Decode CUDA 图，仅小于 ~96 token 的小 prefill 走 eager，24-token prompt TTFT 仅增加 ~8 ms）后，3/9/15/24-token 提示词、16K–130K Prefill 与 32K/64K/130K Needle 全部一次通过，Decode 单步实测缩短 2–3%。

### Stage 5：Prefill 专项 A/B 与 `lm_head` 量化评估（12-11，`v0.3.4`）
新增 `scripts/prefill_budget.py` 对 4096-token Prefill 建账，并对四项高嫌疑杠杆完成受控实验：
- 切换 `NCCL_PROTO=Simple`：无收益，200 Gbit/s 单口链路已是上限。
- 扩大 `MAX_NUM_BATCHED_TOKENS=16384`：反降 8–9% 且 KV 减半，否决。
- 剖析 164 个小 bf16 投影：独立 cuBLAS 跑在 50–80 TFLOPS，轨迹中 890 μs 是并发流竞争而非算子缺陷。
- FP8 `lm_head` 微基准实测：4.0 → 2.0 ms/次（潜在收益 5–6%），因 e4m3 权重引入约 2.5 rms 绝对 logit 噪声（与真实 top-k 间距同量级），暂归档为可选方案。

### Stage 6：全链路 Kernel 普查、All-Reduce 融合与 mHC Prefill 算子落地（12-12，`v0.3.5` → `v0.3.6`）
1. **Triton 16.8 MB 带宽普查：** 通过 `scripts/sweep_gemv.py` 摸清 Triton Split-K GEMV 在 16.8 MB 投影下的极限为 ~233 GB/s（72 μs），不敌 DeepGEMM TMA 流水线的 285 GB/s（59 μs），确认 `wo_a/wo_b` 的 92/79 μs 差距源自 DeepGEMM 自身的 `sm120_dispatch.hpp` 配置。
2. **All-Reduce 诊断与补丁 #12 融合：** 双节点配对 Trace + 独立 NCCL 2.30.7 压测表明，48 KB 稳态 22.6 μs 已触达 NCCL 25 μs 下限，均值拉高至 40 μs 源于 Rank-0 计算偏斜（慢 1.4 ms/step）、周期性 9 ms 卡顿与 CUDA Graph 首次代理唤醒（0.5–0.75 ms）。落地补丁 #12 将每层紧邻的 Routed Latent（24 KB）与 Shared Expert（48 KB）合并为单次 72 KB All-Reduce（46 μs → 28 μs × 45 层）。
3. **mHC Prefill 融合内核（补丁 #13，子代理研发）：** 针对 Prefill 占 14%（~290–320 ms/4K chunk）的 mHC 算子栈，在 `M >= 768`（`residual_cur` 超过 GB10 24 MiB L2 Cache）时，将三遍 DRAM 读写融合为单遍 Triton 融合核（`post-mix + prenorm GEMM`，`tf32x3` 满 FP32 精度）+ 寄存器常驻 `pre-norm RMS` 核，单算子提速 **1.31×** 且 GEMM 精度较原 DeepGEMM TF32 提升 **400 倍**。
4. **`v0.3.6-gb10` 联合上线验证：** 补丁 #12 与 #13 打包发布为 `v0.3.6-gb10` 并在双机完成全量验证：Decode All-Reduce **185 → 140 次/步**（NCCL **7.5 → 5.5 ms**）、Prose C=1 **69.0 → 67.7 ms**、Code C=1 **70.7 → 69.7 ms**、Chat C=4 **121.6 → 116.0 ms（81.1 tok/s）**；Prefill mHC 内核 **~290 → 186 ms/4K chunk**，全长度 Prefill 提速 1–2%（4K 突破 **2,024 tok/s**，16K **2,065 tok/s**，130K **1,897 tok/s**），3/9/15-token 提示词与 32K/64K/130K 大海捞针全部通过。

---

## 4. 核心优化手段详解

### 4.1 十三项 SM121 补丁全景清单（`patches/patch_gb10_ernie55.py`）

全部 13 项修改均采用**幂等、严格单锚点断言（anchor-asserted）**的 Python 补丁脚本在 Docker 构建期注入，并在构建末期对全部受影响模块执行字节码编译校验，确保上游依赖升级时不会静默失效。

| # | 归属镜像 | 优化模块 | 核心技术手段 | 精度与效果验证 |
| ---: | --- | --- | --- | --- |
| 1 | v0.3.0 | DeepGEMM SM121 头文件 | 为全部 11 个 Blackwell `sm120_*.cuh` 内核生成 `sm121_*.cuh` 别名宏 | 解锁 GB10 原生 DeepGEMM 块级 FP8 加速，算子达 285 GB/s 带宽上限 |
| 2 | v0.3.0 | 权重加载器（`weight_utils.py`） | 每加载完一个 safetensors 分片后执行 `posix_fadvise(..., POSIX_FADV_DONTNEED)` | 防止 155 GB 权重在统一内存系统撑爆 OS 页缓存引发 Linux OOM |
| 3 | v0.3.0 | IPC 共享内存广播 | `shm_broadcast.py` 中 `busy_loop_s` 由 `1s` 调降至 `0.002s` | 降低 Grace ARM64 P-core 无效自旋占用 |
| 4 | v0.3.0 | HCA + MLA-DSA 稀疏注意力 | 在 `vllm_ernie` 接入 SM120/SM121 FlashInfer 稀疏 MLA 后端并转发 per-head `sinks` | 解决上游 FlashMLA 排除 SM121 导致无法启动的问题，支持 `fp8_ds_mla` KV |
| 5 | v0.3.0 | `VHAPostMix`（46 层） | 预折叠连续转置缓冲区 `Ut`，并将 TP 间 All-Reduce 由 fp32 转为原生 `bf16` | vs fp32 `cos=0.9999994`；削减 68% 跨节点 RoCEv2 通信量达 50% |
| 6 | v0.3.0 | `GatedDeepGemmLinear`（46 层） | 解除 `TP==1` 限制，融合 `sigmoid + mul + UE8M0 FP8 quant` 后执行 All-Reduce | 数学位级等价（`diff=0.0`），消除逐层独立门控与量化内核开销 |
| 7 | v0.3.0 | `b12x` MXFP4 MoE | 修复 `MoEDynamicKernelSitu` 参数转发，并在 `tiny_decode.py` epilogue 写入精确 SiTU 激活 | `1 <= M <= 3` 走 TinyDecode（+1.08 ms/step）；`M >= 4` 保持 Dynamic 去重 |
| 8 | v0.3.0 | FlashIndexer 头填充 | 内核内零拷贝 `OUT_HEADS=16` 填充替代外部 3 次 `torch.cat` | 消除 Prefill 分块拷贝开销，完整保留 `launch_pdl=True` 流水线重叠 |
| 9 | v0.3.0 | DSpark Markov + Multimax | 201,216 全词表无截断融合 FP8 Markov 权重 + 寄存器内 Multimax + 内联 `-inf` 保留 | 单步节省 **2.1–5.6 ms**，消除全词表 `isneginf + masked_fill_` 扫描 |
| 10 | v0.3.2 | `--linear-backend` 分发 | 指定后端不支持某层形状（如 N=1600）时按层回退默认序；`is_bmm`（`wo_a`）强制留守 DeepGEMM | 打通 `b12x` / `triton` 稠密后端受控 A/B 能力 |
| 11 | v0.3.4 | MoE Router Gate（45 层） | `GateLinear` 保留 checkpoint 原生 `bf16` 权重；`M <= 16` 走自研 Split-K Triton GEMV | 孤立 **120 → 39 μs**（引擎内 55 μs），vs fp64 精度 `5e-7`；Decode 步时降 **2–3%** |
| 12 | v0.3.5 / v0.3.6 | MoE Runner All-Reduce（45 层） | 在 `moe_runner.py` 中拼接 Routed Latent（24 KB）与 Shared Expert（48 KB）为单次 72 KB All-Reduce | 逐元素和不变；AR **185 → 140 次/步**，NCCL **7.5 → 5.5 ms/step**，Chat C=4 **-5.6 ms/step** |
| 13 | v0.3.6 | mHC Prefill 融合算子（82 处） | `patches/mhc_prefill_triton.py` 对 `M >= 768` 融合 `post-mix + prenorm GEMM (tf32x3)` + 寄存器常驻 `pre-norm RMS` | 孤立 4K **2.79 → 2.13 ms (1.31×)**；引擎内 **~290 → 186 ms/4K chunk**；GEMM 精度较旧核高 **400×**；Prefill 全长度 **+1–2%** |

### 4.2 自研三大核心算子/通信优化原理解析

1. **MoE Router Split-K Triton GEMV（补丁 #11，`patches/router_gemm_triton.py`）**
   百度插件原实现将 `GateLinear` 设为 `params_dtype=float32`，在加载时将 `[512, 4096]` 的 bf16 权重强转为 fp32（17 MB）。由于 vLLM 0.32 在 SM120 家族禁用了所有专用 Router 内核，该层回退至通用 fp32 `F.linear`，在 Decode 阶段（$M \le 8$）每次调用耗时高达 **120 μs**，且直接卡在每层 MoE 计算前的关键路径上。

   补丁 #11 保持权重为原始 `bf16`（访存量减半至 8.4 MB），并对 $M \le 16$ 启用自定义 Triton Split-K 内核（`BLOCK_M=16, BLOCK_N=32, BLOCK_K=128`，动态 Split-K 使网格规模控制在 ≤256 个 CTA，`fp32` 累加 + `atomic_add` 归约），孤立实测 39 μs（引擎内并发平均 55 μs），与 fp64 参考值误差仅 `5e-7`；$M > 16$ 的 Prefill 批次则走 `torch.mm(..., out_dtype=torch.float32)`。

2. **MoE Routed + Shared All-Reduce 融合（补丁 #12，`moe_runner.py`）**
   每层 MoE 在执行非线性的 `routed_output_transform` 之前，会连续发起两次同步通信：先规约 24 KB 的路由专家隐向量，紧接着规约 48 KB 的共享专家输出。在 200 Gbit/s RoCEv2 链路上，小包通信受限于延迟而非带宽：24 KB + 48 KB 两次串行耗时 **46 μs**（且第二次通信极易承接 Rank-0 抖动引起的突发拥塞，飙升至 105 μs）；将其沿尾维 `torch.cat` 合并为单次 72 KB All-Reduce 仅需 **28 μs**。`v0.3.6` 实测整步 All-Reduce 从 185 次降至 **140 次**，NCCL 总耗时从 7.5 ms 降至 **5.5 ms/step**（合并后的单次通信同时吸收了突发波）。

3. **mHC Prefill 融合 Triton 内核（补丁 #13，`patches/mhc_prefill_triton.py`）**
   在 Prefill 阶段，当 `M >= 768`（`H=4096, hc_mult=4` 下 `residual_cur` 达 24 MiB 以上，M=4096 时高达 **134 MB**，彻底溢出 GB10 的 24 MiB L2 Cache）时，原路径对 `residual_cur` 造成三次 DRAM 往返：
   1. `mhc_post_tilelang` 写出 `residual_cur`（207–223 GB/s）；
   2. DeepGEMM 的 `sm120_tf32_hc_prenorm_gemm` 重读 `residual_cur`（仅 33 CTA、5.7 TFLOP/s，实测 Trace 中频发 4–8 ms 尖峰毛刺）；
   3. `mhc_pre_big_fuse_with_norm_tilelang` 再次重读 `residual_cur`（96 线程、每 SM 仅 3 CTA，低占用率 195 GB/s）。

   补丁 #13 对 `M >= 768`（`M <= 512` 保持 L2 常驻旧路径不变）分发两枚定制 Triton 内核：
   - `_mhc_post_prenorm_gemm_hc4_kernel`：融合 `mhc_post` 与 `prenorm GEMM`，在一次流式遍历中写出 `residual_cur` 的同时，直接在寄存器/SMEM 内用 `input_precision="tf32x3"` 完成 `[M, 16384] @ [16384, 24]` 投影与平方和规约，彻底省去一次 134 MB DRAM 重读并消除 DeepGEMM TF32 延迟毛刺；
   - `_mhc_pre_big_fuse_norm_hc4_kernel`：寄存器常驻实现 ERNIE 5.5 专用 `1 / (sqrt(mean) + eps)` RMS 归一化与 Sinkhorn 迭代，大幅提升 SM 占用率。
   - **微基准与数值精度（dgx1, M=4096）：** `post+prenorm` 从 `1.90 → 1.41 ms`，`pre-norm` 从 `0.87 → 0.72 ms`，合计 **`2.79 → 2.13 ms`（1.31×，实测带宽 214–219 GB/s，紧贴芯片 229 GB/s 拷贝上限）**；`M=8192` 从 `5.49 → 4.23 ms`。数值方面，`res_cur` 位级一致，GEMM 输出相对 FP64 误差仅 `5.5e-6`（旧 DeepGEMM TF32 为 `2.2e-3`，**精度高 400 倍**），mix 系数误差 `1e-7`（旧 `1e-4`），层输入 bf16 精确匹配率 **99.997%**（旧 99.29%）。

### 4.3 被验证无效或暂缓的方案（负向实验归档）

| 实验方案 | 预期目标 | 实测结果 | 根因结论 |
| --- | --- | --- | --- |
| `LINEAR_BACKEND=b12x`（SM120 原生块 FP8 GEMM） | 替代 DeepGEMM 提升小 N 稠密投影效率 | Dense 家族 26.2 vs 25.1 ms/step；Code C=1 步时 69.8 vs 70–73 ms（持平） | 两者在 $M \le 8$、小 N（4–8 MB）下均受 CTA 数量不足的延迟瓶颈限制 |
| `LINEAR_BACKEND=triton`（通用块 FP8 GEMM） | 验证 Triton 通用后端表现 | Decode 步时 75.2 / 122.5 / 76.7 ms（**慢 5–7%**） | 未利用 SM120 TMA 异步流水线，吞吐显著落后 DeepGEMM |
| 小 N 投影 Split-K Triton GEMV（`v0.3.3`，已移除） | 收割小 N 投影 ~11 ms/step 理论带宽空间 | 单算子 `q/kv` 91→35 μs、gate 74→24 μs，但**端到端步时维持 ~70 ms 无收益** | 目标投影运行在辅助流上被 `wq_b` 与 Attention 掩盖；额外访存并发反而拖慢同刻 DeepGEMM（59→91 μs） |
| 16.8 MB 投影（`wo_a`/`wo_b`）Triton Split-K 替换 | 优化 92 μs / 79 μs 关键路径投影 | `sweep_gemv.py` 遍扫所有 tile 均触顶 ~233 GB/s（72 μs），理论全步仅省 ~1 ms | DeepGEMM 最优配置靠 TMA 达 285 GB/s（59 μs），且原地重排为 UE8M0 布局，无法共享权重 |
| `NCCL_PROTO=Simple` 替代 `LL,Simple` | 加速 32 MiB Prefill 大包 All-Reduce | Prefill（1K–130K）完全一致，Decode 在噪声内 | 当前 32 MiB 已跑出单口 200 Gbit/s 链路 75% 有效速率，瓶颈在物理线速而非协议 |
| `MAX_NUM_BATCHED_TOKENS=16384` | 摊薄 Prefill 每 chunk 读取 76 GB MoE 权重开销 | Prefill **反降 8–9%**（16K: 2,052→1,866；130K: 1,879→1,731），且 KV Cache 减半（445K→234K） | 大 chunk 显著放大临时激活显存与内存争抢，8192 已接近最优点 |
| FP8 `lm_head` 量化（微基准已测，暂未上线） | 将 2×4.0 ms 词表头投影砍半，提速 5–6% | cuBLASLt / DeepGEMM 实测 **4.0 → 2.0 ms/次**（单步可省 3.6–4.0 ms） | e4m3 权重带 ~3% rms 误差，在 4096 维点积下产生 ~2.5 rms 绝对 logit 噪声，危及 top-k 质量；留作 opt-in |

---

## 5. 性能剖析与全量基准测试数据

### 5.1 Decode 单步耗时剖析（v0.3.6，k=5，C=1，墙钟 ~67.7 ms）

经补丁 #11（Router Triton）与补丁 #12（MoE All-Reduce 融合）优化后，`v0.3.6` 的单步墙钟收敛至 **67.7 ms**（Backbone ~53 ms + Tail ~13 ms；因多流并行，GPU 累计核时 ~76 ms）：

| 算子家族 | 调用次数 / 步 | 平均单次耗时 | 单步 GPU 核时 | 占比 | 瓶颈分析 |
| --- | ---: | ---: | ---: | ---: | --- |
| Dense FP8 GEMM（`deep_gemm sm120_fp8_fp4_gemm_1d1d`） | 388 | 65 μs | 25.1 ms | 33% | 16.8 MB 投影已达 287 GB/s 天花板；4–8 MB 小 N 投影 ~110–215 GB/s（多被重叠掩盖） |
| MoE MXFP4 Expert（`b12x MoEDynamicKernelSitu`） | 45（42+3） | 528 μs | 22.3 ms | 29% | 随命中专家数线性扩展（k=7 为 635 μs），已触带宽天花板 |
| 长尾小算子（FP8 Quant / Sparse MLA / mHC / `situ_and_mul` / Markov） | 大量 | 2–25 μs | ~11.0 ms | 14% | `compilation_config.mode=NONE` 未开启 `torch.compile` 融合 |
| `lm_head` GEMV（`cutlass::Kernel2` bf16 wmma） | 2 | 3.3–4.0 ms | 6.6–7.9 ms | 9% | Verify 与 Draft 各读一次 824 MB 权重，受拒绝采样依赖无法融合 |
| **NCCL All-Reduce（`RING_LL` over RoCEv2，补丁 #12 后）** | **140**（原 185） | **39 μs**（稳态 22.6 μs） | **5.5 ms**（原 7.5 ms） | **7%** | 每 HCA 层 3 次（VHA 96K / `wo_b` 48K / 合并 MoE 72K）；剩余均值偏高来自 Rank-0 偏斜与 Graph 首包唤醒 |
| Indexer `wq_b` GEMM（bf16 wmma, 辅助流） | 42 | 65 μs | 2.7 ms | 4% | ~260 GB/s，与注意力主路径重叠 |
| **Router Gate（补丁 #11 Triton bf16；原 fp32 118 μs）** | **45** | **55 μs**（孤立 39 μs） | **2.5 ms**（原 ~5.0 ms） | **3%** | 位于 MoE 关键路径，与 `fc1_latent_proj`（66 μs）并行 |

**单 HCA 层关键路径链（v0.3.6 实态）：**

```mermaid
flowchart LR
    Q["q-proj pair<br/>91 us"] --> WOA["wo_a einsum<br/>92 us"]
    WOA --> WOB["wo_b + AR<br/>79 us + 23 us"]
    WOB --> RG["Router Gate<br/>39-55 us (原 120 us)"]
    RG --> MOE["MoE MXFP4 Expert<br/>530 us"]
    MOE --> AR["Merged MoE AR 72KB<br/>28 us (原 46 us, 已上线)"]
```

### 5.2 Prefill 单块耗时剖析（4096-token Chunk，v0.3.2 → v0.3.6）

`v0.3.2` 基线下 4096-token 单块耗时 2.34 s（稳态 2.23 s，GPU 忙碌率 99%）；`v0.3.6` 上线补丁 #11 与补丁 #13 后，mHC 家族由三核 **~290–320 ms** 降至两核 **186 ms**（`82 × 1.50 + 82 × 0.72 ms`），4K TTFT 降至 **2,025 ms（2,024 tok/s）**：

| 算子家族 | v0.3.2 基线（ms / 4K chunk） | v0.3.6 变化与现状 | 瓶颈分析 |
| --- | ---: | --- | --- |
| Dense GEMMs（DeepGEMM FP8 / cuBLAS bf16 / Gate） | 844 ms（36%） | 补丁 #11 移除 fp32 `magma_sgemmEx`（155 ms）改走 bf16→fp32 | 164 个小 bf16 投影实为并发流争抢（独立 50–80 TFLOPS） |
| MoE W4A8 Phase 1+2（b12x） | 407 ms（18%） | v0.3.6 约 **370 ms** | 仅达 FP4 峰值约 ~24%，~68% 消耗在全量读取 76 GB 专家权重 |
| NCCL All-Reduce（164 次 × 32 MiB） | 366 ms（16%） | 仍为单口 200 Gbit/s 75% 有效速率 | 第二根 QSFP 线缆尚未接入，协议与 chunk 已定型 |
| **mHC Mixers（`post` / `pre` / TF32 `mapping_proj`）** | ~320 ms（14%，三核 ~290 ms） | **补丁 #13 降至 186 ms（省 ~104 ms GPU 核时）** | 消除 134 MB DRAM 重读与 DeepGEMM TF32 尖峰毛刺 |
| Sparse MLA Attention | 213 ms（9%） | 无变化 | 130K 相比 16K 仅降速 8.1%，长上下文下尚未主导 |
| Norm / Quant / RoPE | 202 ms（9%） | 无变化 | 访存密集型小算子 |
| Elementwise / Embedding / Copy | ~180 ms（8%） | 无变化 | 零散拷贝与逐元素操作 |

### 5.3 DSpark 投机解码 k 值扫描与接受率规律

实测表明，单步耗时严格遵循线性律 $\text{step}(k) \approx 54 + 3.1k\text{ ms}$（C=1 下 $k=3/5/7$ 分别为 62.4 / 70.7 / 74.3 ms；C=4 约为 1.6×），而逐位置条件接受概率 $P(\ge i)$ 独立于 $k$：

- **Greedy Code（C=1，Pos 1 → 7）：** `0.90 → 0.76 → 0.66 → 0.55 → 0.41 → 0.34 → 0.30`
- **Prose / Thinking（C=1，Pos 1 → 7）：** `0.71 → 0.43 → 0.23 → 0.11 → 0.04 → 0.01 → 0.01`

| 配置（v0.3.0） | Code C=1（tok/s / step / acc%） | Prose C=1（tok/s / step / acc%） | Prose C=4（tok/s / step） | Chat(Think) C=4（tok/s / step） | 适用场景结论 |
| --- | --- | --- | --- | --- | --- |
| `k = 3`（`k3b`） | 54.4 / 64.5 ms / 84.7% | 37.9 / **62.4 ms** / 46.6% | **92.2** / **97.8 ms** | **93.1** / **105.8 ms** | 散文/思考对话最优（+4–10% vs k=5），但代码慢 ~16% |
| **`k = 5`（默认）** | **65.0** / 71.8 ms / 74.4% | **39.2** / 70.7 ms / 36.8% | 82.2 / 115.9 ms | 76.1 / 130.0 ms | **“代码 + 对话”混合负载几何平均最优解** |
| `k = 7`（`k7b`） | 62.7* / 77.5 ms / 55.8% | 32.5 / 74.3 ms / 21.9% | 77.0 / 142.9 ms | 72.8 / 140.1 ms | 纯代码理论 +4% vs k=5，但散文/高并发步时惩罚显著 |

> *注：单次短跑的 tok/s 受随机文本接受率波动 ±30% 影响，应以固定位置接受率 × 步时成本模型（$E_k / \text{step}(k)$）评估 $k$ 的真实期望收益。*

### 5.4 关键优化手段 A/B 对照（Decode 单步耗时，k=5）

| 实验变体 | Prose C=1 步时 | Code C=1 步时 | Prose C=4 步时 | Chat(Think) C=4 步时 / 吞吐 | 关键结果文件 |
| --- | ---: | ---: | ---: | --- | --- |
| Triton Dense（`LINEAR_BACKEND=triton`） | 75.2 ms | 76.7 ms | 122.5 ms | — | `results/bench-20261207-034956-k5-triton.md` |
| Split-K 试验（`v0.3.3`，已移除） | 70.3 ms | 72.9 ms | 116.5 ms | 126.9 ms / 76.0 tok/s | `results/bench-20261207-050602-k5-splitk.md` |
| DeepGEMM 基线（`v0.3.2`） | 70.2 ms | 73.3 ms | 116.0 ms | 130.0 ms / 76.1 tok/s (v0.3.0) | `results/bench-20261207-023601-k5-dg-base.md` |
| b12x Dense（`LINEAR_BACKEND=b12x`） | 70.2 ms | 69.7 ms | 115.3 ms | — | `results/bench-20261207-033200-k5-b12x.md` |
| v0.3.4 Router Triton（关闭 breakable graph） | 68.0 ms | 71.7 ms | 113.7 ms | 121.6 ms / 78.5 tok/s | `results/bench-20261210-025420-k5-router-nobreak.md` |
| v0.3.4 复测（restored） | 69.0 ms | 70.7 ms | 113.4 ms | — | `results/bench-20261211-002229-restored.md` |
| **v0.3.6（+补丁 #12 融合 AR + 补丁 #13 mHC）** | **67.7 ms** | **69.7 ms** | 116.6 ms | **116.0 ms / 81.1 tok/s** | `results/bench-20261212-140158-v036.md` |

### 5.5 Decode 全并发扩展数据（v0.3.0 完整矩阵，k=5）

数据来源：`results/bench-20261201-020701-k5-v030-full.md`。

| 负载类型 | 并发 C | 输入 / 样本数 | 聚合吞吐 (tok/s) | 单流吞吐 (tok/s) | TTFT p50 (ms) | TPOT p50 (ms) | Step (ms) | ITL p99 (ms) | 接受率 / 步均接受 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Greedy Prose | 1 | 2049 / 4 | 39.2 | 40.7 | 1,151 | 24.91 | 70.7 | 76.31 | 36.8% / 1.84 |
| Greedy Prose | 2 | 2049 / 4 | 53.0 | 27.6 | 491 | 37.40 | 86.5 | 94.77 | 26.2% / 1.31 |
| Greedy Prose | 4 | 2049 / 8 | 82.2 | 23.8 | 1,114 | 44.01 | 115.9 | 126.14 | 32.7% / 1.63 |
| Greedy Prose | 8 | 2049 / 16 | **119.7** | 16.4 | 1,336 | 63.92 | 158.0 | 162.69 | 29.4% / 1.47 |
| Sampled Prose (T=0.6, p=0.95) | 1 | 2049 / 4 | 35.7 | 36.4 | 294 | 28.35 | 70.2 | 74.93 | 29.5% / 1.48 |
| Sampled Prose (T=0.6, p=0.95) | 2 | 2049 / 4 | 58.1 | 30.1 | 392 | 34.10 | 87.0 | 94.09 | 31.0% / 1.55 |
| Sampled Prose (T=0.6, p=0.95) | 4 | 2049 / 8 | 77.2 | 19.7 | 485 | 51.19 | 115.0 | 123.18 | 24.9% / 1.25 |
| Sampled Prose (T=0.6, p=0.95) | 8 | 2049 / 16 | **119.4** | 16.8 | 640 | 60.43 | 146.8 | 165.02 | 28.6% / 1.43 |
| Greedy Code | 1 | 19 / 2 | **65.0** | **65.1** | 194 | 15.20 | 71.8 | 79.09 | 74.4% / 3.72 |
| Greedy Code | 4 | 20 / 4 | **132.3** | 34.5 | 473 | 28.90 | 132.3 | 146.03 | 71.5% / 3.58 |
| Thinking Chat（512 out） | 4 | 2073 / 8 | 76.1 | 19.4 | 1,940 | 44.74 | 130.0 | 262.28 | 38.1% / 1.91 |
| Thinking Chat（512 out） | 8 | 2073 / 16 | **116.0** | 15.2 | 1,509 | 66.16 | 191.3 | 1,185.21 | 37.8% / 1.89 |

### 5.6 长上下文 Prefill 吞吐与大海捞针（1K → 130K，C=1）

| 上下文深度 | v0.3.0 基线（TTFT / 吞吐） | v0.3.4 `LL,Simple`（TTFT / 吞吐） | v0.3.4 `Simple`（吞吐） | v0.3.4 `MNBT=16384`（吞吐） | **v0.3.6 + mHC Triton（TTFT / 吞吐）** | v0.3.6 Needle（3 密码 / TTFT） |
| --- | --- | --- | ---: | ---: | --- | --- |
| 1,025 tokens | 772 ms / 1,327 tok/s | 690 ms / 1,485 tok/s | 1,496 tok/s | 1,432 tok/s | **646 ms / 1,586 tok/s** | — |
| 4,097 tokens | 2,104 ms / 1,947 tok/s | 2,058 ms / 1,990 tok/s | 1,951 tok/s | 1,862 tok/s | **2,025 ms / 2,024 tok/s** | — |
| 16,385 tokens | 8,008 ms / 2,046 tok/s | 7,986 ms / 2,052 tok/s | 2,045 tok/s | 1,866 tok/s | **7,934 ms / 2,065 tok/s** | — |
| 32,769 tokens | 16,105 ms / 2,035 tok/s | 15,963 ms / 2,053 tok/s | 2,049 tok/s | 1,861 tok/s | **15,911 ms / 2,060 tok/s** | **3 / 3**（16.04 s） |
| 65,537 tokens | 33,290 ms / 1,969 tok/s | 32,896 ms / 1,992 tok/s | 1,992 tok/s | 1,828 tok/s | **33,077 ms / 1,981 tok/s** | **3 / 3**（33.01 s） |
| 130,001 tokens | 69,940 ms / 1,859 tok/s | 69,174 ms / 1,879 tok/s | 1,885 tok/s | 1,731 tok/s | **68,513 ms / 1,897 tok/s** | **3 / 3**（68.81 s） |

### 5.7 与社区双 GB10 参考方案横向对比

| 方案 | 推理引擎与权重格式 | Prefill（4K–16K, C=1） | Decode C=1（Prose / Code） | Decode C=4 聚合 | 现状与局限 |
| --- | --- | --- | --- | --- | --- |
| **本项目（v0.3.6）** | vLLM 0.32.0 + 13 项 SM121 补丁，原版百度权重 | **2,024–2,065 tok/s**（130K 1,897） | 39–44 / **62–68 tok/s**（67.7–69.7 ms/step） | **82–92 tok/s**（Chat 81.1 / Code 132） | 标准 OpenAI API + Thinking + Tool Call + 完整运维与压测闭环 |
| Hyperflare GB10 TP2（Hiroshiya） | Hyperflare（PR 500）专用导出分片 | 1,708 tok/s（@2K）；100K ~1,945 | 44.68 tok/s（llama-benchy） | 89.20 tok/s | 导出复现流程不完整，硬限 8 并发 / 4K chunk / k≤7 |
| Xdd-xund v0.3.0 | vLLM 0.32.0 + 9 项 SM121 补丁（本项目基础） | 未公布完整矩阵 | 29.3（采样）/ 62.3–66.8（代码） | 未公布 | KV 17.14 GiB；未含 Router Triton、Breakable Graph 排雷、AR 融合与 mHC 融合 |
| tedngai | vLLM 0.32.0 + NGC 26.07 基础镜像 | 未公布 | 38.7（散文）/ 49.0（代码） | 未公布 | 400K 上下文验证（C=3, 0.85 util） |
| SGLang Nightly（社区尝试） | SGLang + Triton Attn + Marlin | — | 初始化即触发 Linux OOM | — | 缺少 SM121 `flashmla_sparse` 内核，尚未跑通 |

---

## 6. 已知风险、未解问题与下一阶段路线图

### 6.1 近期已完成与即刻待测项
- [x] **补丁 #12（MoE 融合 All-Reduce）** 上线 `v0.3.6-gb10` 并验证通过（185 → 140 次/步，NCCL 7.5 → 5.5 ms/step）
- [x] **补丁 #13（mHC Prefill Triton 融合内核）** 上线 `v0.3.6-gb10` 并验证通过（~290 → 186 ms/4K chunk，4K 突破 2,024 tok/s）
- [ ] 测试关闭 `dgx0` 桌面环境（`sudo systemctl stop gdm`），复测双 Rank Trace 验证 Rank-0 1.4 ms/step 计算偏斜与 9 ms 周期卡顿是否清零

### 6.2 Phase 2 剩余优化路线图（按投入产出比排序）

| 方向 | 优化项 | 理论收益 | 工程复杂度与风险 |
| --- | --- | --- | --- |
| Decode | **1. `dgx0` 无头化消除 Rank-0 偏斜** | **~1.0–1.5 ms/step（+1.5–2.2%）** | 极低；停用 `gdm` 即可实测，零代码与精度风险 |
| Decode | **2. 消除 CUDA Graph 首包 NCCL 代理唤醒停顿** | **~1.1 ms/step（+1.6%）** | 中；需更少 Graph 切分或常驻轮询代理扩展 |
| Decode | **3. FP8 `lm_head` 量化（Opt-in）** | **~3.6–4.0 ms/step（+5–6%）** | 实现低（`_scaled_mm`），但需严格评测代码/推理精度回退 |
| Decode | **4. DevX + ATS 单跳 2-Rank All-Reduce C++ 扩展** | **~2.0 ms/step（针对剩余 140 次 AR）** | 高；需先通过 GPU MMIO 到 ConnectX-7 UAR 的回环 PoC 门禁 |
| Decode | **5. DeepGEMM `sm120_dispatch.hpp` 调优（`wo_a`/`wo_b`）** | **~1.7 ms/step（+2.5%）** | 中高；修改第三方 C++ 模板并重编译 |
| Decode | **6. 移植 SM121 Varlen 支持解锁自适应 k** | 代码保 k=7、对话降 k=3（双场景同时 +4–10%） | 高；需改造 FlashIndexer 与 SM120 Sparse-MLA metadata builder |
| Prefill | **7. 接入第二根 QSFP 线缆启用双口 RoCEv2** | 通信占比 16% 有望减半（**+6–8%**） | 硬件接线即得，零代码风险 |
| Prefill | **8. b12x W4A8 Prefill MoE 内核优化** | 当前仅达 FP4 峰值的 ~24%（370 ms/chunk，潜力大） | 高；深度定制 CuTe/CUTLASS 内核 |

### 6.3 未解运维瓶颈与上线护栏

- **未解之谜——Head 节点加载慢 3.5×：** 热启动 13.3 分钟中，`dgx0`（Head）加载 128 个分片耗时 **581 s**，而 `dgx1`（Worker）仅需 **167 s**。`py-spy --native` 定位到主线程 97% CPU 自旋在 `cuMemcpyHtoDAsync_v2` 等待 mmap 缺页（351 major faults/s）。已排除核心类型（X925）、桌面进程、ext4/预读设置、磁盘冷读速度（双机均 0.5–0.8 GB/s）及单核内存带宽（双机均 22 GiB/s）。后续待做三组单变量实验：主从角色互换（判断随节点还是随 Rank）、`MBX_LOAD_DROP_CACHE=0`、以及启用 `--safetensors-load-strategy prefetch` 配合 8 线程预取。
- **严禁在 `v0.3.4` 及以后镜像重新开启 `VLLM_USE_BREAKABLE_CUDAGRAPH=1`：** 与 bf16 Router Gate 组合必在 9-token Prefill 尾块触发双节点段错误。任何新算子变更必须通过 3-token、9-token 与 16K Prompt 回归。
- **镜像留存与回退策略：** 双节点当前保留 `v0.3.6-gb10`（线上运行）、`v0.3.4-gb10`、`v0.3.2-gb10`、`v0.3.0-gb10`（历史回退）；`v0.3.1`、`v0.3.3`、`v0.3.5` 已清理。
- **统一内存 OOM 防线：** `dgx0` 共享 GNOME 桌面显存，`GPU_MEMORY_UTILIZATION=0.8776` 启动后仅余 ~6 GiB，如遇桌面重负载 OOM 应回退至 `0.86`。
