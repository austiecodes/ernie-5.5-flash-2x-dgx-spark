# Third-party notices

| Component | Origin | License | Used for |
| --- | --- | --- | --- |
| `patches/patch_gb10_ernie55.py` | [Xdd-xund/ERNIE-5.5-Flash-2x-DGX-Spark](https://github.com/Xdd-xund/ERNIE-5.5-Flash-2x-DGX-Spark) at commit `71a66d4`, `patches/patch_gb10_ernie55.py` (unmodified, SHA-256 `dec4fc0bdb36da2cc1802b34d3a48a4e39cea0d6726dc97f5ddc5c713ccd2144`) | Apache-2.0 (`patches/LICENSE.xdd-apache-2.0.txt`) | SM121 adaptation patches applied at image build time |
| Dockerfile pin set, serve arguments, NCCL profile | same repository, `Dockerfile` and `scripts/launch_cluster.py` | Apache-2.0 | Reimplemented in `Dockerfile`, `docker-compose.ernie.yml`, `.env.ernie.example` |
| Base image choice, `vllm[b12x]` MXFP4 MoE path | [tedngai/ernie55-2x-dgx-spark](https://github.com/tedngai/ernie55-2x-dgx-spark) | see repository | Design reference |
| Compose skeleton, launcher flow, NCCL block, operational scripts | [MiaAI-Lab/DeepSeek-v4-Flash-DSpark-2x-DGX-Spark](https://github.com/MiaAI-Lab/DeepSeek-v4-Flash-DSpark-2x-DGX-Spark) | see repository | Design reference for `docker-compose.ernie.yml` and `scripts/` |
| vLLM 0.32.0, b12x 1.5.1, FlashInfer 0.7.0.post1, TileLang, CuTe DSL | PyPI / GitHub | Apache-2.0 and respective licenses | Installed into the image |
| [baidu/vLLM-ERNIE](https://github.com/baidu/vLLM-ERNIE) at `ba322a5634f91d3e6f96ae711df72ddaf3c38b6e` | Baidu | see repository | ERNIE 5.5 model plugin |
| `nvcr.io/nvidia/pytorch:26.07-py3` | NVIDIA NGC | NGC license | Base image |
