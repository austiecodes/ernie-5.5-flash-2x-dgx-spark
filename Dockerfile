# ==============================================================================
# ERNIE-5.5-Flash-Preview runtime for 2x NVIDIA DGX Spark (GB10, SM121), TP=2 over RoCEv2.
#
# The pinned stack and the SM121 patch set follow
#   Xdd-xund/ERNIE-5.5-Flash-2x-DGX-Spark v0.3.0 (Apache-2.0), commit 71a66d4.
# The base image is nvcr.io/nvidia/pytorch:26.07-py3 (the same base as
#   tedngai/ernie55-2x-dgx-spark) because Docker Hub is not reachable from the
#   build host, the Dockerfile carries no `# syntax=` directive: that would pull
#   the frontend image from Docker Hub. patch_gb10_ernie55.py locates packages
#   through module __file__ paths, so it does not depend on the base image's
#   site-packages layout.
#
# Build: scripts/build-image.sh
# ==============================================================================

ARG BASE_IMAGE=nvcr.io/nvidia/pytorch:26.07-py3
FROM ${BASE_IMAGE}

ARG HTTP_PROXY=""
ARG HTTPS_PROXY=""
ARG NO_PROXY=""
ARG PIP_INDEX_URL=""
ARG VLLM_ERNIE_REPO=https://github.com/baidu/vLLM-ERNIE.git
ARG VLLM_ERNIE_COMMIT=ba322a5634f91d3e6f96ae711df72ddaf3c38b6e

USER root
WORKDIR /workspace

# 1. ConnectX-7 RoCEv2 user-space verbs providers and git.
#    Proxy variables are exported per RUN and never baked into the image ENV.
RUN export http_proxy="${HTTP_PROXY}" https_proxy="${HTTPS_PROXY}" no_proxy="${NO_PROXY}" \
           HTTP_PROXY="${HTTP_PROXY}" HTTPS_PROXY="${HTTPS_PROXY}" NO_PROXY="${NO_PROXY}" \
    && apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        git \
        ca-certificates \
        ibverbs-providers \
        libibverbs1 \
        libibverbs-dev \
        rdma-core \
        iproute2 \
    && rm -rf /var/lib/apt/lists/*

# 2. Install vLLM 0.32.0 with the b12x extra (SM120/SM121 MXFP4 MoE kernels), FlashInfer,
#    TileLang and CuTe DSL. PyPI serves the aarch64 torch wheel that vLLM pins, so no
#    PyTorch index override is needed. NCCL is then raised to 2.30.7, the release validated
#    with the RoCE profile in docker-compose.ernie.yml (torch pulls 2.29.7).
#    PIP_INDEX_URL should point at a domestic mirror on hosts where pypi.org is slow.
RUN export http_proxy="${HTTP_PROXY}" https_proxy="${HTTPS_PROXY}" no_proxy="${NO_PROXY}" \
           HTTP_PROXY="${HTTP_PROXY}" HTTPS_PROXY="${HTTPS_PROXY}" NO_PROXY="${NO_PROXY}" \
    && python3 -m pip install --no-cache-dir ${PIP_INDEX_URL:+--index-url "${PIP_INDEX_URL}"} \
         "vllm[b12x]==0.32.0" \
         "b12x==1.5.1" \
         "flashinfer-python==0.7.0.post1" \
         "tilelang==0.1.12" \
         "nvidia-cutlass-dsl[cu13]==4.8.0" \
         "fastsafetensors==0.4.0" \
    && python3 -m pip install --no-cache-dir ${PIP_INDEX_URL:+--index-url "${PIP_INDEX_URL}"} \
         "nvidia-nccl-cu13==2.30.7" \
    && (python3 -m pip uninstall -y flashinfer-cubin flashinfer-jit-cache || true)

# 3. Baidu vLLM-ERNIE plugin at the pinned commit, editable, without dependency resolution
#    (its pyproject declares vllm==0.32.0, which the previous step already installed).
RUN export http_proxy="${HTTP_PROXY}" https_proxy="${HTTPS_PROXY}" no_proxy="${NO_PROXY}" \
           HTTP_PROXY="${HTTP_PROXY}" HTTPS_PROXY="${HTTPS_PROXY}" NO_PROXY="${NO_PROXY}" \
    && git init /opt/vLLM-ERNIE \
    && git -C /opt/vLLM-ERNIE remote add origin "${VLLM_ERNIE_REPO}" \
    && git -C /opt/vLLM-ERNIE fetch --depth 1 origin "${VLLM_ERNIE_COMMIT}" \
    && git -C /opt/vLLM-ERNIE checkout FETCH_HEAD \
    && python3 -m pip install --no-cache-dir --no-build-isolation --no-deps -e /opt/vLLM-ERNIE

# 4. Apply the thirteen SM121 adaptation and speed patches; the script aborts when an anchor
#    is missing and byte-compiles every patched file.
COPY patches/patch_gb10_ernie55.py /opt/vLLM-ERNIE/patch_gb10_ernie55.py
COPY patches/router_gemm_triton.py /opt/vLLM-ERNIE/router_gemm_triton.py
COPY patches/mhc_prefill_triton.py /opt/vLLM-ERNIE/mhc_prefill_triton.py
RUN python3 /opt/vLLM-ERNIE/patch_gb10_ernie55.py

LABEL org.opencontainers.image.title="ernie55-dual-spark" \
      org.opencontainers.image.version="0.3.6-gb10" \
      org.opencontainers.image.licenses="Apache-2.0" \
      ai.ernie.vllm_version="0.32.0" \
      ai.ernie.vllm_ernie_commit="${VLLM_ERNIE_COMMIT}" \
      ai.ernie.arch="arm64-gb10-sm121" \
      ai.ernie.patches="source:Xdd-xund/ERNIE-5.5-Flash-2x-DGX-Spark@71a66d4"

ENV VLLM_IMAGE_TAG=ernie55-dual-spark:v0.3.6-gb10

ENTRYPOINT ["vllm", "serve"]
