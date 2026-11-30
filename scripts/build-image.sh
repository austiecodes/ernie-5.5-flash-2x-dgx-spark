#!/usr/bin/env bash
# ==============================================================================
# Build the ERNIE-5.5 SM121 runtime image on this node (the head) and stream it
# to the worker over the fabric link. Run on the head node after syncing this
# directory there. The build context is Dockerfile + patches/ only.
#
# Usage: scripts/build-image.sh [--tag IMAGE] [--base-image IMAGE] [--no-sync]
# ==============================================================================
set -euo pipefail
# shellcheck source=lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
load_env

IMAGE_TAG="${IMAGE}"
BASE_IMAGE="nvcr.io/nvidia/pytorch:26.07-py3"
SYNC_WORKER=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tag)        IMAGE_TAG="$2"; shift 2 ;;
    --base-image) BASE_IMAGE="$2"; shift 2 ;;
    --no-sync)    SYNC_WORKER=0; shift ;;
    -h|--help)
      sed -n '2,8p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
      exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

build_args=(--build-arg "BASE_IMAGE=${BASE_IMAGE}")
[[ -n "${HTTP_PROXY:-}" ]] && build_args+=(--build-arg "HTTP_PROXY=${HTTP_PROXY}")
[[ -n "${HTTPS_PROXY:-}" ]] && build_args+=(--build-arg "HTTPS_PROXY=${HTTPS_PROXY}")
[[ -n "${NO_PROXY:-}" ]] && build_args+=(--build-arg "NO_PROXY=${NO_PROXY}")
[[ -n "${PIP_INDEX_URL:-}" ]] && build_args+=(--build-arg "PIP_INDEX_URL=${PIP_INDEX_URL}")

log "[1/2] Building ${IMAGE_TAG} on $(hostname) (base: ${BASE_IMAGE})"
DOCKER_BUILDKIT=1 docker build "${build_args[@]}" -t "${IMAGE_TAG}" "${REPO_ROOT}"

# Prove the SM121 patches landed: the plugin must import and the patched
# attention module must expose the SM120 backends. No GPU is needed for this.
docker run --rm --entrypoint python3 "${IMAGE_TAG}" -c '
import vllm, vllm_ernie, b12x
from vllm_ernie.models.ernie5_5.nvidia import attention as a
assert hasattr(a, "Ernie5_5FlashInferMLASparseSM120Backend") and hasattr(a, "Ernie5_5HCAFlashInferSM120Attention"), "SM121 attention patches missing"
print("vllm", vllm.__version__, "| plugin", vllm_ernie.__file__, "| b12x", b12x.__file__, "| SM121 patches present")'
ok "Image verified: plugin imports and SM121 DSA selector is present"

if [[ "${SYNC_WORKER}" -eq 1 ]]; then
  log "[2/2] Streaming ${IMAGE_TAG} to ${WORKER_SSH}"
  if command -v zstd >/dev/null 2>&1 && ssh -n -o BatchMode=yes "${WORKER_SSH}" "command -v zstd" >/dev/null 2>&1; then
    docker save "${IMAGE_TAG}" | zstd -T0 -1 \
      | ssh -T -o BatchMode=yes -o Compression=no "${WORKER_SSH}" "zstd -d | docker load"
  else
    docker save "${IMAGE_TAG}" | gzip -1 \
      | ssh -T -o BatchMode=yes -o Compression=no "${WORKER_SSH}" "gunzip | docker load"
  fi
  worker "docker image inspect '${IMAGE_TAG}' --format 'worker has {{.RepoTags}} {{.Size}}'"
  ok "Image loaded on the worker"
else
  log "[2/2] Skipped worker sync (--no-sync)"
fi
