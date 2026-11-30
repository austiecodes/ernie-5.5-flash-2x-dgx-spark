#!/usr/bin/env bash
# Stop ERNIE-5.5 on both nodes: worker first, then head. Run on the head node.
# Usage: scripts/stop-ernie.sh [--purge]   (--purge also removes the JIT cache)
set -euo pipefail
# shellcheck source=lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
load_env

PURGE=0
[[ "${1:-}" == "--purge" ]] && PURGE=1

log "Stopping rank 1 on ${WORKER_IP}"
worker_compose "${WORKER_IP}" down --remove-orphans --timeout 30 || warn "worker down returned $?"
ssh -T -o BatchMode=yes "${WORKER_SSH}" "docker rm -f '${CONTAINER_NAME}'" >/dev/null 2>&1 || true

log "Stopping rank 0 on ${HEAD_IP}"
compose 0 "${HEAD_IP}" down --remove-orphans --timeout 30 || warn "head down returned $?"
docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true

if [[ "${PURGE}" -eq 1 ]]; then
  # The cache is written by root inside the container, so purge it through a
  # throwaway container from the local image (Docker Hub is not reachable here).
  purge='rm -rf /c/* /c/.[!.]*'
  log "Removing JIT caches"
  docker run --rm --entrypoint sh -v "${CACHE_DIR}:/c" "${IMAGE}" -c "${purge}" || warn "head cache purge returned $?"
  ssh -T -o BatchMode=yes "${WORKER_SSH}" "docker run --rm --entrypoint sh -v '${CACHE_DIR}:/c' '${IMAGE}' -c '${purge}'" \
    || warn "worker cache purge returned $?"
fi
ok "stopped"
