#!/usr/bin/env bash
# ==============================================================================
# Start ERNIE-5.5-Flash-Preview on two DGX Sparks. Run on the head node.
#
# Flow (after MiaAI-Lab's DSpark launcher): pre-flight -> sync compose + env to
# the worker -> worker rank 1 up -> head rank 0 up -> poll /v1/models -> smoke
# request. The worker starts first so that rank 0 does not time out waiting for
# the distributed group; a cold JIT cache makes the first start take 10-15 min.
#
# Usage: scripts/start-ernie.sh [--skip-check] [--no-smoke]
# ==============================================================================
set -euo pipefail
# shellcheck source=lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
load_env

RUN_CHECK=1
SMOKE=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-check) RUN_CHECK=0; shift ;;
    --no-smoke)   SMOKE=0; shift ;;
    -h|--help) sed -n '2,10p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

if [[ "${RUN_CHECK}" -eq 1 ]]; then
  log "[1/5] Pre-flight"
  "${REPO_ROOT}/scripts/check-prereqs.sh"
else
  log "[1/5] Pre-flight skipped"
fi

log "[2/5] Syncing compose file and env to ${WORKER_SSH}:${REMOTE_DIR}"
ssh -T -o BatchMode=yes "${WORKER_SSH}" "mkdir -p '${REMOTE_DIR}'"
# Atomic per file: upload to a temporary name, then move into place.
for f in "${COMPOSE_FILE}" "${ENV_FILE}"; do
  scp -q -o BatchMode=yes "${f}" "${WORKER_SSH}:${REMOTE_DIR}/$(basename "${f}").tmp"
  ssh -T -o BatchMode=yes "${WORKER_SSH}" "mv '${REMOTE_DIR}/$(basename "${f}").tmp' '${REMOTE_DIR}/$(basename "${f}")'"
done
ok "worker has the current compose file and env"

# Best effort: drop the page cache left behind by image pulls and loads. The unified
# pool is shared with the GPU, and page cache is reclaimable but only under pressure.
# Needs passwordless sudo; skipped silently otherwise.
for target in local worker; do
  if [[ "${target}" == local ]]; then drop_cmd=(sudo -n sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'); else drop_cmd=(ssh -n -o BatchMode=yes "${WORKER_SSH}" "sudo -n sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'"); fi
  "${drop_cmd[@]}" >/dev/null 2>&1 && log "page cache dropped (${target})" || log "page cache kept (${target}: no passwordless sudo)"
done

log "[3/5] Starting rank 1 on ${WORKER_IP} (headless)"
worker_compose "${WORKER_IP}" up -d --force-recreate
sleep 5

log "[4/5] Starting rank 0 on ${HEAD_IP}"
compose 0 "${HEAD_IP}" up -d --force-recreate

log "[5/5] Waiting for $(api_base)/v1/models (up to ${READY_TIMEOUT_S:-1800}s; cold JIT takes 10-15 min)"
wait_start=${SECONDS}
deadline=$((wait_start + READY_TIMEOUT_S))
ready=0
while (( SECONDS < deadline )); do
  if curl -fsS --max-time 5 "$(api_base)/v1/models" >/dev/null 2>&1; then
    ready=1; break
  fi
  # Surface a crashed rank immediately instead of waiting for the deadline. The
  # API server outlives a dead EngineCore until VLLM_ENGINE_READY_TIMEOUT_S, so
  # the container state alone is not enough; scan the recent log as well.
  fatal_re='terminate called after throwing|EngineCore failed|Engine core process died|died with |CUDA out of memory|torch.OutOfMemoryError|Address already in use|NCCL error|Traceback \(most recent call last\)'
  for rank_ip in "${WORKER_IP}" "${HEAD_IP}"; do
    if [[ "${rank_ip}" == "${HEAD_IP}" ]]; then
      state="$(docker inspect -f '{{.State.Status}}' "${CONTAINER_NAME}" 2>/dev/null || echo absent)"
      recent="$(docker logs --since 20s "${CONTAINER_NAME}" 2>&1 || true)"
    else
      state="$(ssh -n -o BatchMode=yes "${WORKER_SSH}" "docker inspect -f '{{.State.Status}}' '${CONTAINER_NAME}'" 2>/dev/null || echo absent)"
      recent="$(ssh -n -o BatchMode=yes "${WORKER_SSH}" "docker logs --since 20s '${CONTAINER_NAME}'" 2>&1 || true)"
    fi
    if [[ "${state}" == "exited" || "${state}" == "dead" || "${state}" == "absent" ]]; then
      err "rank on ${rank_ip} is ${state}; see scripts/logs-ernie.sh"
      exit 2
    fi
    if grep -qE "${fatal_re}" <<<"${recent}"; then
      err "fatal line in the ${rank_ip} log; see scripts/logs-ernie.sh"
      exit 2
    fi
  done
  printf '\r  %4ds elapsed' "$((SECONDS - wait_start))"
  sleep 15
done
echo

if [[ "${ready}" -ne 1 ]]; then
  err "engine not ready after ${READY_TIMEOUT_S}s; see scripts/logs-ernie.sh"
  exit 3
fi
ok "engine ready on $(api_base)"

if [[ "${SMOKE}" -eq 1 ]]; then
  "${REPO_ROOT}/scripts/smoke-ernie.sh"
fi

echo
ok "ERNIE-5.5-Flash-Preview is serving on http://${HEAD_IP}:${PORT}/v1 (model: ${SERVED_MODEL_NAME})"
echo "   logs:   scripts/logs-ernie.sh"
echo "   status: scripts/status-ernie.sh"
echo "   stop:   scripts/stop-ernie.sh"
