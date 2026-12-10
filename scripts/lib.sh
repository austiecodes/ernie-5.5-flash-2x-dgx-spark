#!/usr/bin/env bash
# Shared helpers for the ERNIE-5.5 launcher scripts. Source this file; do not run it.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${REPO_ROOT}/.env.ernie"
COMPOSE_FILE="${REPO_ROOT}/docker-compose.ernie.yml"
PROJECT_NAME="ernie55"

load_env() {
  if [[ ! -f "${ENV_FILE}" ]]; then
    echo "ERROR: ${ENV_FILE} is missing. Copy .env.ernie.example to .env.ernie and edit it." >&2
    exit 1
  fi
  # Values already set in the calling environment win over the file, the same rule
  # docker compose applies to --env-file. Only simple KEY=VALUE lines are supported.
  local key value
  while IFS='=' read -r key value; do
    key="${key%%[[:space:]]*}"
    [[ -z "${key}" ]] && continue
    export "${key}=${!key:-${value}}"
  done < <(grep -vE '^[[:space:]]*(#|$)' "${ENV_FILE}")
  for required in IMAGE WORKER_SSH HEAD_IP WORKER_IP FABRIC_IFNAME RDMA_HCAS MODEL_DIR CACHE_DIR REMOTE_DIR; do
    if [[ -z "${!required:-}" ]]; then
      echo "ERROR: ${required} must be set in ${ENV_FILE}" >&2
      exit 1
    fi
  done
}

log() { printf '\033[1;34m[%s]\033[0m %s\n' "$(date +%H:%M:%S)" "$*"; }
ok()  { printf '\033[1;32m[%s] OK:\033[0m %s\n' "$(date +%H:%M:%S)" "$*"; }
err() { printf '\033[1;31m[%s] ERROR:\033[0m %s\n' "$(date +%H:%M:%S)" "$*" >&2; }

# Run a command on the worker node.
worker() {
  ssh -T -o BatchMode=yes -o ConnectTimeout=10 "${WORKER_SSH}" "$@"
}

# docker compose for one node. Usage: compose <rank 0|1> <node ip> <compose args...>
# Rank 1 runs headless. Per-node values go through the shell environment, which
# takes precedence over --env-file.
compose() {
  local rank="$1" ip="$2"
  shift 2
  local headless=""
  [[ "${rank}" == "1" ]] && headless="1"
  NODE_RANK="${rank}" VLLM_HOST_IP="${ip}" HEADLESS="${headless}" \
    docker compose -f "${COMPOSE_FILE}" --env-file "${ENV_FILE}" --project-name "${PROJECT_NAME}" "$@"
}

# Tuning variables that a caller may override in its shell; they are forwarded to the
# worker so both ranks always see the same values.
FORWARDED_VARS=(IMAGE NCCL_DEBUG NCCL_PROTO GPU_MEMORY_UTILIZATION MAX_MODEL_LEN MAX_NUM_SEQS MAX_NUM_BATCHED_TOKENS NUM_SPEC_TOKENS LINEAR_BACKEND VLLM_USE_BREAKABLE_CUDAGRAPH ENABLE_DSPARK ENABLE_FLASHINDEXER NCCL_MAX_NCHANNELS NCCL_MIN_NCHANNELS MBX_LOAD_DROP_CACHE SAFETENSORS_PREFETCH_THREADS TORCH_PROFILER_DIR)

forwarded_env() {
  local out="" k
  for k in "${FORWARDED_VARS[@]}"; do
    [[ -n "${!k:-}" ]] && out+="${k}='${!k}' "
  done
  printf '%s' "${out}"
}

# Run docker compose on the worker in REMOTE_DIR. The worker has its own copy of
# the compose file and env file (synced by start-ernie.sh). Tuning overrides are
# passed through the remote shell environment.
worker_compose() {
  local ip="$1"
  shift
  worker "cd '${REMOTE_DIR}' && $(forwarded_env) NODE_RANK=1 VLLM_HOST_IP='${ip}' HEADLESS=1 docker compose -f '${COMPOSE_FILE##*/}' --env-file '${ENV_FILE##*/}' --project-name '${PROJECT_NAME}' $*"
}

container_id() {
  docker ps -aq --filter "name=^${CONTAINER_NAME:-ernie55-dual-spark}$"
}

api_base() { printf 'http://127.0.0.1:%s' "${PORT:-8898}"; }
