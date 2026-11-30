#!/usr/bin/env bash
# ==============================================================================
# Pre-flight check for the two-node ERNIE-5.5 cluster. Run on the head node.
# Verifies SSH, fabric reachability, GPU capability, unified memory headroom,
# RoCEv2 GIDs, Docker with the NVIDIA runtime, weights, cache dirs and the image
# on both nodes.
#
# Usage: scripts/check-prereqs.sh [--skip-weights] [--skip-image]
# ==============================================================================
set -euo pipefail
# shellcheck source=lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
load_env

SKIP_WEIGHTS=0
SKIP_IMAGE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-weights) SKIP_WEIGHTS=1; shift ;;
    --skip-image)   SKIP_IMAGE=1; shift ;;
    -h|--help) sed -n '2,8p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

PASS=0 WARN=0 FAIL=0
pass() { echo "  [PASS] $*"; PASS=$((PASS + 1)); }
warn() { echo "  [WARN] $*"; WARN=$((WARN + 1)); }
fail() { echo "  [FAIL] $*"; FAIL=$((FAIL + 1)); }

echo "======================================================================"
echo " ERNIE-5.5-Flash-Preview  dual DGX Spark pre-flight"
echo " head   $(hostname)  ${HEAD_IP}   ${FABRIC_IFNAME}  HCAs=${RDMA_HCAS}  GID=${NCCL_IB_GID_INDEX}"
echo " worker ${WORKER_SSH}  ${WORKER_IP}"
echo " image  ${IMAGE}"
echo " model  ${MODEL_DIR}"
echo "======================================================================"

echo; echo "[1/8] SSH and fabric"
SSH_OK=0
if ssh -n -o BatchMode=yes -o ConnectTimeout=6 "${WORKER_SSH}" "echo ok" >/dev/null 2>&1; then
  pass "passwordless SSH to ${WORKER_SSH}"; SSH_OK=1
else
  fail "cannot SSH to ${WORKER_SSH} in BatchMode (run ssh-copy-id from the head)"
fi
if ping -c 2 -W 2 "${WORKER_IP}" >/dev/null 2>&1; then
  pass "ping ${HEAD_IP} -> ${WORKER_IP}"
else
  fail "cannot ping ${WORKER_IP} on ${FABRIC_IFNAME}"
fi
if ssh -n -o BatchMode=yes -o ConnectTimeout=6 "${WORKER_SSH}" "mkdir -p '${REMOTE_DIR}' '${CACHE_DIR}'" 2>/dev/null; then
  pass "worker directories ready: ${REMOTE_DIR}, ${CACHE_DIR}"
else
  fail "cannot create ${REMOTE_DIR} / ${CACHE_DIR} on the worker"
fi
mkdir -p "${CACHE_DIR}" && pass "head cache dir ready: ${CACHE_DIR}"

echo; echo "[2/8] GPU capability 12.1 (GB10 / SM121)"
gpu_cmd='nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader'
if gpu0="$(eval "${gpu_cmd}" 2>/dev/null)" && [[ "${gpu0}" == *"12.1"* ]]; then pass "head GPU: ${gpu0}"; else fail "head GPU is not CC 12.1 (${gpu0:-nvidia-smi failed})"; fi
if [[ "${SSH_OK}" -eq 1 ]] && gpu1="$(ssh -n -o BatchMode=yes "${WORKER_SSH}" "${gpu_cmd}" 2>/dev/null)" && [[ "${gpu1}" == *"12.1"* ]]; then pass "worker GPU: ${gpu1}"; else fail "worker GPU is not CC 12.1 (${gpu1:-unreachable})"; fi

echo; echo "[3/8] Unified memory headroom (121 GiB per node; the model needs ~115 GiB)"
mem_cmd='awk "/MemTotal/ {t=\$2/1048576} /MemAvailable/ {a=\$2/1048576} END {printf \"%.1f %.1f\n\", t, a}" /proc/meminfo'
check_mem() {
  local label="$1" tot="$2" avail="$3"
  if awk "BEGIN {exit !(${tot} >= 115.0)}"; then pass "${label} RAM: total=${tot} GiB, available=${avail} GiB"
  else fail "${label} total RAM ${tot} GiB is below 115 GiB"; fi
  awk "BEGIN {exit !(${avail} >= 105.0)}" || warn "${label} MemAvailable ${avail} GiB < 105 GiB; stop other GPU workloads first"
}
if read -r tot avail < <(eval "${mem_cmd}"); then check_mem "head" "${tot}" "${avail}"; else fail "cannot read /proc/meminfo"; fi
if [[ "${SSH_OK}" -eq 1 ]] && read -r tot avail < <(ssh -n -o BatchMode=yes "${WORKER_SSH}" "${mem_cmd}" 2>/dev/null); then check_mem "worker" "${tot}" "${avail}"; else fail "cannot read worker memory"; fi

echo; echo "[4/8] ConnectX-7 interface and RoCEv2 GID ${NCCL_IB_GID_INDEX}"
if ip -4 addr show dev "${FABRIC_IFNAME}" 2>/dev/null | grep -qF "inet ${HEAD_IP}/"; then
  pass "head ${FABRIC_IFNAME} has ${HEAD_IP}"
else
  fail "head ${FABRIC_IFNAME} does not hold ${HEAD_IP} (port 1 would be enp1s0f1np1 with HCAs rocep1s0f1,roceP2p1s0f1)"
fi
check_hcas() {
  local label="$1"; shift
  local hca path type
  for hca in ${RDMA_HCAS//,/ }; do
    path="/sys/class/infiniband/${hca}/ports/1/gid_attrs/types/${NCCL_IB_GID_INDEX}"
    if type="$("$@" "cat '${path}'" 2>/dev/null)" && [[ "${type}" == *"RoCE v2"* ]]; then
      pass "${label} ${hca} GID[${NCCL_IB_GID_INDEX}] = ${type}"
    else
      fail "${label} ${hca} GID[${NCCL_IB_GID_INDEX}] is '${type:-missing}' (expected RoCE v2; check 'rdma link')"
    fi
  done
}
check_hcas head eval
if [[ "${SSH_OK}" -eq 1 ]]; then
  if ssh -n -o BatchMode=yes "${WORKER_SSH}" "ip -4 addr show dev '${FABRIC_IFNAME}'" 2>/dev/null | grep -qF "inet ${WORKER_IP}/"; then
    pass "worker ${FABRIC_IFNAME} has ${WORKER_IP}"
  else
    fail "worker ${FABRIC_IFNAME} does not hold ${WORKER_IP}"
  fi
  check_hcas worker ssh -n -o BatchMode=yes "${WORKER_SSH}"
fi

echo; echo "[5/8] Docker GPU access (named nvidia runtime or CDI), no stale container"
# Capture, then grep: under pipefail a transient non-zero exit of `docker info` would
# otherwise turn a matching pipeline into a FAIL.
docker_gpu_re='Runtimes.*nvidia|nvidia.com/gpu=all'
head_info="$(docker info 2>/dev/null || true)"
grep -qE "${docker_gpu_re}" <<<"${head_info}" && pass "head Docker exposes the GPU (runtime or CDI)" || fail "head Docker has no nvidia runtime and no nvidia.com/gpu CDI device"
if [[ "${SSH_OK}" -eq 1 ]]; then
  worker_info="$(ssh -n -o BatchMode=yes "${WORKER_SSH}" "docker info" 2>/dev/null || true)"
  grep -qE "${docker_gpu_re}" <<<"${worker_info}" && pass "worker Docker exposes the GPU (runtime or CDI)" || fail "worker Docker has no nvidia runtime and no nvidia.com/gpu CDI device (or SSH failed)"
fi
for node in head worker; do
  if [[ "${node}" == head ]]; then running="$(docker ps -q --filter "name=^${CONTAINER_NAME}$")"; else running="$(ssh -n -o BatchMode=yes "${WORKER_SSH}" "docker ps -q --filter 'name=^${CONTAINER_NAME}$'" 2>/dev/null)"; fi
  [[ -z "${running}" ]] && pass "${node}: no running ${CONTAINER_NAME}" || fail "${node}: ${CONTAINER_NAME} is already running; run scripts/stop-ernie.sh first"
done
if ss -ltn 2>/dev/null | grep -qE ":((${PORT},${MASTER_PORT})|(${MASTER_PORT},${PORT}))\b"; then
  fail "port ${PORT} or ${MASTER_PORT} is in use on the head"
else
  pass "head ports ${PORT} and ${MASTER_PORT} are free"
fi

echo; echo "[6/8] Image on both nodes"
if [[ "${SKIP_IMAGE}" -eq 1 ]]; then
  warn "skipped (--skip-image)"
else
  docker image inspect "${IMAGE}" --format 'head has {{.RepoTags}} ({{.Size}} bytes)' >/dev/null 2>&1 && pass "head has ${IMAGE}" || fail "head lacks ${IMAGE}; run scripts/build-image.sh"
  if [[ "${SSH_OK}" -eq 1 ]] && ssh -n -o BatchMode=yes "${WORKER_SSH}" "docker image inspect '${IMAGE}'" >/dev/null 2>&1; then
    pass "worker has ${IMAGE}"
  else
    fail "worker lacks ${IMAGE}; run scripts/build-image.sh (it syncs) or --no-sync then load manually"
  fi
fi

echo; echo "[7/8] Weights (128 shards + flashindexer + config.json)"
if [[ "${SKIP_WEIGHTS}" -eq 1 ]]; then
  warn "skipped (--skip-weights)"
else
  weights_cmd='d="$1"; c=$(find "$d" -maxdepth 1 -type f -name "model-*-of-00128.safetensors" 2>/dev/null | wc -l); fi=$(find "$d/flashindexer" -maxdepth 1 -type f -name "*.safetensors" 2>/dev/null | wc -l); cfg=0; [[ -f "$d/config.json" ]] && cfg=1; echo "$c $fi $cfg"'
  read -r c fi cfg < <(bash -c "${weights_cmd}" _ "${MODEL_DIR}")
  [[ "${c}" -eq 128 && "${fi}" -ge 1 && "${cfg}" -eq 1 ]] && pass "head weights complete at ${MODEL_DIR}" || fail "head weights incomplete (shards=${c}/128 flashindexer=${fi} config=${cfg})"
  if [[ "${SSH_OK}" -eq 1 ]] && read -r c fi cfg < <(ssh -n -o BatchMode=yes "${WORKER_SSH}" "bash -c '${weights_cmd}' _ '${MODEL_DIR}'" 2>/dev/null); then
    [[ "${c}" -eq 128 && "${fi}" -ge 1 && "${cfg}" -eq 1 ]] && pass "worker weights complete at ${MODEL_DIR}" || fail "worker weights incomplete (shards=${c}/128 flashindexer=${fi} config=${cfg})"
  else
    fail "cannot verify worker weights at ${MODEL_DIR}"
  fi
fi

echo; echo "[8/8] Page cache (the loader drops each shard after it consumes it; other pages are reclaimed under pressure)"
if cache_gb="$(awk '/^Cached:/ {printf "%.1f", $2/1048576}' /proc/meminfo 2>/dev/null)" && awk "BEGIN {exit !(${cache_gb} > 100.0)}"; then
  warn "head page cache holds ${cache_gb} GiB; the unified pool is shared with the GPU"
else
  pass "head page cache is modest (${cache_gb:-?} GiB)"
fi

echo
echo "----------------------------------------------------------------------"
echo " ${PASS} passed, ${WARN} warnings, ${FAIL} failed"
echo "----------------------------------------------------------------------"
[[ "${FAIL}" -eq 0 ]]
