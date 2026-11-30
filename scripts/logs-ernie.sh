#!/usr/bin/env bash
# Tail the logs of both ranks. Run on the head node.
# Usage: scripts/logs-ernie.sh [head|worker|both] [lines]
set -uo pipefail
# shellcheck source=lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
load_env

which="${1:-both}"
tail_n="${2:-200}"

if [[ "${which}" == "head" || "${which}" == "both" ]]; then
  echo "=================== head ($(hostname)) last ${tail_n} ==================="
  docker logs --tail "${tail_n}" "${CONTAINER_NAME}" 2>&1
fi
if [[ "${which}" == "worker" || "${which}" == "both" ]]; then
  echo "=================== worker (${WORKER_IP}) last ${tail_n} ==================="
  ssh -n -o BatchMode=yes "${WORKER_SSH}" "docker logs --tail '${tail_n}' '${CONTAINER_NAME}'" 2>&1
fi
