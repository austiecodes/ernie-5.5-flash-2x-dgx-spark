#!/usr/bin/env bash
# Show the state of both ranks, the API and NCCL transport. Run on the head node.
set -uo pipefail
# shellcheck source=lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
load_env

inspect_fmt='{{.State.Status}} health={{if .State.Health}}{{.State.Health.Status}}{{else}}n/a{{end}} image={{.Config.Image}}'

echo "== ranks"
if out="$(docker inspect -f "${inspect_fmt}" "${CONTAINER_NAME}" 2>/dev/null)"; then
  printf '  %-7s %-10s %s\n' head "${HEAD_IP}" "${out}"
else
  printf '  %-7s %-10s absent\n' head "${HEAD_IP}"
fi
if out="$(ssh -n -o BatchMode=yes "${WORKER_SSH}" "docker inspect -f '${inspect_fmt}' '${CONTAINER_NAME}'" 2>/dev/null)"; then
  printf '  %-7s %-10s %s\n' worker "${WORKER_IP}" "${out}"
else
  printf '  %-7s %-10s absent\n' worker "${WORKER_IP}"
fi

echo; echo "== API"
if models="$(curl -fsS --max-time 5 "$(api_base)/v1/models" 2>/dev/null)"; then
  ids="$(python3 -c 'import json,sys; print(", ".join(m["id"] for m in json.load(sys.stdin)["data"]))' <<<"${models}")"
  echo "  ready: ${ids}"
else
  echo "  not ready"
fi

echo; echo "== NCCL transport in the head log (needs NCCL_DEBUG=INFO in .env.ernie)"
echo "   'via NET/IB' = RoCE, 'via NET/Socket' = TCP fallback"
docker logs "${CONTAINER_NAME}" 2>&1 | grep -E "NET/IB|NET/Socket|Using network|Bootstrap :" | tail -5 | sed 's/^/  /' || true
