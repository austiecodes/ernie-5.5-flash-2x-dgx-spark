#!/usr/bin/env bash
# Trace one greedy request with the torch profiler on both ranks. Run on the head
# node after start-ernie.sh. TORCH_PROFILER_DIR in .env.ernie enables the
# /start_profile and /stop_profile endpoints; each rank writes its trace under
# CACHE_DIR on its own node. Open the JSON in chrome://tracing or Perfetto.
#
# Usage: scripts/profile-ernie.sh [max_tokens] [prompt]
#   default: 128 tokens on a coding task, where DSpark accepts ~90% of drafts
set -euo pipefail
# shellcheck source=lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
load_env

if [[ -z "${TORCH_PROFILER_DIR:-}" ]]; then
  err "TORCH_PROFILER_DIR is empty in ${ENV_FILE}; set it and run scripts/start-ernie.sh"
  exit 1
fi
max_tokens="${1:-128}"
prompt="${2:-Write a complete Python implementation of an LRU cache class with type hints and docstrings, followed by unit tests.}"
marker="$(date +%s)"

log "profiling one greedy request (${max_tokens} tokens) on $(api_base)"
curl -fsS -X POST "$(api_base)/start_profile" >/dev/null
curl -fsS --max-time 600 "$(api_base)/v1/completions" -H 'Content-Type: application/json' \
  -d "$(python3 - "$SERVED_MODEL_NAME" "$max_tokens" "$prompt" <<'EOF'
import json, sys
print(json.dumps({
    "model": sys.argv[1],
    "prompt": sys.argv[2],
    "max_tokens": int(sys.argv[3]),
    "temperature": 0,
    "ignore_eos": True,
}))
EOF
)" >/dev/null
curl -fsS -X POST "$(api_base)/stop_profile" >/dev/null
sleep 10  # the ranks export and compress their traces after the stop

for node in head worker; do
  echo "== traces (${node})"
  list="find '${CACHE_DIR}' -type f -name '*.json*' -newermt '@${marker}' -exec ls -la {} \; 2>/dev/null"
  if [[ "${node}" == head ]]; then
    bash -c "${list}" || true
  else
    ssh -n -o BatchMode=yes "${WORKER_SSH}" "${list}" || true
  fi
done
