#!/usr/bin/env bash
# Restart the engine once per NUM_SPEC_TOKENS value and benchmark each. Run on a
# machine that reaches the head node with key-based SSH (HEAD_SSH) and has uv for
# bench/. Each value costs one warm restart (about 12 min) plus the bench sections.
# Results are tagged k<value> in results/.
#
# Usage: scripts/sweep-spec-tokens.sh [k ...]        default: 3 5 7
#   HEAD_SSH        default user@head-node
#   REMOTE_DIR      repo copy on the head node
#   API             default http://127.0.0.1:8898
#   BENCH_SECTIONS  default "decode code chat"
#   BENCH_FLAGS     default "--quick"
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HEAD_SSH="${HEAD_SSH:-user@head-node}"
REMOTE_DIR="${REMOTE_DIR:-/home/user/ernie-5.5-flash-2x-dgx-spark}"
API="${API:-http://127.0.0.1:8898}"
BENCH_SECTIONS="${BENCH_SECTIONS:-decode code chat}"
BENCH_FLAGS="${BENCH_FLAGS-"--quick"}"

ks=("$@")
[[ ${#ks[@]} -gt 0 ]] || ks=(3 5 7)

for k in "${ks[@]}"; do
  echo "=== NUM_SPEC_TOKENS=${k}: restart on ${HEAD_SSH}"
  ssh "${HEAD_SSH}" "cd '${REMOTE_DIR}' && NUM_SPEC_TOKENS=${k} scripts/start-ernie.sh --skip-check --no-smoke"
  echo "=== NUM_SPEC_TOKENS=${k}: bench ${BENCH_SECTIONS}"
  # shellcheck disable=SC2086
  (cd "${ROOT}/bench" && uv run python bench_ernie.py --api "${API}" ${BENCH_FLAGS} --tag "k${k}" ${BENCH_SECTIONS})
done
echo "results: ${ROOT}/results (files tagged k<value>; compare step ms and tok/s per workload)"
