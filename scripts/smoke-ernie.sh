#!/usr/bin/env bash
# Send one chat completion and one greedy decode to the local API and print
# throughput. Run on the head node after start-ernie.sh.
# Usage: scripts/smoke-ernie.sh
set -euo pipefail
# shellcheck source=lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
load_env

echo "== chat completion (thinking on)"
# vLLM 0.32 names the field `reasoning`; `reasoning_content` is the pre-0.32 name.
curl -fsS --max-time 600 "$(api_base)/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "$(python3 - "$SERVED_MODEL_NAME" <<'EOF'
import json, sys
print(json.dumps({
    "model": sys.argv[1],
    "messages": [{"role": "user", "content": "用一句话介绍你自己，然后计算 17*23。"}],
    "max_tokens": 256,
    "temperature": 0.6,
}))
EOF
)" | python3 -c '
import json, sys
r = json.load(sys.stdin)
m = r["choices"][0]["message"]
print("content   :", (m.get("content") or "").strip()[:300])
print("reasoning :", (m.get("reasoning") or m.get("reasoning_content") or "<none>").strip()[:200], "...")
u = r["usage"]
print("usage     :", u)
'

echo
echo "== greedy decode speed (256 tokens, ignore_eos)"
python3 - "$(api_base)" "${SERVED_MODEL_NAME}" <<'EOF'
import json, sys, time, urllib.request
base, model = sys.argv[1], sys.argv[2]
body = json.dumps({
    "model": model,
    "prompt": "Write a long, detailed essay about the history of the Roman Empire.",
    "max_tokens": 256, "temperature": 0, "ignore_eos": True,
}).encode()
req = urllib.request.Request(base + "/v1/completions", data=body, headers={"Content-Type": "application/json"})
t0 = time.time()
with urllib.request.urlopen(req, timeout=600) as resp:
    r = json.load(resp)
dt = time.time() - t0
n = r["usage"]["completion_tokens"]
print(f"completion_tokens: {n} | wall: {dt:.2f}s (includes TTFT) | >= {n / dt:.1f} tok/s end-to-end")
EOF
