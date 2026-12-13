#!/usr/bin/env bash
# Base gpt-oss-20b headroom eval through OpenRouter (pinned to DeepInfra BF16, as served by our vLLM path);
# grading stays local in bubblewrap. The real key lives only in the local proxy.
# usage: or_headroom.sh <num_examples> <wave_size> <out_dir_name> <time_budget_s> <seed> [dataset]
# The key comes from the file OPENROUTER_KEY_FILE names, or from OPENROUTER_API_KEY; the eval process never holds it.
# PYTHON is the eval environment's interpreter (default: python); ledgers go under OR_RUNS_DIR (default: ~/pp-runs).
set -euo pipefail
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$S/../../../.."
PY="${PYTHON:-python}"
out="${OR_RUNS_DIR:-$HOME/pp-runs}/$3"
mkdir -p "$out"
keyfile=$(mktemp)
chmod 600 "$keyfile"
if [ -n "${OPENROUTER_KEY_FILE:-}" ]; then
  tr -d '"\r' < "$OPENROUTER_KEY_FILE" > "$keyfile"
else
  printf '%s' "${OPENROUTER_API_KEY:-}" > "$keyfile"
fi
unset OPENROUTER_API_KEY
[ -s "$keyfile" ] || { echo "no OpenRouter key: set OPENROUTER_KEY_FILE or OPENROUTER_API_KEY"; rm -f "$keyfile"; exit 1; }
port=18$((RANDOM % 900 + 100))
"$PY" "$S/or_proxy.py" "$port" "$keyfile" "$out/ledger.jsonl" &
proxy=$!
trap 'kill $proxy 2>/dev/null; rm -f "$keyfile"' EXIT
sleep 1
rm -f "$keyfile"
export OPENAI_API_KEY=dummy-local-proxy
export HALO_EVAL_EXTRA_BODY='{"provider": {"order": ["deepinfra/bf16"], "allow_fallbacks": false, "require_parameters": true}, "usage": {"include": true}}'
"$PY" -m competition.patchproof.eval_patchproof \
  --model openai/gpt-oss-20b \
  --base_url "http://127.0.0.1:$port/v1" \
  --dataset "${6:-competition/patchproof/data/headroom.jsonl}" \
  --full --num_examples "$1" --num_samples 1 --seed "$5" \
  --wave_size "$2" --time_budget "$4" \
  --output_dir "$out"
