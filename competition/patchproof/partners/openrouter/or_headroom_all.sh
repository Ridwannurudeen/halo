#!/usr/bin/env bash
# 136 headroom tasks x 3 seeds, one seed after another, on OpenRouter (DeepInfra BF16).
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for seed in 20261206 20261207 20261208; do
  bash "$S/or_headroom.sh" 136 68 "or-headroom-$seed" 1800 "$seed" 2>&1 \
    | grep -vE 'Warning|_cpu_device_warning|examples/s' | tail -12
  echo "seed $seed exit ${PIPESTATUS[0]}"
done
