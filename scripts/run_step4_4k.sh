#!/bin/bash
set -u
cd "$(dirname "$0")/.."
source scripts/setup_env.sh >/dev/null
for c in 0 1; do
  pgrep -a llama-server && { echo "residual llama-server! abort"; exit 1; }
  echo "##### coding_4k custom=$c N256 #####"
  python3 scripts/ab_regression.py --tag s4_4k_c$c --custom $c --profile 1 --gpu-exp 256 --ctx 8192 --prompts coding_4k,math_4k || echo FAILED
  sleep 5
done
echo "##### ALL DONE #####"
