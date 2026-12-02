#!/bin/bash
# Step 2: q8_0 KV × 300K (-c 307200 -np 2) で N_gpu=256 / 248 が収まるか。直列。
set -u
cd "$(dirname "$0")/.."
source scripts/setup_env.sh >/dev/null
for n in 256 248; do
  pgrep -a llama-server && { echo "residual llama-server! abort"; exit 1; }
  echo "##### q8_0 KV c=307200 np=2 N_gpu=$n #####"; free -g | sed -n 2p
  python3 scripts/ab_regression.py --tag s2_q8_n$n --custom 1 --profile 0 --gpu-exp $n --ctx 307200 --np 2 --kv q8_0 --c2 --prompts coding_512,math_512 && break
  echo "N_gpu=$n failed"; sleep 5
done
echo "##### ALL DONE #####"
