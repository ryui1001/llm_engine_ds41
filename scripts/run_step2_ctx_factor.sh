#!/bin/bash
# Step 2c: C=2 速度低下の要因分離（N_gpu / -c / KV 型）。直列。
set -u
cd "$(dirname "$0")/.."
source scripts/setup_env.sh >/dev/null
run() { tag="$1"; shift
  echo "##### $tag : $* #####"; free -g | sed -n 2p
  pgrep -a llama-server && { echo "residual llama-server! abort"; exit 1; }
  python3 scripts/ab_regression.py --tag "$tag" --custom 1 --profile 1 --np 2 --c2 --prompts coding_512,math_512 "$@" || echo "FAILED $tag"
  sleep 5; }
run s2c_n240_c8k_f16   --gpu-exp 240 --ctx 8192
run s2c_n224_c8k_f16   --gpu-exp 224 --ctx 8192
run s2c_n224_c300k_f16 --gpu-exp 224 --ctx 307200
run s2c_n240_c300k_f16 --gpu-exp 240 --ctx 307200
echo "##### ALL DONE #####"
