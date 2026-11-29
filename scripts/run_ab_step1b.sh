#!/bin/bash
# Step 1b: ケース C 証明（プロンプト／N_gpu 差）と C=2 の A/B。直列実行。
set -u
cd "$(dirname "$0")/.."
source scripts/setup_env.sh >/dev/null
run() { tag="$1"; shift
  echo "##### $tag : $* #####"; free -g | sed -n 2p
  pgrep -a llama-server && { echo "residual llama-server! abort"; exit 1; }
  python3 scripts/ab_regression.py --tag "$tag" "$@"; sleep 5; }
P=coding_512,math_512,steady_sort
run s1b_n256_prof  --custom 1 --profile 1 --gpu-exp 256 --prompts $P
run s1b_n224_prof  --custom 1 --profile 1 --gpu-exp 224 --prompts $P
run s1b_c2_main    --custom 0 --profile 0 --gpu-exp 256 --np 2 --c2 --prompts coding_512,math_512
run s1b_c2_custom  --custom 1 --profile 0 --gpu-exp 256 --np 2 --c2 --prompts coding_512,math_512
echo "##### ALL DONE #####"
