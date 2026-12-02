#!/bin/bash
# Step 1: CUSTOM_FORWARD=0/1 × PROFILE=0/1 を逐次実行（多重起動禁止のため直列）
set -u
cd "$(dirname "$0")/.."
source scripts/setup_env.sh >/dev/null
for cfg in "0 0" "1 0" "0 1" "1 1"; do
  set -- $cfg
  tag="s1_c${1}_p${2}"
  echo "##### custom=$1 profile=$2 #####"
  free -g | sed -n 2p
  pgrep -a llama-server && { echo "residual llama-server! abort"; exit 1; }
  python3 scripts/ab_regression.py --custom "$1" --profile "$2" --tag "$tag" --ctx 8192
  sleep 5
done
echo "##### ALL DONE #####"
