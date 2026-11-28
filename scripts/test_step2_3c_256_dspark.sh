#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/setup_env.sh"
cd "$PROJECT_DIR"

CLI_BIN="./third_party/llama.cpp/build/bin/llama-cli"
MODEL_PATH="models/UD-IQ1_M/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00001-of-00005.gguf"
DSPARK_PATH="models/UD-IQ1_M/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf"
PLACEMENT_JSON="models/UD-IQ1_M/ds41_expert_placement_256.json"

echo "=== 1. Testing A6000x2 TP=2 (N_gpu=256, CPU=IQ1_M Zen2 AVX2) WITHOUT DSpark ==="
DS41_GPU_EXPERTS=256 \
DS41_THREADS=32 \
DS41_CPU_QTYPE=none \
DS41_EXPERT_PLACEMENT="$PLACEMENT_JSON" \
DS41_PROFILE=1 \
numactl --interleave=all "$CLI_BIN" \
    -m "$MODEL_PATH" \
    -dev CUDA0,CUDA1 -sm tensor -ts 40,48 -ngl 99 \
    -ot "per_layer_token_embd\.weight=CPU" \
    -t 8 --poll 0 -lm mmap -lzm on -c 8192 -fa on \
    -p "Write a Python function to compute Fibonacci numbers using dynamic programming." \
    -n 64 --temp 0 --seed 42 -st --no-display-prompt -v \
    > logs/test_256_nodspark.log 2>&1 || true

sed 's/\x1b\[[0-9;]*m//g' logs/test_256_nodspark.log | grep -E "Prompt:|Generation:|DS41-RAM-GUARD|DS41-HYBRID-CPU|out of memory|failed" | tail -n 10 || true

echo ""
echo "=== 2. Testing A6000x2 TP=2 (N_gpu=256, CPU=IQ1_M Zen2 AVX2) WITH DSpark on CUDA2 ==="
DS41_GPU_EXPERTS=256 \
DS41_THREADS=32 \
DS41_CPU_QTYPE=none \
DS41_EXPERT_PLACEMENT="$PLACEMENT_JSON" \
DS41_PROFILE=1 \
numactl --interleave=all "$CLI_BIN" \
    -m "$MODEL_PATH" \
    -dev CUDA0,CUDA1 -sm tensor -ts 40,48 -ngl 99 \
    -ot "per_layer_token_embd\.weight=CPU" \
    -md "$DSPARK_PATH" -ngld 99 -devd CUDA2 \
    -t 8 --poll 0 -lm mmap -lzm on -c 8192 -fa on \
    -p "Write a Python function to compute Fibonacci numbers using dynamic programming." \
    -n 64 --temp 0 --seed 42 -st --no-display-prompt -v \
    > logs/test_256_dspark.log 2>&1 || true

sed 's/\x1b\[[0-9;]*m//g' logs/test_256_dspark.log | grep -E "Prompt:|Generation:|draft acceptance|DS41-RAM-GUARD|DS41-HYBRID-CPU|out of memory|failed" | tail -n 12 || true
