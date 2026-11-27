#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/setup_env.sh"
cd "$PROJECT_DIR"

CLI_BIN="./third_party/llama.cpp/build/bin/llama-cli"
MODEL_PATH="models/UD-IQ1_M/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00001-of-00005.gguf"
LOG_FILE="logs/step2_2b_test.log"
mkdir -p logs

echo "=== Running Task 2-2b Static Hybrid MoE Test (GPU=300, CPU=84, Threads=32) ==="
DS41_GPU_EXPERTS=${DS41_GPU_EXPERTS:-300} \
DS41_THREADS=${DS41_THREADS:-8} \
DS41_PROFILE=1 \
numactl --interleave=all "$CLI_BIN" \
    -m "$MODEL_PATH" \
    -ngl 99 \
    -ts 40,40,20 \
    -ot "per_layer_token_embd\.weight=CPU" \
    -t 8 --poll 0 \
    -lm mmap -lzm on \
    -c 4096 -fa on \
    -p "Write a short Python function to compute Fibonacci numbers using dynamic programming." \
    -n 64 --temp 0 --seed 42 \
    -st \
    --no-display-prompt \
    -v \
    > "$LOG_FILE" 2>&1 || true

echo "=== Hybrid MoE Init Logs ==="
grep -E "DS41-HYBRID-MOE|DS41-RAM-GUARD|cudaMalloc|error|OOM" "$LOG_FILE" | head -n 30 || true

echo ""
echo "=== Output & Speed ==="
sed 's/\x1b\[[0-9;]*m//g' "$LOG_FILE" | grep -E "Prompt:|Generation:|predicted_per_second|Parsed message" | tail -n 10 || true

echo ""
echo "=== DS41_PROFILE Breakdown (last 5 tokens) ==="
grep "\[DS41_PROFILE\]" "$LOG_FILE" | tail -n 5 || true
