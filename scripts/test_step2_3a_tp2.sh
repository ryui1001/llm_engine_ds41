#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/setup_env.sh"
cd "$PROJECT_DIR"

CLI_BIN="./third_party/llama.cpp/build/bin/llama-cli"
MODEL_PATH="models/UD-IQ1_M/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00001-of-00005.gguf"
PLACEMENT_JSON="models/UD-IQ1_M/ds41_expert_placement_248.json"
LOG_FILE="logs/step2_3a_tp2_test.log"
mkdir -p logs

echo "=== Testing Task 2-3a: A6000x2 (CUDA0,CUDA1) TP=2 with N_gpu=248, Q4_0 ==="

DS41_GPU_EXPERTS=248 \
DS41_THREADS=32 \
DS41_CPU_QTYPE=q4_0 \
DS41_MAX_CPU_EXPS_GB=104 \
DS41_EXPERT_PLACEMENT="models/UD-IQ1_M/ds41_expert_placement_248.json" \
DS41_PROFILE=1 \
numactl --interleave=all "$CLI_BIN" \
    -m "$MODEL_PATH" \
    -dev CUDA0,CUDA1 \
    -sm tensor \
    -ts 40,48 \
    -ngl 99 \
    -ot "per_layer_token_embd\.weight=CPU" \
    -t 8 --poll 0 \
    -lm mmap -lzm on \
    -c 4096 -fa on \
    -p "Write a Python function to compute Fibonacci numbers." \
    -n 32 --temp 0 --seed 42 \
    -st --no-display-prompt \
    -v \
    > "$LOG_FILE" 2>&1 || true

echo "=== Init Logs ==="
grep -E "DS41-HYBRID-MOE|DS41-RAM-GUARD|CUDA0|CUDA1|split_mode|error|fatal|OOM" "$LOG_FILE" | head -n 30 || true

echo ""
echo "=== Output & Speed ==="
sed 's/\x1b\[[0-9;]*m//g' "$LOG_FILE" | grep -E "Prompt:|Generation:|predicted_per_second|Parsed message" | tail -n 10 || true

echo ""
echo "=== DS41_PROFILE Breakdown (last 5 tokens) ==="
grep "\[DS41_PROFILE\]" "$LOG_FILE" | tail -n 5 || true
