#!/bin/bash
# scripts/bench_step2_1_sweep1.sh
# Step 2-1 (1): Full 40L Non-MoE on GPU (-ngl 99) + Front vs Back MoE CPU Offload
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/setup_env.sh"

CLI_BIN="$PROJECT_ROOT/third_party/llama.cpp/build/bin/llama-cli"
MODEL_PATH="$PROJECT_ROOT/models/UD-IQ1_M/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00001-of-00005.gguf"
LOG_DIR="$PROJECT_ROOT/logs"
mkdir -p "$LOG_DIR"

PROMPT="Explain the difference between synchronous and asynchronous execution in 3 sentences."

run_case() {
    local name="$1"
    local ts="$2"
    shift 2
    local logfile="$LOG_DIR/step2_1_${name}.log"
    echo "============================================================"
    echo "=== Running Step 2-1 Case: $name (ts=$ts) ==="
    echo "Args: $*"
    echo "============================================================"
    DS41_PROFILE=1 numactl --interleave=all "$CLI_BIN" \
        -m "$MODEL_PATH" \
        -ngl 99 \
        -ts "$ts" \
        -c 4096 \
        -fa on \
        -p "$PROMPT" \
        -n 24 \
        --temp 0 \
        -st \
        --no-display-prompt \
        "$@" > "$logfile" 2>&1 || true

    echo "--- Output & Timing ($name) ---"
    grep -E "Prompt:|Generation:|cudaMalloc failed|error|DS41_PROFILE" "$logfile" | tail -n 15 || true
}

# Case 1A: Front 14 layers MoE on CPU (-ncmoe 14) + Engram on CPU
run_case "1A_front14_cpu" "56,28,16" \
    -ot "per_layer_token_embd\.weight=CPU" \
    -ncmoe 14

# Case 1B: Back 11 layers MoE (blk.29..39) on CPU + Engram on CPU
run_case "1B_back11_cpu" "34,33,33" \
    -ot "per_layer_token_embd\.weight=CPU,blk\.(29|3[0-9])\.ffn_.*_exps\.weight=CPU"
