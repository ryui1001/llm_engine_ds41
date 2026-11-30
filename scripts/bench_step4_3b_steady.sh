#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/setup_env.sh"
cd "$PROJECT_DIR"

SERVER_BIN="./third_party/llama.cpp/build/bin/llama-server"
MODEL_PATH="models/UD-IQ1_M/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00001-of-00005.gguf"
PLACEMENT_JSON="models/UD-IQ1_M/ds41_expert_placement_256.json"
PORT=8087
URL="http://127.0.0.1:${PORT}"

wait_for_server() {
    local pid="$1"
    for i in $(seq 1 300); do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "Server exited unexpectedly!"
            return 1
        fi
        if curl -sf "${URL}/health" >/dev/null 2>&1; then
            return 0
        fi
        sleep 1
    done
    echo "Server startup timeout!"
    return 1
}

run_bench() {
    local skip_cpu="$1"
    local log_file="logs/bench_step4_3b_steady_skip${skip_cpu}.log"
    echo "=== Measuring Steady Decode Speed (skip_cpu=${skip_cpu}, max_tokens=128) ==="
    
    DS41_CUSTOM_FORWARD=1 \
    DS41_SKIP_CPU="${skip_cpu}" \
    DS41_GPU_EXPERTS=256 \
    DS41_THREADS=32 \
    DS41_CPU_QTYPE=none \
    DS41_EXPERT_PLACEMENT="$PLACEMENT_JSON" \
    DS41_CUSTOM_PROFILE=0 \
    DS41_PROFILE=0 \
    numactl --interleave=all "$SERVER_BIN" \
        -m "$MODEL_PATH" --port "$PORT" \
        -dev CUDA0,CUDA1 -sm tensor -ts 40,48 \
        -ngl 99 -ot "per_layer_token_embd\.weight=CPU" \
        -t 8 --poll 0 -lm mmap -lzm on -c 4096 -fa on \
        > "$log_file" 2>&1 &
    local server_pid=$!
    trap "kill $server_pid 2>/dev/null || true" EXIT
    wait_for_server "$server_pid"

    echo "1. Warmup request (16 tokens, warm SSD Engram & capture CUDA Graph)..."
    curl -s "${URL}/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d '{
            "messages": [{"role": "user", "content": "Hello, describe python."}],
            "max_tokens": 16,
            "temperature": 0.0
        }' > /dev/null

    sleep 1

    echo "2. Steady state benchmark request (128 tokens)..."
    local res
    res=$(curl -s "${URL}/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d '{
            "messages": [{"role": "user", "content": "Write a comprehensive Python script for sorting algorithms including quicksort, mergesort, and heapsort with benchmark comparisons."}],
            "max_tokens": 128,
            "temperature": 0.0
        }')

    sleep 1
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
    trap - EXIT

    echo "=== Timing Results for skip_cpu=${skip_cpu} ==="
    grep -E "eval time =|prompt eval time =" "$log_file" | tail -n 4
    echo ""
}

mkdir -p logs
run_bench 1
sleep 2
run_bench 0
