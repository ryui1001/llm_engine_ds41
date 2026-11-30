#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/setup_env.sh"
cd "$PROJECT_DIR"

SERVER_BIN="./third_party/llama.cpp/build/bin/llama-server"
MODEL_PATH="models/UD-IQ1_M/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00001-of-00005.gguf"
PLACEMENT_JSON="models/UD-IQ1_M/ds41_expert_placement_256.json"
PORT=8090
URL="http://127.0.0.1:${PORT}"
LOG_FILE="logs/test_300k_kv.log"

mkdir -p logs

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

echo "=== Milestone 2 Part 3: Testing 300K KV (150K x 2 slots) VRAM Budget ==="
echo "Pre-launch memory & GPU status:"
free -h
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv

DS41_CUSTOM_FORWARD=1 \
DS41_GPU_EXPERTS=256 \
DS41_THREADS=32 \
DS41_CPU_QTYPE=none \
DS41_EXPERT_PLACEMENT="$PLACEMENT_JSON" \
DS41_CUSTOM_PROFILE=1 \
DS41_PROFILE=1 \
DS41_SKIP_CPU=0 \
numactl --interleave=all "$SERVER_BIN" \
    -m "$MODEL_PATH" --port "$PORT" \
    -dev CUDA0,CUDA1 -sm tensor -ts 40,48 \
    -ngl 99 -ot "per_layer_token_embd\.weight=CPU" \
    -t 8 --poll 0 -lm mmap -lzm on \
    -c 307200 -np 2 -fa on \
    -ctk q8_0 -ctv q8_0 \
    > "$LOG_FILE" 2>&1 &
SERVER_PID=$!
trap "kill $SERVER_PID 2>/dev/null || true" EXIT

echo "Waiting for server (PID=$SERVER_PID) to load model and allocate 300K KV..."
wait_for_server "$SERVER_PID"

echo "Server ready! Checking VRAM allocation across 3 GPUs:"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv

echo "Sending completion request to slot 0..."
curl -s "${URL}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{"messages":[{"role":"user","content":"Say hello in 5 words."}],"max_tokens":10,"temperature":0.0}' \
    | jq . || true

echo "Sending completion request to slot 1..."
curl -s "${URL}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{"messages":[{"role":"user","content":"Count from 1 to 5."}],"max_tokens":10,"temperature":0.0}' \
    | jq . || true

echo "Checking log output for custom profile & KV offsets:"
grep -E "DS41-KV-OFFS|DS41-PROF|DS41-HYBRID-CPU" "$LOG_FILE" | head -n 20 || true

echo "Stopping server..."
kill "$SERVER_PID" 2>/dev/null || true
wait "$SERVER_PID" 2>/dev/null || true
echo "=== Part 3 300K KV Test Complete ==="
