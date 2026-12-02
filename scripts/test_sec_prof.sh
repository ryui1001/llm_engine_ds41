#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/setup_env.sh"
cd "$PROJECT_DIR"

SERVER_BIN="./third_party/llama.cpp/build/bin/llama-server"
MODEL_PATH="models/UD-IQ1_M/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00001-of-00005.gguf"
PLACEMENT_JSON="models/UD-IQ1_M/ds41_expert_placement_248.json"
PORT=8085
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

echo "=== Testing DS41_CUSTOM_GRAPH=0 with DS41_SKIP_CPU=1 (GPU 13-section profiling) ==="
DS41_CUSTOM_FORWARD=1 \
DS41_CUSTOM_GRAPH=0 \
DS41_SKIP_CPU=1 \
DS41_GPU_EXPERTS=248 \
DS41_THREADS=32 \
DS41_CPU_QTYPE=none \
DS41_EXPERT_PLACEMENT="$PLACEMENT_JSON" \
DS41_CUSTOM_PROFILE=1 \
DS41_PROFILE=1 \
numactl --interleave=all "$SERVER_BIN" \
    -m "$MODEL_PATH" --port "$PORT" \
    -dev CUDA0,CUDA1 -sm tensor -ts 40,48 \
    -ngl 99 -ot "per_layer_token_embd\.weight=CPU" \
    -t 8 --poll 0 -lm mmap -lzm on -c 4096 -fa on \
    > logs/test_sec_prof.log 2>&1 &
CAND_PID=$!
trap "kill $CAND_PID 2>/dev/null || true" EXIT
wait_for_server "$CAND_PID"

echo "Server ready. Sending completion request for 10 tokens..."
curl -s "${URL}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 10,
        "temperature": 0.0
    }' > /dev/null

sleep 1
kill "$CAND_PID" 2>/dev/null || true
wait "$CAND_PID" 2>/dev/null || true
trap - EXIT

grep -A 20 "DS41_SEC_PROF" logs/test_sec_prof.log || grep -A 20 "\[SEC\]" logs/test_sec_prof.log || tail -n 40 logs/test_sec_prof.log
