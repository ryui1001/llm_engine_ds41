#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/setup_env.sh"
cd "$PROJECT_DIR"

SERVER_BIN="./third_party/llama.cpp/build/bin/llama-server"
MODEL_PATH="models/UD-IQ1_M/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00001-of-00005.gguf"
PLACEMENT_JSON="models/UD-IQ1_M/ds41_expert_placement.json"
PORT=8082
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

echo "=== Starting Step 2-2c Server to capture 64-token reference ==="
DS41_GPU_EXPERTS=312 \
DS41_THREADS=32 \
DS41_CPU_QTYPE=q8_0 \
DS41_MAX_CPU_EXPS_GB=105 \
DS41_EXPERT_PLACEMENT="$PLACEMENT_JSON" \
numactl --interleave=all "$SERVER_BIN" \
    -m "$MODEL_PATH" --port "$PORT" \
    -ngl 99 -ts 40,40,20 \
    -ot "per_layer_token_embd\.weight=CPU" \
    -t 8 --poll 0 -lm mmap -lzm on -c 4096 -fa on \
    > logs/eval_ref_step2_3_server.log 2>&1 &
SRV_PID=$!
trap "kill $SRV_PID 2>/dev/null || true" EXIT
wait_for_server "$SRV_PID"

python3 scripts/eval_step2_3.py --mode capture-ref --url "$URL" \
    --ref-file benchmarks/results/ref_teacher_forced_64tok.json

kill "$SRV_PID" 2>/dev/null || true
wait "$SRV_PID" 2>/dev/null || true
trap - EXIT
