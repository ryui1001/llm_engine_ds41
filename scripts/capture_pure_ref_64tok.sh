#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/setup_env.sh"
cd "$PROJECT_DIR"

SERVER_BIN="./third_party/llama.cpp/build/bin/llama-server"
MODEL_PATH="models/UD-IQ1_M/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00001-of-00005.gguf"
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

echo "=== Starting Pure Step 2-1 Baseline Server (DS41_GPU_EXPERTS=0, Pure IQ1_M) ==="
DS41_GPU_EXPERTS=0 \
numactl --interleave=all "$SERVER_BIN" \
    -m "$MODEL_PATH" --port "$PORT" \
    -ngl 99 -ts 34,29,37 \
    -ot "per_layer_token_embd\.weight=CPU,blk\.3[1-9]\.ffn_.*_exps\.weight=CPU" \
    -t 32 -lm mmap -lzm on -c 4096 -fa on \
    > logs/eval_pure_ref_64tok_server.log 2>&1 &
SRV_PID=$!
trap "kill $SRV_PID 2>/dev/null || true" EXIT
wait_for_server "$SRV_PID"

python3 scripts/eval_step2_3.py --mode capture-ref --url "$URL" \
    --ref-file benchmarks/results/ref_teacher_forced_64tok_pure.json

kill "$SRV_PID" 2>/dev/null || true
wait "$SRV_PID" 2>/dev/null || true
trap - EXIT
