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

echo "=== Starting Task 2-2c Server (GPU=312 Hot Placement, CPU=72 Q4_0) ==="
DS41_GPU_EXPERTS=312 \
DS41_THREADS=32 \
DS41_CPU_QTYPE=q8_0 \
DS41_EXPERT_PLACEMENT="$PLACEMENT_JSON" \
numactl --interleave=all "$SERVER_BIN" \
    -m "$MODEL_PATH" --port "$PORT" \
    -ngl 99 -ts 40,40,20 \
    -ot "per_layer_token_embd\.weight=CPU" \
    -t 8 --poll 0 -lm mmap -lzm on -c 20480 -fa on \
    > logs/eval_cand_2_2c_server.log 2>&1 &
CAND_PID=$!
trap "kill $CAND_PID 2>/dev/null || true" EXIT
wait_for_server "$CAND_PID"

echo "=== 1. Running Quality Gate (eval_step2_2.py) ==="
python3 scripts/eval_step2_2.py --mode eval-cand --url "$URL" \
    --cand-file benchmarks/results/cand_step2_2c.json \
    --gate-out benchmarks/results/eval_gate_step2_2c.json

echo "=== 2. Running Benchmark Suite (512 / 4K / 16K) ==="
python3 scripts/bench_suite.py \
    --base-url "${URL}/v1" \
    --engine-name "llama.cpp-ds41-step2-2c" \
    --model-name "DeepSeek-V4.1-Flash-UD-IQ1_M" \
    --prompts "coding_512,math_512,summary_512,coding_4k,math_4k,summary_4k,coding_16k" \
    --sampling-modes "deterministic" \
    --max-tokens-det 128 \
    --output benchmarks/results/step2_2c_hot_placement.json

kill "$CAND_PID" 2>/dev/null || true
wait "$CAND_PID" 2>/dev/null || true
trap - EXIT
