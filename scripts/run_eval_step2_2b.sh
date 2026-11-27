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

# 1. Reference (Step 2-1 baseline)
if [ ! -f "benchmarks/results/ref_teacher_forced.json" ]; then
    echo "=== 1. Starting Reference Server (Step 2-1 Baseline) ==="
    DS41_GPU_EXPERTS=0 numactl --interleave=all "$SERVER_BIN" \
        -m "$MODEL_PATH" --port "$PORT" \
        -ngl 99 -ts 34,29,37 \
        -ot "per_layer_token_embd\.weight=CPU,blk\.3[1-9]\.ffn_.*_exps\.weight=CPU" \
        -t 32 -lm mmap -lzm on -c 4096 -fa on \
        > logs/eval_ref_server.log 2>&1 &
    REF_PID=$!
    trap "kill $REF_PID 2>/dev/null || true" EXIT
    wait_for_server "$REF_PID"
    python3 scripts/eval_step2_2.py --mode capture-ref --url "$URL"
    kill "$REF_PID" 2>/dev/null || true
    wait "$REF_PID" 2>/dev/null || true
    trap - EXIT
fi

# 2. Candidate (Task 2-2b Static Hybrid MoE)
echo "=== 2. Starting Candidate Server (Task 2-2b: GPU=312, CPU=72 Q4_0) ==="
DS41_GPU_EXPERTS=312 DS41_THREADS=32 numactl --interleave=all "$SERVER_BIN" \
    -m "$MODEL_PATH" --port "$PORT" \
    -ngl 99 -ts 40,40,20 \
    -ot "per_layer_token_embd\.weight=CPU" \
    -t 8 --poll 0 -lm mmap -lzm on -c 4096 -fa on \
    > logs/eval_cand_2_2b_server.log 2>&1 &
CAND_PID=$!
trap "kill $CAND_PID 2>/dev/null || true" EXIT
wait_for_server "$CAND_PID"
python3 scripts/eval_step2_2.py --mode eval-cand --url "$URL" \
    --cand-file benchmarks/results/cand_step2_2b.json \
    --gate-out benchmarks/results/eval_gate_step2_2b.json
kill "$CAND_PID" 2>/dev/null || true
wait "$CAND_PID" 2>/dev/null || true
trap - EXIT
