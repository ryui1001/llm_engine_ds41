#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/setup_env.sh"
cd "$PROJECT_DIR"

SERVER_BIN="./third_party/llama.cpp/build/bin/llama-server"
MODEL_PATH="models/UD-IQ1_M/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00001-of-00005.gguf"
PLACEMENT_JSON="models/UD-IQ1_M/ds41_expert_placement_248.json"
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

run_one() {
    local qtype="$1"
    local label="$2"
    echo ""
    echo "================================================================"
    echo "=== Testing A6000x2 TP=2 (N_gpu=248) with CPU_QTYPE=${qtype} ==="
    echo "================================================================"
    DS41_GPU_EXPERTS=248 \
    DS41_THREADS=32 \
    DS41_CPU_QTYPE="$qtype" \
    DS41_EXPERT_PLACEMENT="$PLACEMENT_JSON" \
    DS41_PROFILE=1 \
    numactl --interleave=all "$SERVER_BIN" \
        -m "$MODEL_PATH" --port "$PORT" \
        -dev CUDA0,CUDA1 -sm tensor -ts 40,48 \
        -ngl 99 -ot "per_layer_token_embd\.weight=CPU" \
        -t 8 --poll 0 -lm mmap -lzm on -c 4096 -fa on \
        > "logs/eval_2_3c_${label}.log" 2>&1 &
    local pid=$!
    trap "kill $pid 2>/dev/null || true" EXIT
    wait_for_server "$pid"

    python3 scripts/eval_step2_3.py --mode eval-cand --url "$URL" \
        --ref-file benchmarks/results/ref_teacher_forced_64tok.json \
        --cand-file "benchmarks/results/cand_2_3c_${label}.json" \
        --gate-out "benchmarks/results/eval_gate_2_3c_${label}.json" || true

    echo "--- Profile Summary (${label}) ---"
    grep -E "DS41-RAM-GUARD|DS41-HYBRID-CPU" "logs/eval_2_3c_${label}.log" | tail -n 10 || true

    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    trap - EXIT
    sleep 2
}

run_one "none" "iq1m"
run_one "q2_k" "q2k"
