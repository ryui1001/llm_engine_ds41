#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/setup_env.sh"
cd "$PROJECT_DIR"

SERVER_BIN="./third_party/llama.cpp/build/bin/llama-server"
MODEL_PATH="models/UD-IQ1_M/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00001-of-00005.gguf"
PLACEMENT_JSON="models/UD-IQ1_M/ds41_expert_placement_256.json"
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

echo "=== Starting Step 2-3c Final Server (A6000x2 TP=2 [256] + EPYC IQ1_M Zen2 AVX2 [128, 32.96 GiB]) ==="
DS41_GPU_EXPERTS=256 \
DS41_THREADS=32 \
DS41_CPU_QTYPE=none \
DS41_EXPERT_PLACEMENT="$PLACEMENT_JSON" \
numactl --interleave=all "$SERVER_BIN" \
    -m "$MODEL_PATH" --port "$PORT" \
    -dev CUDA0,CUDA1 -sm tensor -ts 40,48 \
    -ngl 99 -ot "per_layer_token_embd\.weight=CPU" \
    -t 8 --poll 0 -lm mmap -lzm on -c 8192 -fa on \
    > logs/bench_step2_3c_final.log 2>&1 &
SRV_PID=$!
trap "kill $SRV_PID 2>/dev/null || true" EXIT
wait_for_server "$SRV_PID"

echo "=== 1. Quality Gate (N=64 CE-PPL + KLD vs Pure IQ1_M Baseline) ==="
python3 scripts/eval_step2_3.py --mode eval-cand --url "$URL" \
    --ref-file benchmarks/results/ref_teacher_forced_64tok_pure.json \
    --cand-file benchmarks/results/cand_step2_3c_256.json \
    --gate-out benchmarks/results/eval_gate_step2_3c_256.json || true

echo "=== 2. Benchmark Suite (512 / 4K) ==="
python3 scripts/bench_suite.py \
    --base-url "${URL}/v1" \
    --engine-name "llama.cpp-ds41-step2-3c-tp2-iq1m" \
    --model-name "DeepSeek-V4.1-Flash-UD-IQ1_M" \
    --prompts "coding_512,math_512,summary_512,coding_4k,math_4k" \
    --sampling-modes "deterministic" \
    --max-tokens-det 128 \
    --output benchmarks/results/step2_3c_tp2_iq1m.json

kill "$SRV_PID" 2>/dev/null || true
wait "$SRV_PID" 2>/dev/null || true
trap - EXIT
