#!/bin/bash
# scripts/run_llamacpp_iq1m.sh
# Runs llama-server for DeepSeek-V4.1-Flash UD-IQ1_M + DSpark on Port 8080
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/setup_env.sh"

MODEL_PATH="$PROJECT_ROOT/models/UD-IQ1_M/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00001-of-00005.gguf"
DRAFT_PATH="$PROJECT_ROOT/models/UD-IQ1_M/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf"
SERVER_BIN="$PROJECT_ROOT/third_party/llama.cpp/build/bin/llama-server"
LOG_DIR="$PROJECT_ROOT/logs"
LOG_FILE="$LOG_DIR/llamacpp_server.log"

mkdir -p "$LOG_DIR"

if [ ! -f "$SERVER_BIN" ]; then
    echo "Error: $SERVER_BIN not found. Please run scripts/build_llamacpp.sh first."
    exit 1
fi

if [ ! -f "$MODEL_PATH" ]; then
    echo "Error: Model not found at $MODEL_PATH"
    exit 1
fi

PORT=${PORT:-8080}
HOST="${HOST:-127.0.0.1}"
CTX_SIZE=${CTX_SIZE:-32768}
N_GPU_LAYERS=${N_GPU_LAYERS:-30}

# GPU allocation: GPU0 (effective ~42GB), GPU1 (effective ~46GB), GPU2 (effective ~22GB)
# This perfectly fits ~30 layers of DeepSeek-V4.1-Flash across 3 GPUs without OOM
TENSOR_SPLIT="42,46,22"

echo "============================================================"
echo "=== Starting llama-server for DeepSeek-V4.1-Flash UD-IQ1_M ==="
echo "Port: $PORT"
echo "Model: $MODEL_PATH"
echo "GPU Layers: $N_GPU_LAYERS"
echo "Tensor Split: $TENSOR_SPLIT"
echo "Context Size: $CTX_SIZE"
echo "Logging to: $LOG_FILE"
echo "============================================================"

# NUMA memory interleaving across all 4 nodes (EPYC 7402P NPS4)
CMD=(numactl --interleave=all "$SERVER_BIN" \
    -m "$MODEL_PATH" \
    --host "$HOST" \
    --port "$PORT" \
    -ngl "$N_GPU_LAYERS" \
    -ts "$TENSOR_SPLIT" \
    -c "$CTX_SIZE" \
    --metrics \
    --jinja \
    -fa on \
    -cb \
    -np 2)

# Optional draft model if enabled
if [ "${USE_DRAFT:-0}" = "1" ] && [ -f "$DRAFT_PATH" ]; then
    echo "Enabling DSpark Drafter: $DRAFT_PATH"
    CMD+=(--model-draft "$DRAFT_PATH" -ngld 999)
fi

echo "Executing: ${CMD[*]}"
"${CMD[@]}" 2>&1 | tee "$LOG_FILE"
