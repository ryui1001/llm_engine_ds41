#!/bin/bash
set -euo pipefail

ROOT="/home/inui/デスクトップ/interests/local_llm"
REPORT="$ROOT/reports/model-comparison-20261108"
STATE="$REPORT/runtime/deepseek"
RUNTIME="/home/inui/.local/share/strata/components/control/0.1.68"
ENGINE="/home/inui/.local/share/strata/components/engine/0.1.67-linux-x86_64-cuda-cuda13"
MODELS="$REPORT/model-q6k"
PACK="$REPORT/deepseek-pack-q6k"
PORT=8081

echo "============================================================"
echo "=== Strata DeepSeek-V4.1 (UD-IQ2_XXS) Runner ==="
echo "============================================================"

# Ensure strata-dsv41 link exists in ENGINE
if [ ! -e "$ENGINE/strata-dsv41" ]; then
    ln -sf "$ENGINE/strata" "$ENGINE/strata-dsv41"
fi

# Ensure config.json uses --gpu instead of --gpus
CONFIG_FILE="$STATE/config.json"
if grep -q '"--gpus"' "$CONFIG_FILE"; then
    echo "Updating --gpus to --gpu in $CONFIG_FILE..."
    sed -i 's/"--gpus"/"--gpu"/g' "$CONFIG_FILE"
fi

echo "Checking model files in $MODELS/UD-IQ2_XXS..."
du -sh "$MODELS/UD-IQ2_XXS"

# Detect GPU minors
GPU_INFO="$(python3 - <<'PY'
from pathlib import Path
import subprocess, re
for uuid in subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).splitlines():
    for p in Path('/proc/driver/nvidia/gpus').glob('*/information'):
        s = p.read_text()
        if uuid in s:
            print(uuid, re.search(r'Device Minor:\s*(\d+)', s).group(1))
            break
PY
)"

GPU_BINDS=()
UUIDS=()
while read -r uuid minor; do
    UUIDS+=("$uuid")
    GPU_BINDS+=(--dev-bind "/dev/nvidia$minor" "/dev/nvidia$minor")
done <<< "$GPU_INFO"

CUDA_DEVICES="$(IFS=,; echo "${UUIDS[0]},${UUIDS[1]}")"
echo "Target GPUs: $CUDA_DEVICES (GPU 0 & GPU 1)"

mkdir -p "$STATE/cuda-cache"

echo "Launching Strata via bwrap in background..."
numactl --interleave=all bwrap \
    --unshare-user --unshare-ipc --unshare-pid --unshare-uts --die-with-parent --new-session --cap-drop ALL \
    --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/sbin /sbin --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
    --dir /etc --ro-bind /etc/ld.so.cache /etc/ld.so.cache --proc /proc --dev /dev --ro-bind /sys /sys \
    "${GPU_BINDS[@]}" --dev-bind /dev/nvidiactl /dev/nvidiactl --dev-bind /dev/nvidia-uvm /dev/nvidia-uvm \
    --ro-bind "$RUNTIME" /runtime --ro-bind "$ENGINE" /engine --ro-bind "$MODELS" /models --ro-bind "$PACK" /pack \
    --bind "$STATE" /state \
    --tmpfs /tmp --dir /home --tmpfs /home/llm --clearenv --setenv HOME /home/llm \
    --setenv PATH /runtime/python/bin:/usr/bin:/bin --setenv LD_LIBRARY_PATH /engine:/runtime/python/lib:/usr/lib/x86_64-linux-gnu \
    --setenv PYTHONPATH /runtime --setenv CUDA_VISIBLE_DEVICES "$CUDA_DEVICES" --setenv CUDA_CACHE_PATH /state/cuda-cache \
    --setenv STRATA_NO_ACQUIRE 1 --setenv STRATA_PACKAGED 1 --setenv STRATA_ROUTE_TAIL_SKIP 0 --setenv STRATA_NUMA_POOL 1 \
    --chdir /runtime /runtime/python/bin/python3 -m serve.server --engine strata --config /state/config.json --offline --host 127.0.0.1 --port "$PORT" \
    > "$STATE/server.log" 2>&1 &

SERVER_PID=$!
echo "Strata started with PID: $SERVER_PID. Waiting for port $PORT to be ready..."

# Health check loop (timeout 300s)
for i in {1..60}; do
    if curl -s "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
        echo "Strata server is READY on http://127.0.0.1:$PORT!"
        echo "$SERVER_PID" > "$STATE/server.pid"
        exit 0
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "Error: Strata process exited unexpectedly. Last 20 lines of server.log:"
        tail -n 20 "$STATE/server.log" || true
        exit 1
    fi
    sleep 5
done

echo "Timeout waiting for Strata to become ready."
exit 1
