#!/bin/bash
# scripts/setup_env.sh
# Source this file to setup build and runtime environment for local-engine_ds41

export CUDA_HOME="/home/inui/デスクトップ/interests/local_llm/reports/rans-hllc-runtime-20261108/llama-toolchain/lib/python3.12/site-packages/nvidia/cu13"
export CUDACXX="$CUDA_HOME/bin/nvcc"
export PATH="/home/inui/.local/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

# Ensure lib64 and unversioned .so links exist for CMake's FindCUDAToolkit
if [ -d "$CUDA_HOME/lib" ]; then
    if [ ! -e "$CUDA_HOME/lib64" ]; then
        ln -sf lib "$CUDA_HOME/lib64"
    fi
    for sofile in "$CUDA_HOME/lib"/*.so.*; do
        if [ -f "$sofile" ]; then
            base_so="$(echo "$sofile" | sed 's/\.so\..*$/.so/')"
            if [ ! -e "$base_so" ]; then
                ln -sf "$(basename "$sofile")" "$base_so"
            fi
        fi
    done
fi

# Ensure nvml.h is present in CUDA_HOME/include
if [ -d "$CUDA_HOME/include" ] && [ ! -f "$CUDA_HOME/include/nvml.h" ]; then
    echo "Fetching nvml.h into $CUDA_HOME/include/..."
    curl -sL https://raw.githubusercontent.com/NVIDIA/nvidia-settings/master/src/nvml.h -o "$CUDA_HOME/include/nvml.h"
fi

echo "=== Environment Configured ==="
echo "CUDA_HOME: $CUDA_HOME"
echo "NVCC: $(which nvcc 2>/dev/null || echo 'not in PATH')"
echo "CMake: $(which cmake 2>/dev/null || echo 'not in PATH')"
echo "=============================="
