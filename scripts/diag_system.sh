#!/bin/bash
set -euo pipefail

echo "========================================="
echo "=== System & Compiler Diagnostics ==="
echo "========================================="

echo ""
echo "--- 1. OS & Kernel ---"
uname -a
if [ -f /etc/os-release ]; then
    cat /etc/os-release | grep -E '^(NAME|VERSION|ID)='
fi

echo ""
echo "--- 2. CPU & Architecture ---"
LC_ALL=C lscpu | grep -E '^(Model name|Socket\(s\)|Core\(s\) per socket|Thread\(s\) per core|NUMA node\(s\)|CPU\(s\):|L1d cache|L1i cache|L2 cache|L3 cache)' || true

echo ""
echo "--- 3. NUMA Topology ---"
if command -v numactl >/dev/null 2>&1; then
    numactl -H
else
    echo "numactl is not installed."
fi

echo ""
echo "--- 4. Memory (RAM) ---"
free -h

echo ""
echo "--- 5. Storage / Disk Space ---"
df -h .

echo ""
echo "--- 6. Build Tools & Compilers ---"
echo -n "GCC: " && (gcc --version 2>/dev/null | head -n 1 || echo "not found")
echo -n "G++: " && (g++ --version 2>/dev/null | head -n 1 || echo "not found")
echo -n "Clang: " && (clang --version 2>/dev/null | head -n 1 || echo "not found")
echo -n "Make: " && (make --version 2>/dev/null | head -n 1 || echo "not found")
echo -n "CMake: " && (cmake --version 2>/dev/null | head -n 1 || echo "not found")
echo -n "Python3: " && (python3 --version 2>/dev/null | head -n 1 || echo "not found")
echo -n "uv: " && (/home/inui/.local/bin/uv --version 2>/dev/null || which uv 2>/dev/null || echo "not found")

echo ""
echo "--- 7. CUDA Toolchain & Profilers ---"
NVCC_CANDIDATES=(
    "$(which nvcc 2>/dev/null || true)"
    "/usr/local/cuda/bin/nvcc"
    "/home/inui/デスクトップ/interests/local_llm/reports/rans-hllc-runtime-20261108/llama-toolchain/lib/python3.12/site-packages/nvidia/cu13/bin/nvcc"
    "/home/inui/デスクトップ/interests/local_llm/reports/rans-hllc-runtime-20261108/uv-cache/archive-v0/nVRYx1FusR47n0I3/nvidia/cu13/bin/nvcc"
)

FOUND_NVCC=""
for cand in "${NVCC_CANDIDATES[@]}"; do
    if [ -n "$cand" ] && [ -x "$cand" ]; then
        FOUND_NVCC="$cand"
        break
    fi
done

if [ -n "$FOUND_NVCC" ]; then
    echo "NVCC Path: $FOUND_NVCC"
    "$FOUND_NVCC" --version
    
    CUDA_HOME="$(dirname "$(dirname "$FOUND_NVCC")")"
    echo "CUDA Root: $CUDA_HOME"
    
    if [ -d "$CUDA_HOME/include" ]; then
        echo "Headers directory: $CUDA_HOME/include"
    fi
    
    if [ -d "$CUDA_HOME/lib" ]; then
        echo "Libraries directory: $CUDA_HOME/lib"
    fi
else
    echo "NVCC not found."
fi

echo ""
echo "--- Checking nsys / ncu Profilers ---"
echo -n "nsys: " && (which nsys 2>/dev/null || echo "not found")
echo -n "ncu: " && (which ncu 2>/dev/null || echo "not found")

echo ""
echo "Diagnostics complete."
