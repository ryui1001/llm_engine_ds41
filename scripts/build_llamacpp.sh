#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
LLAMA_CPP_DIR="$PROJECT_ROOT/third_party/llama.cpp"
BUILD_DIR="$LLAMA_CPP_DIR/build"

# Source environment
source "$SCRIPT_DIR/setup_env.sh"

echo "============================================================"
echo "=== Building llama.cpp for CUDA 13.5 (sm_86) + NUMA ==="
echo "============================================================"

# Clone if not exists
if [ ! -d "$LLAMA_CPP_DIR" ]; then
    echo "Cloning llama.cpp..."
    mkdir -p "$PROJECT_ROOT/third_party"
    git clone --depth 1 https://github.com/ggerganov/llama.cpp.git "$LLAMA_CPP_DIR"
fi

# Keep the existing build directory for incremental builds.
# (Do not rm -rf "$BUILD_DIR"; a clean build is only needed when changing the toolchain.)

echo "Configuring CMake..."
cmake -B "$BUILD_DIR" -S "$LLAMA_CPP_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=86 \
    -DCMAKE_CUDA_COMPILER="$CUDACXX" \
    -DCUDAToolkit_ROOT="$CUDA_HOME" \
    -DCMAKE_CUDA_FLAGS="-I$CUDA_HOME/include" \
    -DGGML_NUMA=ON

echo "Building binaries (llama-cli, llama-server, llama-bench) with 24 threads..."
cmake --build "$BUILD_DIR" --config Release -j24 --target llama-cli llama-server llama-bench

echo "Build complete. Verifying llama-cli binary..."
"$BUILD_DIR/bin/llama-cli" --version || true

echo "============================================================"
echo "=== llama.cpp successfully built at $BUILD_DIR/bin/ ==="
echo "============================================================"
