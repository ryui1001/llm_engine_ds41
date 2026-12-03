cmake_minimum_required(VERSION 3.24)

# project() の auto-detect で標準・アーキテクチャが上書きされないよう、
# キャッシュ変数として事前に設定する。現在の GPU（A6000 2枚 + 3090）は全て SM 8.6。
set(CMAKE_CXX_STANDARD 17 CACHE STRING "C++ standard")
set(CMAKE_CUDA_STANDARD 17 CACHE STRING "CUDA C++ standard")
set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "CUDA architectures")

project(ds41_engine_v2 LANGUAGES CXX CUDA)

# ビルド種別が未指定なら Release を既定にする。Release では CUDA に -O3 が付くが、
# 明示的な指定に依存しないよう後段の target_compile_options でも -O3 を保証する。
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type (Debug/Release/RelWithDebInfo)" FORCE)
endif()

set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-O3 -march=znver2)
endif()

add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-O3>)

# DS41_CUDA_FMAD (default ON)
#   ON  : nvcc の既定どおり FMA 縮約を許可する（従来のビルドと同一）。
#   OFF : CUDA のコンパイルフラグに --fmad=false を追加し、積和の FMA 縮約を禁止する。
#         丸めが各積和で行われるようになるため、参照実装の CE-PPL / Top-1 が
#         FMA 縮約で落ちている場合の A/B に使う。実行時オプションではなく
#         コンパイル時オプションなので、比較するときは両方をビルドし直すこと。
option(DS41_CUDA_FMAD "Allow FMA contraction in CUDA code (OFF adds --fmad=false)" ON)
if(NOT DS41_CUDA_FMAD)
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
    message(STATUS "DS41_CUDA_FMAD=OFF: adding --fmad=false to CUDA compiles")
endif()

# DS41_PTXAS_VERBOSE (default OFF)
#   ON  : CUDA コンパイルに `-Xptxas -v` を追加し、レジスタ数・スピル量を
#         ビルドログに出力する（診断用）。
option(DS41_PTXAS_VERBOSE "Print ptxas register/spill info at build (diagnostic)" OFF)
if(DS41_PTXAS_VERBOSE)
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>)
    message(STATUS "DS41_PTXAS_VERBOSE=ON: adding -Xptxas -v to CUDA compiles")
endif()

# DS41_RMS_F4 (default OFF)
#   ON  : rms_norm_kernel を float4 版にする。累積順が変わるためビット一致では
#         ない。実モデル評価で品質ガードを通ることを確認してから有効化する。
option(DS41_RMS_F4 "Use float4 rms_norm kernel (non-bit-exact FP32 order)" ON)
if(DS41_RMS_F4)
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-DDS41_RMS_F4=1>)
    message(STATUS "DS41_RMS_F4=ON: using float4 rms_norm kernel")
endif()

# DS41_FA_WARP (default OFF)
#   ON  : flash_attention_kernel_warp（warp=1 キー・shared q・half2 コアレス）を
#         FA の実装として採用。FP32 縮約順が変わるためビット一致ではない。
#         実モデル評価で品質ガードを通ることを確認してから有効化する。
option(DS41_FA_WARP "Use warp-parallel FA kernel (non-bit-exact FP32 order)" ON)
if(DS41_FA_WARP)
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-DDS41_FA_WARP=1>)
    message(STATUS "DS41_FA_WARP=ON: using warp-parallel FA kernel")
endif()

# Do not enable -use_fast_math: the reference relies on precise expf/rsqrtf/RoPE
# rounding, and fast intrinsics move intermediate values by more than 1e-4.

# 数値に影響するオプションをバイナリへ埋め込み、eval JSON の build_options と
# CMakeCache.txt を照合できるようにする（T1）。
execute_process(
    COMMAND git rev-parse HEAD
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/.."
    OUTPUT_VARIABLE DS41_GIT_COMMIT
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
if(NOT DS41_GIT_COMMIT)
    set(DS41_GIT_COMMIT "unknown")
endif()
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/build_options.hpp.in"
    "${CMAKE_CURRENT_BINARY_DIR}/build_options.hpp"
    @ONLY)

find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
    set_property(GLOBAL PROPERTY RULE_LAUNCH_COMPILE "${CCACHE_PROGRAM}")
    set_property(GLOBAL PROPERTY RULE_LAUNCH_LINK "${CCACHE_PROGRAM}")
endif()

add_library(ds41_v2_core gguf_loader.cpp placement.cpp cpu_topology.cpp)
target_include_directories(ds41_v2_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")

add_library(ds41_v2_weights model_weights.cu)
target_include_directories(ds41_v2_weights PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(ds41_v2_weights PUBLIC ds41_v2_core CUDA::cudart Threads::Threads)

add_library(ds41_v2_decode p2p_allreduce.cu cpu_moe_avx2.cpp kv_cache_dsv4.cu decode_kernels.cu decode_engine.cu)
target_include_directories(ds41_v2_decode PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(ds41_v2_decode PUBLIC ds41_v2_weights ds41_v2_core CUDA::cudart)
# 旧設定は CUDA_SEPARABLE_COMPILATION / CUDA_RESOLVE_DEVICE_SYMBOLS を有効にしていたが、
# クロス TU で参照する __device__ シンボルは無い。decode_engine.cu の __global__ は
# 同一 TU 内でのみ起動し、launch_* は通常のホスト関数、ExpertDeviceEntry などの
# デバイス構造体はヘッダ定義のみ。よって RDC は不要で、リンク時間と -rdc 由来の
# レジスタ制約を避けるため無効化する。

add_executable(v2-test-loader tests/test_loader.cu)
target_link_libraries(v2-test-loader PRIVATE ds41_v2_core ds41_v2_weights)
set_target_properties(v2-test-loader PROPERTIES BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}")

add_executable(v2-test-decode tests/test_decode.cu)
target_include_directories(v2-test-decode PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(v2-test-decode PRIVATE ds41_v2_core ds41_v2_weights ds41_v2_decode)
set_target_properties(v2-test-decode PROPERTIES BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}")

enable_testing()
add_test(NAME v2-test-loader-smoke COMMAND v2-test-loader --smoke)
add_test(NAME v2-test-decode-unit COMMAND v2-test-decode --unit)
add_test(NAME v2-test-decode-verify-nt4 COMMAND v2-test-decode --verify-nt4)
set_tests_properties(v2-test-decode-verify-nt4 PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/..")
