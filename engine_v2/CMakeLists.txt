cmake_minimum_required(VERSION 3.24)
project(ds41_engine_v2 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 86)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-O3 -march=znver2)
endif()
# Do not enable -use_fast_math: the reference relies on precise expf/rsqrtf/RoPE
# rounding, and fast intrinsics move intermediate values by more than 1e-4.

find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
    set_property(GLOBAL PROPERTY RULE_LAUNCH_COMPILE "${CCACHE_PROGRAM}")
    set_property(GLOBAL PROPERTY RULE_LAUNCH_LINK "${CCACHE_PROGRAM}")
endif()

add_library(ds41_v2_core gguf_loader.cpp placement.cpp)
target_include_directories(ds41_v2_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")

add_library(ds41_v2_weights model_weights.cu)
target_include_directories(ds41_v2_weights PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(ds41_v2_weights PUBLIC ds41_v2_core CUDA::cudart Threads::Threads)

add_library(ds41_v2_decode p2p_allreduce.cu cpu_moe_avx2.cpp kv_cache_dsv4.cu decode_kernels.cu decode_engine.cu)
target_include_directories(ds41_v2_decode PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(ds41_v2_decode PUBLIC ds41_v2_weights ds41_v2_core CUDA::cudart)
set_target_properties(ds41_v2_decode PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON)

add_executable(v2-test-loader tests/test_loader.cu)
target_link_libraries(v2-test-loader PRIVATE ds41_v2_core ds41_v2_weights)
set_target_properties(v2-test-loader PROPERTIES BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}")

add_executable(v2-test-decode tests/test_decode.cu)
target_link_libraries(v2-test-decode PRIVATE ds41_v2_core ds41_v2_weights ds41_v2_decode)
set_target_properties(v2-test-decode PROPERTIES BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}")

enable_testing()
add_test(NAME v2-test-loader-smoke COMMAND v2-test-loader --smoke)
add_test(NAME v2-test-decode-unit COMMAND v2-test-decode --unit)
add_test(NAME v2-test-decode-verify-nt4 COMMAND v2-test-decode --verify-nt4)
set_tests_properties(v2-test-decode-verify-nt4 PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/..")
