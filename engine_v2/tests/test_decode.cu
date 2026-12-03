#include "build_options.hpp"
#include "cpu_moe_avx2.hpp"
#include "decode_engine.hpp"
#include "decode_kernels.cuh"
#include "mmvq_dense.cuh"
#include "kv_cache_dsv4.hpp"
#include "p2p_allreduce.hpp"
#include "quant_types.hpp"

#include <cuda_runtime_api.h>
#include <immintrin.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using ds41::DeviceTensor;
using ds41::TensorInfo;

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void test_quant_types() {
    using ds41::quant::QuantType;
    require(ds41::quant::block_bytes(QuantType::F32) == 4, "wrong F32 block size");
    require(ds41::quant::block_bytes(QuantType::F16) == 2, "wrong F16 block size");
    require(ds41::quant::block_bytes(QuantType::BF16) == 2, "wrong BF16 block size");
    require(ds41::quant::block_bytes(QuantType::Q8_0) == 34, "wrong Q8_0 block size");
    require(ds41::quant::block_bytes(QuantType::Q6_K) == 210, "wrong Q6_K block size");
    require(ds41::quant::block_bytes(QuantType::Q5_K) == 176, "wrong Q5_K block size");
    require(ds41::quant::block_bytes(QuantType::IQ4_NL) == 18, "wrong IQ4_NL block size");
    require(ds41::quant::block_bytes(QuantType::IQ1_S) == 50, "wrong IQ1_S block size");
    require(ds41::quant::block_bytes(QuantType::IQ1_M) == 56, "wrong IQ1_M block size");
    require(ds41::quant::block_bytes(QuantType::IQ2_XS) == 74, "wrong IQ2_XS block size");
    require(ds41::quant::block_bytes(QuantType::IQ2_XXS) == 66, "wrong IQ2_XXS block size");
    require(ds41::quant::block_bytes(QuantType::IQ2_S) == 82, "wrong IQ2_S block size");
    require(ds41::quant::block_bytes(QuantType::Q8_K) == 292, "wrong Q8_K block size");
    require(ds41::quant::quant_row_bytes(QuantType::Q8_0, 64) == 68,
            "wrong Q8_0 row bytes");
    require(ds41::quant::quant_row_bytes(QuantType::Q6_K, 512) == 420,
            "wrong Q6_K row bytes");
    require(ds41::quant::quant_row_bytes(QuantType::Q8_K, 256) == 292,
            "wrong Q8_K row bytes");
}

void require_cuda(cudaError_t status, const std::string & message) {
    require(status == cudaSuccess, message + ": " + cudaGetErrorString(status));
}

void test_p2p_allreduce() {
    constexpr size_t max_elems = 64;
    constexpr size_t n_elems = 19;
    constexpr uint32_t calls_per_step = 2;
    ds41::P2pAllReduceRing ring0(0, 1, max_elems, calls_per_step);
    ds41::P2pAllReduceRing ring1(1, 0, max_elems, calls_per_step);
    require(ring0.initialize(), "GPU 0 P2P init failed");
    require(ring1.initialize(), "GPU 1 P2P init failed");
    ring0.connect(ring1);
    ring1.connect(ring0);

    cudaStream_t stream0 = nullptr;
    cudaStream_t stream1 = nullptr;
    require_cuda(cudaSetDevice(0), "GPU 0 select failed");
    require_cuda(cudaStreamCreate(&stream0), "GPU 0 stream create failed");
    require_cuda(cudaSetDevice(1), "GPU 1 select failed");
    require_cuda(cudaStreamCreate(&stream1), "GPU 1 stream create failed");

    float * input0 = nullptr;
    float * input1 = nullptr;
    float * output0 = nullptr;
    float * output1 = nullptr;
    require_cuda(cudaSetDevice(0), "GPU 0 select failed");
    require_cuda(cudaMalloc(&input0, n_elems * sizeof(float)), "GPU 0 input alloc failed");
    require_cuda(cudaMalloc(&output0, n_elems * sizeof(float)), "GPU 0 output alloc failed");
    require_cuda(cudaSetDevice(1), "GPU 1 select failed");
    require_cuda(cudaMalloc(&input1, n_elems * sizeof(float)), "GPU 1 input alloc failed");
    require_cuda(cudaMalloc(&output1, n_elems * sizeof(float)), "GPU 1 output alloc failed");

    std::vector<float> host0(n_elems);
    std::vector<float> host1(n_elems);
    std::vector<float> expected(n_elems);
    for (size_t i = 0; i < n_elems; ++i) {
        host0[i] = static_cast<float>(static_cast<int>(i) - 9) * 0.25f;
        host1[i] = static_cast<float>(static_cast<int>(i) % 7) * 0.5f;
        expected[i] = host0[i] + host1[i];
    }
    require_cuda(cudaSetDevice(0), "GPU 0 select failed");
    require_cuda(cudaMemcpy(input0, host0.data(), n_elems * sizeof(float), cudaMemcpyHostToDevice),
                 "GPU 0 input copy failed");
    require_cuda(cudaSetDevice(1), "GPU 1 select failed");
    require_cuda(cudaMemcpy(input1, host1.data(), n_elems * sizeof(float), cudaMemcpyHostToDevice),
                 "GPU 1 input copy failed");

    require(ring0.set_step(0, stream0) && ring1.set_step(0, stream1), "P2P set_step failed");
    std::array<bool, 2> launched = {false, false};
    std::thread worker0([&]() { launched[0] = ring0.launch(input0, output0, n_elems, 0, stream0); });
    std::thread worker1([&]() { launched[1] = ring1.launch(input1, output1, n_elems, 0, stream1); });
    worker0.join();
    worker1.join();
    require(launched[0] && launched[1], "P2P normal launch failed");
    require_cuda(cudaSetDevice(0), "GPU 0 select failed");
    require_cuda(cudaStreamSynchronize(stream0), "GPU 0 sync failed");
    require_cuda(cudaSetDevice(1), "GPU 1 select failed");
    require_cuda(cudaStreamSynchronize(stream1), "GPU 1 sync failed");

    auto compare_outputs = [&]() {
        std::vector<float> actual0(n_elems);
        std::vector<float> actual1(n_elems);
        require_cuda(cudaSetDevice(0), "GPU 0 select failed");
        require_cuda(cudaMemcpy(actual0.data(), output0, n_elems * sizeof(float),
                                cudaMemcpyDeviceToHost), "GPU 0 output copy failed");
        require_cuda(cudaSetDevice(1), "GPU 1 select failed");
        require_cuda(cudaMemcpy(actual1.data(), output1, n_elems * sizeof(float),
                                cudaMemcpyDeviceToHost), "GPU 1 output copy failed");
        if (std::memcmp(actual0.data(), expected.data(), n_elems * sizeof(float)) != 0) {
            for (size_t i = 0; i < n_elems; ++i) {
                if (std::memcmp(&actual0[i], &expected[i], sizeof(float)) != 0) {
                    std::fprintf(stderr, "GPU 0 mismatch at %zu: actual=%.9g expected=%.9g\n",
                                 i, actual0[i], expected[i]);
                    break;
                }
            }
        }
        if (std::memcmp(actual1.data(), expected.data(), n_elems * sizeof(float)) != 0) {
            for (size_t i = 0; i < n_elems; ++i) {
                if (std::memcmp(&actual1[i], &expected[i], sizeof(float)) != 0) {
                    std::fprintf(stderr, "GPU 1 mismatch at %zu: actual=%.9g expected=%.9g\n",
                                 i, actual1[i], expected[i]);
                    break;
                }
            }
        }
        require(std::memcmp(actual0.data(), expected.data(), n_elems * sizeof(float)) == 0,
                "GPU 0 P2P result is not bit exact");
        require(std::memcmp(actual1.data(), expected.data(), n_elems * sizeof(float)) == 0,
                "GPU 1 P2P result is not bit exact");
        require(!ring0.timeout_flag() && !ring1.timeout_flag(), "P2P timeout detected");
    };
    compare_outputs();

    cudaGraph_t graph0 = nullptr;
    cudaGraph_t graph1 = nullptr;
    cudaGraphExec_t exec0 = nullptr;
    cudaGraphExec_t exec1 = nullptr;
    require_cuda(cudaSetDevice(0), "GPU 0 select failed");
    require_cuda(cudaStreamBeginCapture(stream0, cudaStreamCaptureModeRelaxed), "GPU 0 capture failed");
    require(ring0.launch(input0, output0, n_elems, 0, stream0), "GPU 0 capture launch failed");
    require(ring0.launch(input0, output0, n_elems, 1, stream0), "GPU 0 capture launch failed");
    require_cuda(cudaStreamEndCapture(stream0, &graph0), "GPU 0 end capture failed");
    require_cuda(cudaGraphInstantiate(&exec0, graph0, nullptr, nullptr, 0), "GPU 0 instantiate failed");
    require_cuda(cudaSetDevice(1), "GPU 1 select failed");
    require_cuda(cudaStreamBeginCapture(stream1, cudaStreamCaptureModeRelaxed), "GPU 1 capture failed");
    require(ring1.launch(input1, output1, n_elems, 0, stream1), "GPU 1 capture launch failed");
    require(ring1.launch(input1, output1, n_elems, 1, stream1), "GPU 1 capture launch failed");
    require_cuda(cudaStreamEndCapture(stream1, &graph1), "GPU 1 end capture failed");
    require_cuda(cudaGraphInstantiate(&exec1, graph1, nullptr, nullptr, 0), "GPU 1 instantiate failed");

    for (uint32_t step : {2u, 4u}) {
        require(ring0.set_step(step, stream0) && ring1.set_step(step, stream1), "P2P set_step failed");
        std::thread graph_worker0([&]() {
            require_cuda(cudaSetDevice(0), "GPU 0 select failed");
            require_cuda(cudaGraphLaunch(exec0, stream0), "GPU 0 graph launch failed");
        });
        std::thread graph_worker1([&]() {
            require_cuda(cudaSetDevice(1), "GPU 1 select failed");
            require_cuda(cudaGraphLaunch(exec1, stream1), "GPU 1 graph launch failed");
        });
        graph_worker0.join();
        graph_worker1.join();
        require_cuda(cudaSetDevice(0), "GPU 0 select failed");
        require_cuda(cudaStreamSynchronize(stream0), "GPU 0 graph sync failed");
        require_cuda(cudaSetDevice(1), "GPU 1 select failed");
        require_cuda(cudaStreamSynchronize(stream1), "GPU 1 graph sync failed");
        compare_outputs();
    }

    require_cuda(cudaGraphExecDestroy(exec0), "GPU 0 graph exec destroy failed");
    require_cuda(cudaGraphExecDestroy(exec1), "GPU 1 graph exec destroy failed");
    require_cuda(cudaGraphDestroy(graph0), "GPU 0 graph destroy failed");
    require_cuda(cudaGraphDestroy(graph1), "GPU 1 graph destroy failed");
    require_cuda(cudaStreamDestroy(stream0), "GPU 0 stream destroy failed");
    require_cuda(cudaStreamDestroy(stream1), "GPU 1 stream destroy failed");
    require_cuda(cudaSetDevice(0), "GPU 0 select failed");
    require_cuda(cudaFree(input0), "GPU 0 input free failed");
    require_cuda(cudaFree(output0), "GPU 0 output free failed");
    require_cuda(cudaSetDevice(1), "GPU 1 select failed");
    require_cuda(cudaFree(input1), "GPU 1 input free failed");
    require_cuda(cudaFree(output1), "GPU 1 output free failed");
}

float test_half_to_float(uint16_t bits) {
    return _cvtsh_ss(bits);
}

int8_t test_grid_byte(uint64_t entry, size_t index) {
    return static_cast<int8_t>((entry >> (8 * index)) & 0xffu);
}

std::vector<uint8_t> make_cpu_weights(ds41::quant::QuantType type, size_t blocks) {
    std::vector<uint8_t> bytes(blocks * ds41::quant::block_bytes(type));
    for (size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = static_cast<uint8_t>((i * 37 + 11) & 0xff);
    }
    const uint16_t scale = 0x2400;
    if (type == ds41::quant::QuantType::IQ1_S) {
        for (size_t block = 0; block < blocks; ++block) {
            std::memcpy(bytes.data() + block * 50, &scale, sizeof(scale));
        }
    } else if (type == ds41::quant::QuantType::IQ1_M) {
        for (size_t block = 0; block < blocks; ++block) {
            uint8_t * scales = bytes.data() + block * 56 + 48;
            for (size_t i = 0; i < 8; ++i) {
                scales[i] = static_cast<uint8_t>(0x20 | (i & 0xf));
            }
        }
    } else {
        for (size_t block = 0; block < blocks; ++block) {
            std::memcpy(bytes.data() + block * ds41::quant::block_bytes(type),
                        &scale, sizeof(scale));
        }
    }
    return bytes;
}

std::vector<ds41::quant::block_q8_K> make_cpu_inputs(size_t blocks) {
    std::vector<ds41::quant::block_q8_K> input(blocks);
    for (size_t block = 0; block < blocks; ++block) {
        input[block].d = 0.25f;
        for (size_t i = 0; i < 256; ++i) {
            input[block].qs[i] = static_cast<int8_t>(static_cast<int>((i * 29 + block * 7) % 255) - 127);
        }
        for (size_t group = 0; group < 16; ++group) {
            int sum = 0;
            for (size_t i = 0; i < 16; ++i) {
                sum += input[block].qs[group * 16 + i];
            }
            input[block].bsums[group] = static_cast<int16_t>(sum);
        }
    }
    return input;
}

float ref_iq1_s(const uint8_t * weights, const ds41::quant::block_q8_K * input) {
    const auto * block = reinterpret_cast<const ds41::quant::block_iq1_s *>(weights);
    double sum = 0.0;
    for (size_t k = 0; k < 256; ++k) {
        const size_t ib = k / 32;
        const size_t l = (k % 32) / 8;
        const size_t j = k % 8;
        const uint16_t qh = block->qh[ib];
        const uint32_t index = block->qs[4 * ib + l] | (((qh >> (3 * l)) & 7u) << 8);
        const int local_scale = 2 * ((qh >> 12) & 7) + 1;
        const float delta = (qh & 0x8000) ? -0.125f : 0.125f;
        const int grid = test_grid_byte(ds41::quant::iq1s_grid[index], j);
        sum += test_half_to_float(block->d) * local_scale * (grid + delta) * input->qs[k];
    }
    return input->d * sum;
}

float ref_iq1_m(const uint8_t * weights, const ds41::quant::block_q8_K * input) {
    const auto * block = reinterpret_cast<const ds41::quant::block_iq1_m *>(weights);
    uint16_t scales[4];
    std::memcpy(scales, block->scales, sizeof(scales));
    const uint16_t d_bits = static_cast<uint16_t>((scales[0] >> 12) |
        ((scales[1] >> 8) & 0x00f0) | ((scales[2] >> 4) & 0x0f00) | (scales[3] & 0xf000));
    double sum = 0.0;
    for (size_t g = 0; g < 16; ++g) {
        const int local_scale = 2 * ((block->scales[g / 4] >> (3 * (g % 4))) & 7) + 1;
        for (size_t p = 0; p < 2; ++p) {
            const uint32_t index = block->qs[2 * g + p] |
                (((block->qh[g] >> (4 * p)) & 7u) << 8);
            const float delta = (block->qh[g] & (0x08u << (4 * p))) ? -0.125f : 0.125f;
            for (size_t j = 0; j < 8; ++j) {
                const size_t k = 16 * g + 8 * p + j;
                const int grid = test_grid_byte(ds41::quant::iq1s_grid[index], j);
                sum += test_half_to_float(d_bits) * local_scale * (grid + delta) * input->qs[k];
            }
        }
    }
    return input->d * sum;
}

float ref_iq2_xxs(const uint8_t * weights, const ds41::quant::block_q8_K * input) {
    const auto * block = reinterpret_cast<const ds41::quant::block_iq2_xxs *>(weights);
    double sum = 0.0;
    for (size_t ib = 0; ib < 8; ++ib) {
        uint32_t aux[2];
        std::memcpy(aux, block->qs + 4 * ib, sizeof(aux));
        const auto * bytes = reinterpret_cast<const uint8_t *>(aux);
        const float db = test_half_to_float(block->d) * (0.5f + (aux[1] >> 28)) * 0.25f;
        for (size_t l = 0; l < 4; ++l) {
            const auto * grid = reinterpret_cast<const uint8_t *>(ds41::quant::iq2xxs_grid + bytes[l]);
            const uint8_t signs = ds41::quant::ksigns_iq2xs[(aux[1] >> (7 * l)) & 127];
            for (size_t j = 0; j < 8; ++j) {
                const size_t k = ib * 32 + l * 8 + j;
                sum += db * grid[j] * ((signs & ds41::quant::kmask_iq2xs[j]) ? -1.0f : 1.0f) *
                       input->qs[k];
            }
        }
    }
    return input->d * sum;
}

float ref_iq2_xs(const uint8_t * weights, const ds41::quant::block_q8_K * input) {
    const auto * block = reinterpret_cast<const ds41::quant::block_iq2_xs *>(weights);
    double sum = 0.0;
    for (size_t ib = 0; ib < 8; ++ib) {
        const float db0 = test_half_to_float(block->d) * (0.5f + (block->scales[ib] & 0xf)) * 0.25f;
        const float db1 = test_half_to_float(block->d) * (0.5f + (block->scales[ib] >> 4)) * 0.25f;
        for (size_t l = 0; l < 4; ++l) {
            const uint16_t packed = block->qs[4 * ib + l];
            const auto * grid = reinterpret_cast<const uint8_t *>(ds41::quant::iq2xs_grid + (packed & 511));
            const uint8_t signs = ds41::quant::ksigns_iq2xs[packed >> 9];
            const float db = l < 2 ? db0 : db1;
            for (size_t j = 0; j < 8; ++j) {
                const size_t k = ib * 32 + l * 8 + j;
                sum += db * grid[j] * ((signs & ds41::quant::kmask_iq2xs[j]) ? -1.0f : 1.0f) *
                       input->qs[k];
            }
        }
    }
    return input->d * sum;
}

float ref_iq2_s(const uint8_t * weights, const ds41::quant::block_q8_K * input) {
    const auto * block = reinterpret_cast<const ds41::quant::block_iq2_s *>(weights);
    double sum = 0.0;
    const uint8_t * qs = block->qs;
    const uint8_t * signs = block->qs + 32;
    for (size_t ib = 0; ib < 8; ++ib) {
        const float db0 = test_half_to_float(block->d) * (0.5f + (block->scales[ib] & 0xf)) * 0.25f;
        const float db1 = test_half_to_float(block->d) * (0.5f + (block->scales[ib] >> 4)) * 0.25f;
        for (size_t l = 0; l < 4; ++l) {
            const size_t index = qs[l] | ((block->qh[ib] << (8 - 2 * l)) & 0x300);
            const auto * grid = reinterpret_cast<const uint8_t *>(ds41::quant::iq2s_grid + index);
            const float db = l < 2 ? db0 : db1;
            for (size_t j = 0; j < 8; ++j) {
                const size_t k = ib * 32 + l * 8 + j;
                sum += db * grid[j] * ((signs[l] & ds41::quant::kmask_iq2xs[j]) ? -1.0f : 1.0f) *
                       input->qs[k];
            }
        }
        qs += 4;
        signs += 4;
    }
    return input->d * sum;
}

float ref_cpu_dot(ds41::quant::QuantType type, const uint8_t * weights,
                  const ds41::quant::block_q8_K * input, size_t blocks) {
    float result = 0.0f;
    for (size_t block = 0; block < blocks; ++block) {
        const uint8_t * current = weights + block * ds41::quant::block_bytes(type);
        switch (type) {
            case ds41::quant::QuantType::IQ1_S: result += ref_iq1_s(current, input + block); break;
            case ds41::quant::QuantType::IQ1_M: result += ref_iq1_m(current, input + block); break;
            case ds41::quant::QuantType::IQ2_XXS: result += ref_iq2_xxs(current, input + block); break;
            case ds41::quant::QuantType::IQ2_XS: result += ref_iq2_xs(current, input + block); break;
            case ds41::quant::QuantType::IQ2_S: result += ref_iq2_s(current, input + block); break;
            default: throw std::runtime_error("unsupported CPU test type");
        }
    }
    return result;
}

void require_close(float actual, float expected, const std::string & message) {
    const bool same_infinity = std::isinf(actual) && std::isinf(expected) &&
                               std::signbit(actual) == std::signbit(expected);
    require(same_infinity || std::fabs(actual - expected) <= 1e-5f,
            message + ": actual=" + std::to_string(actual) + " expected=" + std::to_string(expected));
}

int32_t test_nearest_int(float value) {
    const float shifted = value + 12582912.0f;
    int32_t bits = 0;
    std::memcpy(&bits, &shifted, sizeof(bits));
    return (bits & 0x007fffff) - 0x00400000;
}

void test_q8_k_quantizer() {
    std::array<float, 256> values{};
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = std::sin(static_cast<float>(i) * 0.17f) * 3.25f;
    }
    ds41::quant::block_q8_K actual{};
    ds41::cpu::quantize_q8_k(values.data(), &actual, 1);
    float amax = 0.0f;
    float maximum = 0.0f;
    for (float value : values) {
        const float magnitude = std::fabs(value);
        if (magnitude > amax) {
            amax = magnitude;
            maximum = value;
        }
    }
    const float inverse = maximum != 0.0f ? -127.0f / maximum : 0.0f;
    require(actual.d == (maximum != 0.0f ? 1.0f / inverse : 0.0f), "wrong Q8_K scale");
    for (size_t i = 0; i < values.size(); ++i) {
        const int quantized = maximum == 0.0f ? 0 : std::min(127, test_nearest_int(inverse * values[i]));
        require(actual.qs[i] == quantized, "wrong Q8_K quant");
    }
    for (size_t group = 0; group < 16; ++group) {
        int sum = 0;
        for (size_t i = 0; i < 16; ++i) sum += actual.qs[group * 16 + i];
        require(actual.bsums[group] == sum, "wrong Q8_K bsums");
    }
    std::array<float, 256> zeros{};
    ds41::quant::block_q8_K zero{};
    zero.bsums[0] = 123;
    ds41::cpu::quantize_q8_k(zeros.data(), &zero, 1);
    require(zero.d == 0.0f, "wrong zero Q8_K scale");
    for (int16_t sum : zero.bsums) require(sum == 0, "zero Q8_K bsums not cleared");
}

void test_cpu_moe_dots() {
    using ds41::quant::QuantType;
    const std::array<QuantType, 5> types = {
        QuantType::IQ1_S, QuantType::IQ1_M, QuantType::IQ2_XXS, QuantType::IQ2_XS, QuantType::IQ2_S};
    for (QuantType type : types) {
        for (size_t blocks : {size_t(1), size_t(9), size_t(20)}) {
            const auto weights = make_cpu_weights(type, blocks);
            const auto input = make_cpu_inputs(blocks);
            const float expected = ref_cpu_dot(type, weights.data(), input.data(), blocks);
            float actual = 0.0f;
            switch (type) {
                case QuantType::IQ1_S: actual = ds41::cpu::dot_iq1_s(weights.data(), input.data(), blocks); break;
                case QuantType::IQ1_M: actual = ds41::cpu::dot_iq1_m(weights.data(), input.data(), blocks); break;
                case QuantType::IQ2_XXS: actual = ds41::cpu::dot_iq2_xxs(weights.data(), input.data(), blocks); break;
                case QuantType::IQ2_XS: actual = ds41::cpu::dot_iq2_xs(weights.data(), input.data(), blocks); break;
                case QuantType::IQ2_S: actual = ds41::cpu::dot_iq2_s(weights.data(), input.data(), blocks); break;
                default: break;
            }
            require_close(actual, expected, "CPU dot mismatch type=" +
                          std::to_string(static_cast<uint32_t>(type)) +
                          " blocks=" + std::to_string(blocks));
        }
    }

    const auto gate = make_cpu_weights(QuantType::IQ1_S, 4);
    const auto up = make_cpu_weights(QuantType::IQ1_M, 4);
    const auto input = make_cpu_inputs(4);
    const auto input4 = make_cpu_inputs(16);
    float gate1 = 0.0f;
    float up1 = 0.0f;
    ds41::cpu::dot_iq1_s_dual_1(gate.data(), gate.data(), input.data(), 1, &gate1, &up1);
    require_close(gate1, ref_cpu_dot(QuantType::IQ1_S, gate.data(), input.data(), 1), "IQ1_S dual1 gate");
    require_close(up1, ref_cpu_dot(QuantType::IQ1_S, gate.data(), input.data(), 1), "IQ1_S dual1 up");
    ds41::cpu::dot_iq1_m_dual_1(up.data(), up.data(), input.data(), 1, &gate1, &up1);
    require_close(gate1, ref_cpu_dot(QuantType::IQ1_M, up.data(), input.data(), 1), "IQ1_M dual1 gate");
    require_close(up1, ref_cpu_dot(QuantType::IQ1_M, up.data(), input.data(), 1), "IQ1_M dual1 up");

    std::array<float, 8> dual2_s{};
    std::array<float, 8> dual4_s{};
    std::array<float, 4> single2_s{};
    std::array<float, 4> single4_s{};
    std::array<float, 8> dual2_m{};
    std::array<float, 8> dual4_m{};
    std::array<float, 4> single2_m{};
    std::array<float, 4> single4_m{};
    ds41::cpu::dot_iq1_s_dual_2(gate.data(), gate.data(), input.data(), 2, dual2_s.data());
    ds41::cpu::dot_iq1_s_dual_4(gate.data(), gate.data(), input4.data(), 4, dual4_s.data());
    ds41::cpu::dot_iq1_s_single_2(gate.data(), input.data(), 2, single2_s.data());
    ds41::cpu::dot_iq1_s_single_4(gate.data(), input4.data(), 4, single4_s.data());
    ds41::cpu::dot_iq1_m_dual_2(up.data(), up.data(), input.data(), 2, dual2_m.data());
    ds41::cpu::dot_iq1_m_dual_4(up.data(), up.data(), input4.data(), 4, dual4_m.data());
    ds41::cpu::dot_iq1_m_single_2(up.data(), input.data(), 2, single2_m.data());
    ds41::cpu::dot_iq1_m_single_4(up.data(), input4.data(), 4, single4_m.data());
    for (size_t token = 0; token < 2; ++token) {
        const float expected_s = ref_cpu_dot(QuantType::IQ1_S, gate.data(), input.data() + token * 2, 2);
        const float expected_m = ref_cpu_dot(QuantType::IQ1_M, up.data(), input.data() + token * 2, 2);
        require_close(single2_s[token], expected_s, "IQ1_S single2");
        require_close(single2_m[token], expected_m, "IQ1_M single2");
        require_close(dual2_s[2 * token], expected_s, "IQ1_S dual2 gate");
        require_close(dual2_s[2 * token + 1], expected_s, "IQ1_S dual2 up");
        require_close(dual2_m[2 * token], expected_m, "IQ1_M dual2 gate");
        require_close(dual2_m[2 * token + 1], expected_m, "IQ1_M dual2 up");
    }
    for (size_t token = 0; token < 4; ++token) {
        const float expected_s = ref_cpu_dot(QuantType::IQ1_S, gate.data(), input4.data() + token * 4, 4);
        const float expected_m = ref_cpu_dot(QuantType::IQ1_M, up.data(), input4.data() + token * 4, 4);
        require_close(single4_s[token], expected_s, "IQ1_S single4");
        require_close(single4_m[token], expected_m, "IQ1_M single4");
        require_close(dual4_s[2 * token], expected_s, "IQ1_S dual4 gate");
        require_close(dual4_s[2 * token + 1], expected_s, "IQ1_S dual4 up");
        require_close(dual4_m[2 * token], expected_m, "IQ1_M dual4 gate");
        require_close(dual4_m[2 * token + 1], expected_m, "IQ1_M dual4 up");
    }
}

void test_cpu_moe_pool() {
    ds41::CpuMoePool pool;
    require(pool.start(4), "CPU pool start failed");
    const std::clock_t idle_start = std::clock();
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    const double idle_cpu = static_cast<double>(std::clock() - idle_start) / CLOCKS_PER_SEC;
    require(idle_cpu < 0.05, "CPU pool is not sleeping while idle");

    const auto gate = make_cpu_weights(ds41::quant::QuantType::IQ1_S, 256);
    const auto up = make_cpu_weights(ds41::quant::QuantType::IQ1_S, 256);
    const auto down = make_cpu_weights(ds41::quant::QuantType::IQ1_S, 8);
    const auto input = make_cpu_inputs(1);
    std::vector<ds41::quant::block_q8_K> mid(1);
    std::array<float, 8> output{};
    std::array<float, 256> activation{};
    for (size_t row = 0; row < 256; ++row) {
        const float g = ref_cpu_dot(ds41::quant::QuantType::IQ1_S,
                                    gate.data() + row * 50, input.data(), 1);
        const float u = ref_cpu_dot(ds41::quant::QuantType::IQ1_S,
                                    up.data() + row * 50, input.data(), 1);
        activation[row] = std::min(g, 10.0f) / (1.0f + std::exp(-std::min(g, 10.0f))) *
                          std::max(-10.0f, std::min(10.0f, u));
    }
    ds41::cpu::quantize_q8_k(activation.data(), mid.data(), 1);

    std::atomic<bool> timeout{false};
    ds41::CpuMoeRequest request;
    request.gate = gate.data();
    request.up = up.data();
    request.down = down.data();
    request.gate_type = ds41::quant::QuantType::IQ1_S;
    request.up_type = ds41::quant::QuantType::IQ1_S;
    request.down_type = ds41::quant::QuantType::IQ1_S;
    request.input = input.data();
    request.input_blocks = 1;
    request.mid = mid.data();
    request.mid_blocks = 1;
    request.gate_rows = 256;
    request.down_rows = 8;
    request.output = output.data();
    request.weight = 0.75f;
    request.timeout = &timeout;
pool.submit(request);
require(pool.wait_idle(), "CPU pool wait failed");
    for (size_t row = 0; row < 8; ++row) {
        const float expected = request.weight * ref_cpu_dot(
            ds41::quant::QuantType::IQ1_S, down.data() + row * 50, mid.data(), 1);
        require_close(output[row], expected, "CPU pool expert output mismatch");
    }

    std::array<float, 8> stale{};
    stale.fill(123.0f);
    auto saved_output = output;
    request.output = stale.data();
    timeout.store(true);
pool.submit(request);
require(!pool.wait_idle(), "CPU pool timeout was not propagated");
    require(stale == std::array<float, 8>{123, 123, 123, 123, 123, 123, 123, 123},
            "CPU pool wrote stale output after timeout");
    output = saved_output;
pool.stop();
}

void test_dsv4_kv_layout() {
    const auto full = ds41::kv_layout(ds41::Dsv4KvConfig{204800});
    require(full.raw_cells == 256, "wrong raw SWA capacity");
    require(full.csa_cells == 102400, "wrong CSA capacity");
    require(full.hca_cells == 204800, "wrong HCA capacity");
    require(full.k_bytes == 635ULL * 1024 * 1024, "wrong 200K K cache size");
    require(full.total_bytes <= 645ULL * 1024 * 1024, "DSV4 KV exceeds 645 MiB");
    require(ds41::is_csa_owner(2) && ds41::is_csa_owner(8) && ds41::is_csa_owner(14),
            "wrong CSA owner layers");
    require(!ds41::is_csa_owner(20) && ds41::is_hca_owner(20), "wrong HCA owner layer");

    const auto small = ds41::kv_layout(ds41::Dsv4KvConfig{256});
    ds41::Dsv4KvCache cache;
    require(cache.initialize(0, ds41::Dsv4KvConfig{256}), "small KV cache init failed");
    require(cache.bytes() == small.total_bytes, "wrong KV cache allocation size");
    require(cache.stream() != nullptr, "KV cache stream missing");
    require(cache.raw_k(0) != nullptr && cache.raw_k(39) != nullptr, "raw KV pointer missing");
    require(cache.csa_k(2) != nullptr && cache.csa_k(14) != nullptr, "CSA KV pointer missing");
    require(cache.hca_k() != nullptr, "HCA KV pointer missing");
    require(cache.csa_state_kv(8) != nullptr && cache.csa_state_score(8) != nullptr,
            "CSA state pointer missing");
    require(cache.hca_state_kv() != nullptr && cache.hca_state_score() != nullptr,
            "HCA state pointer missing");
}

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t count) : count_(count) {
        if (count_ > 0) require_cuda(cudaMalloc(&data_, count_ * sizeof(T)), "device alloc failed");
    }
    ~DeviceBuffer() { if (data_ != nullptr) cudaFree(data_); }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer & operator=(const DeviceBuffer &) = delete;
    void upload(const T * host) {
        require_cuda(cudaMemcpy(data_, host, count_ * sizeof(T), cudaMemcpyHostToDevice),
                     "device upload failed");
    }
    void download(T * host) const {
        require_cuda(cudaMemcpy(host, data_, count_ * sizeof(T), cudaMemcpyDeviceToHost),
                     "device download failed");
    }
    T * data() const { return data_; }
private:
    T * data_ = nullptr;
    size_t count_ = 0;
};

void test_q8_k_quantizer_parity() {
    struct Case { std::vector<float> values; const char * name; };
    std::vector<Case> test_cases;
    {
        std::vector<float> values(256);
        for (size_t i = 0; i < values.size(); ++i)
            values[i] = std::sin(static_cast<float>(i) * 0.17f) * 3.25f;
        test_cases.push_back({values, "random-like"});
    }
    {
        std::vector<float> values(256, 0.0f);
        test_cases.push_back({values, "all-zero"});
    }
    {
        std::vector<float> values(256, 0.0f);
        for (size_t i = 0; i < values.size(); ++i) values[i] = (i % 2 == 0) ? 2.5f : -2.5f;
        test_cases.push_back({values, "duplicate-magnitude"});
    }
    {
        std::vector<float> values(256, 1.0f);
        values[5] = 4.0f; values[9] = -4.0f; values[200] = 4.0f;
        test_cases.push_back({values, "duplicate-max-with-first"});
    }
    {
        std::vector<float> values(256, 0.1f);
        for (size_t i = 0; i < values.size(); ++i) values[i] += static_cast<float>(i % 3) * 0.001f;
        test_cases.push_back({values, "small-uniform"});
    }
    require_cuda(cudaSetDevice(0), "GPU 0 select failed");
    for (const auto & test_case : test_cases) {
        const size_t n = test_case.values.size();
        DeviceBuffer<float> d_input(n);
        d_input.upload(test_case.values.data());
        DeviceBuffer<ds41::quant::block_q8_K> d_output(1);
        cudaStream_t stream = nullptr;
        require_cuda(cudaStreamCreate(&stream), "stream create failed");
        require(ds41::launch_quantize_q8_K(d_input.data(), d_output.data(), n, 1, stream),
                std::string("parity quantize launch failed: ") + test_case.name);
        require_cuda(cudaStreamSynchronize(stream), "parity quantize sync failed");
        require_cuda(cudaStreamDestroy(stream), "stream destroy failed");
        ds41::quant::block_q8_K gpu_block{};
        d_output.download(&gpu_block);
        ds41::quant::block_q8_K cpu_block{};
        ds41::cpu::quantize_q8_k(test_case.values.data(), &cpu_block, 1);
        if (std::memcmp(&gpu_block, &cpu_block, sizeof(ds41::quant::block_q8_K)) != 0) {
            std::fprintf(stderr, "Q8_K parity mismatch (%s): gpu d=%.9g cpu d=%.9g\n",
                         test_case.name, gpu_block.d, cpu_block.d);
            for (int i = 0; i < 256; ++i) {
                if (gpu_block.qs[i] != cpu_block.qs[i]) {
                    std::fprintf(stderr, "  q[%d]: gpu=%d cpu=%d\n", i, gpu_block.qs[i], cpu_block.qs[i]);
                    break;
                }
            }
            for (int i = 0; i < 16; ++i) {
                if (gpu_block.bsums[i] != cpu_block.bsums[i]) {
                    std::fprintf(stderr, "  bsum[%d]: gpu=%d cpu=%d\n", i, gpu_block.bsums[i], cpu_block.bsums[i]);
                    break;
                }
            }
            require(false, std::string("Q8_K parity mismatch: ") + test_case.name);
        }
    }
}

void test_rms_norm() {
    constexpr size_t n = 5120;
    constexpr uint32_t nt = 2;
    std::vector<float> input(n * nt);
    std::vector<float> weight(n);
    for (size_t i = 0; i < input.size(); ++i) input[i] = std::sin(static_cast<float>(i) * 0.01f);
    for (size_t i = 0; i < n; ++i) weight[i] = 0.5f + static_cast<float>(i % 17) / 17.0f;
    DeviceBuffer<float> d_input(input.size());
    DeviceBuffer<float> d_weight(n);
    DeviceBuffer<float> d_output(input.size());
    d_input.upload(input.data());
    d_weight.upload(weight.data());
    cudaStream_t stream = nullptr;
    require_cuda(cudaStreamCreate(&stream), "stream create failed");
    ds41::launch_rms_norm(d_input.data(), d_weight.data(), d_output.data(), n, nt, 1e-20f, stream);
    require_cuda(cudaStreamSynchronize(stream), "rms sync failed");
    std::vector<float> actual(input.size());
    d_output.download(actual.data());
    for (size_t token = 0; token < nt; ++token) {
        double sum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double value = input[token * n + i];
            sum += value * value;
        }
        const float scale = static_cast<float>(1.0 / std::sqrt(sum / n + 1e-20));
        for (size_t i = 0; i < n; ++i) {
            const float expected = input[token * n + i] * scale * weight[i];
            require_close(actual[token * n + i], expected, "RMSNorm mismatch");
        }
    }
    require_cuda(cudaStreamDestroy(stream), "stream destroy failed");
}

float test_sigmoid(float value) {
    return 1.0f / (1.0f + std::exp(-value));
}

void test_hc_kernels() {
    constexpr size_t d = 5120;
    constexpr size_t streams = 4;
    constexpr uint32_t nt = 1;
    std::vector<float> input(d * streams * nt);
    std::vector<float> weight(d * streams * 24);
    std::vector<float> scale = {0.7f, 1.1f, 0.9f};
    std::vector<float> base(24);
    for (size_t i = 0; i < input.size(); ++i) input[i] = std::sin(static_cast<float>(i) * 0.013f);
    for (size_t i = 0; i < weight.size(); ++i) weight[i] = std::cos(static_cast<float>(i) * 0.007f);
    for (size_t i = 0; i < base.size(); ++i) base[i] = static_cast<float>(i) * 0.01f;
    DeviceBuffer<float> d_input(input.size());
    DeviceBuffer<float> d_weight(weight.size());
    DeviceBuffer<float> d_scale(scale.size());
    DeviceBuffer<float> d_base(base.size());
    DeviceBuffer<float> d_mixes(24 * nt);
    DeviceBuffer<float> d_comb(16 * nt);
    DeviceBuffer<float> d_pre(4 * nt);
    DeviceBuffer<float> d_post(4 * nt);
    DeviceBuffer<float> d_cur(d * nt);
    DeviceBuffer<float> d_out(d * streams * nt);
    d_input.upload(input.data());
    d_weight.upload(weight.data());
    d_scale.upload(scale.data());
    d_base.upload(base.data());
    TensorInfo source;
    source.type = 0;
    source.ne = {static_cast<int64_t>(d * streams), 24, 1, 1};
    DeviceTensor descriptor;
    descriptor.source = &source;
    descriptor.data = reinterpret_cast<uint8_t *>(d_weight.data());
    descriptor.ne = source.ne;
    descriptor.row_bytes = d * streams * sizeof(float);
    descriptor.nbytes = weight.size() * sizeof(float);
    cudaStream_t stream = nullptr;
    require_cuda(cudaStreamCreate(&stream), "stream create failed");
    ds41::launch_hc_mixes(d_input.data(), descriptor, d_scale.data(), d_base.data(),
                          d_mixes.data(), nt, stream);
    ds41::launch_hc_sinkhorn(d_mixes.data(), d_scale.data(), d_base.data(),
                             d_comb.data(), nt, 1e-6f, stream);
    std::vector<float> pre(4 * nt);
    std::vector<float> post(4 * nt);
    for (size_t s = 0; s < 4; ++s) {
        pre[s] = test_sigmoid(0.7f * 0.0f + base[s]) + 1e-6f;
        post[s] = 2.0f * test_sigmoid(1.1f * 0.0f + base[4 + s]);
    }
    DeviceBuffer<float> d_pre_host(pre.size());
    DeviceBuffer<float> d_post_host(post.size());
    d_pre_host.upload(pre.data());
    d_post_host.upload(post.data());
    ds41::launch_hc_pre(d_input.data(), d_pre_host.data(), d_cur.data(), d, nt, stream);
    ds41::launch_hc_post(d_cur.data(), d_input.data(), d_post_host.data(), d_comb.data(),
                         d_out.data(), d, nt, stream);
    require_cuda(cudaStreamSynchronize(stream), "HC sync failed");
    std::vector<float> mixes(24 * nt);
    std::vector<float> comb(16 * nt);
    std::vector<float> cur(d * nt);
    std::vector<float> out(input.size());
    d_mixes.download(mixes.data());
    d_comb.download(comb.data());
    d_cur.download(cur.data());
    d_out.download(out.data());
    for (size_t row = 0; row < 24; ++row) {
        double sum = 0.0;
        for (size_t i = 0; i < d * streams; ++i) sum += static_cast<double>(weight[row * d * streams + i]) * input[i];
        require(std::fabs(mixes[row] - static_cast<float>(sum)) <= 1e-3f,
                "HC mix mismatch");
    }
    std::array<float, 16> matrix{};
    for (size_t dst = 0; dst < 4; ++dst) {
        for (size_t src = 0; src < 4; ++src) {
            matrix[dst + 4 * src] = mixes[8 + dst + 4 * src] * scale[2] + base[8 + dst + 4 * src];
        }
    }
    for (size_t src = 0; src < 4; ++src) {
        float maximum = matrix[4 * src];
        for (size_t dst = 1; dst < 4; ++dst) maximum = std::max(maximum, matrix[dst + 4 * src]);
        float denom = 0.0f;
        for (size_t dst = 0; dst < 4; ++dst) denom += std::exp(matrix[dst + 4 * src] - maximum);
        for (size_t dst = 0; dst < 4; ++dst) {
            matrix[dst + 4 * src] = std::exp(matrix[dst + 4 * src] - maximum) / denom + 1e-6f;
        }
    }
    for (size_t dst = 0; dst < 4; ++dst) {
        float denom = 1e-6f;
        for (size_t src = 0; src < 4; ++src) denom += matrix[dst + 4 * src];
        for (size_t src = 0; src < 4; ++src) matrix[dst + 4 * src] /= denom;
    }
    for (size_t iteration = 1; iteration < 20; ++iteration) {
        for (size_t src = 0; src < 4; ++src) {
            float denom = 1e-6f;
            for (size_t dst = 0; dst < 4; ++dst) denom += matrix[dst + 4 * src];
            for (size_t dst = 0; dst < 4; ++dst) matrix[dst + 4 * src] /= denom;
        }
        for (size_t dst = 0; dst < 4; ++dst) {
            float denom = 1e-6f;
            for (size_t src = 0; src < 4; ++src) denom += matrix[dst + 4 * src];
            for (size_t src = 0; src < 4; ++src) matrix[dst + 4 * src] /= denom;
        }
    }
    for (size_t i = 0; i < 16; ++i) require_close(comb[i], matrix[i], "HC Sinkhorn mismatch");
    for (size_t i = 0; i < d; ++i) {
        float expected = 0.0f;
        for (size_t s = 0; s < 4; ++s) expected += input[s * d + i] * pre[s];
        require_close(cur[i], expected, "HC pre mismatch");
        float post_value = post[0] * cur[i];
        for (size_t s = 0; s < 4; ++s) post_value += matrix[0 + 4 * s] * input[s * d + i];
        require_close(out[i], post_value, "HC post mismatch");
    }
    require_cuda(cudaStreamDestroy(stream), "stream destroy failed");
}

void test_rope_and_q2() {
    constexpr size_t n = 512;
    constexpr uint32_t nt = 2;
    std::vector<float> input(n * nt);
    for (size_t i = 0; i < input.size(); ++i) input[i] = std::sin(static_cast<float>(i) * 0.03f);
    std::vector<int64_t> positions = {3, 17};
    DeviceBuffer<float> d_input(input.size());
    DeviceBuffer<float> d_output(input.size());
    DeviceBuffer<int64_t> d_positions(nt);
    d_input.upload(input.data());
    d_positions.upload(positions.data());
    cudaStream_t stream = nullptr;
    require_cuda(cudaStreamCreate(&stream), "stream create failed");
    ds41::RopeParams raw{64, 448, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0};
    ds41::RopeParams compressed{64, 448, 160000.0f, 1.0f / 16.0f, 1.0f,
                                1.0f / (1.0f + 0.1f * std::log(16.0f)), 32.0f, 1.0f, 65536};
    ds41::RopeParams indexer{64, 64, 160000.0f, 1.0f / 16.0f, 1.0f,
                             1.0f / (1.0f + 0.1f * std::log(16.0f)), 32.0f, 1.0f, 65536};
    for (const auto & params : {raw, compressed, indexer}) {
        ds41::launch_rope(d_input.data(), d_output.data(), n, nt, d_positions.data(), params, stream);
        require_cuda(cudaStreamSynchronize(stream), "rope sync failed");
        std::vector<float> actual(input.size());
        d_output.download(actual.data());
        const float theta_scale = std::pow(params.freq_base, -2.0f / params.dimension_count);
        const float corr_low = std::max(0.0f, params.dimension_count *
            std::log(static_cast<float>(params.n_ctx_orig) / (params.beta_fast * 2.0f * static_cast<float>(M_PI))) /
            (2.0f * std::log(params.freq_base)));
        const float corr_high = std::min(static_cast<float>(params.dimension_count - 1), params.dimension_count *
            std::log(static_cast<float>(params.n_ctx_orig) / (params.beta_slow * 2.0f * static_cast<float>(M_PI))) /
            (2.0f * std::log(params.freq_base)));
        for (size_t token = 0; token < nt; ++token) {
            for (size_t pair = 0; pair < params.dimension_count / 2; ++pair) {
                const size_t i0 = params.offset + 2 * pair;
                const float theta_extrap = positions[token] * std::pow(theta_scale, static_cast<float>(pair));
                float theta = params.freq_scale * theta_extrap;
                float mscale = params.attn_factor;
                if (params.ext_factor != 0.0f) {
                    const float y = (static_cast<float>(pair) - corr_low) /
                                    std::max(0.001f, corr_high - corr_low);
                    const float ramp = (1.0f - std::min(1.0f, std::max(0.0f, y))) * params.ext_factor;
                    theta = params.freq_scale * theta_extrap * (1.0f - ramp) + theta_extrap * ramp;
                    mscale *= 1.0f + 0.1f * std::log(1.0f / params.freq_scale);
                }
                const float cosine = std::cos(theta) * mscale;
                const float sine = std::sin(theta) * mscale;
                const float x0 = input[token * n + i0];
                const float x1 = input[token * n + i0 + 1];
                require_close(actual[token * n + i0], x0 * cosine - x1 * sine, "RoPE x0 mismatch");
                require_close(actual[token * n + i0 + 1], x0 * sine + x1 * cosine, "RoPE x1 mismatch");
            }
        }
        ds41::launch_derope(d_output.data(), d_input.data(), n, nt, d_positions.data(), params, stream);
        require_cuda(cudaStreamSynchronize(stream), "derope sync failed");
        d_input.download(actual.data());
        for (size_t i = 0; i < input.size(); ++i) require_close(actual[i], input[i], "De-RoPE mismatch");
        d_input.upload(input.data());
    }

    std::vector<float> multi_head_input(nt * 2 * n);
    for (size_t token = 0; token < nt; ++token) {
        for (size_t head = 0; head < 2; ++head) {
            std::copy_n(input.data() + token * n, n,
                        multi_head_input.data() + (token * 2 + head) * n);
        }
    }
    DeviceBuffer<float> d_multi_head(multi_head_input.size());
    DeviceBuffer<float> d_multi_head_output(multi_head_input.size());
    DeviceBuffer<float> d_single_head_output(n);
    d_multi_head.upload(multi_head_input.data());
    require(ds41::launch_rope_heads(d_multi_head.data(), d_multi_head_output.data(), 2, n,
                                    nt, d_positions.data(), raw, stream),
            "multi-head RoPE launch failed");
    std::vector<float> multi_head_actual(multi_head_input.size());
    d_multi_head_output.download(multi_head_actual.data());
    for (size_t token = 0; token < nt; ++token) {
        for (size_t head = 0; head < 2; ++head) {
            require(ds41::launch_rope(d_multi_head.data() + (token * 2 + head) * n,
                                      d_single_head_output.data(), n, 1,
                                      d_positions.data() + token, raw, stream),
                    "single-head RoPE launch failed");
            require_cuda(cudaStreamSynchronize(stream), "multi-head RoPE sync failed");
            std::vector<float> single_head_actual(n);
            d_single_head_output.download(single_head_actual.data());
            for (size_t i = 0; i < n; ++i) {
                require_close(multi_head_actual[(token * 2 + head) * n + i],
                              single_head_actual[i], "multi-head RoPE mismatch");
            }
        }
    }

    std::vector<float> gate = {-12.0f, -1.0f, 0.0f, 2.0f, 12.0f};
    std::vector<float> up = {20.0f, -20.0f, 3.0f, 4.0f, -4.0f};
    std::vector<float> expected(gate.size());
    for (size_t i = 0; i < gate.size(); ++i) {
        const float g = std::min(gate[i], 10.0f);
        const float u = std::max(-10.0f, std::min(10.0f, up[i]));
        expected[i] = g / (1.0f + std::exp(-g)) * u;
    }
    DeviceBuffer<float> d_gate(gate.size());
    DeviceBuffer<float> d_up(up.size());
    DeviceBuffer<float> d_q2(gate.size());
    d_gate.upload(gate.data());
    d_up.upload(up.data());
    ds41::launch_q2_swiglu(d_gate.data(), d_up.data(), d_q2.data(), gate.size(), stream);
    require_cuda(cudaStreamSynchronize(stream), "q2 sync failed");
    std::vector<float> actual(gate.size());
    d_q2.download(actual.data());
    for (size_t i = 0; i < gate.size(); ++i) require_close(actual[i], expected[i], "Q2 mismatch");
    require_cuda(cudaStreamDestroy(stream), "stream destroy failed");
}

void test_typed_gemv_parity() {
    using ds41::quant::QuantType;
    const std::array<QuantType, 10> types = {
        QuantType::IQ1_S, QuantType::IQ1_M, QuantType::IQ2_XXS, QuantType::IQ2_XS,
        QuantType::IQ2_S, QuantType::Q6_K, QuantType::Q5_K, QuantType::Q8_0,
        QuantType::BF16, QuantType::F16};
    constexpr size_t rows = 3;
    constexpr uint32_t nt = 2;
    cudaStream_t stream = nullptr;
    require_cuda(cudaStreamCreate(&stream), "typed gemv stream create failed");
    for (QuantType type : types) {
        const size_t blocks_per_row = 256 / ds41::quant::traits(type).block_size;
        const size_t n = 256;
        const size_t weight_bytes = rows * ds41::quant::block_bytes(type) * blocks_per_row;
        std::vector<uint8_t> weights(weight_bytes);
        for (size_t i = 0; i < weights.size(); ++i) {
            weights[i] = static_cast<uint8_t>((i * 31 + 17) & 0xff);
        }
        DeviceBuffer<uint8_t> device_weights(weights.size());
        DeviceBuffer<float> device_input(nt * n);
        DeviceBuffer<float> generic_output(nt * rows);
        DeviceBuffer<float> typed_output(nt * rows);
        device_weights.upload(weights.data());
        std::vector<float> input_float(nt * n);
        for (size_t i = 0; i < input_float.size(); ++i) {
            input_float[i] = static_cast<float>((i % 41) - 20) * 0.125f;
        }
        device_input.upload(input_float.data());
        TensorInfo source;
        source.type = static_cast<uint32_t>(type);
        source.ne = {static_cast<int64_t>(n), static_cast<int64_t>(rows), 1, 1};
        DeviceTensor descriptor;
        descriptor.source = &source;
        descriptor.data = device_weights.data();
        descriptor.ne = source.ne;
        descriptor.row_bytes = ds41::quant::block_bytes(type) * blocks_per_row;
        descriptor.nbytes = weights.size();
        require(ds41::launch_gemv(descriptor, device_input.data(), generic_output.data(),
                                  nt, stream, false), "generic typed-gemv launch failed");
        require(ds41::launch_gemv(descriptor, device_input.data(), typed_output.data(),
                                  nt, stream, true), "specialized typed-gemv launch failed");
        require_cuda(cudaStreamSynchronize(stream), "typed gemv sync failed");
        std::vector<float> generic(nt * rows);
        std::vector<float> typed(nt * rows);
        generic_output.download(generic.data());
        typed_output.download(typed.data());
        double maximum = 0.0;
        for (size_t i = 0; i < generic.size(); ++i) {
            maximum = std::max(maximum, std::fabs(double(generic[i]) - double(typed[i])));
        }
        std::printf("[typed-gemv] type=%u max_abs=%.9g\n", static_cast<uint32_t>(type), maximum);
        require(maximum <= 1e-3, "typed GEMV parity mismatch");
    }
    // 本番経路 (量子化入力) でも型別カーネルの一致を確認する。
    const std::array<QuantType, 4> q8k_types = {QuantType::IQ1_S, QuantType::IQ2_XXS, QuantType::IQ2_XS, QuantType::IQ2_S};
    for (QuantType type : q8k_types) {
        const size_t rows = 4;
        std::vector<uint8_t> weights = make_cpu_weights(type, rows);
        auto q8_input = make_cpu_inputs(nt);
        DeviceBuffer<uint8_t> device_weights(weights.size());
        DeviceBuffer<ds41::quant::block_q8_K> device_q8k(nt);
        DeviceBuffer<float> generic_output(nt * rows);
        DeviceBuffer<float> typed_output(nt * rows);
        device_weights.upload(weights.data());
        device_q8k.upload(q8_input.data());
        TensorInfo source;
        source.type = static_cast<uint32_t>(type);
        source.ne = {256, static_cast<int64_t>(rows), 1, 1};
        DeviceTensor descriptor;
        descriptor.source = &source;
        descriptor.data = device_weights.data();
        descriptor.ne = source.ne;
        descriptor.row_bytes = ds41::quant::block_bytes(type);
        descriptor.nbytes = weights.size();
        require(ds41::launch_gemv_q8_K(descriptor, reinterpret_cast<const float *>(device_q8k.data()), device_q8k.data(),
                                       generic_output.data(), nt, stream, false),
                "generic q8_K typed-gemv launch failed");
        require(ds41::launch_gemv_q8_K(descriptor, reinterpret_cast<const float *>(device_q8k.data()), device_q8k.data(),
                                       typed_output.data(), nt, stream, true),
                "specialized q8_K typed-gemv launch failed");
        require_cuda(cudaStreamSynchronize(stream), "q8_K typed gemv sync failed");
        std::vector<float> generic(nt * rows);
        std::vector<float> typed(nt * rows);
        generic_output.download(generic.data());
        typed_output.download(typed.data());
        double maximum = 0.0;
        for (size_t i = 0; i < generic.size(); ++i) {
            maximum = std::max(maximum, std::fabs(double(generic[i]) - double(typed[i])));
        }
        std::printf("[typed-gemv-q8k] type=%u max_abs=%.9g\n", static_cast<uint32_t>(type), maximum);
        require(maximum <= 1e-3, "typed q8_K GEMV parity mismatch");
    }
    const std::array<QuantType, 3> q81_types = {
        QuantType::Q6_K, QuantType::Q5_K, QuantType::Q8_0};
    for (QuantType type : q81_types) {
        const size_t rows = 4;
        const size_t blocks_per_row = 256 / ds41::quant::traits(type).block_size;
        std::vector<uint8_t> weights(rows * ds41::quant::block_bytes(type) * blocks_per_row);
        for (size_t i = 0; i < weights.size(); ++i) {
            weights[i] = static_cast<uint8_t>((i * 37 + 5) & 0xff);
        }
        auto q8k_input = make_cpu_inputs(nt * 8);
        std::vector<ds41::quant::block_q8_1> q8_input(nt * 8);
        for (size_t i = 0; i < q8_input.size(); ++i) {
            q8_input[i].d = q8k_input[i].d;
            q8_input[i].s = 0;
            std::memcpy(q8_input[i].qs, q8k_input[i].qs, 32);
        }
        DeviceBuffer<uint8_t> device_weights(weights.size());
        DeviceBuffer<ds41::quant::block_q8_1> device_q81(nt * 8);
        DeviceBuffer<float> generic_output(nt * rows);
        DeviceBuffer<float> typed_output(nt * rows);
        device_weights.upload(weights.data());
        device_q81.upload(q8_input.data());
        TensorInfo source;
        source.type = static_cast<uint32_t>(type);
        source.ne = {256, static_cast<int64_t>(rows), 1, 1};
        DeviceTensor descriptor;
        descriptor.source = &source;
        descriptor.data = device_weights.data();
        descriptor.ne = source.ne;
        descriptor.row_bytes = ds41::quant::block_bytes(type) * blocks_per_row;
        descriptor.nbytes = weights.size();
        require(ds41::launch_gemv_q8_1(descriptor, reinterpret_cast<const float *>(device_q81.data()), device_q81.data(),
                                       generic_output.data(), nt, stream, false),
                "generic q8_1 typed-gemv launch failed");
        require(ds41::launch_gemv_q8_1(descriptor, reinterpret_cast<const float *>(device_q81.data()), device_q81.data(),
                                       typed_output.data(), nt, stream, true),
                "specialized q8_1 typed-gemv launch failed");
        require_cuda(cudaStreamSynchronize(stream), "q8_1 typed gemv sync failed");
        std::vector<float> generic(nt * rows);
        std::vector<float> typed(nt * rows);
        generic_output.download(generic.data());
        typed_output.download(typed.data());
        double maximum = 0.0;
        for (size_t i = 0; i < generic.size(); ++i) {
            maximum = std::max(maximum, std::fabs(double(generic[i]) - double(typed[i])));
        }
        std::printf("[typed-gemv-q81] type=%u max_abs=%.9g\n", static_cast<uint32_t>(type), maximum);
        require(maximum <= 1e-3, "typed q8_1 GEMV parity mismatch");
    }
    require_cuda(cudaStreamDestroy(stream), "typed gemv stream destroy failed");
}


void test_mmvq_dense_parity() {
    using ds41::quant::QuantType;
    using ds41::mmvq_dense::launch_mmvq_typed;
    cudaStream_t stream = nullptr;
    require_cuda(cudaStreamCreate(&stream), "mmvq parity stream create failed");
    const std::array<QuantType, 3> types = {
        QuantType::Q6_K, QuantType::Q5_K, QuantType::Q8_0};
    for (QuantType type : types) {
        const auto traits = ds41::quant::traits(type);
        const size_t block_size = traits.block_size;
        const size_t block_bytes = traits.block_bytes;
        const std::array<uint32_t, 3> nts = {1u, 2u, 4u};
        const std::array<size_t, 2> row_counts = {1u, 9u};
        for (uint32_t nt : nts) {
            for (size_t per_row_blocks : {1u, 2u}) {
                const size_t n = block_size * per_row_blocks;
                for (size_t rows : row_counts) {
                    std::vector<uint8_t> weights(rows * per_row_blocks * block_bytes);
                    for (size_t i = 0; i < weights.size(); ++i) {
                        weights[i] = static_cast<uint8_t>((i * 37 + 5) & 0xff);
                    }
                    const uint16_t scale = 0x2400;
                    for (size_t b = 0; b < rows * per_row_blocks; ++b) {
                        uint8_t * block = weights.data() + b * block_bytes;
                        *reinterpret_cast<uint16_t *>(block) = scale;
                        if (type == QuantType::Q5_K) {
                            *reinterpret_cast<uint16_t *>(block + 2) = scale;
                        }
                        if (type == QuantType::Q6_K) {
                            *reinterpret_cast<uint16_t *>(block + 208) = scale;
                        }
                    }
                    const size_t blocks32 = n / 32;
                    std::vector<ds41::quant::block_q8_1> q81(nt * blocks32);
                    for (size_t t = 0; t < nt; ++t) {
                        for (size_t b = 0; b < blocks32; ++b) {
                            auto & block = q81[t * blocks32 + b];
                            block.d = __half_as_ushort(__float2half(0.25f));
                            block.s = 0;
                            for (size_t i = 0; i < 32; ++i) {
                                block.qs[i] = static_cast<int8_t>((i * 29 + b * 7) % 255 - 127);
                            }
                        }
                    }
                    DeviceBuffer<uint8_t> d_weights(weights.size());
                    DeviceBuffer<ds41::quant::block_q8_1> d_q81(q81.size());
                    DeviceBuffer<float> old_output(nt * rows);
                    DeviceBuffer<float> mmvq_output(nt * rows);
                    d_weights.upload(weights.data());
                    d_q81.upload(q81.data());
                    TensorInfo source;
                    source.type = static_cast<uint32_t>(type);
                    source.ne = {static_cast<int64_t>(n), static_cast<int64_t>(rows), 1, 1};
                    DeviceTensor descriptor;
                    descriptor.source = &source;
                    descriptor.data = d_weights.data();
                    descriptor.ne = source.ne;
                    descriptor.row_bytes = block_bytes * per_row_blocks;
                    descriptor.nbytes = weights.size();
                    require(ds41::launch_gemv_q8_1(descriptor, reinterpret_cast<const float *>(d_q81.data()), d_q81.data(),
                                                   old_output.data(), nt, stream, false),
                            "old generic q8_1 launch failed");
                    bool launched = false;
                    if (type == QuantType::Q6_K) {
                        launched = launch_mmvq_typed<QuantType::Q6_K>(
                            d_weights.data(), descriptor.row_bytes, d_q81.data(),
                            mmvq_output.data(), n, rows, nt, stream);
                    } else if (type == QuantType::Q5_K) {
                        launched = launch_mmvq_typed<QuantType::Q5_K>(
                            d_weights.data(), descriptor.row_bytes, d_q81.data(),
                            mmvq_output.data(), n, rows, nt, stream);
                    } else {
                        launched = launch_mmvq_typed<QuantType::Q8_0>(
                            d_weights.data(), descriptor.row_bytes, d_q81.data(),
                            mmvq_output.data(), n, rows, nt, stream);
                    }
                    require(launched, "mmvq launch failed");
                    require_cuda(cudaStreamSynchronize(stream), "mmvq parity sync failed");
                    std::vector<float> old_vals(nt * rows);
                    std::vector<float> mmvq_vals(nt * rows);
                    old_output.download(old_vals.data());
                    mmvq_output.download(mmvq_vals.data());
                    double maximum = 0.0;
                    for (size_t i = 0; i < old_vals.size(); ++i) {
                        maximum = std::max(maximum,
                                           std::fabs(double(old_vals[i]) - double(mmvq_vals[i])));
                    }
                    std::printf("[mmvq] type=%u nt=%u n=%zu rows=%zu max_abs=%.9g\n",
                                static_cast<uint32_t>(type), nt, n, rows, maximum);
                    require(maximum <= 1e-3, "MMVQ parity mismatch");
                }
            }
        }
    }
    require_cuda(cudaStreamDestroy(stream), "mmvq parity stream destroy failed");
}

void test_gemv_f32_warp() {
    using ds41::quant::QuantType;
    constexpr size_t n_input = 512;
    constexpr size_t n_output = 37;
    constexpr uint32_t nt = 2;
    std::vector<float> weights(n_input * n_output);
    for (size_t i = 0; i < weights.size(); ++i) {
        weights[i] = std::sin(static_cast<float>(i) * 0.017f) * 0.75f;
    }
    std::vector<float> input(nt * n_input);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = std::cos(static_cast<float>(i) * 0.011f) * 0.5f;
    }
    DeviceBuffer<float> d_weights(weights.size());
    DeviceBuffer<float> d_input(input.size());
    DeviceBuffer<float> d_generic(nt * n_output);
    DeviceBuffer<float> d_warp(nt * n_output);
    d_weights.upload(weights.data());
    d_input.upload(input.data());
    TensorInfo source;
    source.type = static_cast<uint32_t>(QuantType::F32);
    source.ne = {static_cast<int64_t>(n_input), static_cast<int64_t>(n_output), 1, 1};
    DeviceTensor descriptor;
    descriptor.source = &source;
    descriptor.data = reinterpret_cast<uint8_t *>(d_weights.data());
    descriptor.ne = source.ne;
    descriptor.row_bytes = n_input * sizeof(float);
    descriptor.nbytes = weights.size() * sizeof(float);
    cudaStream_t stream = nullptr;
    require_cuda(cudaStreamCreate(&stream), "f32 gemv stream create failed");
    require(ds41::launch_gemv(descriptor, d_input.data(), d_generic.data(),
                              nt, stream, false), "generic f32 gemv launch failed");
    require(ds41::launch_gemv(descriptor, d_input.data(), d_warp.data(),
                              nt, stream, true), "warp f32 gemv launch failed");
    require_cuda(cudaStreamSynchronize(stream), "f32 gemv sync failed");
    std::vector<float> generic(nt * n_output);
    std::vector<float> warp(nt * n_output);
    d_generic.download(generic.data());
    d_warp.download(warp.data());
    double maximum = 0.0;
    for (size_t i = 0; i < generic.size(); ++i) {
        maximum = std::max(maximum, std::fabs(double(generic[i]) - double(warp[i])));
    }
    std::printf("[gemv-f32-warp] nt=%u rows=%zu max_abs=%.9g\n", nt, n_output, maximum);
    require(maximum <= 1e-3, "F32 warp GEMV parity mismatch");
    require_cuda(cudaStreamDestroy(stream), "f32 gemv stream destroy failed");
}

void test_gemv_and_mailbox() {
    constexpr size_t blocks = 1;
    constexpr size_t rows = 2;
    constexpr uint32_t nt = 2;
    auto iq1 = make_cpu_weights(ds41::quant::QuantType::IQ1_S, rows * blocks);
    auto iq2 = make_cpu_weights(ds41::quant::QuantType::IQ2_S, rows * blocks);
    auto input = make_cpu_inputs(nt * blocks);
    DeviceBuffer<uint8_t> d_iq1(iq1.size());
    DeviceBuffer<uint8_t> d_iq2(iq2.size());
    DeviceBuffer<float> d_input(nt * 256);
    DeviceBuffer<float> d_output(nt * rows);
    d_iq1.upload(iq1.data());
    d_iq2.upload(iq2.data());
    std::vector<float> input_float(nt * 256);
    for (size_t token = 0; token < nt; ++token) {
        for (size_t i = 0; i < 256; ++i) input_float[token * 256 + i] = input[token].qs[i] * input[token].d;
    }
    d_input.upload(input_float.data());
    cudaStream_t stream = nullptr;
    require_cuda(cudaStreamCreate(&stream), "stream create failed");
    auto run_gemv = [&](const std::vector<uint8_t> & weights, DeviceBuffer<uint8_t> & device_weights,
                        ds41::quant::QuantType type, const char * label) {
        TensorInfo source;
        source.type = static_cast<uint32_t>(type);
        source.ne = {256, static_cast<int64_t>(rows), 1, 1};
        DeviceTensor descriptor;
        descriptor.source = &source;
        descriptor.data = reinterpret_cast<uint8_t *>(device_weights.data());
        descriptor.ne = source.ne;
        descriptor.row_bytes = ds41::quant::block_bytes(type);
        descriptor.nbytes = weights.size();
        require(ds41::launch_gemv(descriptor, d_input.data(), d_output.data(), nt, stream),
                std::string(label) + " launch failed");
        require_cuda(cudaStreamSynchronize(stream), "gemv sync failed");
        std::vector<float> actual(nt * rows);
        d_output.download(actual.data());
        for (size_t token = 0; token < nt; ++token) {
            for (size_t row = 0; row < rows; ++row) {
                const float expected = ref_cpu_dot(type, weights.data() + row * blocks * ds41::quant::block_bytes(type),
                                                   input.data() + token * blocks, blocks);
                require_close(actual[token * rows + row], expected, std::string(label) + " mismatch");
            }
        }
    };
    run_gemv(iq1, d_iq1, ds41::quant::QuantType::IQ1_S, "IQ1_S GEMV");
    run_gemv(iq2, d_iq2, ds41::quant::QuantType::IQ2_S, "IQ2_S GEMV");

    std::vector<uint8_t> q6(rows * sizeof(ds41::quant::block_q6_K));
    for (size_t i = 0; i < q6.size(); ++i) q6[i] = static_cast<uint8_t>((i * 29 + 7) & 0xff);
    for (size_t block = 0; block < rows; ++block) {
        const uint16_t d = 0x3000;
        std::memcpy(q6.data() + block * sizeof(ds41::quant::block_q6_K) + 208,
                    &d, sizeof(d));
    }
    DeviceBuffer<uint8_t> d_q6(q6.size());
    d_q6.upload(q6.data());
    TensorInfo q6_source;
    q6_source.type = static_cast<uint32_t>(ds41::quant::QuantType::Q6_K);
    q6_source.ne = {256, static_cast<int64_t>(rows), 1, 1};
    DeviceTensor q6_descriptor;
    q6_descriptor.source = &q6_source;
    q6_descriptor.data = reinterpret_cast<uint8_t *>(d_q6.data());
    q6_descriptor.ne = q6_source.ne;
    q6_descriptor.row_bytes = sizeof(ds41::quant::block_q6_K);
    q6_descriptor.nbytes = q6.size();
    DeviceBuffer<ds41::quant::block_q8_1> d_q6_q8(nt * 8);
    require(ds41::launch_quantize_q8_1(d_input.data(), d_q6_q8.data(), 256, nt, stream) &&
                ds41::launch_gemv_q8_1(q6_descriptor, d_input.data(), d_q6_q8.data(),
                                       d_output.data(), nt, stream),
            "Q6_K quantized GEMV launch failed");
    require_cuda(cudaStreamSynchronize(stream), "Q6_K GEMV sync failed");
    std::vector<ds41::quant::block_q8_1> q6_q8_host(nt * 8);
    d_q6_q8.download(q6_q8_host.data());
    std::vector<float> q6_actual(nt * rows);
    d_output.download(q6_actual.data());
    for (size_t token = 0; token < nt; ++token) {
        for (size_t row = 0; row < rows; ++row) {
            const auto * block = reinterpret_cast<const ds41::quant::block_q6_K *>(
                q6.data() + row * sizeof(ds41::quant::block_q6_K));
            const float d = test_half_to_float(block->d);
            float expected = 0.0f;
            std::array<float, 8> q8_scale{};
            for (size_t sub = 0; sub < 8; ++sub) {
                float amax = 0.0f;
                for (size_t j = 0; j < 32; ++j) {
                    amax = std::max(amax, std::fabs(input_float[token * 256 + sub * 32 + j]));
                }
                q8_scale[sub] = amax / 127.0f;
            }
            for (size_t k = 0; k < 256; ++k) {
                const size_t group = k / 128;
                const size_t lane = k % 128;
                const size_t section = lane / 32;
                const size_t l = lane % 32;
                const uint8_t packed = block->ql[group * 64 + (section % 2) * 32 + l];
                const uint8_t low = section < 2 ? packed & 0xf : packed >> 4;
                const uint8_t high = (block->qh[group * 32 + l] >> (2 * section)) & 3;
                const int value = static_cast<int>(low | (high << 4)) - 32;
                const float scale = q8_scale[k / 32];
                const int q = scale == 0.0f ? 0
                    : static_cast<int>(std::round(input_float[token * 256 + k] / scale));
                expected += d * block->scales[group * 8 + section * 2 + l / 16] * value *
                            q * scale;
            }
            require(std::fabs(q6_actual[token * rows + row] - expected) <=
                        1e-4f * std::max(1.0f, std::fabs(expected)),
                    "Q6_K GEMV mismatch");
        }
    }

    DeviceBuffer<uint64_t> d_request(1);
    DeviceBuffer<uint64_t> d_done(1);
    DeviceBuffer<int32_t> d_timeout(1);
    uint64_t request = 0;
    uint64_t done = 0;
    int32_t timeout = 0;
    ds41::launch_cpu_dispatch(d_request.data(), 42, stream);
    ds41::launch_cpu_combine(d_done.data(), 42, d_timeout.data(), 1000000, stream);
    require_cuda(cudaStreamSynchronize(stream), "mailbox sync failed");
    d_request.download(&request);
    d_timeout.download(&timeout);
    require(request == 42, "CPU mailbox dispatch failed");
    require(timeout > 0, "CPU mailbox timeout not propagated");
    done = 42;
    timeout = 0;
    d_done.upload(&done);
    d_timeout.upload(&timeout);
    ds41::launch_cpu_combine(d_done.data(), 42, d_timeout.data(), 1000000, stream);
    require_cuda(cudaStreamSynchronize(stream), "mailbox success sync failed");
    d_timeout.download(&timeout);
    require(timeout == 0, "CPU mailbox false timeout");
    require_cuda(cudaStreamDestroy(stream), "stream destroy failed");
}

void test_engram_and_attention() {
    std::vector<uint8_t> engram(4 * sizeof(ds41::quant::block_iq4_nl));
    for (size_t block = 0; block < 4; ++block) {
        auto * q = reinterpret_cast<ds41::quant::block_iq4_nl *>(engram.data() + block * sizeof(ds41::quant::block_iq4_nl));
        q->d = static_cast<uint16_t>(0x3000 + block * 0x100);
        for (size_t i = 0; i < 16; ++i) q->qs[i] = static_cast<uint8_t>(i * 17 + block);
    }
    std::array<int32_t, 2> ids = {0, 1};
    std::array<float, 128> host_rows{};
    DeviceBuffer<float> device_rows(128);
    cudaStream_t stream = nullptr;
    require_cuda(cudaStreamCreate(&stream), "stream create failed");
    require(ds41::launch_engram_gather(engram.data(), ids.data(), host_rows.data(), 2, 64,
                                       device_rows.data(), stream), "Engram gather launch failed");
    require_cuda(cudaStreamSynchronize(stream), "Engram gather sync failed");
    for (size_t row = 0; row < 2; ++row) {
        for (size_t block = 0; block < 2; ++block) {
            const auto * q = reinterpret_cast<const ds41::quant::block_iq4_nl *>(
                engram.data() + (row * 2 + block) * 18);
            for (size_t i = 0; i < 16; ++i) {
                const float low = test_half_to_float(q->d) * ds41::quant::kvalues_iq4nl[q->qs[i] & 0xf];
                const float high = test_half_to_float(q->d) * ds41::quant::kvalues_iq4nl[q->qs[i] >> 4];
                require_close(host_rows[row * 64 + block * 32 + i], low, "Engram low nibble mismatch");
                require_close(host_rows[row * 64 + block * 32 + 16 + i], high, "Engram high nibble mismatch");
            }
        }
    }

    constexpr size_t n_comp = 4;
    constexpr uint32_t nt = 2;
    constexpr size_t heads = 32;
    constexpr size_t index_dim = 128;
    std::vector<float> iq(nt * heads * index_dim);
    std::vector<__half> ik(n_comp * 640);
    std::vector<float> iw(nt * heads);
    std::vector<float> mask(n_comp * nt, 0.0f);
    for (size_t i = 0; i < iq.size(); ++i) iq[i] = std::sin(static_cast<float>(i) * 0.03f);
    for (size_t i = 0; i < ik.size(); ++i) ik[i] = __float2half(std::cos(static_cast<float>(i) * 0.02f));
    for (size_t i = 0; i < iw.size(); ++i) iw[i] = 0.1f + static_cast<float>(i % 7) * 0.01f;
    mask[3] = -std::numeric_limits<float>::infinity();
    DeviceBuffer<float> d_iq(iq.size());
    DeviceBuffer<__half> d_ik(ik.size());
    DeviceBuffer<float> d_iw(iw.size());
    DeviceBuffer<float> d_mask(mask.size());
    DeviceBuffer<float> d_score(n_comp * nt);
    d_iq.upload(iq.data());
    d_ik.upload(ik.data());
    d_iw.upload(iw.data());
    d_mask.upload(mask.data());
    require(ds41::launch_indexer_score(d_iq.data(), d_ik.data(), d_iw.data(), d_mask.data(),
                                       d_score.data(), n_comp, nt, stream), "indexer launch failed");
    require_cuda(cudaStreamSynchronize(stream), "indexer sync failed");
    std::vector<float> score(n_comp * nt);
    d_score.download(score.data());
    for (size_t token = 0; token < nt; ++token) {
        for (size_t comp = 0; comp < n_comp; ++comp) {
            float expected = mask[comp * nt + token];
            for (size_t head = 0; head < heads; ++head) {
                float dot = 0.0f;
                for (size_t dim = 0; dim < index_dim; ++dim) {
                    dot += iq[(token * heads + head) * index_dim + dim] * __half2float(ik[comp * 640 + 512 + dim]);
                }
                expected += std::max(0.0f, dot) * iw[token * heads + head];
            }
            require_close(score[comp * nt + token], expected, "indexer score mismatch");
        }
    }

    constexpr uint32_t n_comp_candidate = 32;
    std::vector<float> candidate_score(n_comp_candidate);
    for (size_t i = 0; i < candidate_score.size(); ++i) candidate_score[i] = static_cast<float>(i);
    DeviceBuffer<float> d_candidate_score(candidate_score.size());
    DeviceBuffer<int64_t> d_candidate_positions(1);
    DeviceBuffer<int32_t> d_candidate_ids(4);
    DeviceBuffer<uint8_t> d_candidate_mask(4);
    d_candidate_score.upload(candidate_score.data());
    const int64_t candidate_position = 31;
    d_candidate_positions.upload(&candidate_position);
    require(ds41::launch_candidate_blocks(d_candidate_score.data(), d_candidate_positions.data(),
                                          1, n_comp_candidate, 8, 4,
                                          d_candidate_ids.data(), d_candidate_mask.data(), 1, stream),
            "candidate launch failed");
    require_cuda(cudaStreamSynchronize(stream), "candidate sync failed");
    std::array<int32_t, 4> candidate_ids{};
    std::array<uint8_t, 4> candidate_mask{};
    d_candidate_ids.download(candidate_ids.data());
    d_candidate_mask.download(candidate_mask.data());
    for (size_t i = 0; i < candidate_ids.size(); ++i) {
        require(candidate_ids[i] >= 0 && candidate_ids[i] < 4, "candidate ID out of range");
        require(candidate_mask[candidate_ids[i]] == 1, "candidate mask missing");
    }
    require(candidate_mask[3] == 1, "newest candidate block not pinned");

    DeviceBuffer<int32_t> d_topk(8);
    require(ds41::launch_topk_rows(d_candidate_score.data(), nullptr, n_comp_candidate, 8,
                                   8, d_topk.data(), 1, stream), "top-k launch failed");
    require_cuda(cudaStreamSynchronize(stream), "top-k sync failed");
    std::array<int32_t, 8> topk{};
    d_topk.download(topk.data());
    for (size_t i = 0; i < topk.size(); ++i) {
        require(topk[i] == static_cast<int32_t>(24 + i), "top-k ID mismatch");
    }

    std::vector<__half> compressed(4 * 640);
    for (size_t row = 0; row < 4; ++row) {
        for (size_t dim = 0; dim < 640; ++dim) {
            compressed[row * 640 + dim] = __float2half(static_cast<float>(row * 1000 + dim) / 1024.0f);
        }
    }
    std::array<int32_t, 4> gather_ids = {0, 1, 2, 3};
    DeviceBuffer<__half> d_compressed(compressed.size());
    DeviceBuffer<int32_t> d_gather_ids(gather_ids.size());
    DeviceBuffer<float> d_selected(nt * 2 * 512);
    d_compressed.upload(compressed.data());
    d_gather_ids.upload(gather_ids.data());
    require(ds41::launch_gather_compressed_k(d_compressed.data(), d_gather_ids.data(),
                                             d_selected.data(), 4, nt, 2, stream),
            "compressed K gather launch failed");
    require_cuda(cudaStreamSynchronize(stream), "compressed K gather sync failed");
    std::vector<float> selected(nt * 2 * 512);
    d_selected.download(selected.data());
    for (size_t token = 0; token < nt; ++token) {
        for (size_t k = 0; k < 2; ++k) {
            const size_t id = gather_ids[k * nt + token];
            for (size_t dim = 0; dim < 512; ++dim) {
                require_close(selected[(token * 2 + k) * 512 + dim],
                              __half2float(compressed[id * 640 + dim]), "compressed K mismatch");
            }
        }
    }
    require(selected[0] != selected[2 * 512], "query-specific K was shared");

    constexpr uint32_t attention_heads = 2;
    constexpr uint32_t n_kv = 3;
    std::vector<float> q(nt * attention_heads * 512);
    std::vector<__half> k(nt * n_kv * 512);
    std::vector<float> attention_mask(n_kv * nt, 0.0f);
    std::vector<float> sinks = {0.25f, -0.5f};
    for (size_t i = 0; i < q.size(); ++i) q[i] = std::sin(static_cast<float>(i) * 0.01f) * 0.1f;
    for (size_t i = 0; i < k.size(); ++i) k[i] = __float2half(std::cos(static_cast<float>(i) * 0.013f) * 0.1f);
    attention_mask[2] = -std::numeric_limits<float>::infinity();
    DeviceBuffer<float> d_q(q.size());
    DeviceBuffer<__half> d_k(k.size());
    DeviceBuffer<float> d_attention_mask(attention_mask.size());
    DeviceBuffer<float> d_sinks(sinks.size());
    DeviceBuffer<float> d_attention(q.size());
    d_q.upload(q.data());
    d_k.upload(k.data());
    d_attention_mask.upload(attention_mask.data());
    d_sinks.upload(sinks.data());
    require(ds41::launch_flash_attention(d_q.data(), d_k.data(), d_attention_mask.data(),
                                         d_sinks.data(), d_attention.data(), attention_heads,
                                         n_kv, nt, stream), "attention launch failed");
    require_cuda(cudaStreamSynchronize(stream), "attention sync failed");
    std::vector<float> attention(q.size());
    d_attention.download(attention.data());
    const float scale = 1.0f / std::sqrt(512.0f);
    for (size_t token = 0; token < nt; ++token) {
        for (size_t head = 0; head < attention_heads; ++head) {
            std::array<float, 3> weights{};
            float maximum = -std::numeric_limits<float>::infinity();
            for (size_t key = 0; key < n_kv; ++key) {
                float dot = 0.0f;
                for (size_t dim = 0; dim < 512; ++dim) {
                    dot += q[(token * attention_heads + head) * 512 + dim] *
                           __half2float(k[(token * n_kv + key) * 512 + dim]);
                }
                weights[key] = dot * scale + attention_mask[key * nt + token];
                maximum = std::max(maximum, weights[key]);
            }
            maximum = std::max(maximum, sinks[head]);
            float denominator = std::exp(sinks[head] - maximum);
            for (size_t key = 0; key < n_kv; ++key) {
                weights[key] = std::exp(weights[key] - maximum);
                denominator += weights[key];
            }
            for (size_t dim = 0; dim < 512; ++dim) {
                float expected = 0.0f;
                for (size_t key = 0; key < n_kv; ++key) {
                    expected += weights[key] * __half2float(k[(token * n_kv + key) * 512 + dim]);
                }
                expected /= denominator;
                require_close(attention[(token * attention_heads + head) * 512 + dim],
                              expected, "attention output mismatch");
            }
        }
    }
    require_cuda(cudaStreamDestroy(stream), "stream destroy failed");
}

void test_warp_gemv_all_types() {
    using ds41::quant::QuantType;
    const std::array<QuantType, 7> types = {
        QuantType::IQ1_S, QuantType::IQ2_XXS, QuantType::IQ2_XS, QuantType::IQ2_S,
        QuantType::Q6_K, QuantType::Q5_K, QuantType::Q8_0};
    constexpr size_t n = 512;
    constexpr size_t rows = 9;
    constexpr uint32_t nt = 4;
    cudaStream_t stream = nullptr;
    require_cuda(cudaStreamCreate(&stream), "warp gemv stream create failed");
    const size_t q8k_blocks = nt * (n / 256);
    auto q8k_input = make_cpu_inputs(q8k_blocks);
    std::vector<ds41::quant::block_q8_1> q81_input(nt * (n / 32));
    for (uint32_t token = 0; token < nt; ++token) {
        for (size_t b = 0; b < n / 32; ++b) {
            const auto & source = q8k_input[token * (n / 256) + b / 8];
            auto & target = q81_input[token * (n / 32) + b];
            target.d = __half_as_ushort(__float2half(source.d));
            target.s = 0;
            std::memcpy(target.qs, source.qs + (b % 8) * 32, 32);
        }
    }
    DeviceBuffer<ds41::quant::block_q8_K> d_q8k(q8k_blocks);
    DeviceBuffer<ds41::quant::block_q8_1> d_q81(q81_input.size());
    d_q8k.upload(q8k_input.data());
    d_q81.upload(q81_input.data());
    for (QuantType type : types) {
        const auto traits = ds41::quant::traits(type);
        const size_t per_row_blocks = n / traits.block_size;
        const size_t block_bytes = ds41::quant::block_bytes(type);
        std::vector<uint8_t> weights(rows * per_row_blocks * block_bytes);
        if (traits.block_size == 256) {
            weights = make_cpu_weights(type, rows * per_row_blocks);
        } else {
            for (size_t i = 0; i < weights.size(); ++i) {
                weights[i] = static_cast<uint8_t>((i * 37 + 5) & 0xff);
            }
            for (size_t b = 0; b < rows * per_row_blocks; ++b) {
                uint8_t * block = weights.data() + b * block_bytes;
                *reinterpret_cast<uint16_t *>(block) = 0x2400;
                if (type == QuantType::Q5_K) {
                    *reinterpret_cast<uint16_t *>(block + 2) = 0x2400;
                }
                if (type == QuantType::Q6_K) {
                    *reinterpret_cast<uint16_t *>(block + 208) = 0x2400;
                }
            }
        }
        DeviceBuffer<uint8_t> d_weights(weights.size());
        DeviceBuffer<float> generic_output(nt * rows);
        DeviceBuffer<float> warp_output(nt * rows);
        d_weights.upload(weights.data());
        TensorInfo source;
        source.type = static_cast<uint32_t>(type);
        source.ne = {static_cast<int64_t>(n), static_cast<int64_t>(rows), 1, 1};
        DeviceTensor descriptor;
        descriptor.source = &source;
        descriptor.data = d_weights.data();
        descriptor.ne = source.ne;
        descriptor.row_bytes = ds41::quant::block_bytes(type) * per_row_blocks;
        descriptor.nbytes = weights.size();
        if (traits.block_size == 256) {
            require(ds41::launch_gemv_q8_K(descriptor, reinterpret_cast<const float *>(d_q8k.data()),
                                           d_q8k.data(), generic_output.data(), nt, stream, false),
                    "warp gemv generic q8_K launch failed");
            require(ds41::launch_gemv_q8_K(descriptor, reinterpret_cast<const float *>(d_q8k.data()),
                                           d_q8k.data(), warp_output.data(), nt, stream, true),
                    "warp gemv q8_K launch failed");
        } else {
            require(ds41::launch_gemv_q8_1(descriptor, reinterpret_cast<const float *>(d_q81.data()),
                                           d_q81.data(), generic_output.data(), nt, stream, false),
                    "warp gemv generic q8_1 launch failed");
            require(ds41::launch_gemv_q8_1(descriptor, reinterpret_cast<const float *>(d_q81.data()),
                                           d_q81.data(), warp_output.data(), nt, stream, true),
                    "warp gemv q8_1 launch failed");
        }
        require_cuda(cudaStreamSynchronize(stream), "warp gemv sync failed");
        std::vector<float> generic(nt * rows);
        std::vector<float> warp(nt * rows);
        generic_output.download(generic.data());
        warp_output.download(warp.data());
        double maximum = 0.0;
        for (size_t i = 0; i < generic.size(); ++i) {
            maximum = std::max(maximum, std::fabs(double(generic[i]) - double(warp[i])));
        }
        std::printf("[warp-gemv] type=%u max_abs=%.9g\n", static_cast<uint32_t>(type), maximum);
        require(maximum <= 1e-3, "warp GEMV parity mismatch");
    }
    require_cuda(cudaStreamDestroy(stream), "warp gemv stream destroy failed");
}

void test_hc_fast_parity() {
    // 実モデルと同じ形: 4 stream x 5120 = 20480 次元、24 行。
    constexpr size_t stream_dim = 5120;
    constexpr size_t mix_dim = 4 * stream_dim;
    constexpr uint32_t nt = 4;
    std::vector<float> input(nt * mix_dim);
    std::vector<float> weight(24 * mix_dim);
    std::vector<float> scale = {0.7f, 1.1f, 0.9f};
    std::vector<float> base(24);
    for (size_t i = 0; i < input.size(); ++i) input[i] = std::sin(static_cast<float>(i) * 0.013f);
    for (size_t i = 0; i < weight.size(); ++i) weight[i] = std::cos(static_cast<float>(i) * 0.007f);
    for (size_t i = 0; i < base.size(); ++i) base[i] = static_cast<float>(i) * 0.01f;
    DeviceBuffer<float> d_input(input.size());
    DeviceBuffer<float> d_weight(weight.size());
    DeviceBuffer<float> d_scale(scale.size());
    DeviceBuffer<float> d_base(base.size());
    DeviceBuffer<float> d_mixes(24 * nt);
    d_input.upload(input.data());
    d_weight.upload(weight.data());
    d_scale.upload(scale.data());
    d_base.upload(base.data());
    TensorInfo source;
    source.type = 0;
    source.ne = {static_cast<int64_t>(mix_dim), 24, 1, 1};
    DeviceTensor descriptor;
    descriptor.source = &source;
    descriptor.data = reinterpret_cast<uint8_t *>(d_weight.data());
    descriptor.ne = source.ne;
    descriptor.row_bytes = mix_dim * sizeof(float);
    descriptor.nbytes = weight.size() * sizeof(float);
    cudaStream_t stream = nullptr;
    require_cuda(cudaStreamCreate(&stream), "hc fast stream create failed");
    require(ds41::launch_hc_mixes(d_input.data(), descriptor, d_scale.data(), d_base.data(),
                                  d_mixes.data(), nt, stream), "hc fast mixes launch failed");
    require_cuda(cudaStreamSynchronize(stream), "hc fast sync failed");
    std::vector<float> mixes(24 * nt);
    d_mixes.download(mixes.data());
    // 参照は旧 CUDA カーネルと同じ FP32 順序 (スレッド t が i=t,t+256,... を
    // 蓄積し offset=128..1 の木で結合) で計算する。単純な double 合計は 20480
    // 要素では FP32 ツリー和と 1e-5 を超えて異なる。FMA 縮約の ON/OFF 両方の
    // ビルドで検証できるよう、fma 版と非 fma 版の小さい方を誤差とする。
    double mixes_max = 0.0;
    std::array<float, 256> partial_fma{};
    std::array<float, 256> partial_plain{};
    for (uint32_t token = 0; token < nt; ++token) {
        for (size_t row = 0; row < 24; ++row) {
            for (size_t t = 0; t < 256; ++t) {
                float sum_fma = 0.0f;
                float sum_plain = 0.0f;
                for (size_t i = t; i < mix_dim; i += 256) {
                    const float w = weight[row * mix_dim + i];
                    const float x = input[token * mix_dim + i];
                    sum_fma = std::fma(w, x, sum_fma);
                    const volatile float product = w * x;
                    sum_plain += product;
                }
                partial_fma[t] = sum_fma;
                partial_plain[t] = sum_plain;
            }
            for (size_t offset = 128; offset > 0; offset >>= 1) {
                for (size_t t = 0; t < offset; ++t) {
                    partial_fma[t] += partial_fma[t + offset];
                    partial_plain[t] += partial_plain[t + offset];
                }
            }
            const double actual = mixes[token * 24 + row];
            mixes_max = std::max(mixes_max,
                std::min(std::fabs(actual - double(partial_fma[0])),
                         std::fabs(actual - double(partial_plain[0]))));
        }
    }
    std::printf("[hc-fast] mixes n=%zu rows=24 nt=%u max_abs=%.9g\n",
                mix_dim, nt, mixes_max);
    require(mixes_max <= 1e-5, "hc fast mixes mismatch");
    std::vector<float> pre(4 * nt);
    std::vector<float> post(4 * nt);
    std::vector<float> comb(16 * nt);
    for (uint32_t token = 0; token < nt; ++token) {
        for (size_t stream_index = 0; stream_index < 4; ++stream_index) {
            pre[token * 4 + stream_index] =
                test_sigmoid(0.7f * static_cast<float>(token + stream_index) * 0.1f + base[stream_index]) + 1e-6f;
            post[token * 4 + stream_index] =
                2.0f * test_sigmoid(1.1f * static_cast<float>(token) * 0.1f + base[4 + stream_index]);
            for (size_t src = 0; src < 4; ++src) {
                comb[token * 16 + stream_index + 4 * src] =
                    (static_cast<float>(token) * 0.01f + static_cast<float>(stream_index + src) * 0.02f);
            }
        }
    }
    DeviceBuffer<float> d_pre(pre.size());
    DeviceBuffer<float> d_post(post.size());
    DeviceBuffer<float> d_comb(comb.size());
    DeviceBuffer<float> d_cur(stream_dim * nt);
    DeviceBuffer<float> d_out(stream_dim * 4 * nt);
    d_pre.upload(pre.data());
    d_post.upload(post.data());
    d_comb.upload(comb.data());
    require(ds41::launch_hc_pre(d_input.data(), d_pre.data(), d_cur.data(), stream_dim, nt, stream),
            "hc fast pre launch failed");
    require(ds41::launch_hc_post(d_cur.data(), d_input.data(), d_post.data(), d_comb.data(),
                                 d_out.data(), stream_dim, nt, stream), "hc fast post launch failed");
    require_cuda(cudaStreamSynchronize(stream), "hc fast sync 2 failed");
    std::vector<float> cur(stream_dim * nt);
    std::vector<float> out(stream_dim * 4 * nt);
    d_cur.download(cur.data());
    d_out.download(out.data());
    double pre_max = 0.0;
    double post_max = 0.0;
    for (uint32_t token = 0; token < nt; ++token) {
        for (size_t i = 0; i < stream_dim; ++i) {
            double expected = 0.0;
            for (size_t s = 0; s < 4; ++s) {
                expected += double(input[(token * 4 + s) * stream_dim + i]) * double(pre[token * 4 + s]);
            }
            pre_max = std::max(pre_max,
                               std::fabs(double(cur[token * stream_dim + i]) - expected));
            for (size_t dst = 0; dst < 4; ++dst) {
                double value = double(post[token * 4 + dst]) * double(cur[token * stream_dim + i]);
                for (size_t src = 0; src < 4; ++src) {
                    value += double(comb[token * 16 + dst + 4 * src]) *
                             double(input[(token * 4 + src) * stream_dim + i]);
                }
                post_max = std::max(post_max, std::fabs(
                    double(out[(token * 4 + dst) * stream_dim + i]) - value));
            }
        }
    }
    std::printf("[hc-fast] pre n=%zu nt=%u max_abs=%.9g\n", stream_dim, nt, pre_max);
    std::printf("[hc-fast] post n=%zu nt=%u max_abs=%.9g\n", stream_dim, nt, post_max);
    require(pre_max <= 1e-5 && post_max <= 1e-5, "hc fast pre/post mismatch");
    require_cuda(cudaStreamDestroy(stream), "hc fast stream destroy failed");
}

void test_flash_attention_fast_parity() {
    struct Case { uint32_t n_kv; uint32_t n_heads; uint32_t nt; };
    const std::array<Case, 6> cases = {{
        {256, 2, 1}, {256, 4, 4}, {768, 2, 1}, {768, 4, 4},
        {768, 32, 1}, {768, 32, 4}}}; // 最後の 2 つは実モデルと同じ形
    cudaStream_t stream = nullptr;
    require_cuda(cudaStreamCreate(&stream), "flash attention stream create failed");
    for (const Case & test : cases) {
        const uint32_t n_kv = test.n_kv;
        const uint32_t n_heads = test.n_heads;
        const uint32_t nt = test.nt;
        std::vector<float> q(size_t(nt) * n_heads * 512);
        std::vector<__half> k(size_t(nt) * n_kv * 512);
        std::vector<float> mask(size_t(n_kv) * nt, 0.0f);
        std::vector<float> sinks(n_heads);
        for (size_t i = 0; i < q.size(); ++i) q[i] = std::sin(float(i) * 0.011f) * 0.08f;
        for (size_t i = 0; i < k.size(); ++i) k[i] = __float2half(std::cos(float(i) * 0.017f) * 0.1f);
        for (size_t i = 0; i < sinks.size(); ++i) sinks[i] = 0.25f - 0.1f * float(i);
        if (n_kv > 3) {
            for (uint32_t token = 0; token < nt; ++token) {
                mask[1 * nt + token] = -std::numeric_limits<float>::infinity();
                mask[(n_kv - 1) * nt + token] = 0.05f;
            }
        }
        DeviceBuffer<float> d_q(q.size());
        DeviceBuffer<__half> d_k(k.size());
        DeviceBuffer<float> d_mask(mask.size());
        DeviceBuffer<float> d_sinks(sinks.size());
        DeviceBuffer<float> d_out(q.size());
        d_q.upload(q.data());
        d_k.upload(k.data());
        d_mask.upload(mask.data());
        d_sinks.upload(sinks.data());
        require(ds41::launch_flash_attention(d_q.data(), d_k.data(), d_mask.data(),
                                             d_sinks.data(), d_out.data(), n_heads, n_kv,
                                             nt, stream), "flash attention launch failed");
        require_cuda(cudaStreamSynchronize(stream), "flash attention sync failed");
        std::vector<float> actual(q.size());
        d_out.download(actual.data());
        const float scale = 1.0f / std::sqrt(512.0f);
        double maximum = 0.0;
        for (uint32_t token = 0; token < nt; ++token) {
            for (uint32_t head = 0; head < n_heads; ++head) {
                std::vector<float> weights(n_kv);
                float max_value = -std::numeric_limits<float>::infinity();
                for (uint32_t key = 0; key < n_kv; ++key) {
                    float dot = 0.0f;
                    for (size_t dim = 0; dim < 512; ++dim) {
                        dot += q[(token * n_heads + head) * 512 + dim] *
                               __half2float(k[(token * n_kv + key) * 512 + dim]);
                    }
                    weights[key] = dot * scale + mask[key * nt + token];
                    max_value = std::max(max_value, weights[key]);
                }
                max_value = std::max(max_value, sinks[head]);
                float denominator = std::exp(sinks[head] - max_value);
                for (uint32_t key = 0; key < n_kv; ++key) {
                    weights[key] = std::exp(weights[key] - max_value);
                    denominator += weights[key];
                }
                for (uint32_t key = 0; key < n_kv; ++key) weights[key] /= denominator;
                for (size_t dim = 0; dim < 512; ++dim) {
                    float expected = 0.0f;
                    for (uint32_t key = 0; key < n_kv; ++key) {
                        expected += weights[key] * __half2float(k[(token * n_kv + key) * 512 + dim]);
                    }
                    maximum = std::max(maximum, std::fabs(double(actual[(token * n_heads + head) * 512 + dim]) -
                                                          double(expected)));
                }
            }
        }
        std::printf("[flash-fast] n_kv=%u heads=%u nt=%u max_abs=%.9g\n",
                    n_kv, n_heads, nt, maximum);
        require(maximum <= 1e-5, "flash attention parity mismatch");
    }
    require_cuda(cudaStreamDestroy(stream), "flash attention stream destroy failed");
}

void test_moe_gpu_routed() {
    using ds41::quant::QuantType;
    constexpr QuantType type = QuantType::IQ1_S;
    constexpr size_t hidden = 5120;
    constexpr size_t ffn = 2304;
    constexpr uint32_t nt = 2;
    constexpr int rank = 0;
    constexpr size_t experts = 2;
    const size_t gate_blocks = ffn * (hidden / 256);
    const size_t down_blocks = hidden * (ffn / 256);
    const size_t matrix_bytes = gate_blocks * ds41::quant::block_bytes(type);
    const size_t down_bytes = down_blocks * ds41::quant::block_bytes(type);
    DeviceBuffer<uint8_t> d_gate(matrix_bytes * experts);
    DeviceBuffer<uint8_t> d_up(matrix_bytes * experts);
    DeviceBuffer<uint8_t> d_down(down_bytes * experts);
    for (size_t expert = 0; expert < experts; ++expert) {
        auto gate = make_cpu_weights(type, gate_blocks);
        auto up = make_cpu_weights(type, gate_blocks);
        auto down = make_cpu_weights(type, down_blocks);
        for (size_t i = 0; i < gate.size(); ++i) {
            if (i % 50 >= 2) gate[i] = static_cast<uint8_t>(gate[i] ^ (expert * 37 + 11));
            if (i % 50 >= 2) up[i] = static_cast<uint8_t>(up[i] ^ (expert * 53 + 7));
        }
        for (size_t i = 0; i < down.size(); ++i) {
            if (i % 50 >= 2) down[i] = static_cast<uint8_t>(down[i] ^ (expert * 29 + 3));
        }
        require_cuda(cudaMemcpy(d_gate.data() + expert * matrix_bytes, gate.data(),
                                matrix_bytes, cudaMemcpyHostToDevice), "moe gate upload failed");
        require_cuda(cudaMemcpy(d_up.data() + expert * matrix_bytes, up.data(),
                                matrix_bytes, cudaMemcpyHostToDevice), "moe up upload failed");
        require_cuda(cudaMemcpy(d_down.data() + expert * down_bytes, down.data(),
                                down_bytes, cudaMemcpyHostToDevice), "moe down upload failed");
    }
    const size_t gate_row_bytes = ds41::quant::quant_row_bytes(type, hidden);
    const size_t down_row_bytes = ds41::quant::quant_row_bytes(type, ffn);
    std::vector<ds41::ExpertDeviceEntry> host_table(experts);
    for (size_t expert = 0; expert < experts; ++expert) {
        host_table[expert].gate = d_gate.data() + expert * matrix_bytes;
        host_table[expert].up = d_up.data() + expert * matrix_bytes;
        host_table[expert].down = d_down.data() + expert * down_bytes;
        host_table[expert].gate_row_bytes = gate_row_bytes;
        host_table[expert].up_row_bytes = gate_row_bytes;
        host_table[expert].down_row_bytes = down_row_bytes;
        host_table[expert].gate_type = static_cast<uint8_t>(type);
        host_table[expert].up_type = static_cast<uint8_t>(type);
        host_table[expert].down_type = static_cast<uint8_t>(type);
        host_table[expert].owner_rank = static_cast<uint8_t>(rank);
    }
    DeviceBuffer<ds41::ExpertDeviceEntry> d_table(experts);
    d_table.upload(host_table.data());
    std::vector<int32_t> top_ids(nt * 6, -1);
    std::vector<float> top_weights(nt * 6, 0.0f);
    top_ids[0] = 0; top_ids[1] = 1; top_weights[0] = 0.6f; top_weights[1] = 0.4f;
    top_ids[6] = 1; top_ids[7] = 0; top_weights[6] = 0.3f; top_weights[7] = 0.7f;
    std::vector<float> hidden_host(nt * hidden);
    for (size_t i = 0; i < hidden_host.size(); ++i) {
        hidden_host[i] = std::sin(float(i) * 0.0031f) * 0.5f;
    }
    DeviceBuffer<int32_t> d_top_ids(top_ids.size());
    DeviceBuffer<float> d_top_weights(top_weights.size());
    DeviceBuffer<float> d_hidden(hidden_host.size());
    d_top_ids.upload(top_ids.data());
    d_top_weights.upload(top_weights.data());
    d_hidden.upload(hidden_host.data());
    const size_t q8k_blocks = hidden / 256;
    DeviceBuffer<ds41::quant::block_q8_K> d_q8k(nt * q8k_blocks);
    cudaStream_t stream = nullptr;
    require_cuda(cudaStreamCreate(&stream), "moe stream create failed");
    require(ds41::launch_quantize_q8_K(d_hidden.data(), d_q8k.data(), hidden, nt, stream),
            "moe q8_K quantize failed");
    DeviceBuffer<float> d_moe(nt * hidden);
    // 呼び出し側が用意する MoE 作業領域 (3 カーネル経路はこれ以外を確保しない)。
    DeviceBuffer<float> d_moe_act(nt * 6 * ffn);
    DeviceBuffer<ds41::quant::block_q8_K> d_moe_act_q8k(nt * 6 * (ffn / 256));
    auto run_routed = [&]() {
        require_cuda(cudaMemsetAsync(d_moe.data(), 0, nt * hidden * sizeof(float), stream),
                     "moe memset failed");
        require(ds41::launch_moe_gpu_routed(d_top_ids.data(), d_top_weights.data(),
                                            d_hidden.data(), d_q8k.data(), d_table.data(),
                                            d_moe.data(), d_moe_act.data(),
                                            d_moe_act_q8k.data(), nt, rank, stream),
                "moe gpu routed launch failed");
        require_cuda(cudaStreamSynchronize(stream), "moe sync failed");
        std::vector<float> out(nt * hidden);
        d_moe.download(out.data());
        return out;
    };
    std::vector<float> actual = run_routed();

    std::vector<float> expected(nt * hidden, 0.0f);
    TensorInfo gate_source;
    gate_source.type = static_cast<uint32_t>(type);
    gate_source.ne = {static_cast<int64_t>(hidden), static_cast<int64_t>(ffn), 1, 1};
    TensorInfo down_source;
    down_source.type = static_cast<uint32_t>(type);
    down_source.ne = {static_cast<int64_t>(ffn), static_cast<int64_t>(hidden), 1, 1};
    DeviceBuffer<float> d_ref_gate(nt * ffn);
    DeviceBuffer<float> d_ref_up(nt * ffn);
    DeviceBuffer<float> d_ref_act(nt * ffn);
    DeviceBuffer<ds41::quant::block_q8_K> d_ref_act_q8k(nt * (ffn / 256));
    DeviceBuffer<float> d_ref_down(nt * hidden);
    for (size_t expert = 0; expert < experts; ++expert) {
        DeviceTensor gate_desc;
        gate_desc.source = &gate_source;
        gate_desc.data = d_gate.data() + expert * matrix_bytes;
        gate_desc.ne = gate_source.ne;
        gate_desc.row_bytes = gate_row_bytes;
        gate_desc.nbytes = matrix_bytes;
        DeviceTensor up_desc = gate_desc;
        up_desc.data = d_up.data() + expert * matrix_bytes;
        DeviceTensor down_desc;
        down_desc.source = &down_source;
        down_desc.data = d_down.data() + expert * down_bytes;
        down_desc.ne = down_source.ne;
        down_desc.row_bytes = down_row_bytes;
        down_desc.nbytes = down_bytes;
        require(ds41::launch_gemv_q8_K(gate_desc, reinterpret_cast<const float *>(d_q8k.data()),
                                       d_q8k.data(), d_ref_gate.data(), nt, stream, true),
                "moe reference gate failed");
        require(ds41::launch_gemv_q8_K(up_desc, reinterpret_cast<const float *>(d_q8k.data()),
                                       d_q8k.data(), d_ref_up.data(), nt, stream, true),
                "moe reference up failed");
        require(ds41::launch_q2_swiglu(d_ref_gate.data(), d_ref_up.data(), d_ref_act.data(),
                                       nt * ffn, stream), "moe reference swiglu failed");
        require(ds41::launch_quantize_q8_K(d_ref_act.data(), d_ref_act_q8k.data(), ffn, nt, stream),
                "moe reference activation quantize failed");
        require(ds41::launch_gemv_q8_K(down_desc, reinterpret_cast<const float *>(d_ref_act_q8k.data()),
                                       d_ref_act_q8k.data(), d_ref_down.data(), nt, stream, true),
                "moe reference down failed");
        require_cuda(cudaStreamSynchronize(stream), "moe reference sync failed");
        std::vector<float> down_host(nt * hidden);
        d_ref_down.download(down_host.data());
        for (uint32_t token = 0; token < nt; ++token) {
            float weight = 0.0f;
            for (uint32_t slot = 0; slot < 6; ++slot) {
                if (top_ids[token * 6 + slot] == static_cast<int32_t>(expert)) {
                    weight = top_weights[token * 6 + slot];
                }
            }
            for (size_t i = 0; i < hidden; ++i) {
                expected[token * hidden + i] += weight * down_host[token * hidden + i];
            }
        }
    }
    double maximum = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        maximum = std::max(maximum, std::fabs(double(actual[i]) - double(expected[i])));
    }
    std::printf("[moe-gpu-routed] nt=%u experts=%zu max_abs=%.9g\n", nt, experts, maximum);
    require(maximum <= 1e-3, "moe gpu routed mismatch");
    // 加算順が固定であることの確認: 同一入力で 2 回実行してビット一致を要求する。
    std::vector<float> actual_again = run_routed();
    require(std::memcmp(actual.data(), actual_again.data(),
                        actual.size() * sizeof(float)) == 0,
            "moe gpu routed is not deterministic");
    require_cuda(cudaStreamDestroy(stream), "moe stream destroy failed");
}

std::vector<std::string> decode_model_paths(const std::string & directory) {
    std::vector<std::string> paths;
    for (int i = 1; i <= 5; ++i) {
        char name[160];
        std::snprintf(name, sizeof(name),
                      "%s/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-%05d-of-00005.gguf",
                      directory.c_str(), i);
        paths.emplace_back(name);
    }
    return paths;
}

void test_verify_ref_entry() {
    ds41::GgufLoader loader;
    require(loader.open(decode_model_paths("models/UD-IQ1_M")), "decode model open failed");
    ds41::LoadOptions load_options;
    load_options.placement_json = "models/UD-IQ1_M/ds41_expert_placement.json";
    ds41::ModelWeights weights;
    const bool weights_loaded = weights.load(loader, load_options);
    require(weights_loaded, "decode weight load failed: " + weights.error());
    ds41::DecodeOptions options;
    options.use_graph = false;
    options.max_seq_len = 204800;
    ds41::DecodeEngine engine;
    const bool initialized = engine.initialize(loader, weights, options);
    require(initialized, "decode engine init failed: " + engine.error());
    ds41::DecodeResult rejected;
    require(!engine.forward({}, 0, rejected), "empty decode accepted");
    require(!engine.forward(std::vector<uint32_t>(9, 1), 0, rejected), "nt=9 accepted");
    const std::vector<uint32_t> tokens = {19923, 2058, 14, 8470, 40492, 120988, 16};
    ds41::DecodeResult result;
    if (std::getenv("V2_VERIFY_BATCH") != nullptr) {
        const bool completed = engine.forward(tokens, 0, result);
        require(completed, "40-layer batch decode failed: " + engine.error());
        const size_t vocab = 129280;
        require(result.logits.size() == tokens.size() * vocab, "batch logits shape mismatch");
        result.logits.erase(result.logits.begin(),
                            result.logits.end() - static_cast<std::ptrdiff_t>(vocab));
    } else {
        for (uint32_t position = 0; position < tokens.size(); ++position) {
            const bool completed = engine.forward({tokens[position]}, position, result);
            require(completed, "40-layer decode failed: " + engine.error());
        }
    }
    if (std::getenv("V2_VERIFY_BATCH") == nullptr) {
        require(result.token_ids == std::vector<uint32_t>({tokens.back()}), "decode token echo mismatch");
    }
    require(result.logits.size() == 129280, "full logits shape mismatch");
    for (float value : result.logits) require(std::isfinite(value), "full logits are not finite");
    const auto top1 = static_cast<size_t>(std::max_element(result.logits.begin(), result.logits.end()) -
                                          result.logits.begin());
    std::vector<size_t> ranking(result.logits.size());
    for (size_t i = 0; i < ranking.size(); ++i) ranking[i] = i;
    std::partial_sort(ranking.begin(), ranking.begin() + 10, ranking.end(),
                      [&](size_t a, size_t b) { return result.logits[a] > result.logits[b]; });
    std::fprintf(stderr, "V2 Top-10:");
    for (size_t i = 0; i < 10; ++i) {
        std::fprintf(stderr, " %zu:%.6f", ranking[i], result.logits[ranking[i]]);
    }
    std::fprintf(stderr, "\n");
    std::ofstream dump("build_v2/v2_candidate_logits.bin", std::ios::binary);
    dump.write(reinterpret_cast<const char *>(result.logits.data()),
               static_cast<std::streamsize>(result.logits.size() * sizeof(float)));
    require(top1 == 1004, "V1 reference Top-1 mismatch");
    std::puts("v2-test-decode 40-layer finite PASS");
}

void test_dump_logits_entry(const char * out_path) {
    ds41::GgufLoader loader;
    require(loader.open(decode_model_paths("models/UD-IQ1_M")), "dump-logits model open failed");
    ds41::LoadOptions load_options;
    load_options.placement_json = "models/UD-IQ1_M/ds41_expert_placement.json";
    ds41::ModelWeights weights;
    require(weights.load(loader, load_options), "dump-logits weight load failed: " + weights.error());
    ds41::DecodeOptions options;
    options.use_graph = false;
    options.enable_cpu_moe = true;
    options.max_seq_len = 204800;
    ds41::DecodeEngine engine;
    require(engine.initialize(loader, weights, options), "dump-logits engine init failed: " + engine.error());
    const std::vector<uint32_t> tokens = {24414, 31759, 3977, 2231};
    require(engine.reset_sequence(), "dump-logits reset failed");
    std::vector<float> all;
    for (uint32_t p = 0; p < tokens.size(); ++p) {
        ds41::DecodeResult result;
        require(engine.forward({tokens[p]}, p, result),
                "dump-logits decode failed at pos " + std::to_string(p) + ": " + engine.error());
        require(result.logits.size() == 129280, "dump-logits shape mismatch at pos " + std::to_string(p));
        all.insert(all.end(), result.logits.begin(), result.logits.end());
    }
    std::ofstream out(out_path, std::ios::binary);
    require(out.is_open(), "dump-logits output open failed: " + std::string(out_path));
    out.write(reinterpret_cast<const char *>(all.data()),
              static_cast<std::streamsize>(all.size() * sizeof(float)));
    std::fprintf(stderr, "[dump-logits] wrote %zu logits to %s\n", all.size(), out_path);
}

void test_verify_seq_entry() {
    const char * directory = std::getenv("V2_SEQ_DIR");
    require(directory != nullptr, "V2_SEQ_DIR is not set");
    ds41::GgufLoader loader;
    require(loader.open(decode_model_paths("models/UD-IQ1_M")), "sequence model open failed");
    ds41::LoadOptions load_options;
    load_options.placement_json = "models/UD-IQ1_M/ds41_expert_placement.json";
    ds41::ModelWeights weights;
    require(weights.load(loader, load_options), "sequence weight load failed: " + weights.error());
    ds41::DecodeOptions options;
    options.use_graph = false;
    options.max_seq_len = 204800;
    ds41::DecodeEngine engine;
    require(engine.initialize(loader, weights, options), "sequence engine init failed: " + engine.error());

    for (uint32_t step = 0; step < 256; ++step) {
        const std::string base = std::string(directory) + "/step_" + std::to_string(step);
        std::ifstream meta(base + "/meta.txt");
        if (!meta) break;
        uint32_t token = 0;
        bool found = false;
        std::string line;
        while (std::getline(meta, line)) {
            const auto pos = line.find("tokens=");
            if (pos != std::string::npos) {
                token = static_cast<uint32_t>(std::stoul(line.substr(pos + 7)));
                found = true;
            }
        }
        require(found, "sequence meta has no token at step " + std::to_string(step));
        ds41::DecodeResult result;
        require(engine.forward({token}, step, result),
                "sequence decode failed at step " + std::to_string(step) + ": " + engine.error());
        require(result.logits.size() == 129280, "sequence logits shape mismatch");
        std::ofstream out(base + "/v2_logits.bin", std::ios::binary);
        out.write(reinterpret_cast<const char *>(result.logits.data()),
                  static_cast<std::streamsize>(result.logits.size() * sizeof(float)));
        std::fprintf(stderr, "[v2-seq] step %u token %u\n", step, token);
    }
}

void test_graph_entry() {
    ds41::GgufLoader loader;
    require(loader.open(decode_model_paths("models/UD-IQ1_M")), "graph model open failed");
    ds41::LoadOptions load_options;
    load_options.placement_json = "models/UD-IQ1_M/ds41_expert_placement.json";
    ds41::ModelWeights weights;
    require(weights.load(loader, load_options), "graph weight load failed: " + weights.error());
    const std::vector<uint32_t> tokens = {24414, 31759, 3977, 2231};
    const auto run = [&](uint32_t nt, bool use_graph) {
        ds41::DecodeOptions options;
        options.use_graph = use_graph;
        options.enable_cpu_moe = false;
        options.max_seq_len = 204800;
        ds41::DecodeEngine engine;
        require(engine.initialize(loader, weights, options), "graph engine init failed: " + engine.error());
        std::vector<std::vector<float>> logits;
        for (uint32_t step = 0; step < 12; ++step) {
            std::vector<uint32_t> batch(tokens.begin(), tokens.begin() + nt);
            ds41::DecodeResult result;
            require(engine.forward(batch, step * nt, result), "graph decode failed: " + engine.error());
            logits.push_back(result.logits);
        }
        return logits;
    };
    for (uint32_t nt : {1u}) {
        const auto off = run(nt, false);
        const auto on = run(nt, true);
        for (size_t step = 0; step < off.size(); ++step) {
            double maximum = 0.0;
            for (size_t i = 0; i < off[step].size(); ++i) {
                maximum = std::max(maximum, std::fabs(double(off[step][i]) - double(on[step][i])));
            }
            std::printf("[graph] nt=%u step=%zu max_abs=%.9g\n", nt, step, maximum);
            require(maximum <= 1e-5, "graph OFF/ON logits mismatch");
        }
    }
}

void test_dump_nt4_entry() {
    ds41::GgufLoader loader;
    require(loader.open(decode_model_paths("models/UD-IQ1_M")), "dump model open failed");
    ds41::LoadOptions load_options;
    load_options.placement_json = "models/UD-IQ1_M/ds41_expert_placement.json";
    ds41::ModelWeights weights;
    require(weights.load(loader, load_options), "dump weight load failed: " + weights.error());
    ds41::DecodeOptions options;
    options.use_graph = false;
    options.enable_cpu_moe = false;
    options.max_seq_len = 204800;
    ds41::DecodeEngine engine;
    require(engine.initialize(loader, weights, options), "dump engine init failed: " + engine.error());
    require(engine.reset_sequence(), "dump reset failed");
    ds41::DecodeResult result;
    require(engine.forward({24414, 31759, 3977, 2231}, 0, result), "dump decode failed: " + engine.error());
}

void test_nt4_entry() {
    ds41::GgufLoader loader;
    require(loader.open(decode_model_paths("models/UD-IQ1_M")), "nt4 model open failed");
    ds41::LoadOptions load_options;
    load_options.placement_json = "models/UD-IQ1_M/ds41_expert_placement.json";
    ds41::ModelWeights weights;
    require(weights.load(loader, load_options), "nt4 weight load failed: " + weights.error());
    const std::vector<uint32_t> tokens = {24414, 31759, 3977, 2231};
    const auto run = [&](bool cpu_moe) {
        ds41::DecodeOptions options;
        options.use_graph = false;
        options.enable_cpu_moe = cpu_moe;
        options.max_seq_len = 204800;
        ds41::DecodeEngine engine;
        require(engine.initialize(loader, weights, options), "nt4 engine init failed: " + engine.error());
        require(engine.reset_sequence(), "nt4 reset failed");
        ds41::DecodeResult result;
        require(engine.forward(tokens, 0, result), "nt4 decode failed: " + engine.error());
        require(result.logits.size() == tokens.size() * 129280, "nt4 logits size mismatch");
        return result.logits;
    };
    for (bool cpu_moe : {false, true}) {
        const auto first = run(cpu_moe);
        const auto second = run(cpu_moe);
        double maximum = 0.0;
        size_t mismatches = 0;
        for (size_t i = 0; i < first.size(); ++i) {
            const double difference = std::fabs(double(first[i]) - double(second[i]));
            maximum = std::max(maximum, difference);
            if (difference != 0.0) ++mismatches;
        }
        std::printf("[nt4] mode=%s elements=%zu mismatches=%zu max_abs=%.9g\n",
                    cpu_moe ? "hybrid" : "gpu-only", first.size(), mismatches, maximum);
        require(maximum == 0.0, "nt=4 logits are non-deterministic");
    }
}


// ID-004 厳密検証: 同一の初期 KV 状態（reset_sequence）から nt=4 一括実行と
// nt=1 4 回逐次実行を行い、各位置の logits と選択 KV ID を比較する。
// M4 投機検証の前提となる意味的等価性をビット一致で確認する。
void test_nt4_strict_entry() {
    ds41::GgufLoader loader;
    require(loader.open(decode_model_paths("models/UD-IQ1_M")), "strict model open failed");
    ds41::LoadOptions load_options;
    load_options.placement_json = "models/UD-IQ1_M/ds41_expert_placement.json";
    ds41::ModelWeights weights;
    require(weights.load(loader, load_options), "strict weight load failed: " + weights.error());
    const std::vector<uint32_t> tokens = {24414, 31759, 3977, 2231};

    // nt=4 一括実行（GPU-only・graph 無効: 通常経路での等価性を検証）
    ds41::DecodeOptions options4;
    options4.use_graph = false;
    options4.enable_cpu_moe = false;
    options4.max_seq_len = 204800;
    options4.export_selected = true;
    ds41::DecodeEngine engine4;
    require(engine4.initialize(loader, weights, options4), "strict nt4 engine init failed: " + engine4.error());
    require(engine4.reset_sequence(), "strict nt4 reset failed");
    ds41::DecodeResult result4;
    require(engine4.forward(tokens, 0, result4), "strict nt4 decode failed: " + engine4.error());
    require(result4.logits.size() == tokens.size() * 129280, "strict nt4 logits size mismatch");
    require(result4.selected_kv_ids.size() == 40, "strict nt4 export size mismatch");

    // nt=1 逐次実行（同一初期 KV 状態から）
    ds41::DecodeOptions options1;
    options1.use_graph = false;
    options1.enable_cpu_moe = false;
    options1.max_seq_len = 204800;
    options1.export_selected = true;
    ds41::DecodeEngine engine1;
    require(engine1.initialize(loader, weights, options1), "strict nt1 engine init failed: " + engine1.error());
    require(engine1.reset_sequence(), "strict nt1 reset failed");
    std::array<ds41::DecodeResult, 4> results{};
    for (uint32_t p = 0; p < 4; ++p) {
        require(engine1.forward({tokens[p]}, p, results[p]),
                "strict nt1 decode failed at pos " + std::to_string(p) + ": " + engine1.error());
        require(results[p].logits.size() == 129280,
                "strict nt1 logits size mismatch at pos " + std::to_string(p));
        require(results[p].selected_kv_ids.size() == 40,
                "strict nt1 export size mismatch at pos " + std::to_string(p));
    }

    // logits を位置ごとに比較（ビット一致を要求）
    double max_abs = 0.0;
    size_t logits_mismatches = 0;
    for (uint32_t p = 0; p < 4; ++p) {
        for (size_t i = 0; i < 129280; ++i) {
            const double difference = std::fabs(double(result4.logits[p * 129280 + i]) - double(results[p].logits[i]));
            max_abs = std::max(max_abs, difference);
            if (difference != 0.0) ++logits_mismatches;
        }
    }
    std::printf("[nt4-strict] logits: positions=4 elements=%zu mismatches=%zu max_abs=%.9g\n",
                static_cast<size_t>(4 * 129280), logits_mismatches, max_abs);
    require(max_abs == 0.0, "nt=4 vs nt=1 logits differ");

    // 選択 KV ID を層・位置ごとに比較
    const auto valid_ids = [&](const std::vector<int32_t> & flat, uint32_t token, uint32_t token_count) {
        std::vector<int32_t> out;
        for (uint32_t slot = 0; slot < 512; ++slot) {
            const int32_t value = flat[slot * token_count + token];
            if (value >= 0) out.push_back(value);
        }
        return out;
    };
    size_t id_mismatches = 0;
    size_t compared = 0;
    std::string first_mismatch_layer;
    for (uint32_t layer = 2; layer < 40; ++layer) {
        for (uint32_t p = 0; p < 4; ++p) {
            const auto batched = valid_ids(result4.selected_kv_ids[layer], p, 4);
            const auto sequential = valid_ids(results[p].selected_kv_ids[layer], 0, 1);
            ++compared;
            if (batched != sequential) {
                ++id_mismatches;
                if (first_mismatch_layer.empty()) {
                    first_mismatch_layer = "layer=" + std::to_string(layer) + " pos=" + std::to_string(p)
                        + " batched_ids=" + std::to_string(static_cast<size_t>(batched.size()))
                        + " sequential_ids=" + std::to_string(static_cast<size_t>(sequential.size()));
                }
            }
        }
    }
    std::printf("[nt4-strict] selected KV IDs: layers=38 positions=4 compared=%zu mismatches=%zu",
                compared, id_mismatches);
    if (!first_mismatch_layer.empty()) std::printf(" (first: %s)", first_mismatch_layer.c_str());
    std::printf("\n");
    require(id_mismatches == 0, "selected KV IDs differ between nt=4 and nt=1 x 4");
}

void print_cpu_timing(const ds41::CpuTimingReport & timing, const char * mode, uint32_t nt) {
    if (timing.tokens == 0) return;
    const double tokens = static_cast<double>(timing.tokens);
    const auto per_token = [&](double sum) { return sum / tokens; };
    const double s6_down = per_token(timing.s6_down_sum);
    const double s6_host = per_token(timing.s6_host_accumulate_h2d);
    const double wall = per_token(timing.wall_span);
    const double experts_per_token = static_cast<double>(timing.experts) / tokens;
    const double bytes_per_token = static_cast<double>(timing.bytes) / tokens;
    // 実効 DRAM 帯域: 読出しバイト数 / プール実行スパン（ミリ秒 → 秒）。
    const double effective_gb_s = timing.wall_span > 0.0
        ? static_cast<double>(timing.bytes) * 1000.0 / timing.wall_span / 1e9
        : 0.0;
    std::printf("[cpu-moe-breakdown] mode=%s nt=%u tokens=%llu batches=%llu experts=%llu "
                "bytes=%llu MB (%.1f MB/tok) experts/tok=%.2f\n",
                mode, nt, static_cast<unsigned long long>(timing.tokens),
                static_cast<unsigned long long>(timing.batches),
                static_cast<unsigned long long>(timing.experts),
                static_cast<unsigned long long>(timing.bytes / (1024.0 * 1024.0)),
                bytes_per_token / (1024.0 * 1024.0), experts_per_token);
    std::printf("  %-34s %12s\n", "区間 (ms/tok)", "値");
    std::printf("  %-34s %12.4f\n", "(i) router_ready→D2H 完了", per_token(timing.s1_router_to_copy_done));
    std::printf("  %-34s %12.4f\n", "(ii) CPU 入力準備（q8_k+タスク構築）", per_token(timing.s2_input_prep));
    std::printf("  %-34s %12.4f\n", "(iii) 投入→最初のワーカー開始", per_token(timing.s3_wakeup));
    std::printf("  %-34s %12.4f\n", "(iv) gate+up+SwiGLU（合算）", per_token(timing.s4_gate_sum));
    std::printf("  %-34s %12.4f\n", "(v) mid quantize_q8_k（合算）", per_token(timing.s5_mid_sum));
    std::printf("  %-34s %12.4f\n", "(vi-a) down（合算）", s6_down);
    std::printf("  %-34s %12.4f\n", "(vi-b) 固定順合算→H2D（ホスト）", s6_host);
    std::printf("  %-34s %12.4f\n", "(vi) down+合算→H2D（合算）", s6_down + s6_host);
    std::printf("  %-34s %12.4f\n", "プール壁時計（submit→wait_idle）", wall);
    std::printf("  %-34s %12.2f\n", "実効 DRAM 帯域 (GB/s)", effective_gb_s);
    std::printf("  %-34s %12.2f\n", "  （目安: EPYC 実測 67.5 GB/s）", 67.5);
}

void print_profile(const ds41::ProfileData & profile, const char * mode, uint32_t nt) {
    if (profile.tokens == 0) return;
    const double tokens = static_cast<double>(profile.tokens);
    std::printf("[profile] mode=%s nt=%u tokens=%llu overflow=%llu  (ms/tok)\n",
                mode, nt, static_cast<unsigned long long>(profile.tokens),
                static_cast<unsigned long long>(profile.overflow));
    std::printf("  %-9s %12s %12s %12s\n", "section", "GPU0", "GPU1", "sum");
    // MOE_GPU の 6 区間（router GEMV / router_top6 / hidden 量子化 / gate-up /
    // 中間量子化 / down）をまとめて計時し、合計も併記する。
    double moe_subtotal0 = 0.0;
    double moe_subtotal1 = 0.0;
    for (size_t i = 0; i < ds41::kProfileSectionCount; ++i) {
        const double gpu0 = profile.gpu0[i] / tokens;
        const double gpu1 = profile.gpu1[i] / tokens;
        if (i >= static_cast<size_t>(ds41::ProfileSection::MOE_GPU_GEMV) &&
            i <= static_cast<size_t>(ds41::ProfileSection::MOE_GPU_DOWN)) {
            moe_subtotal0 += gpu0;
            moe_subtotal1 += gpu1;
        }
        std::printf("  %-9s %12.4f %12.4f %12.4f\n",
                    ds41::kProfileSectionNames[i], gpu0, gpu1, gpu0 + gpu1);
    }
    std::printf("  %-9s %12.4f %12.4f %12.4f\n",
                "MOE_GPU_total", moe_subtotal0, moe_subtotal1, moe_subtotal0 + moe_subtotal1);
}

void test_bench_entry(bool profile) {
    ds41::GgufLoader loader;
    require(loader.open(decode_model_paths("models/UD-IQ1_M")), "bench model open failed");
    ds41::LoadOptions load_options;
    load_options.placement_json = "models/UD-IQ1_M/ds41_expert_placement.json";
    ds41::ModelWeights weights;
    require(weights.load(loader, load_options), "bench weight load failed: " + weights.error());

    const char * filter = std::getenv("V2_BENCH_MODE");
    for (bool cpu_moe : {false, true}) {
        for (uint32_t nt : {1u, 4u}) {
            if (filter != nullptr) {
                const bool matches = (cpu_moe && std::string(filter) == "hyb4" && nt == 4) ||
                                     (cpu_moe && std::string(filter) == "hyb1" && nt == 1) ||
                                     (!cpu_moe && std::string(filter) == "gpu4" && nt == 4) ||
                                     (!cpu_moe && std::string(filter) == "gpu1" && nt == 1);
                if (!matches) continue;
            }
            ds41::DecodeOptions options;
            options.use_graph = std::getenv("V2_BENCH_GRAPH") != nullptr;
            options.enable_cpu_moe = cpu_moe;
            if (const char * threads = std::getenv("V2_CPU_THREADS")) {
                const uint32_t parsed = static_cast<uint32_t>(std::stoul(threads));
                if (parsed > 0 && parsed <= 64) options.cpu_threads = parsed;
            }
            options.max_seq_len = 204800;
            options.profile = profile;
            ds41::DecodeEngine engine;
            require(engine.initialize(loader, weights, options), "bench engine init failed: " + engine.error());
            // V2_BENCH_TOKENS="id1,id2,..." で未見プロンプトを指定できる（nt=1 用）。
            // 未設定の場合は標準プロンプトを使う。
            std::vector<uint32_t> tokens;
            const char * env_tokens = std::getenv("V2_BENCH_TOKENS");
            if (env_tokens != nullptr && nt == 1) {
                std::istringstream entry(env_tokens);
                std::string part;
                while (std::getline(entry, part, ',')) {
                    const std::string trimmed = [&]() {
                        size_t begin = part.find_first_not_of(" \t");
                        if (begin == std::string::npos) return std::string();
                        size_t end = part.find_last_not_of(" \t");
                        return part.substr(begin, end - begin + 1);
                    }();
                    if (trimmed.empty()) continue;
                    tokens.push_back(static_cast<uint32_t>(std::stoul(trimmed)));
                }
                if (tokens.empty()) {
                    tokens = std::vector<uint32_t>{19923};
                }
            } else {
                tokens = nt == 1
                    ? std::vector<uint32_t>{19923}
                    : std::vector<uint32_t>{24414, 31759, 3977, 2231};
            }
            const int iterations = nt == 1 ? 10 : 5;
            const size_t tokens_per_iteration = nt == 1 ? tokens.size() : nt;
            for (int i = 0; i < 2; ++i) {
                require(engine.reset_sequence(), "bench reset failed");
                for (size_t p = 0; p < tokens_per_iteration; ++p) {
                    ds41::DecodeResult ignored;
                    require(engine.forward({tokens[p]}, p, ignored), "bench warmup failed: " + engine.error());
                }
            }
            const auto begin = std::chrono::steady_clock::now();
            for (int i = 0; i < iterations; ++i) {
                require(engine.reset_sequence(), "bench reset failed");
                for (size_t p = 0; p < tokens_per_iteration; ++p) {
                    ds41::DecodeResult ignored;
                    require(engine.forward({tokens[p]}, p, ignored), "bench decode failed: " + engine.error());
                }
            }
            const auto end = std::chrono::steady_clock::now();
            const double seconds = std::chrono::duration<double>(end - begin).count();
            const double ms_per_token = seconds * 1000.0 / (iterations * tokens_per_iteration);
            std::printf("[bench] mode=%s nt=%u iters=%d ms/tok=%.3f tok/s=%.2f\n",
                        cpu_moe ? "hybrid" : "gpu-only", nt, iterations,
                        ms_per_token, 1000.0 / ms_per_token);
            if (profile) print_profile(engine.profile(), cpu_moe ? "hybrid" : "gpu-only", nt);
            if (std::getenv("V2_CPU_TIMING") != nullptr) {
                print_cpu_timing(engine.cpu_timing(), cpu_moe ? "hybrid" : "gpu-only", nt);
            }
        }
    }
}

// logits の決定性確認用ハッシュ。外部ライブラリへ依存せず、バイト列に対して
// FNV-1a 64 bit を適用する。参照ハーネス側と同じアルゴリズムで再計算できる。
constexpr uint64_t kFnv1a64Offset = 14695981039346656037ULL;
constexpr uint64_t kFnv1a64Prime = 1099511628211ULL;

uint64_t fnv1a64_update(uint64_t hash, const void * data, size_t bytes) {
    const auto * bytes_ptr = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < bytes; ++i) {
        hash ^= bytes_ptr[i];
        hash *= kFnv1a64Prime;
    }
    return hash;
}

std::string fnv1a64_hex(uint64_t hash) {
    char buffer[17] = {};
    std::snprintf(buffer, sizeof(buffer), "%016llx",
                  static_cast<unsigned long long>(hash));
    return std::string(buffer);
}

void test_eval_seq_entry(const char * input_path, const char * output_path) {
    ds41::GgufLoader loader;
    require(loader.open(decode_model_paths("models/UD-IQ1_M")), "eval-seq model open failed");
    ds41::LoadOptions load_options;
    load_options.placement_json = "models/UD-IQ1_M/ds41_expert_placement.json";
    ds41::ModelWeights weights;
    require(weights.load(loader, load_options), "eval-seq weight load failed: " + weights.error());
    ds41::DecodeOptions options;
    options.use_graph = false;
    options.max_seq_len = 204800;
    ds41::DecodeEngine engine;
    require(engine.initialize(loader, weights, options), "eval-seq engine init failed: " + engine.error());

    std::ifstream input(input_path);
    require(static_cast<bool>(input), std::string("cannot open ") + input_path);
    std::ofstream output(output_path);
    require(static_cast<bool>(output), std::string("cannot write ") + output_path);
    output << std::setprecision(10);
    output << "{\"build_options\":" << DS41_BUILD_OPTIONS_JSON
           << ",\"logits_hash_algo\":\"fnv1a64-bytes\",\"sequences\":[";
    uint64_t sequence_hash = kFnv1a64Offset;
    bool first_sequence = true;
    std::string line;
    while (std::getline(input, line)) {
        if (line.empty()) continue;
        require(engine.reset_sequence(), "eval-seq reset failed");
        std::vector<uint32_t> tokens;
        size_t start = 0;
        while (start < line.size()) {
            const size_t comma = line.find(',', start);
            const std::string field = line.substr(start, comma == std::string::npos
                                                      ? std::string::npos : comma - start);
            if (!field.empty()) tokens.push_back(static_cast<uint32_t>(std::stoul(field)));
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
        if (tokens.empty()) continue;
        output << (first_sequence ? "" : ",") << "{\"steps\":[";
        first_sequence = false;
        for (size_t i = 0; i < tokens.size(); ++i) {
            ds41::DecodeResult result;
            require(engine.forward({tokens[i]}, static_cast<uint32_t>(i), result),
                    "eval-seq decode failed: " + engine.error());
            const float * logits = result.logits.data();
            const size_t n = result.logits.size();
            float maximum = logits[0];
            for (size_t v = 1; v < n; ++v) maximum = std::max(maximum, logits[v]);
            double denominator = 0.0;
            for (size_t v = 0; v < n; ++v) denominator += std::exp(double(logits[v] - maximum));
            std::vector<size_t> ranking(n);
            for (size_t v = 0; v < n; ++v) ranking[v] = v;
            std::partial_sort(ranking.begin(), ranking.begin() + 20, ranking.end(),
                              [&](size_t a, size_t b) { return logits[a] > logits[b]; });
            const int64_t target = i + 1 < tokens.size()
                ? static_cast<int64_t>(tokens[i + 1]) : -1;
            const double logsumexp = maximum + std::log(denominator);
            const double target_logprob = target >= 0
                ? double(logits[target] - maximum) - std::log(denominator) : 0.0;
            // 厳密 target_nll = logsumexp(logits) - logits[target_id]。
            const double target_nll = target >= 0
                ? logsumexp - double(logits[target]) : 0.0;
            // target_rank: logit が target より厳密に大きい個数 + 1（1-based、最大値を rank 1）。
            int64_t target_rank = -1;
            if (target >= 0) {
                int64_t greater = 0;
                const float target_logit = logits[target];
                for (size_t v = 0; v < n; ++v) {
                    if (logits[v] > target_logit) ++greater;
                }
                target_rank = greater + 1;
            }
            const uint64_t logits_hash = fnv1a64_update(
                kFnv1a64Offset, logits, n * sizeof(float));
            sequence_hash = fnv1a64_update(sequence_hash, &logits_hash, sizeof(logits_hash));
            output << (i == 0 ? "" : ",") << "{\"position\":" << i
                   << ",\"token\":" << tokens[i] << ",\"target\":" << target
                   << ",\"target_logprob\":" << target_logprob
                   << ",\"target_nll\":" << target_nll
                   << ",\"target_rank\":" << target_rank
                   << ",\"logits_hash\":\"" << fnv1a64_hex(logits_hash) << "\""
                   << ",\"top20\":[";
            for (size_t k = 0; k < 20; ++k) {
                const size_t id = ranking[k];
                const double prob = std::exp(double(logits[id] - maximum)) / denominator;
                output << (k == 0 ? "" : ",") << "[" << id << "," << prob << "]";
            }
            output << "]}";
            std::fprintf(stderr, "[eval-seq] seq pos %zu token %u\n", i, tokens[i]);
        }
        output << "]}";
    }
    output << "],\"logits_hash_all\":\"" << fnv1a64_hex(sequence_hash) << "\"}\n";
}

} // namespace

int main(int argc, char ** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--unit") {
            test_quant_types();
            test_p2p_allreduce();
            test_q8_k_quantizer();
            test_q8_k_quantizer_parity();
            test_typed_gemv_parity();
            test_mmvq_dense_parity();
            test_gemv_f32_warp();
            test_cpu_moe_dots();
            test_cpu_moe_pool();
            test_dsv4_kv_layout();
            test_rms_norm();
            test_hc_kernels();
            test_hc_fast_parity();
            test_rope_and_q2();
            test_gemv_and_mailbox();
            test_warp_gemv_all_types();
            test_engram_and_attention();
            test_flash_attention_fast_parity();
            test_moe_gpu_routed();
            std::puts("v2-test-decode unit PASS");
            return 0;
        }
        if (argc == 4 && std::string(argv[1]) == "--eval-seq") {
            test_eval_seq_entry(argv[2], argv[3]);
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--verify-seq") {
            test_verify_seq_entry();
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--verify-ref") {
            test_verify_ref_entry();
            return 0;
        }
        if (argc == 3 && std::string(argv[1]) == "--dump-logits") {
            test_dump_logits_entry(argv[2]);
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--verify-graph") {
            test_graph_entry();
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--verify-nt4") {
            test_nt4_entry();
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--verify-nt4-strict") {
            test_nt4_strict_entry();
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--dump-nt4") {
            test_dump_nt4_entry();
            return 0;
        }
        if ((argc == 2 || (argc == 3 && std::string(argv[2]) == "--profile")) &&
            std::string(argv[1]) == "--bench") {
            test_bench_entry(argc == 3);
            return 0;
        }
        std::puts("v2-test-decode: no test selected");
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "v2-test-decode FAIL: %s\n", error.what());
        return 1;
    }
}
