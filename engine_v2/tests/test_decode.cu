#include "p2p_allreduce.hpp"
#include "quant_types.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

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

} // namespace

int main(int argc, char ** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--unit") {
            test_quant_types();
            test_p2p_allreduce();
            std::puts("v2-test-decode unit PASS");
            return 0;
        }
        std::puts("v2-test-decode: no test selected");
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "v2-test-decode FAIL: %s\n", error.what());
        return 1;
    }
}
