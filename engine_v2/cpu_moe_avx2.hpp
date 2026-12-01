#pragma once

#include "quant_types.hpp"

#include <atomic>
#include <cstddef>
#include <memory>

namespace ds41::cpu {

void quantize_q8_k(const float * input, quant::block_q8_K * output, size_t blocks);

float dot_iq1_s(const uint8_t * weights, const quant::block_q8_K * input, size_t blocks);
float dot_iq1_m(const uint8_t * weights, const quant::block_q8_K * input, size_t blocks);
float dot_iq2_xxs(const uint8_t * weights, const quant::block_q8_K * input, size_t blocks);
float dot_iq2_xs(const uint8_t * weights, const quant::block_q8_K * input, size_t blocks);
float dot_iq2_s(const uint8_t * weights, const quant::block_q8_K * input, size_t blocks);

void dot_iq1_s_dual_1(const uint8_t * gate, const uint8_t * up,
                     const quant::block_q8_K * input, size_t blocks,
                     float * gate_out, float * up_out);
void dot_iq1_s_dual_2(const uint8_t * gate, const uint8_t * up,
                     const quant::block_q8_K * input, size_t blocks, float * output);
void dot_iq1_s_dual_4(const uint8_t * gate, const uint8_t * up,
                     const quant::block_q8_K * input, size_t blocks, float * output);
void dot_iq1_s_single_2(const uint8_t * weights, const quant::block_q8_K * input,
                       size_t blocks, float * output);
void dot_iq1_s_single_4(const uint8_t * weights, const quant::block_q8_K * input,
                       size_t blocks, float * output);

void dot_iq1_m_dual_1(const uint8_t * gate, const uint8_t * up,
                     const quant::block_q8_K * input, size_t blocks,
                     float * gate_out, float * up_out);
void dot_iq1_m_dual_2(const uint8_t * gate, const uint8_t * up,
                     const quant::block_q8_K * input, size_t blocks, float * output);
void dot_iq1_m_dual_4(const uint8_t * gate, const uint8_t * up,
                     const quant::block_q8_K * input, size_t blocks, float * output);
void dot_iq1_m_single_2(const uint8_t * weights, const quant::block_q8_K * input,
                       size_t blocks, float * output);
void dot_iq1_m_single_4(const uint8_t * weights, const quant::block_q8_K * input,
                       size_t blocks, float * output);

struct CpuMoeRequest {
    const uint8_t * gate = nullptr;
    const uint8_t * up = nullptr;
    const uint8_t * down = nullptr;
    quant::QuantType gate_type = quant::QuantType::IQ1_S;
    quant::QuantType up_type = quant::QuantType::IQ1_S;
    quant::QuantType down_type = quant::QuantType::IQ1_S;
    const quant::block_q8_K * input = nullptr;
    size_t input_blocks = 0;
    float * activation = nullptr;
    size_t row_begin = 0;
    size_t row_end = 0;
    uint8_t phase = 0;
    quant::block_q8_K * mid = nullptr;
    size_t mid_blocks = 0;
    size_t gate_rows = 0;
    size_t down_rows = 0;
    float * output = nullptr;
    float weight = 1.0f;
    std::atomic<bool> * timeout = nullptr;
};

class CpuMoePool {
public:
    CpuMoePool();
    ~CpuMoePool();
    CpuMoePool(const CpuMoePool &) = delete;
    CpuMoePool & operator=(const CpuMoePool &) = delete;

    bool start(uint32_t threads);
    void submit(const CpuMoeRequest & request);
    bool wait_idle();
    void stop();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ds41::cpu

namespace ds41 {
using cpu::CpuMoePool;
using cpu::CpuMoeRequest;
} // namespace ds41
