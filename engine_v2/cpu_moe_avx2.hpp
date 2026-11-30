#pragma once

#include "quant_types.hpp"

#include <cstddef>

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

} // namespace ds41::cpu
