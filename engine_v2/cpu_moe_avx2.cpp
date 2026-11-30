#include "cpu_moe_avx2.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace ds41::cpu {
namespace {

#define DS41_AVX2 __attribute__((target("avx2,fma,f16c")))

float half_to_float(uint16_t bits) {
    return _cvtsh_ss(bits);
}

int8_t grid_byte(uint64_t entry, size_t index) {
    return static_cast<int8_t>((entry >> (8 * index)) & 0xffu);
}

DS41_AVX2 void dequant_iq1_s(const quant::block_iq1_s & block, float * output) {
    const float d = half_to_float(block.d);
    for (size_t k = 0; k < 256; ++k) {
        const size_t ib = k / 32;
        const size_t l = (k % 32) / 8;
        const size_t j = k % 8;
        const uint16_t qh = block.qh[ib];
        const uint32_t index = block.qs[4 * ib + l] | (((qh >> (3 * l)) & 7u) << 8);
        const int scale = 2 * ((qh >> 12) & 7) + 1;
        const float delta = (qh & 0x8000) ? -quant::kIq1Delta : quant::kIq1Delta;
        output[k] = d * scale * (grid_byte(quant::iq1s_grid[index], j) + delta);
    }
}

DS41_AVX2 void dequant_iq1_m(const quant::block_iq1_m & block, float * output) {
    uint16_t scales[4];
    std::memcpy(scales, block.scales, sizeof(scales));
    const uint16_t d_bits = static_cast<uint16_t>((scales[0] >> 12) |
        ((scales[1] >> 8) & 0x00f0) | ((scales[2] >> 4) & 0x0f00) | (scales[3] & 0xf000));
    const float d = half_to_float(d_bits);
    for (size_t g = 0; g < 16; ++g) {
        const int scale = 2 * ((block.scales[g / 4] >> (3 * (g % 4))) & 7) + 1;
        for (size_t p = 0; p < 2; ++p) {
            const uint32_t index = block.qs[2 * g + p] |
                (((block.qh[g] >> (4 * p)) & 7u) << 8);
            const float delta = (block.qh[g] & (0x08u << (4 * p)))
                ? -quant::kIq1Delta : quant::kIq1Delta;
            for (size_t j = 0; j < 8; ++j) {
                output[16 * g + 8 * p + j] =
                    d * scale * (grid_byte(quant::iq1s_grid[index], j) + delta);
            }
        }
    }
}

DS41_AVX2 void dequant_iq2_xxs(const quant::block_iq2_xxs & block, float * output) {
    const float d = half_to_float(block.d);
    for (size_t ib = 0; ib < 8; ++ib) {
        uint32_t aux[2];
        std::memcpy(aux, block.qs + 4 * ib, sizeof(aux));
        const auto * bytes = reinterpret_cast<const uint8_t *>(aux);
        const float db = d * (0.5f + (aux[1] >> 28)) * 0.25f;
        for (size_t l = 0; l < 4; ++l) {
            const auto * grid = reinterpret_cast<const uint8_t *>(quant::iq2xxs_grid + bytes[l]);
            const uint8_t signs = quant::ksigns_iq2xs[(aux[1] >> (7 * l)) & 127];
            for (size_t j = 0; j < 8; ++j) {
                output[ib * 32 + l * 8 + j] = db * grid[j] *
                    ((signs & quant::kmask_iq2xs[j]) ? -1.0f : 1.0f);
            }
        }
    }
}

DS41_AVX2 void dequant_iq2_xs(const quant::block_iq2_xs & block, float * output) {
    const float d = half_to_float(block.d);
    for (size_t ib = 0; ib < 8; ++ib) {
        const float db0 = d * (0.5f + (block.scales[ib] & 0xf)) * 0.25f;
        const float db1 = d * (0.5f + (block.scales[ib] >> 4)) * 0.25f;
        for (size_t l = 0; l < 4; ++l) {
            const uint16_t packed = block.qs[4 * ib + l];
            const auto * grid = reinterpret_cast<const uint8_t *>(quant::iq2xs_grid + (packed & 511));
            const uint8_t signs = quant::ksigns_iq2xs[packed >> 9];
            const float db = l < 2 ? db0 : db1;
            for (size_t j = 0; j < 8; ++j) {
                output[ib * 32 + l * 8 + j] = db * grid[j] *
                    ((signs & quant::kmask_iq2xs[j]) ? -1.0f : 1.0f);
            }
        }
    }
}

DS41_AVX2 void dequant_iq2_s(const quant::block_iq2_s & block, float * output) {
    const float d = half_to_float(block.d);
    const uint8_t * qs = block.qs;
    const uint8_t * signs = block.qs + 32;
    for (size_t ib = 0; ib < 8; ++ib) {
        const float db0 = d * (0.5f + (block.scales[ib] & 0xf)) * 0.25f;
        const float db1 = d * (0.5f + (block.scales[ib] >> 4)) * 0.25f;
        for (size_t l = 0; l < 4; ++l) {
            const size_t index = qs[l] | ((block.qh[ib] << (8 - 2 * l)) & 0x300);
            const auto * grid = reinterpret_cast<const uint8_t *>(quant::iq2s_grid + index);
            const float db = l < 2 ? db0 : db1;
            for (size_t j = 0; j < 8; ++j) {
                output[ib * 32 + l * 8 + j] = db * grid[j] *
                    ((signs[l] & quant::kmask_iq2xs[j]) ? -1.0f : 1.0f);
            }
        }
        qs += 4;
        signs += 4;
    }
}

__attribute__((target("avx2,fma,f16c"), optimize("no-tree-vectorize")))
float dot_block(const float * weights, const quant::block_q8_K & input) {
    float sum = 0.0f;
    for (size_t k = 0; k < 256; ++k) {
        sum += weights[k] * input.qs[k];
    }
    return input.d * sum;
}

int32_t nearest_int(float value) {
    const float shifted = value + 12582912.0f;
    int32_t bits = 0;
    std::memcpy(&bits, &shifted, sizeof(bits));
    return (bits & 0x007fffff) - 0x00400000;
}

#undef DS41_AVX2

} // namespace

void quantize_q8_k(const float * input, quant::block_q8_K * output, size_t blocks) {
    for (size_t block = 0; block < blocks; ++block) {
        const float * values = input + block * 256;
        float amax = 0.0f;
        float maximum = 0.0f;
        for (size_t i = 0; i < 256; ++i) {
            const float magnitude = std::fabs(values[i]);
            if (magnitude > amax) {
                amax = magnitude;
                maximum = values[i];
            }
        }
        quant::block_q8_K & target = output[block];
        if (maximum == 0.0f) {
            target = {};
            continue;
        }
        const float inverse = -127.0f / maximum;
        target.d = 1.0f / inverse;
        for (size_t i = 0; i < 256; ++i) {
            target.qs[i] = static_cast<int8_t>(std::min(127, nearest_int(inverse * values[i])));
        }
        for (size_t group = 0; group < 16; ++group) {
            int sum = 0;
            for (size_t i = 0; i < 16; ++i) {
                sum += target.qs[group * 16 + i];
            }
            target.bsums[group] = static_cast<int16_t>(sum);
        }
    }
}

float dot_iq1_s(const uint8_t * weights, const quant::block_q8_K * input, size_t blocks) {
    float result = 0.0f;
    alignas(32) float decoded[256];
    for (size_t block = 0; block < blocks; ++block) {
        dequant_iq1_s(*reinterpret_cast<const quant::block_iq1_s *>(weights + block * 50), decoded);
        result += dot_block(decoded, input[block]);
    }
    return result;
}

float dot_iq1_m(const uint8_t * weights, const quant::block_q8_K * input, size_t blocks) {
    float result = 0.0f;
    alignas(32) float decoded[256];
    for (size_t block = 0; block < blocks; ++block) {
        dequant_iq1_m(*reinterpret_cast<const quant::block_iq1_m *>(weights + block * 56), decoded);
        result += dot_block(decoded, input[block]);
    }
    return result;
}

float dot_iq2_xxs(const uint8_t * weights, const quant::block_q8_K * input, size_t blocks) {
    float result = 0.0f;
    alignas(32) float decoded[256];
    for (size_t block = 0; block < blocks; ++block) {
        dequant_iq2_xxs(*reinterpret_cast<const quant::block_iq2_xxs *>(weights + block * 66), decoded);
        result += dot_block(decoded, input[block]);
    }
    return result;
}

float dot_iq2_xs(const uint8_t * weights, const quant::block_q8_K * input, size_t blocks) {
    float result = 0.0f;
    alignas(32) float decoded[256];
    for (size_t block = 0; block < blocks; ++block) {
        dequant_iq2_xs(*reinterpret_cast<const quant::block_iq2_xs *>(weights + block * 74), decoded);
        result += dot_block(decoded, input[block]);
    }
    return result;
}

float dot_iq2_s(const uint8_t * weights, const quant::block_q8_K * input, size_t blocks) {
    float result = 0.0f;
    alignas(32) float decoded[256];
    for (size_t block = 0; block < blocks; ++block) {
        dequant_iq2_s(*reinterpret_cast<const quant::block_iq2_s *>(weights + block * 82), decoded);
        result += dot_block(decoded, input[block]);
    }
    return result;
}

void dot_iq1_s_dual_1(const uint8_t * gate, const uint8_t * up,
                     const quant::block_q8_K * input, size_t blocks,
                     float * gate_out, float * up_out) {
    *gate_out = dot_iq1_s(gate, input, blocks);
    *up_out = dot_iq1_s(up, input, blocks);
}

void dot_iq1_s_dual_2(const uint8_t * gate, const uint8_t * up,
                     const quant::block_q8_K * input, size_t blocks, float * output) {
    for (size_t token = 0; token < 2; ++token) {
        output[2 * token] = dot_iq1_s(gate, input + token * blocks, blocks);
        output[2 * token + 1] = dot_iq1_s(up, input + token * blocks, blocks);
    }
}

void dot_iq1_s_dual_4(const uint8_t * gate, const uint8_t * up,
                     const quant::block_q8_K * input, size_t blocks, float * output) {
    for (size_t token = 0; token < 4; ++token) {
        output[2 * token] = dot_iq1_s(gate, input + token * blocks, blocks);
        output[2 * token + 1] = dot_iq1_s(up, input + token * blocks, blocks);
    }
}

void dot_iq1_s_single_2(const uint8_t * weights, const quant::block_q8_K * input,
                       size_t blocks, float * output) {
    for (size_t token = 0; token < 2; ++token) {
        output[token] = dot_iq1_s(weights, input + token * blocks, blocks);
    }
}

void dot_iq1_s_single_4(const uint8_t * weights, const quant::block_q8_K * input,
                       size_t blocks, float * output) {
    for (size_t token = 0; token < 4; ++token) {
        output[token] = dot_iq1_s(weights, input + token * blocks, blocks);
    }
}

void dot_iq1_m_dual_1(const uint8_t * gate, const uint8_t * up,
                     const quant::block_q8_K * input, size_t blocks,
                     float * gate_out, float * up_out) {
    *gate_out = dot_iq1_m(gate, input, blocks);
    *up_out = dot_iq1_m(up, input, blocks);
}

void dot_iq1_m_dual_2(const uint8_t * gate, const uint8_t * up,
                     const quant::block_q8_K * input, size_t blocks, float * output) {
    for (size_t token = 0; token < 2; ++token) {
        output[2 * token] = dot_iq1_m(gate, input + token * blocks, blocks);
        output[2 * token + 1] = dot_iq1_m(up, input + token * blocks, blocks);
    }
}

void dot_iq1_m_dual_4(const uint8_t * gate, const uint8_t * up,
                     const quant::block_q8_K * input, size_t blocks, float * output) {
    for (size_t token = 0; token < 4; ++token) {
        output[2 * token] = dot_iq1_m(gate, input + token * blocks, blocks);
        output[2 * token + 1] = dot_iq1_m(up, input + token * blocks, blocks);
    }
}

void dot_iq1_m_single_2(const uint8_t * weights, const quant::block_q8_K * input,
                       size_t blocks, float * output) {
    for (size_t token = 0; token < 2; ++token) {
        output[token] = dot_iq1_m(weights, input + token * blocks, blocks);
    }
}

void dot_iq1_m_single_4(const uint8_t * weights, const quant::block_q8_K * input,
                       size_t blocks, float * output) {
    for (size_t token = 0; token < 4; ++token) {
        output[token] = dot_iq1_m(weights, input + token * blocks, blocks);
    }
}

} // namespace ds41::cpu
