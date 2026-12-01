#include "cpu_moe_avx2.hpp"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>

namespace ds41::cpu {
namespace {

#define DS41_AVX2 __attribute__((target("avx2,fma,f16c")))

float half_to_float(uint16_t bits) {
    return _cvtsh_ss(bits);
}

// 符号付き int8 同士の積和。iq1s_grid は -1/0/1 を取るため、maddubs の
// 非符号オペランドを |x|、符号付きオペランドを x の符号で反転した y にする。
DS41_AVX2 inline __m256i mul_add_epi8(const __m256i x, const __m256i y) {
    const __m256i ax = _mm256_sign_epi8(x, x);
    const __m256i sy = _mm256_sign_epi8(y, x);
    return _mm256_maddubs_epi16(ax, sy);
}

DS41_AVX2 inline float hsum_float_8(__m256 value) {
    __m128 sum = _mm_add_ps(_mm256_castps256_ps128(value),
                            _mm256_extractf128_ps(value, 1));
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    sum = _mm_add_ss(sum, _mm_movehdup_ps(sum));
    return _mm_cvtss_f32(sum);
}

// 1 バイトの符号ビット列を 8 バイトの +1/-1 パターンへ展開する。
inline constexpr uint64_t expand_iq2_signs(uint8_t signs) {
    uint64_t pattern = 0;
    for (int i = 0; i < 8; ++i) {
        const uint64_t byte = ((signs >> i) & 1u) ? 0xffu : 0x01u;
        pattern |= byte << (8 * i);
    }
    return pattern;
}

// IQ2_XXS/XS は 7bit の符号添字を ksigns_iq2xs で引く。
inline constexpr std::array<uint64_t, 128> make_iq2_sign_table() {
    std::array<uint64_t, 128> table{};
    for (int i = 0; i < 128; ++i) {
        table[i] = expand_iq2_signs(quant::ksigns_iq2xs[i]);
    }
    return table;
}

// IQ2_S は生の 8bit 符号バイトをそのまま使う。
inline constexpr std::array<uint64_t, 256> make_iq2_sign_table8() {
    std::array<uint64_t, 256> table{};
    for (int i = 0; i < 256; ++i) {
        table[i] = expand_iq2_signs(static_cast<uint8_t>(i));
    }
    return table;
}

constexpr std::array<uint64_t, 128> kIq2SignTable = make_iq2_sign_table();
constexpr std::array<uint64_t, 256> kIq2SignTable8 = make_iq2_sign_table8();

DS41_AVX2 void dot_iq1_s_kernel(const quant::block_iq1_s * x, const quant::block_q8_K * y,
                                size_t nb, float * result) {
    const __m256i mone8 = _mm256_set1_epi8(1);
    __m256 accum = _mm256_setzero_ps();
    __m256 accum_delta = _mm256_setzero_ps();
    for (size_t i = 0; i < nb; ++i) {
        const int8_t * q8 = y[i].qs;
        const uint8_t * qs = x[i].qs;
        const uint16_t * qh = x[i].qh;
        __m256i sumi = _mm256_setzero_si256();
        __m256i sumi_delta = _mm256_setzero_si256();
        for (size_t ib = 0; ib < 8; ++ib) {
            const uint16_t h = qh[ib];
            const __m256i q1b = _mm256_set_epi64x(
                static_cast<long long>(quant::iq1s_grid[qs[4 * ib + 3] | ((h >> 1) & 0x700)]),
                static_cast<long long>(quant::iq1s_grid[qs[4 * ib + 2] | ((h << 2) & 0x700)]),
                static_cast<long long>(quant::iq1s_grid[qs[4 * ib + 1] | ((h << 5) & 0x700)]),
                static_cast<long long>(quant::iq1s_grid[qs[4 * ib + 0] | ((h << 8) & 0x700)]));
            const __m256i q8b = _mm256_loadu_si256(
                reinterpret_cast<const __m256i *>(q8 + 32 * ib));
            const int16_t scale = static_cast<int16_t>(2 * ((h >> 12) & 7) + 1);
            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(
                mul_add_epi8(q1b, q8b), _mm256_set1_epi16(scale)));
            const int16_t delta_scale = (h & 0x8000)
                ? static_cast<int16_t>(-scale) : scale;
            sumi_delta = _mm256_add_epi32(sumi_delta, _mm256_madd_epi16(
                _mm256_maddubs_epi16(mone8, q8b), _mm256_set1_epi16(delta_scale)));
        }
        const float d = y[i].d * half_to_float(x[i].d);
        accum = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), accum);
        accum_delta = _mm256_fmadd_ps(_mm256_set1_ps(d),
                                      _mm256_cvtepi32_ps(sumi_delta), accum_delta);
    }
    *result = hsum_float_8(accum) + quant::kIq1Delta * hsum_float_8(accum_delta);
}

DS41_AVX2 void dot_iq1_s_dual_kernel(const quant::block_iq1_s * gate,
                                     const quant::block_iq1_s * up,
                                     const quant::block_q8_K * y, size_t nb,
                                     float * gate_out, float * up_out) {
    const __m256i mone8 = _mm256_set1_epi8(1);
    __m256 accum_gate = _mm256_setzero_ps();
    __m256 accum_up = _mm256_setzero_ps();
    __m256 accum_gate_delta = _mm256_setzero_ps();
    __m256 accum_up_delta = _mm256_setzero_ps();
    for (size_t i = 0; i < nb; ++i) {
        const int8_t * q8 = y[i].qs;
        __m256i sumi_gate = _mm256_setzero_si256();
        __m256i sumi_up = _mm256_setzero_si256();
        __m256i sumi_gate_delta = _mm256_setzero_si256();
        __m256i sumi_up_delta = _mm256_setzero_si256();
        for (size_t ib = 0; ib < 8; ++ib) {
            const uint16_t hg = gate[i].qh[ib];
            const uint16_t hu = up[i].qh[ib];
            const __m256i q8b = _mm256_loadu_si256(
                reinterpret_cast<const __m256i *>(q8 + 32 * ib));
            const __m256i q8sum = _mm256_maddubs_epi16(mone8, q8b);
            const __m256i grid_gate = _mm256_set_epi64x(
                static_cast<long long>(quant::iq1s_grid[gate[i].qs[4 * ib + 3] | ((hg >> 1) & 0x700)]),
                static_cast<long long>(quant::iq1s_grid[gate[i].qs[4 * ib + 2] | ((hg << 2) & 0x700)]),
                static_cast<long long>(quant::iq1s_grid[gate[i].qs[4 * ib + 1] | ((hg << 5) & 0x700)]),
                static_cast<long long>(quant::iq1s_grid[gate[i].qs[4 * ib + 0] | ((hg << 8) & 0x700)]));
            const __m256i grid_up = _mm256_set_epi64x(
                static_cast<long long>(quant::iq1s_grid[up[i].qs[4 * ib + 3] | ((hu >> 1) & 0x700)]),
                static_cast<long long>(quant::iq1s_grid[up[i].qs[4 * ib + 2] | ((hu << 2) & 0x700)]),
                static_cast<long long>(quant::iq1s_grid[up[i].qs[4 * ib + 1] | ((hu << 5) & 0x700)]),
                static_cast<long long>(quant::iq1s_grid[up[i].qs[4 * ib + 0] | ((hu << 8) & 0x700)]));
            const int16_t scale_gate = static_cast<int16_t>(2 * ((hg >> 12) & 7) + 1);
            const int16_t scale_up = static_cast<int16_t>(2 * ((hu >> 12) & 7) + 1);
            sumi_gate = _mm256_add_epi32(sumi_gate, _mm256_madd_epi16(
                mul_add_epi8(grid_gate, q8b), _mm256_set1_epi16(scale_gate)));
            sumi_up = _mm256_add_epi32(sumi_up, _mm256_madd_epi16(
                mul_add_epi8(grid_up, q8b), _mm256_set1_epi16(scale_up)));
            const int16_t delta_gate = (hg & 0x8000)
                ? static_cast<int16_t>(-scale_gate) : scale_gate;
            const int16_t delta_up = (hu & 0x8000)
                ? static_cast<int16_t>(-scale_up) : scale_up;
            sumi_gate_delta = _mm256_add_epi32(sumi_gate_delta,
                _mm256_madd_epi16(q8sum, _mm256_set1_epi16(delta_gate)));
            sumi_up_delta = _mm256_add_epi32(sumi_up_delta,
                _mm256_madd_epi16(q8sum, _mm256_set1_epi16(delta_up)));
        }
        const float d = y[i].d;
        const float d_gate = d * half_to_float(gate[i].d);
        const float d_up = d * half_to_float(up[i].d);
        accum_gate = _mm256_fmadd_ps(_mm256_set1_ps(d_gate),
                                     _mm256_cvtepi32_ps(sumi_gate), accum_gate);
        accum_up = _mm256_fmadd_ps(_mm256_set1_ps(d_up),
                                   _mm256_cvtepi32_ps(sumi_up), accum_up);
        accum_gate_delta = _mm256_fmadd_ps(_mm256_set1_ps(d_gate),
                                           _mm256_cvtepi32_ps(sumi_gate_delta),
                                           accum_gate_delta);
        accum_up_delta = _mm256_fmadd_ps(_mm256_set1_ps(d_up),
                                         _mm256_cvtepi32_ps(sumi_up_delta),
                                         accum_up_delta);
    }
    *gate_out = hsum_float_8(accum_gate) + quant::kIq1Delta * hsum_float_8(accum_gate_delta);
    *up_out = hsum_float_8(accum_up) + quant::kIq1Delta * hsum_float_8(accum_up_delta);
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
            const __m128i packed = _mm_cvtsi64_si128(static_cast<long long>(quant::iq1s_grid[index]));
            const __m256 values = _mm256_add_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(packed)), _mm256_set1_ps(delta));
            _mm256_storeu_ps(output + 16 * g + 8 * p,
                             _mm256_mul_ps(values, _mm256_set1_ps(d * scale)));
        }
    }
}

DS41_AVX2 void dot_iq2_xxs_kernel(const quant::block_iq2_xxs * x,
                                  const quant::block_q8_K * y, size_t nb, float * result) {
    __m256 accum = _mm256_setzero_ps();
    for (size_t i = 0; i < nb; ++i) {
        const int8_t * q8 = y[i].qs;
        __m256i sumi = _mm256_setzero_si256();
        for (size_t ib = 0; ib < 8; ++ib) {
            const uint16_t lo = x[i].qs[4 * ib + 0];
            const uint16_t hi = x[i].qs[4 * ib + 1];
            const uint32_t high = static_cast<uint32_t>(x[i].qs[4 * ib + 2]) |
                                  (static_cast<uint32_t>(x[i].qs[4 * ib + 3]) << 16);
            const __m256i grid = _mm256_set_epi64x(
                static_cast<long long>(quant::iq2xxs_grid[hi >> 8]),
                static_cast<long long>(quant::iq2xxs_grid[hi & 0xff]),
                static_cast<long long>(quant::iq2xxs_grid[lo >> 8]),
                static_cast<long long>(quant::iq2xxs_grid[lo & 0xff]));
            const __m256i signs = _mm256_set_epi64x(
                static_cast<long long>(kIq2SignTable[(high >> 21) & 127]),
                static_cast<long long>(kIq2SignTable[(high >> 14) & 127]),
                static_cast<long long>(kIq2SignTable[(high >> 7) & 127]),
                static_cast<long long>(kIq2SignTable[high & 127]));
            const __m256i q8b = _mm256_loadu_si256(
                reinterpret_cast<const __m256i *>(q8 + 32 * ib));
            const int16_t scale = static_cast<int16_t>(2 * (high >> 28) + 1);
            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(
                _mm256_maddubs_epi16(grid, _mm256_sign_epi8(q8b, signs)),
                _mm256_set1_epi16(scale)));
        }
        const float d = y[i].d * half_to_float(x[i].d);
        accum = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), accum);
    }
    *result = 0.125f * hsum_float_8(accum);
}

DS41_AVX2 void dot_iq2_xs_kernel(const quant::block_iq2_xs * x,
                                 const quant::block_q8_K * y, size_t nb, float * result) {
    __m256 accum = _mm256_setzero_ps();
    for (size_t i = 0; i < nb; ++i) {
        const int8_t * q8 = y[i].qs;
        __m256i sumi = _mm256_setzero_si256();
        for (size_t ib = 0; ib < 8; ++ib) {
            const uint16_t p0 = x[i].qs[4 * ib + 0];
            const uint16_t p1 = x[i].qs[4 * ib + 1];
            const uint16_t p2 = x[i].qs[4 * ib + 2];
            const uint16_t p3 = x[i].qs[4 * ib + 3];
            const __m256i grid = _mm256_set_epi64x(
                static_cast<long long>(quant::iq2xs_grid[p3 & 511]),
                static_cast<long long>(quant::iq2xs_grid[p2 & 511]),
                static_cast<long long>(quant::iq2xs_grid[p1 & 511]),
                static_cast<long long>(quant::iq2xs_grid[p0 & 511]));
            const __m256i signs = _mm256_set_epi64x(
                static_cast<long long>(kIq2SignTable[p3 >> 9]),
                static_cast<long long>(kIq2SignTable[p2 >> 9]),
                static_cast<long long>(kIq2SignTable[p1 >> 9]),
                static_cast<long long>(kIq2SignTable[p0 >> 9]));
            const __m256i q8b = _mm256_loadu_si256(
                reinterpret_cast<const __m256i *>(q8 + 32 * ib));
            const uint8_t sc = x[i].scales[ib];
            const __m256i scale = _mm256_set_m128i(
                _mm_set1_epi16(static_cast<int16_t>(2 * (sc >> 4) + 1)),
                _mm_set1_epi16(static_cast<int16_t>(2 * (sc & 0xf) + 1)));
            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(
                _mm256_maddubs_epi16(grid, _mm256_sign_epi8(q8b, signs)), scale));
        }
        const float d = y[i].d * half_to_float(x[i].d);
        accum = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), accum);
    }
    *result = 0.125f * hsum_float_8(accum);
}

DS41_AVX2 void dot_iq2_s_kernel(const quant::block_iq2_s * x,
                                const quant::block_q8_K * y, size_t nb, float * result) {
    __m256 accum = _mm256_setzero_ps();
    for (size_t i = 0; i < nb; ++i) {
        const int8_t * q8 = y[i].qs;
        __m256i sumi = _mm256_setzero_si256();
        for (size_t ib = 0; ib < 8; ++ib) {
            const uint8_t * idx = x[i].qs + 4 * ib;
            const uint8_t * signs = x[i].qs + 32 + 4 * ib;
            const uint16_t h = x[i].qh[ib];
            const __m256i grid = _mm256_set_epi64x(
                static_cast<long long>(quant::iq2s_grid[idx[3] | ((h << 2) & 0x300)]),
                static_cast<long long>(quant::iq2s_grid[idx[2] | ((h << 4) & 0x300)]),
                static_cast<long long>(quant::iq2s_grid[idx[1] | ((h << 6) & 0x300)]),
                static_cast<long long>(quant::iq2s_grid[idx[0] | ((h << 8) & 0x300)]));
            const __m256i sign_bits = _mm256_set_epi64x(
                static_cast<long long>(kIq2SignTable8[signs[3]]),
                static_cast<long long>(kIq2SignTable8[signs[2]]),
                static_cast<long long>(kIq2SignTable8[signs[1]]),
                static_cast<long long>(kIq2SignTable8[signs[0]]));
            const __m256i q8b = _mm256_loadu_si256(
                reinterpret_cast<const __m256i *>(q8 + 32 * ib));
            const uint8_t sc = x[i].scales[ib];
            const __m256i scale = _mm256_set_m128i(
                _mm_set1_epi16(static_cast<int16_t>(2 * (sc >> 4) + 1)),
                _mm_set1_epi16(static_cast<int16_t>(2 * (sc & 0xf) + 1)));
            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(
                _mm256_maddubs_epi16(grid, _mm256_sign_epi8(q8b, sign_bits)), scale));
        }
        const float d = y[i].d * half_to_float(x[i].d);
        accum = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), accum);
    }
    *result = 0.125f * hsum_float_8(accum);
}

DS41_AVX2 double horizontal_sum(__m256d value) {
    __m128d sum = _mm_add_pd(_mm256_castpd256_pd128(value),
                             _mm256_extractf128_pd(value, 1));
    sum = _mm_add_pd(sum, _mm_unpackhi_pd(sum, sum));
    return _mm_cvtsd_f64(sum);
}

DS41_AVX2 float dot_block(const float * weights, const quant::block_q8_K & input) {
    __m256d low = _mm256_setzero_pd();
    __m256d high = _mm256_setzero_pd();
    for (size_t k = 0; k < 256; k += 8) {
        const __m256 w = _mm256_loadu_ps(weights + k);
        const __m256i q8 = _mm256_cvtepi8_epi32(
            _mm_loadl_epi64(reinterpret_cast<const __m128i *>(input.qs + k)));
        const __m256 product = _mm256_mul_ps(w, _mm256_cvtepi32_ps(q8));
        low = _mm256_add_pd(low, _mm256_cvtps_pd(_mm256_castps256_ps128(product)));
        high = _mm256_add_pd(high, _mm256_cvtps_pd(_mm256_extractf128_ps(product, 1)));
    }
    return static_cast<float>(input.d * (horizontal_sum(low) + horizontal_sum(high)));
}

int32_t nearest_int(float value) {
    const float shifted = value + 12582912.0f;
    int32_t bits = 0;
    std::memcpy(&bits, &shifted, sizeof(bits));
    return (bits & 0x007fffff) - 0x00400000;
}

#undef DS41_AVX2

float dot_by_type(quant::QuantType type, const uint8_t * weights,
                  const quant::block_q8_K * input, size_t blocks) {
    switch (type) {
        case quant::QuantType::IQ1_S: return dot_iq1_s(weights, input, blocks);
        case quant::QuantType::IQ1_M: return dot_iq1_m(weights, input, blocks);
        case quant::QuantType::IQ2_XXS: return dot_iq2_xxs(weights, input, blocks);
        case quant::QuantType::IQ2_XS: return dot_iq2_xs(weights, input, blocks);
        case quant::QuantType::IQ2_S: return dot_iq2_s(weights, input, blocks);
        default: throw std::invalid_argument("unsupported CPU expert type");
    }
}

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
    dot_iq1_s_kernel(reinterpret_cast<const quant::block_iq1_s *>(weights), input, blocks,
                     &result);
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
    dot_iq2_xxs_kernel(reinterpret_cast<const quant::block_iq2_xxs *>(weights), input, blocks,
                       &result);
    return result;
}

float dot_iq2_xs(const uint8_t * weights, const quant::block_q8_K * input, size_t blocks) {
    float result = 0.0f;
    dot_iq2_xs_kernel(reinterpret_cast<const quant::block_iq2_xs *>(weights), input, blocks,
                      &result);
    return result;
}

float dot_iq2_s(const uint8_t * weights, const quant::block_q8_K * input, size_t blocks) {
    float result = 0.0f;
    dot_iq2_s_kernel(reinterpret_cast<const quant::block_iq2_s *>(weights), input, blocks,
                     &result);
    return result;
}

void dot_iq1_s_dual_1(const uint8_t * gate, const uint8_t * up,
                     const quant::block_q8_K * input, size_t blocks,
                     float * gate_out, float * up_out) {
    dot_iq1_s_dual_kernel(reinterpret_cast<const quant::block_iq1_s *>(gate),
                          reinterpret_cast<const quant::block_iq1_s *>(up),
                          input, blocks, gate_out, up_out);
}

void dot_iq1_s_dual_2(const uint8_t * gate, const uint8_t * up,
                     const quant::block_q8_K * input, size_t blocks, float * output) {
    for (size_t token = 0; token < 2; ++token) {
        dot_iq1_s_dual_kernel(reinterpret_cast<const quant::block_iq1_s *>(gate),
                              reinterpret_cast<const quant::block_iq1_s *>(up),
                              input + token * blocks, blocks,
                              output + 2 * token, output + 2 * token + 1);
    }
}

void dot_iq1_s_dual_4(const uint8_t * gate, const uint8_t * up,
                     const quant::block_q8_K * input, size_t blocks, float * output) {
    for (size_t token = 0; token < 4; ++token) {
        dot_iq1_s_dual_kernel(reinterpret_cast<const quant::block_iq1_s *>(gate),
                              reinterpret_cast<const quant::block_iq1_s *>(up),
                              input + token * blocks, blocks,
                              output + 2 * token, output + 2 * token + 1);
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

namespace {

// フルエキスパート投入時の行チャンク幅。gate/up は 1 行が軽いので細かく、
// down は 1 行が重いので粗く分割して、キュー操作のオーバーヘッドを抑える。
constexpr size_t kFullGateChunkRows = 256;
constexpr size_t kFullDownChunkRows = 512;

} // namespace

struct CpuMoePool::Impl {
    enum class TaskKind : uint8_t { Legacy, FullGate, FullDown };

    // submit_full_experts で 1 エキスパートにつき 1 個だけ作る進行状態。
    // キュー内のタスクは生ポインタでこれを参照する。unique_ptr で保持するので
    // full_experts ベクターが再確保されても実体のアドレスは変わらない。
    struct FullExpert {
        CpuMoeRequest base;
        size_t gate_remaining = 0; // mutex 下でのみ更新
        size_t down_remaining = 0; // mutex 下でのみ更新
    };

    struct Task {
        TaskKind kind = TaskKind::Legacy;
        CpuMoeRequest request; // Legacy（従来 submit）のペイロード
        FullExpert * expert = nullptr;
        size_t row_begin = 0;
        size_t row_end = 0;
    };

    std::mutex mutex;
    std::condition_variable work_cv;
    std::condition_variable done_cv;
    std::deque<Task> queue;
    std::vector<std::unique_ptr<FullExpert>> full_experts;
    std::vector<std::thread> workers;
    std::atomic<bool> stop{false};
    std::atomic<size_t> pending{0};
    bool failed = false;

    // [begin, end) の gate/up + SwiGLU を activation に書く。
    void run_gate(const CpuMoeRequest & request, size_t begin, size_t end,
                  float * activation) {
        const size_t gate_stride = request.input_blocks * quant::block_bytes(request.gate_type);
        const size_t up_stride = request.input_blocks * quant::block_bytes(request.up_type);
        for (size_t row = begin; row < end; ++row) {
            const float gate = dot_by_type(request.gate_type, request.gate + row * gate_stride,
                                           request.input, request.input_blocks);
            const float up = dot_by_type(request.up_type, request.up + row * up_stride,
                                         request.input, request.input_blocks);
            const float clamped_gate = std::min(gate, 10.0f);
            const float clamped_up = std::max(-10.0f, std::min(10.0f, up));
            activation[row] = clamped_gate / (1.0f + std::exp(-clamped_gate)) * clamped_up;
        }
    }

    // [begin, end) の down を output に書く。mid は量子化済みであること。
    void run_down(const CpuMoeRequest & request, size_t begin, size_t end) {
        const size_t down_stride = request.mid_blocks * quant::block_bytes(request.down_type);
        for (size_t row = begin; row < end; ++row) {
            const float value = dot_by_type(request.down_type, request.down + row * down_stride,
                                            request.mid, request.mid_blocks);
            request.output[row] = request.weight * value;
        }
    }

    void process(const CpuMoeRequest & request) {
        if (request.timeout != nullptr && request.timeout->load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lock(mutex);
            failed = true;
            return;
        }
        if (request.gate == nullptr || request.up == nullptr || request.down == nullptr ||
            request.input == nullptr || request.mid == nullptr || request.output == nullptr ||
            request.input_blocks == 0 || request.mid_blocks == 0 ||
            request.gate_rows == 0 || request.down_rows == 0) {
            std::lock_guard<std::mutex> lock(mutex);
            failed = true;
            return;
        }
        const bool chunked = request.row_end != 0;
        std::vector<float> local_activation;
        float * activation = request.activation;
        if (activation == nullptr) {
            local_activation.resize(request.gate_rows);
            activation = local_activation.data();
        }
        const size_t rows = request.phase == 0 ? request.gate_rows : request.down_rows;
        const size_t begin = std::min(request.row_begin, rows);
        const size_t end = request.row_end == 0 ? rows : std::min(request.row_end, rows);
        // phase 1 のチャンクは gate/up を再計算しない（従来挙動を維持）。
        run_gate(request, (!chunked || request.phase == 0) ? begin : end, end, activation);
        if (chunked && request.phase == 0) return;
        quantize_q8_k(activation, request.mid, request.mid_blocks);
        const size_t down_begin = chunked ? std::min(request.row_begin, request.down_rows) : 0;
        const size_t down_end = chunked ? std::min(request.row_end, request.down_rows)
                                        : request.down_rows;
        run_down(request, down_begin, down_end);
    }

    static bool valid_full_expert(const CpuMoeRequest & request) {
        return request.gate != nullptr && request.up != nullptr && request.down != nullptr &&
               request.input != nullptr && request.activation != nullptr &&
               request.mid != nullptr && request.output != nullptr &&
               request.input_blocks != 0 && request.mid_blocks != 0 &&
               request.gate_rows != 0 && request.down_rows != 0;
    }

    // mutex 保持前提。down チャンクを積み、pending を加算する。積んだ数を返す。
    size_t enqueue_down_locked(FullExpert & expert) {
        const CpuMoeRequest & base = expert.base;
        size_t begin = 0;
        size_t chunks = 0;
        while (begin < base.down_rows) {
            const size_t end = std::min(begin + kFullDownChunkRows, base.down_rows);
            Task task;
            task.kind = TaskKind::FullDown;
            task.expert = &expert;
            task.row_begin = begin;
            task.row_end = end;
            queue.push_back(std::move(task));
            ++chunks;
            begin = end;
        }
        expert.down_remaining = chunks;
        pending.fetch_add(chunks, std::memory_order_release);
        return chunks;
    }

    // mutex 保持前提。フルエキスパート状態を解放する。全 down タスク完了後にのみ呼ぶ。
    void release_expert_locked(FullExpert * expert) {
        full_experts.erase(
            std::remove_if(full_experts.begin(), full_experts.end(),
                           [expert](const std::unique_ptr<FullExpert> & entry) {
                               return entry.get() == expert;
                           }),
            full_experts.end());
    }

    // gate/up チャンク 1 個を処理する。担当エキスパートの最後のチャンクなら、
    // mid を 1 回だけ量子化して down チャンクを投入する。
    void run_full_gate_task(const Task & task) {
        FullExpert * expert = task.expert;
        const CpuMoeRequest & base = expert->base;
        run_gate(base, task.row_begin, task.row_end, base.activation);

        bool last = false;
        {
            std::lock_guard<std::mutex> lock(mutex);
            // 残数カウンタは必ず mutex 下で減らす。最後の 1 個を観測した
            // スレッドだけが phase 遷移を起こすので、遷移の取りこぼしはない。
            if (--expert->gate_remaining == 0) {
                last = true;
            } else {
                pending.fetch_sub(1, std::memory_order_acq_rel);
            }
        }
        if (!last) {
            return;
        }

        // このタスクは down 投入まで pending に数えられたままなので、
        // 量子化中に wait_idle() が pending==0 を観測して早期復帰することはない。
        quantize_q8_k(base.activation, base.mid, base.mid_blocks);

        bool enqueued = false;
        {
            std::lock_guard<std::mutex> lock(mutex);
            enqueued = enqueue_down_locked(*expert) != 0;
            if (!enqueued) {
                // down_rows == 0 の防御経路。状態を即解放する。
                release_expert_locked(expert);
            }
            // down チャンクは加算済み。最後に gate タスク自身を retire する。
            pending.fetch_sub(1, std::memory_order_acq_rel);
        }
        if (enqueued) {
            work_cv.notify_all();
        }
    }

    // down チャンク 1 個を処理する。最後の 1 個でエキスパート状態を解放する。
    void run_full_down_task(const Task & task) {
        FullExpert * expert = task.expert;
        const CpuMoeRequest & base = expert->base;
        run_down(base, task.row_begin, task.row_end);

        bool last = false;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (--expert->down_remaining == 0) {
                last = true;
            }
            // 完了カウントの更新と通知の判定を同じ mutex 下で行う。
            pending.fetch_sub(1, std::memory_order_acq_rel);
            if (last) {
                release_expert_locked(expert);
            }
        }
    }

    void run_legacy_task(const CpuMoeRequest & request) {
        process(request);
        // 完了カウントの更新と通知を同じ mutex 下で行う。
        // ロック外での更新では待機側の予測評価と競合し通知を取りこぼせる。
        std::lock_guard<std::mutex> lock(mutex);
        pending.fetch_sub(1, std::memory_order_acq_rel);
    }

    void worker_main() {
        while (!stop.load(std::memory_order_acquire)) {
            for (size_t spin = 0; spin < 1024 && pending.load(std::memory_order_relaxed) == 0;
                 ++spin) {
                _mm_pause();
            }
            Task task;
            {
                std::unique_lock<std::mutex> lock(mutex);
                work_cv.wait(lock, [&]() { return stop.load(std::memory_order_acquire) ||
                                                   !queue.empty(); });
                if (stop.load(std::memory_order_acquire)) {
                    return;
                }
                task = std::move(queue.front());
                queue.pop_front();
            }
            switch (task.kind) {
                case TaskKind::Legacy:
                    run_legacy_task(task.request);
                    break;
                case TaskKind::FullGate:
                    run_full_gate_task(task);
                    break;
                case TaskKind::FullDown:
                    run_full_down_task(task);
                    break;
            }
            done_cv.notify_all();
        }
    }
};

CpuMoePool::CpuMoePool() = default;

CpuMoePool::~CpuMoePool() {
    stop();
}

bool CpuMoePool::start(uint32_t threads) {
    if (impl_ != nullptr) {
        return false;
    }
    impl_ = std::make_unique<Impl>();
    const size_t count = std::max<size_t>(1, std::min<size_t>(64, threads));
    impl_->workers.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        impl_->workers.emplace_back([this]() { impl_->worker_main(); });
    }
    return true;
}

void CpuMoePool::submit(const CpuMoeRequest & request) {
    if (impl_ == nullptr) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        Impl::Task task;
        task.kind = Impl::TaskKind::Legacy;
        task.request = request;
        impl_->queue.push_back(std::move(task));
        impl_->pending.fetch_add(1, std::memory_order_release);
    }
    impl_->work_cv.notify_one();
}

void CpuMoePool::submit_full_experts(const std::vector<CpuMoeRequest> & experts) {
    if (impl_ == nullptr || experts.empty()) {
        return;
    }
    size_t enqueued = 0;
    {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        for (const CpuMoeRequest & request : experts) {
            if (request.timeout != nullptr &&
                request.timeout->load(std::memory_order_acquire)) {
                impl_->failed = true;
                continue;
            }
            if (!Impl::valid_full_expert(request)) {
                impl_->failed = true;
                continue;
            }
            // 1 エキスパートにつき 1 個だけ確保する（チャンクごとの確保はしない）。
            auto state = std::make_unique<Impl::FullExpert>();
            state->base = request;
            state->base.row_begin = 0;
            state->base.row_end = 0;
            state->base.phase = 0;
            // 先に所有を確定させ、キュー投入が例外を投げても宙に浮いた
            // タスクポインタを残さない。
            impl_->full_experts.push_back(std::move(state));
            Impl::FullExpert * expert = impl_->full_experts.back().get();

            size_t chunks = 0;
            size_t begin = 0;
            while (begin < expert->base.gate_rows) {
                const size_t end = std::min(begin + kFullGateChunkRows, expert->base.gate_rows);
                Impl::Task task;
                task.kind = Impl::TaskKind::FullGate;
                task.expert = expert;
                task.row_begin = begin;
                task.row_end = end;
                impl_->queue.push_back(std::move(task));
                ++chunks;
                begin = end;
            }
            expert->gate_remaining = chunks;
            // 投入と pending 加算を同じ mutex 下で行い、wait_idle() との競合を防ぐ。
            impl_->pending.fetch_add(chunks, std::memory_order_release);
            enqueued += chunks;
        }
    }
    if (enqueued != 0) {
        // 複数エキスパート分の gate チャンクを一括投入するので全員を起こす。
        impl_->work_cv.notify_all();
    }
}

bool CpuMoePool::wait_idle() {
    if (impl_ == nullptr) {
        return true;
    }
    std::unique_lock<std::mutex> lock(impl_->mutex);
    impl_->done_cv.wait(lock, [&]() { return impl_->pending.load(std::memory_order_acquire) == 0; });
    return !impl_->failed;
}

void CpuMoePool::stop() {
    if (impl_ == nullptr) {
        return;
    }
    impl_->stop.store(true, std::memory_order_release);
    impl_->work_cv.notify_all();
    for (auto & worker : impl_->workers) {
        if (worker.joinable()) {
            worker.join();
        }
    }
    impl_.reset();
}

} // namespace ds41::cpu
