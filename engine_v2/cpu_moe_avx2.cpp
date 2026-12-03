#include "cpu_moe_avx2.hpp"
#include "cpu_topology.hpp"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>
#include <pthread.h>
#include <sched.h>
#include <cstring>
#include <cstdlib>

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

// 同じ入力 q8_K ブロックを 1 度だけ読み、gate/up の内積を同時に進める。
// 演算順は単独内積と同じ（整数和 -> d 乗算 -> FMA -> 水平和）なのでビット一致する。
DS41_AVX2 void dot_iq2_xxs_dual_kernel(const quant::block_iq2_xxs * gate,
                                       const quant::block_iq2_xxs * up,
                                       const quant::block_q8_K * y, size_t nb,
                                       float * gate_out, float * up_out) {
    __m256 accum_gate = _mm256_setzero_ps();
    __m256 accum_up = _mm256_setzero_ps();
    for (size_t i = 0; i < nb; ++i) {
        const int8_t * q8 = y[i].qs;
        __m256i sumi_gate = _mm256_setzero_si256();
        __m256i sumi_up = _mm256_setzero_si256();
        for (size_t ib = 0; ib < 8; ++ib) {
            const uint16_t glo = gate[i].qs[4 * ib + 0];
            const uint16_t ghi = gate[i].qs[4 * ib + 1];
            const uint32_t ghigh = static_cast<uint32_t>(gate[i].qs[4 * ib + 2]) |
                                   (static_cast<uint32_t>(gate[i].qs[4 * ib + 3]) << 16);
            const __m256i grid_gate = _mm256_set_epi64x(
                static_cast<long long>(quant::iq2xxs_grid[ghi >> 8]),
                static_cast<long long>(quant::iq2xxs_grid[ghi & 0xff]),
                static_cast<long long>(quant::iq2xxs_grid[glo >> 8]),
                static_cast<long long>(quant::iq2xxs_grid[glo & 0xff]));
            const __m256i signs_gate = _mm256_set_epi64x(
                static_cast<long long>(kIq2SignTable[(ghigh >> 21) & 127]),
                static_cast<long long>(kIq2SignTable[(ghigh >> 14) & 127]),
                static_cast<long long>(kIq2SignTable[(ghigh >> 7) & 127]),
                static_cast<long long>(kIq2SignTable[ghigh & 127]));
            const uint16_t ulo = up[i].qs[4 * ib + 0];
            const uint16_t uhi = up[i].qs[4 * ib + 1];
            const uint32_t uhigh = static_cast<uint32_t>(up[i].qs[4 * ib + 2]) |
                                   (static_cast<uint32_t>(up[i].qs[4 * ib + 3]) << 16);
            const __m256i grid_up = _mm256_set_epi64x(
                static_cast<long long>(quant::iq2xxs_grid[uhi >> 8]),
                static_cast<long long>(quant::iq2xxs_grid[uhi & 0xff]),
                static_cast<long long>(quant::iq2xxs_grid[ulo >> 8]),
                static_cast<long long>(quant::iq2xxs_grid[ulo & 0xff]));
            const __m256i signs_up = _mm256_set_epi64x(
                static_cast<long long>(kIq2SignTable[(uhigh >> 21) & 127]),
                static_cast<long long>(kIq2SignTable[(uhigh >> 14) & 127]),
                static_cast<long long>(kIq2SignTable[(uhigh >> 7) & 127]),
                static_cast<long long>(kIq2SignTable[uhigh & 127]));
            const __m256i q8b = _mm256_loadu_si256(
                reinterpret_cast<const __m256i *>(q8 + 32 * ib));
            const int16_t scale_gate = static_cast<int16_t>(2 * (ghigh >> 28) + 1);
            const int16_t scale_up = static_cast<int16_t>(2 * (uhigh >> 28) + 1);
            sumi_gate = _mm256_add_epi32(sumi_gate, _mm256_madd_epi16(
                _mm256_maddubs_epi16(grid_gate, _mm256_sign_epi8(q8b, signs_gate)),
                _mm256_set1_epi16(scale_gate)));
            sumi_up = _mm256_add_epi32(sumi_up, _mm256_madd_epi16(
                _mm256_maddubs_epi16(grid_up, _mm256_sign_epi8(q8b, signs_up)),
                _mm256_set1_epi16(scale_up)));
        }
        const float d = y[i].d;
        const float d_gate = d * half_to_float(gate[i].d);
        const float d_up = d * half_to_float(up[i].d);
        accum_gate = _mm256_fmadd_ps(_mm256_set1_ps(d_gate),
                                     _mm256_cvtepi32_ps(sumi_gate), accum_gate);
        accum_up = _mm256_fmadd_ps(_mm256_set1_ps(d_up),
                                   _mm256_cvtepi32_ps(sumi_up), accum_up);
    }
    *gate_out = 0.125f * hsum_float_8(accum_gate);
    *up_out = 0.125f * hsum_float_8(accum_up);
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

DS41_AVX2 void dot_iq2_xs_dual_kernel(const quant::block_iq2_xs * gate,
                                      const quant::block_iq2_xs * up,
                                      const quant::block_q8_K * y, size_t nb,
                                      float * gate_out, float * up_out) {
    __m256 accum_gate = _mm256_setzero_ps();
    __m256 accum_up = _mm256_setzero_ps();
    for (size_t i = 0; i < nb; ++i) {
        const int8_t * q8 = y[i].qs;
        __m256i sumi_gate = _mm256_setzero_si256();
        __m256i sumi_up = _mm256_setzero_si256();
        for (size_t ib = 0; ib < 8; ++ib) {
            const uint16_t gp0 = gate[i].qs[4 * ib + 0];
            const uint16_t gp1 = gate[i].qs[4 * ib + 1];
            const uint16_t gp2 = gate[i].qs[4 * ib + 2];
            const uint16_t gp3 = gate[i].qs[4 * ib + 3];
            const __m256i grid_gate = _mm256_set_epi64x(
                static_cast<long long>(quant::iq2xs_grid[gp3 & 511]),
                static_cast<long long>(quant::iq2xs_grid[gp2 & 511]),
                static_cast<long long>(quant::iq2xs_grid[gp1 & 511]),
                static_cast<long long>(quant::iq2xs_grid[gp0 & 511]));
            const __m256i signs_gate = _mm256_set_epi64x(
                static_cast<long long>(kIq2SignTable[gp3 >> 9]),
                static_cast<long long>(kIq2SignTable[gp2 >> 9]),
                static_cast<long long>(kIq2SignTable[gp1 >> 9]),
                static_cast<long long>(kIq2SignTable[gp0 >> 9]));
            const uint16_t up0 = up[i].qs[4 * ib + 0];
            const uint16_t up1 = up[i].qs[4 * ib + 1];
            const uint16_t up2 = up[i].qs[4 * ib + 2];
            const uint16_t up3 = up[i].qs[4 * ib + 3];
            const __m256i grid_up = _mm256_set_epi64x(
                static_cast<long long>(quant::iq2xs_grid[up3 & 511]),
                static_cast<long long>(quant::iq2xs_grid[up2 & 511]),
                static_cast<long long>(quant::iq2xs_grid[up1 & 511]),
                static_cast<long long>(quant::iq2xs_grid[up0 & 511]));
            const __m256i signs_up = _mm256_set_epi64x(
                static_cast<long long>(kIq2SignTable[up3 >> 9]),
                static_cast<long long>(kIq2SignTable[up2 >> 9]),
                static_cast<long long>(kIq2SignTable[up1 >> 9]),
                static_cast<long long>(kIq2SignTable[up0 >> 9]));
            const __m256i q8b = _mm256_loadu_si256(
                reinterpret_cast<const __m256i *>(q8 + 32 * ib));
            const uint8_t gsc = gate[i].scales[ib];
            const __m256i gscale = _mm256_set_m128i(
                _mm_set1_epi16(static_cast<int16_t>(2 * (gsc >> 4) + 1)),
                _mm_set1_epi16(static_cast<int16_t>(2 * (gsc & 0xf) + 1)));
            const uint8_t usc = up[i].scales[ib];
            const __m256i uscale = _mm256_set_m128i(
                _mm_set1_epi16(static_cast<int16_t>(2 * (usc >> 4) + 1)),
                _mm_set1_epi16(static_cast<int16_t>(2 * (usc & 0xf) + 1)));
            sumi_gate = _mm256_add_epi32(sumi_gate, _mm256_madd_epi16(
                _mm256_maddubs_epi16(grid_gate, _mm256_sign_epi8(q8b, signs_gate)), gscale));
            sumi_up = _mm256_add_epi32(sumi_up, _mm256_madd_epi16(
                _mm256_maddubs_epi16(grid_up, _mm256_sign_epi8(q8b, signs_up)), uscale));
        }
        const float d = y[i].d;
        const float d_gate = d * half_to_float(gate[i].d);
        const float d_up = d * half_to_float(up[i].d);
        accum_gate = _mm256_fmadd_ps(_mm256_set1_ps(d_gate),
                                     _mm256_cvtepi32_ps(sumi_gate), accum_gate);
        accum_up = _mm256_fmadd_ps(_mm256_set1_ps(d_up),
                                   _mm256_cvtepi32_ps(sumi_up), accum_up);
    }
    *gate_out = 0.125f * hsum_float_8(accum_gate);
    *up_out = 0.125f * hsum_float_8(accum_up);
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

DS41_AVX2 void dot_iq2_s_dual_kernel(const quant::block_iq2_s * gate,
                                     const quant::block_iq2_s * up,
                                     const quant::block_q8_K * y, size_t nb,
                                     float * gate_out, float * up_out) {
    __m256 accum_gate = _mm256_setzero_ps();
    __m256 accum_up = _mm256_setzero_ps();
    for (size_t i = 0; i < nb; ++i) {
        const int8_t * q8 = y[i].qs;
        __m256i sumi_gate = _mm256_setzero_si256();
        __m256i sumi_up = _mm256_setzero_si256();
        for (size_t ib = 0; ib < 8; ++ib) {
            const uint8_t * gidx = gate[i].qs + 4 * ib;
            const uint8_t * gsigns = gate[i].qs + 32 + 4 * ib;
            const uint16_t gh = gate[i].qh[ib];
            const __m256i grid_gate = _mm256_set_epi64x(
                static_cast<long long>(quant::iq2s_grid[gidx[3] | ((gh << 2) & 0x300)]),
                static_cast<long long>(quant::iq2s_grid[gidx[2] | ((gh << 4) & 0x300)]),
                static_cast<long long>(quant::iq2s_grid[gidx[1] | ((gh << 6) & 0x300)]),
                static_cast<long long>(quant::iq2s_grid[gidx[0] | ((gh << 8) & 0x300)]));
            const __m256i sign_bits_gate = _mm256_set_epi64x(
                static_cast<long long>(kIq2SignTable8[gsigns[3]]),
                static_cast<long long>(kIq2SignTable8[gsigns[2]]),
                static_cast<long long>(kIq2SignTable8[gsigns[1]]),
                static_cast<long long>(kIq2SignTable8[gsigns[0]]));
            const uint8_t * uidx = up[i].qs + 4 * ib;
            const uint8_t * usigns = up[i].qs + 32 + 4 * ib;
            const uint16_t uh = up[i].qh[ib];
            const __m256i grid_up = _mm256_set_epi64x(
                static_cast<long long>(quant::iq2s_grid[uidx[3] | ((uh << 2) & 0x300)]),
                static_cast<long long>(quant::iq2s_grid[uidx[2] | ((uh << 4) & 0x300)]),
                static_cast<long long>(quant::iq2s_grid[uidx[1] | ((uh << 6) & 0x300)]),
                static_cast<long long>(quant::iq2s_grid[uidx[0] | ((uh << 8) & 0x300)]));
            const __m256i sign_bits_up = _mm256_set_epi64x(
                static_cast<long long>(kIq2SignTable8[usigns[3]]),
                static_cast<long long>(kIq2SignTable8[usigns[2]]),
                static_cast<long long>(kIq2SignTable8[usigns[1]]),
                static_cast<long long>(kIq2SignTable8[usigns[0]]));
            const __m256i q8b = _mm256_loadu_si256(
                reinterpret_cast<const __m256i *>(q8 + 32 * ib));
            const uint8_t gsc = gate[i].scales[ib];
            const __m256i gscale = _mm256_set_m128i(
                _mm_set1_epi16(static_cast<int16_t>(2 * (gsc >> 4) + 1)),
                _mm_set1_epi16(static_cast<int16_t>(2 * (gsc & 0xf) + 1)));
            const uint8_t usc = up[i].scales[ib];
            const __m256i uscale = _mm256_set_m128i(
                _mm_set1_epi16(static_cast<int16_t>(2 * (usc >> 4) + 1)),
                _mm_set1_epi16(static_cast<int16_t>(2 * (usc & 0xf) + 1)));
            sumi_gate = _mm256_add_epi32(sumi_gate, _mm256_madd_epi16(
                _mm256_maddubs_epi16(grid_gate, _mm256_sign_epi8(q8b, sign_bits_gate)), gscale));
            sumi_up = _mm256_add_epi32(sumi_up, _mm256_madd_epi16(
                _mm256_maddubs_epi16(grid_up, _mm256_sign_epi8(q8b, sign_bits_up)), uscale));
        }
        const float d = y[i].d;
        const float d_gate = d * half_to_float(gate[i].d);
        const float d_up = d * half_to_float(up[i].d);
        accum_gate = _mm256_fmadd_ps(_mm256_set1_ps(d_gate),
                                     _mm256_cvtepi32_ps(sumi_gate), accum_gate);
        accum_up = _mm256_fmadd_ps(_mm256_set1_ps(d_up),
                                   _mm256_cvtepi32_ps(sumi_up), accum_up);
    }
    *gate_out = 0.125f * hsum_float_8(accum_gate);
    *up_out = 0.125f * hsum_float_8(accum_up);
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

// gate/up が同じ整数量子化なら 1 回の q8_K ロードで両方の内積を求める。
// それ以外（IQ1_M など）は従来どおり個別に計算する。
inline void dot_gate_up_row(quant::QuantType type, const uint8_t * gate,
                            const uint8_t * up, const quant::block_q8_K * input,
                            size_t blocks, float * gate_out, float * up_out) {
    switch (type) {
        case quant::QuantType::IQ1_S:
            dot_iq1_s_dual_kernel(reinterpret_cast<const quant::block_iq1_s *>(gate),
                                  reinterpret_cast<const quant::block_iq1_s *>(up),
                                  input, blocks, gate_out, up_out);
            return;
        case quant::QuantType::IQ2_XXS:
            dot_iq2_xxs_dual_kernel(reinterpret_cast<const quant::block_iq2_xxs *>(gate),
                                    reinterpret_cast<const quant::block_iq2_xxs *>(up),
                                    input, blocks, gate_out, up_out);
            return;
        case quant::QuantType::IQ2_XS:
            dot_iq2_xs_dual_kernel(reinterpret_cast<const quant::block_iq2_xs *>(gate),
                                   reinterpret_cast<const quant::block_iq2_xs *>(up),
                                   input, blocks, gate_out, up_out);
            return;
        case quant::QuantType::IQ2_S:
            dot_iq2_s_dual_kernel(reinterpret_cast<const quant::block_iq2_s *>(gate),
                                  reinterpret_cast<const quant::block_iq2_s *>(up),
                                  input, blocks, gate_out, up_out);
            return;
        default:
            *gate_out = dot_by_type(type, gate, input, blocks);
            *up_out = dot_by_type(type, up, input, blocks);
            return;
    }
}

} // namespace

namespace {

#define DS41_AVX2 __attribute__((target("avx2,fma,f16c")))

// q8_K 量子化の AVX2 版。スカラー版と 1 ビットも違わない結果になるよう、
// - amax は最大値の比較のみベクトル化し、最大値を取る先頭要素の選択は
//   スカラー版と同じ「最初にその絶対値へ到達した要素」で行う
// - nearest_int は同じマジックナンバー丸め（round-to-nearest-even）を
//   int32 ベクトルで再現する
// - bsums は int8 のまま maddubs/madd で 16 要素ずつ合計する
// ようにしている。
DS41_AVX2 void quantize_q8_k_avx2(const float * input, quant::block_q8_K * output,
                                  size_t blocks) {
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 magic = _mm256_set1_ps(12582912.0f);
    const __m256i low_mask = _mm256_set1_epi32(0x007fffff);
    const __m256i round_bias = _mm256_set1_epi32(0x00400000);
    const __m256i q8_max = _mm256_set1_epi32(127);
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i pack_order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    for (size_t block = 0; block < blocks; ++block) {
        const float * values = input + block * 256;
        quant::block_q8_K & target = output[block];

        __m256 vmax = _mm256_setzero_ps();
        for (size_t i = 0; i < 256; i += 8) {
            const __m256 v = _mm256_loadu_ps(values + i);
            const __m256 magnitude = _mm256_and_ps(abs_mask, v);
            // スカラー版の `magnitude > amax` と同じく、NaN は比較が偽になるので
            // 決して選ばれない（maxps は NaN を返し得るため使わない）。
            vmax = _mm256_blendv_ps(vmax, magnitude,
                                    _mm256_cmp_ps(magnitude, vmax, _CMP_GT_OQ));
        }
        __m128 m = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        m = _mm_max_ss(m, _mm_movehdup_ps(m));
        const float amax = _mm_cvtss_f32(m);
        if (amax == 0.0f) {
            // 全要素が 0（または NaN のみ）。スカラー版と同じくゼロブロック。
            target = {};
            continue;
        }

        // スカラー版は |v| > amax の厳密比較で最大値を選ぶため、同じ絶対値を
        // 持つ要素が複数ある場合は先頭が選ばれる。この順序を保つ。
        float maximum = 0.0f;
        {
            const __m256 limit = _mm256_set1_ps(amax);
            for (size_t i = 0; i < 256; i += 8) {
                const __m256 v = _mm256_loadu_ps(values + i);
                const __m256 hit = _mm256_cmp_ps(_mm256_and_ps(abs_mask, v),
                                                 limit, _CMP_EQ_OQ);
                const int mask = _mm256_movemask_ps(hit);
                if (mask != 0) {
                    maximum = values[i + static_cast<size_t>(__builtin_ctz(mask))];
                    break;
                }
            }
        }

        const float inverse = -127.0f / maximum;
        target.d = 1.0f / inverse;
        const __m256 scale = _mm256_set1_ps(inverse);
        uint8_t * qs = reinterpret_cast<uint8_t *>(target.qs);
        for (size_t i = 0; i < 256; i += 32) {
            __m256i packed[4];
            for (size_t part = 0; part < 4; ++part) {
                const __m256 v = _mm256_loadu_ps(values + i + part * 8);
                const __m256 shifted = _mm256_add_ps(_mm256_mul_ps(v, scale), magic);
                __m256i q = _mm256_sub_epi32(
                    _mm256_and_si256(_mm256_castps_si256(shifted), low_mask), round_bias);
                packed[part] = _mm256_min_epi32(q, q8_max);
            }
            // 32 個の int32 を int8 へ詰め、順序を [a0-3 a4-7 b0-3 b4-7 ...] に直す。
            const __m256i p01 = _mm256_packs_epi32(packed[0], packed[1]);
            const __m256i p23 = _mm256_packs_epi32(packed[2], packed[3]);
            __m256i bytes = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23),
                                                        pack_order);
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(qs + i), bytes);
            // 16 バイトずつ 2 グループの合計を求める。
            const __m256i sums16 = _mm256_maddubs_epi16(ones8, bytes);
            const __m256i sums32 = _mm256_madd_epi16(sums16, ones16);
            __m128i lo = _mm256_castsi256_si128(sums32);
            __m128i hi = _mm256_extracti128_si256(sums32, 1);
            lo = _mm_hadd_epi32(lo, lo);
            lo = _mm_hadd_epi32(lo, lo);
            hi = _mm_hadd_epi32(hi, hi);
            hi = _mm_hadd_epi32(hi, hi);
            target.bsums[2 * (i / 32)] = static_cast<int16_t>(_mm_cvtsi128_si32(lo));
            target.bsums[2 * (i / 32) + 1] = static_cast<int16_t>(_mm_cvtsi128_si32(hi));
        }
    }
}

#undef DS41_AVX2

} // namespace

void quantize_q8_k(const float * input, quant::block_q8_K * output, size_t blocks) {
    quantize_q8_k_avx2(input, output, blocks);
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

void dot_iq2_xxs_dual_1(const uint8_t * gate, const uint8_t * up,
                        const quant::block_q8_K * input, size_t blocks,
                        float * gate_out, float * up_out) {
    dot_iq2_xxs_dual_kernel(reinterpret_cast<const quant::block_iq2_xxs *>(gate),
                            reinterpret_cast<const quant::block_iq2_xxs *>(up),
                            input, blocks, gate_out, up_out);
}

void dot_iq2_xs_dual_1(const uint8_t * gate, const uint8_t * up,
                       const quant::block_q8_K * input, size_t blocks,
                       float * gate_out, float * up_out) {
    dot_iq2_xs_dual_kernel(reinterpret_cast<const quant::block_iq2_xs *>(gate),
                           reinterpret_cast<const quant::block_iq2_xs *>(up),
                           input, blocks, gate_out, up_out);
}

void dot_iq2_s_dual_1(const uint8_t * gate, const uint8_t * up,
                      const quant::block_q8_K * input, size_t blocks,
                      float * gate_out, float * up_out) {
    dot_iq2_s_dual_kernel(reinterpret_cast<const quant::block_iq2_s *>(gate),
                          reinterpret_cast<const quant::block_iq2_s *>(up),
                          input, blocks, gate_out, up_out);
}

namespace {

// フルエキスパート投入時の行チャンク幅。32 スレッドで 6*nt エキスパートが
// 同時に走るとき、1 タスクが 1 エキスパートの全行を担当するようにして
// 出力バッファの false sharing を避ける。
// 計時用: steady_clock の ns 差。計時無効時は絶対に呼ばない。
static int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

constexpr size_t kFullGateChunkRows = 32;
constexpr size_t kFullDownChunkRows = 64;

// 事前確保する固定配列の上限。エキスパート 1 個あたり gate 1 + down 1 = 2 タスク
// なので、kMaxExperts=512 でも 1024 タスクに収まる。
constexpr size_t kMaxTasks = 4096;
constexpr size_t kMaxExperts = 512;
constexpr size_t kMaxLegacy = 256;

// 空振り時に _mm_pause で回す回数と、ブロックへ移るまでの連続空振り回数。
// 数十マイクロ秒だけスピンし、その後は condition_variable で眠るので、
// アイドル時の CPU 使用率はほぼ 0 に保たれる。
constexpr int kSpinPauseIterations = 64;
constexpr int kSpinBeforeBlock = 32;

size_t chunk_count(size_t rows, size_t chunk_rows) {
    return (rows + chunk_rows - 1) / chunk_rows;
}

} // namespace

struct CpuMoePool::Impl {
    enum class TaskKind : uint8_t { Legacy = 0, FullGate = 1, FullDown = 2 };

    // タスク配列の 1 スロット。エキスパートはインデックスで参照するため、
    // 配列の置き場所が変わってもポインタが無効になることはない。
    struct Task {
        TaskKind kind = TaskKind::Legacy;
        uint32_t expert = 0;
        uint32_t legacy = 0;
        uint32_t begin = 0;
        uint32_t end = 0;
    };

    // 1 エキスパート分の進行状態。キュー内のタスクからはインデックス越しに
    // 触る。gate の残数・down の残数・mid 量子化完了はすべて atomic なので、
    // ホットパスで mutex を取らない。
    struct FullExpert {
        CpuMoeRequest base;
        std::atomic<uint32_t> gate_remaining{0};
        std::atomic<uint32_t> down_remaining{0};
        std::atomic<bool> ready{false};
    };

    struct Scratch {
        // legacy 経路で activation が未指定のときだけ使う作業バッファ。
        // タスクごとではなくワーカーごとに 1 個だけ確保する。
        std::vector<float> activation;
    };

    // (投入済みタスク数 << 32) | 次に取得するインデックス。
    // publish と claim を 1 ワードにまとめてあるので、バッチ先頭への巻き戻し
    // (reset) とワーカーの取得が交差しても「古い published と新しい next」の
    // ような不整合を観測しない。
    std::atomic<uint64_t> task_state{0};

    Task tasks[kMaxTasks];
    FullExpert experts[kMaxExperts];
    CpuMoeRequest legacy[kMaxLegacy];
    size_t published = 0;
    size_t expert_count = 0;
    size_t legacy_count = 0;

    std::atomic<size_t> pending{0};
    std::atomic<bool> failed{false};
    std::atomic<bool> stop{false};

    // アイドルスレッドを 1 物理コア 1 スレッドで固定する（V2_CPU_PIN 時のみ）。
    bool pinned = false;
    // sysfs トポロジから選んだ物理コア（SMT 兄弟を二重に使わない）。
    // DS41_PHYSICAL_CORE_PIN=1 のときだけ設定し、既定は従来の % 48 を維持する。
    std::vector<int> physical_cpus;
    // 計時（既定無効）。run_full_gate_task/run_full_down_task が累積し、
    // engine が timing() で取得する。
    bool timing_enabled = false;
    std::atomic<int64_t> gate_ns{0};
    std::atomic<int64_t> mid_ns{0};
    std::atomic<int64_t> down_ns{0};
    std::atomic<int64_t> batch_start_ns{0};
    std::atomic<int64_t> first_claim_ns{0};

    std::mutex work_mutex;   // 投入と、眠る前の判定だけが取る
    std::condition_variable work_cv;
    std::mutex done_mutex;   // バッチ完了通知だけが取る
    std::condition_variable done_cv;

    std::vector<std::thread> workers;
    std::vector<Scratch> scratch;

    static uint32_t next_index(uint64_t state) {
        return static_cast<uint32_t>(state);
    }

    static uint32_t published_index(uint64_t state) {
        return static_cast<uint32_t>(state >> 32);
    }

    bool has_unclaimed() const {
        const uint64_t state = task_state.load(std::memory_order_acquire);
        return next_index(state) < published_index(state);
    }

    // ロックフリーのタスク取得。成功したら [0, published) の一意な
    // インデックスを返す。CAS が失敗しても、取得済みインデックスは
    // 単調増加するので二重取得は起きない。
    bool claim(size_t & index) {
        uint64_t state = task_state.load(std::memory_order_acquire);
        for (;;) {
            const uint32_t next = next_index(state);
            if (next >= published_index(state)) {
                return false;
            }
            if (task_state.compare_exchange_weak(state, state + 1,
                                                 std::memory_order_acq_rel,
                                                 std::memory_order_acquire)) {
                index = next;
                return true;
            }
        }
    }

    // 投入済みタスク数を進める。work_mutex 保持前提（投入スレッドは 1 本）。
    void publish_tasks(size_t count) {
        uint64_t state = task_state.load(std::memory_order_relaxed);
        for (;;) {
            const uint64_t desired = state + (static_cast<uint64_t>(count) << 32);
            if (task_state.compare_exchange_weak(state, desired, std::memory_order_acq_rel,
                                                 std::memory_order_relaxed)) {
                return;
            }
        }
    }

    // バッチ先頭へ巻き戻す。pending == 0（= 全タスク完了）かつ work_mutex
    // 保持が前提。task_state は 1 ワードなので、巻き戻し中に claim が
    // 走っても古いインデックスを新バッチのタスクとして誤取得しない。
    void reset_batch() {
        task_state.store(0, std::memory_order_release);
        published = 0;
        expert_count = 0;
        legacy_count = 0;
    }

    // タスク 1 個の完了。バッチ最後の 1 個だけが done_cv を叩く。
    void complete_one() {
        if (pending.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            // 待機側は同じ done_mutex 下で pending == 0 を判定するので、
            // mutex を取ってから notify すれば取りこぼしはない。
            std::lock_guard<std::mutex> lock(done_mutex);
            done_cv.notify_all();
        }
    }

    // [begin, end) の gate/up + SwiGLU を activation に書く。
    void run_gate(const CpuMoeRequest & request, size_t begin, size_t end,
                  float * activation) {
        const size_t gate_stride = request.input_blocks * quant::block_bytes(request.gate_type);
        const size_t up_stride = request.input_blocks * quant::block_bytes(request.up_type);
        const bool dual = request.gate_type == request.up_type &&
                          (request.gate_type == quant::QuantType::IQ1_S ||
                           request.gate_type == quant::QuantType::IQ2_XXS ||
                           request.gate_type == quant::QuantType::IQ2_XS ||
                           request.gate_type == quant::QuantType::IQ2_S);
        for (size_t row = begin; row < end; ++row) {
            const uint8_t * gate_row = request.gate + row * gate_stride;
            const uint8_t * up_row = request.up + row * up_stride;
            if (row + 1 < end) {
                // 次の行の重みブロックを先にキャッシュへ載せる。
                _mm_prefetch(reinterpret_cast<const char *>(
                                 request.gate + (row + 1) * gate_stride), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char *>(
                                 request.up + (row + 1) * up_stride), _MM_HINT_T1);
            }
            float gate = 0.0f;
            float up = 0.0f;
            if (dual) {
                dot_gate_up_row(request.gate_type, gate_row, up_row, request.input,
                                request.input_blocks, &gate, &up);
            } else {
                gate = dot_by_type(request.gate_type, gate_row, request.input,
                                   request.input_blocks);
                up = dot_by_type(request.up_type, up_row, request.input,
                                 request.input_blocks);
            }
            const float clamped_gate = std::min(gate, 10.0f);
            const float clamped_up = std::max(-10.0f, std::min(10.0f, up));
            activation[row] = clamped_gate / (1.0f + std::exp(-clamped_gate)) * clamped_up;
        }
    }

    // [begin, end) の down を output に書く。mid は量子化済みであること。
    void run_down(const CpuMoeRequest & request, size_t begin, size_t end) {
        const size_t down_stride = request.mid_blocks * quant::block_bytes(request.down_type);
        for (size_t row = begin; row < end; ++row) {
            if (row + 1 < end) {
                _mm_prefetch(reinterpret_cast<const char *>(
                                 request.down + (row + 1) * down_stride), _MM_HINT_T1);
            }
            const float value = dot_by_type(request.down_type, request.down + row * down_stride,
                                            request.mid, request.mid_blocks);
            request.output[row] = request.weight * value;
        }
    }

    void process(const CpuMoeRequest & request, Scratch & scratch_buffer) {
        if (request.timeout != nullptr && request.timeout->load(std::memory_order_acquire)) {
            failed.store(true, std::memory_order_relaxed);
            return;
        }
        if (request.gate == nullptr || request.up == nullptr || request.down == nullptr ||
            request.input == nullptr || request.mid == nullptr || request.output == nullptr ||
            request.input_blocks == 0 || request.mid_blocks == 0 ||
            request.gate_rows == 0 || request.down_rows == 0) {
            failed.store(true, std::memory_order_relaxed);
            return;
        }
        const bool chunked = request.row_end != 0;
        float * activation = request.activation;
        if (activation == nullptr) {
            if (scratch_buffer.activation.size() < request.gate_rows) {
                scratch_buffer.activation.resize(request.gate_rows);
            }
            activation = scratch_buffer.activation.data();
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

    bool acceptable(const CpuMoeRequest & request) {
        if (request.timeout != nullptr &&
            request.timeout->load(std::memory_order_acquire)) {
            failed.store(true, std::memory_order_relaxed);
            return false;
        }
        if (!valid_full_expert(request)) {
            failed.store(true, std::memory_order_relaxed);
            return false;
        }
        return true;
    }

    // gate/up チャンク 1 個。担当エキスパートの最後のチャンクなら、mid の
    // 量子化を 1 回だけ行って down 側を解放する。activation への書き込みは
    // 各チャンクが互いに素で、最後の fetch_sub が全書き込みを acquire する。
    void run_full_gate_task(const Task & task) {
        FullExpert & expert = experts[task.expert];
        const CpuMoeRequest & base = expert.base;
        const bool timings = timing_enabled;
        int64_t t_gate = timings ? now_ns() : 0;
        run_gate(base, task.begin, task.end, base.activation);
        if (timings) gate_ns.fetch_add(now_ns() - t_gate, std::memory_order_relaxed);
        if (expert.gate_remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            int64_t t_mid = timings ? now_ns() : 0;
            quantize_q8_k(base.activation, base.mid, base.mid_blocks);
            if (timings) mid_ns.fetch_add(now_ns() - t_mid, std::memory_order_relaxed);
            expert.ready.store(true, std::memory_order_release);
        }
        complete_one();
    }

    // down チャンク 1 個。mid の量子化完了を待ってから [begin, end) を書く。
    // down タスクのインデックスは全 gate タスクより後ろなので、ここで待つ
    // 相手の gate タスクは必ず誰かが処理中である。
    void run_full_down_task(const Task & task) {
        FullExpert & expert = experts[task.expert];
        while (!expert.ready.load(std::memory_order_acquire)) {
            if (stop.load(std::memory_order_acquire)) {
                complete_one();
                return;
            }
            _mm_pause();
        }
        const bool timings = timing_enabled;
        int64_t t_down = timings ? now_ns() : 0;
        run_down(expert.base, task.begin, task.end);
        if (timings) down_ns.fetch_add(now_ns() - t_down, std::memory_order_relaxed);
        expert.down_remaining.fetch_sub(1, std::memory_order_acq_rel);
        complete_one();
    }

    // 従来 submit() の 1 リクエスト。
    void run_legacy_task(const CpuMoeRequest & request, Scratch & scratch_buffer) {
        process(request, scratch_buffer);
        complete_one();
    }

    void run_task(size_t index, Scratch & scratch_buffer) {
        const Task task = tasks[index];
        switch (task.kind) {
            case TaskKind::Legacy:
                run_legacy_task(legacy[task.legacy], scratch_buffer);
                break;
            case TaskKind::FullGate:
                run_full_gate_task(task);
                break;
            case TaskKind::FullDown:
                run_full_down_task(task);
                break;
        }
    }

    void worker_main(size_t worker_index) {
        if (pinned) {
            const size_t logical = physical_cpus.empty()
                ? worker_index % 48
                : physical_cpus[worker_index % physical_cpus.size()];
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(logical, &set);
            pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
        }
        Scratch & scratch_buffer = scratch[worker_index];
        int idle_spins = 0;
        for (;;) {
            if (stop.load(std::memory_order_acquire)) {
                return;
            }
            size_t index = 0;
            if (claim(index)) {
                idle_spins = 0;
                if (timing_enabled) {
                    int64_t expected = 0;
                    const int64_t elapsed = now_ns() - batch_start_ns.load(std::memory_order_relaxed);
                    first_claim_ns.compare_exchange_strong(expected, elapsed,
                                                           std::memory_order_acq_rel,
                                                           std::memory_order_acquire);
                }
                run_task(index, scratch_buffer);
                continue;
            }
            if (idle_spins < kSpinBeforeBlock) {
                ++idle_spins;
                for (int i = 0; i < kSpinPauseIterations; ++i) {
                    _mm_pause();
                }
                continue;
            }
            {
                std::unique_lock<std::mutex> lock(work_mutex);
                work_cv.wait(lock, [this]() {
                    return stop.load(std::memory_order_acquire) || has_unclaimed();
                });
            }
            idle_spins = 0;
        }
    }

    // 固定配列に収まらない異常バッチ用。結果は同じで、並列性だけ落ちる。
    void run_inline(const std::vector<CpuMoeRequest> & requests) {
        Scratch local;
        for (const CpuMoeRequest & request : requests) {
            if (!acceptable(request)) {
                continue;
            }
            run_gate(request, 0, request.gate_rows, request.activation);
            quantize_q8_k(request.activation, request.mid, request.mid_blocks);
            run_down(request, 0, request.down_rows);
        }
    }

    // work_mutex 保持前提。gate タスクを全エキスパート分並べ、そのあとに
    // down タスクを並べる。インデックスは単調増加なので、down の取得は
    // 必ず gate の全チャンク確保より後になる。
    void build_tasks(const std::vector<CpuMoeRequest> & requests) {
        const size_t first_expert = expert_count;
        const size_t first_task = published;
        for (const CpuMoeRequest & request : requests) {
            if (!acceptable(request)) {
                continue;
            }
            FullExpert & expert = experts[expert_count];
            expert.base = request;
            expert.base.row_begin = 0;
            expert.base.row_end = 0;
            expert.base.phase = 0;
            expert.ready.store(false, std::memory_order_relaxed);
            uint32_t chunks = 0;
            for (size_t begin = 0; begin < request.gate_rows; begin += kFullGateChunkRows) {
                const size_t end = std::min(begin + kFullGateChunkRows, request.gate_rows);
                tasks[published++] = Task{TaskKind::FullGate,
                                          static_cast<uint32_t>(expert_count), 0,
                                          static_cast<uint32_t>(begin),
                                          static_cast<uint32_t>(end)};
                ++chunks;
            }
            expert.gate_remaining.store(chunks, std::memory_order_relaxed);
            ++expert_count;
        }
        for (size_t e = first_expert; e < expert_count; ++e) {
            const CpuMoeRequest & base = experts[e].base;
            uint32_t chunks = 0;
            for (size_t begin = 0; begin < base.down_rows; begin += kFullDownChunkRows) {
                const size_t end = std::min(begin + kFullDownChunkRows, base.down_rows);
                tasks[published++] = Task{TaskKind::FullDown, static_cast<uint32_t>(e), 0,
                                          static_cast<uint32_t>(begin),
                                          static_cast<uint32_t>(end)};
                ++chunks;
            }
            experts[e].down_remaining.store(chunks, std::memory_order_relaxed);
        }
        const size_t count = published - first_task;
        // pending の加算を publish より先に済ませる。取得側は publish の
        // acquire でこの加算を観測するので、未加算のまま減算されることはない。
        pending.fetch_add(count, std::memory_order_release);
        publish_tasks(count);
    }

    void submit_full(const std::vector<CpuMoeRequest> & requests) {
        bool notify = false;
        bool inline_fallback = false;
        if (timing_enabled) {
            first_claim_ns.store(0, std::memory_order_release);
            batch_start_ns.store(now_ns(), std::memory_order_release);
        }
        {
            std::lock_guard<std::mutex> lock(work_mutex);
            if (pending.load(std::memory_order_relaxed) == 0) {
                reset_batch();
            }
            size_t accepted = 0;
            size_t need = 0;
            for (const CpuMoeRequest & request : requests) {
                if (!acceptable(request)) {
                    continue;
                }
                ++accepted;
                need += chunk_count(request.gate_rows, kFullGateChunkRows) +
                        chunk_count(request.down_rows, kFullDownChunkRows);
            }
            if (accepted == 0) {
                return;
            }
            if (expert_count + accepted > kMaxExperts || published + need > kMaxTasks) {
                inline_fallback = true;
            } else {
                // 2 周目の acceptable() は 1 周目より厳しくなる一方（timeout は
                // false -> true のみ）なので、published が kMaxTasks を超えない。
                build_tasks(requests);
                notify = true;
            }
        }
        if (notify) {
            work_cv.notify_all();
        }
        if (inline_fallback) {
            run_inline(requests);
        }
    }

    void submit_legacy(const CpuMoeRequest & request) {
        bool notify = false;
        bool inline_run = false;
        {
            std::lock_guard<std::mutex> lock(work_mutex);
            if (pending.load(std::memory_order_relaxed) == 0) {
                reset_batch();
            }
            if (legacy_count == kMaxLegacy || published == kMaxTasks) {
                inline_run = true;
            } else {
                legacy[legacy_count] = request;
                tasks[published] = Task{TaskKind::Legacy, 0,
                                        static_cast<uint32_t>(legacy_count), 0, 0};
                ++published;
                ++legacy_count;
                pending.fetch_add(1, std::memory_order_release);
                publish_tasks(1);
                notify = true;
            }
        }
        if (notify) {
            work_cv.notify_all();
        }
        if (inline_run) {
            Scratch local;
            process(request, local);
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
    // 既定はピン留め（同一プロセスのプールスレッドを 1 物理コア 1 スレッドに固定）。
    // V2_CPU_PIN=0 で無効化。
    const char * pin_env = std::getenv("V2_CPU_PIN");
    impl_->pinned = pin_env == nullptr || std::strcmp(pin_env, "0") != 0;
    const char * physical_pin_env = std::getenv("DS41_PHYSICAL_CORE_PIN");
    if (impl_->pinned && physical_pin_env != nullptr && std::strcmp(physical_pin_env, "1") == 0) {
        impl_->physical_cpus = ds41::select_physical_cpus(ds41::read_cpu_topology(), count);
    }
    impl_->scratch.resize(count);
    impl_->workers.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        impl_->workers.emplace_back([this, i]() { impl_->worker_main(i); });
    }
    return true;
}

void CpuMoePool::submit(const CpuMoeRequest & request) {
    if (impl_ == nullptr) {
        return;
    }
    impl_->submit_legacy(request);
}

void CpuMoePool::submit_full_experts(const std::vector<CpuMoeRequest> & experts) {
    if (impl_ == nullptr || experts.empty()) {
        return;
    }
    impl_->submit_full(experts);
}

void CpuMoePool::set_timing_enabled(bool enabled) {
    if (impl_ != nullptr) impl_->timing_enabled = enabled;
}

void CpuMoePool::reset_timing() {
    if (impl_ == nullptr) return;
    impl_->gate_ns.store(0, std::memory_order_relaxed);
    impl_->mid_ns.store(0, std::memory_order_relaxed);
    impl_->down_ns.store(0, std::memory_order_relaxed);
    impl_->first_claim_ns.store(0, std::memory_order_relaxed);
    impl_->batch_start_ns.store(0, std::memory_order_relaxed);
}

CpuPoolTiming CpuMoePool::timing() const {
    CpuPoolTiming result;
    if (impl_ == nullptr) return result;
    result.gate_ns = impl_->gate_ns.load(std::memory_order_relaxed);
    result.mid_ns = impl_->mid_ns.load(std::memory_order_relaxed);
    result.down_ns = impl_->down_ns.load(std::memory_order_relaxed);
    result.first_claim_ns = impl_->first_claim_ns.load(std::memory_order_relaxed);
    return result;
}

bool CpuMoePool::wait_idle() {
    if (impl_ == nullptr) {
        return true;
    }
    std::unique_lock<std::mutex> lock(impl_->done_mutex);
    impl_->done_cv.wait(lock, [this]() {
        return impl_->pending.load(std::memory_order_acquire) == 0;
    });
    return !impl_->failed.load(std::memory_order_acquire);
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
