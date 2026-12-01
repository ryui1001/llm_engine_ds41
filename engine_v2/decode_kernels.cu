#include "decode_kernels.cuh"

#include "quant_types.hpp"

#include <cuda_fp16.h>
#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <mutex>

namespace ds41 {
namespace {

constexpr size_t kEmbeddingDim = 5120;
constexpr size_t kExpertFfnDim = 2304;
constexpr uint32_t kMoeSlotCount = 6;

// __constant__ はワープ内で index が揃わないと直列化する。全型の GEMV で
// 各レーンが異なる LUT 要素を引くため、グローバル配列 + __ldg に移す。
__device__ uint64_t d_iq1s_grid[2048];
__device__ uint64_t d_iq2s_grid[1024];
__device__ uint64_t d_iq2xxs_grid[256];
__device__ uint64_t d_iq2xs_grid[512];
__device__ uint8_t d_ksigns_iq2xs[128];
__device__ uint8_t d_kmask_iq2xs[8];
__device__ int8_t d_kvalues_iq4nl[16];
__device__ uint64_t d_signmask8[256];

__device__ __forceinline__ int warp_sum_i(int v) {
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down_sync(0xffffffffu, v, offset);
    return v;
}
__device__ __forceinline__ float warp_sum_f(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down_sync(0xffffffffu, v, offset);
    return v;
}
__device__ __forceinline__ double warp_sum_d(double v) {
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down_sync(0xffffffffu, v, offset);
    return v;
}
__device__ __forceinline__ int dot4(int8_t a0, int8_t a1, int8_t a2, int8_t a3,
                                    int8_t b0, int8_t b1, int8_t b2, int8_t b3) {
    const int a = static_cast<int>(static_cast<uint8_t>(a0)) |
                  (static_cast<int>(static_cast<uint8_t>(a1)) << 8) |
                  (static_cast<int>(static_cast<uint8_t>(a2)) << 16) |
                  (static_cast<int>(static_cast<uint8_t>(a3)) << 24);
    const int b = static_cast<int>(static_cast<uint8_t>(b0)) |
                  (static_cast<int>(static_cast<uint8_t>(b1)) << 8) |
                  (static_cast<int>(static_cast<uint8_t>(b2)) << 16) |
                  (static_cast<int>(static_cast<uint8_t>(b3)) << 24);
    return __dp4a(a, b, 0);
}
__device__ __forceinline__ int pack4_i32(int8_t a0, int8_t a1, int8_t a2, int8_t a3) {
    return static_cast<int>(static_cast<uint8_t>(a0)) |
           (static_cast<int>(static_cast<uint8_t>(a1)) << 8) |
           (static_cast<int>(static_cast<uint8_t>(a2)) << 16) |
           (static_cast<int>(static_cast<uint8_t>(a3)) << 24);
}

std::array<std::once_flag, 2> table_once;

__device__ float half_to_float(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

__device__ int8_t grid_byte(const uint64_t * grid, uint32_t index, size_t lane) {
    return static_cast<int8_t>((__ldg(grid + index) >> (8 * lane)) & 0xffu);
}

__device__ void scale_min_q5(uint32_t index, const uint8_t * scales,
                             uint8_t & scale, uint8_t & minimum) {
    if (index < 4) {
        scale = scales[index] & 63;
        minimum = scales[index + 4] & 63;
    } else {
        scale = (scales[index + 4] & 0xf) | ((scales[index - 4] >> 6) << 4);
        minimum = (scales[index + 4] >> 4) | ((scales[index] >> 6) << 4);
    }
}

__device__ float quant_element(quant::QuantType type, const uint8_t * block, size_t k) {
    switch (type) {
        case quant::QuantType::F32:
            return *reinterpret_cast<const float *>(block + k * sizeof(float));
        case quant::QuantType::F16:
            return half_to_float(*reinterpret_cast<const uint16_t *>(block + k * sizeof(uint16_t)));
        case quant::QuantType::BF16: {
            const uint16_t bits = *reinterpret_cast<const uint16_t *>(block + k * sizeof(uint16_t));
            return __uint_as_float(static_cast<uint32_t>(bits) << 16);
        }
        case quant::QuantType::Q8_0: {
            const auto * q = reinterpret_cast<const quant::block_q8_0 *>(block);
            return half_to_float(q->d) * q->qs[k];
        }
        case quant::QuantType::Q5_K: {
            const auto * q = reinterpret_cast<const quant::block_q5_K *>(block);
            const size_t group = k / 64;
            const size_t lane = k % 64;
            const bool high = lane >= 32;
            const size_t l = lane % 32;
            const uint8_t packed = q->qs[group * 32 + l];
            const uint8_t bit = static_cast<uint8_t>((high ? 2u : 1u) << (2 * group));
            const uint8_t high_bit = (q->qh[l] & bit) ? 16 : 0;
            uint8_t scale;
            uint8_t minimum;
            scale_min_q5(static_cast<uint32_t>(group * 2 + (high ? 1 : 0)), q->scales,
                         scale, minimum);
            const int value = (high ? packed >> 4 : packed & 0xf) + high_bit;
            return half_to_float(q->d) * scale * value - half_to_float(q->dmin) * minimum;
        }
        case quant::QuantType::Q6_K: {
            const auto * q = reinterpret_cast<const quant::block_q6_K *>(block);
            const size_t group = k / 128;
            const size_t lane = k % 128;
            const size_t section = lane / 32;
            const size_t l = lane % 32;
            const uint8_t packed = q->ql[group * 64 + (section % 2) * 32 + l];
            const uint8_t low = section < 2 ? packed & 0xf : packed >> 4;
            const uint8_t high = (q->qh[group * 32 + l] >> (2 * section)) & 3;
            const int value = static_cast<int>(low | (high << 4)) - 32;
            return half_to_float(q->d) * q->scales[group * 8 + section * 2 + l / 16] * value;
        }
        case quant::QuantType::IQ4_NL: {
            const auto * q = reinterpret_cast<const quant::block_iq4_nl *>(block);
            const uint8_t packed = q->qs[(k % 32) / 2];
            const uint8_t index = k < 16 ? packed & 0xf : packed >> 4;
            return half_to_float(q->d) * __ldg(d_kvalues_iq4nl + index);
        }
        case quant::QuantType::IQ1_S: {
            const auto * q = reinterpret_cast<const quant::block_iq1_s *>(block);
            const size_t ib = k / 32;
            const size_t l = (k % 32) / 8;
            const size_t j = k % 8;
            const uint16_t qh = q->qh[ib];
            const uint32_t index = q->qs[4 * ib + l] | (((qh >> (3 * l)) & 7u) << 8);
            const int scale = 2 * ((qh >> 12) & 7) + 1;
            const float delta = (qh & 0x8000) ? -quant::kIq1Delta : quant::kIq1Delta;
            return half_to_float(q->d) * scale * (grid_byte(d_iq1s_grid, index, j) + delta);
        }
        case quant::QuantType::IQ1_M: {
            const auto * q = reinterpret_cast<const quant::block_iq1_m *>(block);
            const size_t g = k / 16;
            const size_t p = (k % 16) / 8;
            const size_t j = k % 8;
            const uint32_t index = q->qs[2 * g + p] | (((q->qh[g] >> (4 * p)) & 7u) << 8);
            const int scale = 2 * ((q->scales[g / 4] >> (3 * (g % 4))) & 7) + 1;
            const float delta = (q->qh[g] & (0x08u << (4 * p)))
                ? -quant::kIq1Delta : quant::kIq1Delta;
            const uint16_t s0 = q->scales[0];
            const uint16_t s1 = q->scales[1];
            const uint16_t s2 = q->scales[2];
            const uint16_t s3 = q->scales[3];
            const uint16_t bits = static_cast<uint16_t>((s0 >> 12) |
                ((s1 >> 8) & 0x00f0) | ((s2 >> 4) & 0x0f00) | (s3 & 0xf000));
            return half_to_float(bits) * scale * (grid_byte(d_iq1s_grid, index, j) + delta);
        }
        case quant::QuantType::IQ2_XXS: {
            const auto * q = reinterpret_cast<const quant::block_iq2_xxs *>(block);
            const size_t ib = k / 32;
            const size_t l = (k % 32) / 8;
            const size_t j = k % 8;
            const uint32_t high = static_cast<uint32_t>(q->qs[4 * ib + 2]) |
                                  (static_cast<uint32_t>(q->qs[4 * ib + 3]) << 16);
            const uint8_t grid_index = static_cast<uint8_t>(q->qs[4 * ib + l / 2] >>
                                                            (8 * (l % 2)));
            const float db = half_to_float(q->d) * (0.5f + (high >> 28)) * 0.25f;
            const uint8_t signs = __ldg(d_ksigns_iq2xs + ((high >> (7 * l)) & 127));
            const auto * grid = reinterpret_cast<const uint8_t *>(d_iq2xxs_grid + grid_index);
            return db * __ldg(grid + j) * ((signs & __ldg(d_kmask_iq2xs + j)) ? -1.0f : 1.0f);
        }
        case quant::QuantType::IQ2_XS: {
            const auto * q = reinterpret_cast<const quant::block_iq2_xs *>(block);
            const size_t ib = k / 32;
            const size_t l = (k % 32) / 8;
            const size_t j = k % 8;
            const uint16_t packed = q->qs[4 * ib + l];
            const float db = half_to_float(q->d) *
                (0.5f + ((l < 2 ? q->scales[ib] & 0xf : q->scales[ib] >> 4))) * 0.25f;
            const uint8_t signs = __ldg(d_ksigns_iq2xs + (packed >> 9));
            const auto * grid = reinterpret_cast<const uint8_t *>(d_iq2xs_grid + (packed & 511));
            return db * __ldg(grid + j) * ((signs & __ldg(d_kmask_iq2xs + j)) ? -1.0f : 1.0f);
        }
        case quant::QuantType::IQ2_S: {
            const auto * q = reinterpret_cast<const quant::block_iq2_s *>(block);
            const size_t ib = k / 32;
            const size_t l = (k % 32) / 8;
            const size_t j = k % 8;
            const size_t index = q->qs[ib * 4 + l] |
                ((q->qh[ib] << (8 - 2 * l)) & 0x300);
            const float db = half_to_float(q->d) *
                (0.5f + ((l < 2 ? q->scales[ib] & 0xf : q->scales[ib] >> 4))) * 0.25f;
            const uint8_t signs = q->qs[32 + ib * 4 + l];
            const auto * grid = reinterpret_cast<const uint8_t *>(d_iq2s_grid + index);
            return db * __ldg(grid + j) * ((signs & __ldg(d_kmask_iq2xs + j)) ? -1.0f : 1.0f);
        }
        case quant::QuantType::Q8_K:
            return reinterpret_cast<const quant::block_q8_K *>(block)->d *
                   reinterpret_cast<const quant::block_q8_K *>(block)->qs[k];
    }
    return 0.0f;
}

__global__ void rms_norm_kernel(const float * input, const float * weight,
                                float * output, size_t n, float eps) {
    const size_t token = blockIdx.x;
    const float * x = input + token * n;
    float sum = 0.0f;
    for (size_t i = threadIdx.x; i < n; i += blockDim.x) sum += x[i] * x[i];
    __shared__ float partial[256];
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (size_t offset = 128; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) partial[threadIdx.x] += partial[threadIdx.x + offset];
        __syncthreads();
    }
    const float scale = rsqrtf(partial[0] / static_cast<float>(n) + eps);
    for (size_t i = threadIdx.x; i < n; i += blockDim.x) output[token * n + i] = x[i] * scale * weight[i];
}

__global__ void hc_mixes_kernel(const float * input, const float * weight,
                                const float * scale, const float * base,
                                float * mixes, size_t n, uint32_t nt) {
    const size_t token = blockIdx.x;
    const size_t row = blockIdx.y;
    const float * x = input + token * n;
    const float * w = weight + row * n;
    float sum = 0.0f;
    for (size_t i = threadIdx.x; i < n; i += blockDim.x) sum += w[i] * x[i];
    __shared__ float partial[256];
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (size_t offset = 128; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) partial[threadIdx.x] += partial[threadIdx.x + offset];
        __syncthreads();
    }
    if (threadIdx.x == 0) mixes[token * 24 + row] = partial[0];
    (void) scale;
    (void) base;
}

__global__ void hc_sinkhorn_kernel(const float * mixes, const float * scale,
                                   const float * base, float * comb,
                                   uint32_t nt, float eps) {
    if (threadIdx.x != 0) return;
    const size_t token = blockIdx.x;
    const float * m = mixes + token * 24;
    float matrix[16];
    for (size_t dst = 0; dst < 4; ++dst) {
        for (size_t src = 0; src < 4; ++src) {
            matrix[dst + 4 * src] = m[8 + dst + 4 * src] * scale[2] + base[8 + dst + 4 * src];
        }
    }
    for (size_t src = 0; src < 4; ++src) {
        float maximum = matrix[4 * src];
        for (size_t dst = 1; dst < 4; ++dst) maximum = fmaxf(maximum, matrix[dst + 4 * src]);
        float denom = 0.0f;
        for (size_t dst = 0; dst < 4; ++dst) denom += expf(matrix[dst + 4 * src] - maximum);
        for (size_t dst = 0; dst < 4; ++dst) {
            matrix[dst + 4 * src] = expf(matrix[dst + 4 * src] - maximum) / denom + eps;
        }
    }
    for (size_t dst = 0; dst < 4; ++dst) {
        float denom = eps;
        for (size_t src = 0; src < 4; ++src) denom += matrix[dst + 4 * src];
        for (size_t src = 0; src < 4; ++src) matrix[dst + 4 * src] /= denom;
    }
    for (size_t iteration = 1; iteration < 20; ++iteration) {
        for (size_t src = 0; src < 4; ++src) {
            float denom = eps;
            for (size_t dst = 0; dst < 4; ++dst) denom += matrix[dst + 4 * src];
            for (size_t dst = 0; dst < 4; ++dst) matrix[dst + 4 * src] /= denom;
        }
        for (size_t dst = 0; dst < 4; ++dst) {
            float denom = eps;
            for (size_t src = 0; src < 4; ++src) denom += matrix[dst + 4 * src];
            for (size_t src = 0; src < 4; ++src) matrix[dst + 4 * src] /= denom;
        }
    }
    for (size_t i = 0; i < 16; ++i) comb[token * 16 + i] = matrix[i];
    (void) nt;
}

__global__ void hc_pre_kernel(const float * input, const float * pre,
                              float * output, size_t n, uint32_t nt) {
    const size_t token = blockIdx.x;
    for (size_t i = threadIdx.x; i < n; i += blockDim.x) {
        float sum = 0.0f;
        for (size_t stream = 0; stream < 4; ++stream) {
            sum += input[(token * 4 + stream) * n + i] * pre[token * 4 + stream];
        }
        output[token * n + i] = sum;
    }
    (void) nt;
}

__global__ void hc_post_kernel(const float * current, const float * residual,
                               const float * post, const float * comb,
                               float * output, size_t n, uint32_t nt) {
    const size_t token = blockIdx.x;
    for (size_t i = threadIdx.x; i < n; i += blockDim.x) {
        float sum = post[token * 4] * current[token * n + i];
        for (size_t src = 0; src < 4; ++src) {
            sum += comb[token * 16 + 4 * src] * residual[(token * 4 + src) * n + i];
        }
        output[(token * 4 + 0) * n + i] = sum;
        for (size_t dst = 1; dst < 4; ++dst) {
            float value = post[token * 4 + dst] * current[token * n + i];
            for (size_t src = 0; src < 4; ++src) {
                value += comb[token * 16 + dst + 4 * src] *
                         residual[(token * 4 + src) * n + i];
            }
            output[(token * 4 + dst) * n + i] = value;
        }
    }
    (void) nt;
}

template <bool Inverse>
__global__ void rope_kernel(const float * input, float * output, size_t n,
                            uint32_t nt, const int64_t * positions,
                            RopeParams params) {
    const size_t token = blockIdx.x;
    const size_t pair = blockIdx.y;
    const size_t i0 = params.offset + 2 * pair;
    if (i0 + 1 >= n) return;
    const float theta_scale = powf(params.freq_base, -2.0f / params.dimension_count);
    const float theta_extrap = static_cast<float>(positions[token]) *
                               powf(theta_scale, static_cast<float>(pair));
    float theta = params.freq_scale * theta_extrap;
    float mscale = params.attn_factor;
    if (params.ext_factor != 0.0f) {
        const float corr_low = fmaxf(0.0f, params.dimension_count *
            logf(static_cast<float>(params.n_ctx_orig) /
                 (params.beta_fast * 2.0f * static_cast<float>(M_PI))) /
            (2.0f * logf(params.freq_base)));
        const float corr_high = fminf(static_cast<float>(params.dimension_count - 1),
            params.dimension_count *
            logf(static_cast<float>(params.n_ctx_orig) /
                 (params.beta_slow * 2.0f * static_cast<float>(M_PI))) /
            (2.0f * logf(params.freq_base)));
        const float y = (static_cast<float>(pair) - corr_low) /
                        fmaxf(0.001f, corr_high - corr_low);
        const float ramp = (1.0f - fminf(1.0f, fmaxf(0.0f, y))) * params.ext_factor;
        theta = params.freq_scale * theta_extrap * (1.0f - ramp) + theta_extrap * ramp;
        mscale *= 1.0f + 0.1f * logf(1.0f / params.freq_scale);
    }
    float cosine = cosf(theta) * mscale;
    float sine = sinf(theta) * mscale;
    if constexpr (Inverse) sine = -sine;
    const float x0 = input[token * n + i0];
    const float x1 = input[token * n + i0 + 1];
    output[token * n + i0] = x0 * cosine - x1 * sine;
    output[token * n + i0 + 1] = x0 * sine + x1 * cosine;
    (void) nt;
}

template <bool Inverse>
__global__ void rope_heads_kernel(const float * input, float * output,
                                  uint32_t heads, size_t head_dim, uint32_t nt,
                                  const int64_t * positions, RopeParams params) {
    const size_t token = blockIdx.x;
    const size_t head = blockIdx.y;
    const size_t pair = blockIdx.z;
    const size_t i0 = params.offset + 2 * pair;
    if (i0 + 1 >= head_dim) return;
    const float theta_scale = powf(params.freq_base, -2.0f / params.dimension_count);
    const float theta_extrap = static_cast<float>(positions[token]) *
                               powf(theta_scale, static_cast<float>(pair));
    float theta = params.freq_scale * theta_extrap;
    float mscale = params.attn_factor;
    if (params.ext_factor != 0.0f) {
        const float corr_low = fmaxf(0.0f, params.dimension_count *
            logf(static_cast<float>(params.n_ctx_orig) /
                 (params.beta_fast * 2.0f * static_cast<float>(M_PI))) /
            (2.0f * logf(params.freq_base)));
        const float corr_high = fminf(static_cast<float>(params.dimension_count - 1),
            params.dimension_count *
            logf(static_cast<float>(params.n_ctx_orig) /
                 (params.beta_slow * 2.0f * static_cast<float>(M_PI))) /
            (2.0f * logf(params.freq_base)));
        const float y = (static_cast<float>(pair) - corr_low) /
                        fmaxf(0.001f, corr_high - corr_low);
        const float ramp = (1.0f - fminf(1.0f, fmaxf(0.0f, y))) * params.ext_factor;
        theta = params.freq_scale * theta_extrap * (1.0f - ramp) + theta_extrap * ramp;
        mscale *= 1.0f + 0.1f * logf(1.0f / params.freq_scale);
    }
    float cosine = cosf(theta) * mscale;
    float sine = sinf(theta) * mscale;
    if constexpr (Inverse) sine = -sine;
    const size_t base = (token * heads + head) * head_dim;
    const float x0 = input[base + i0];
    const float x1 = input[base + i0 + 1];
    output[base + i0] = x0 * cosine - x1 * sine;
    output[base + i0 + 1] = x0 * sine + x1 * cosine;
    (void) nt;
}

__global__ void q2_kernel(const float * gate, const float * up, float * output) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const float g = fminf(gate[i], 10.0f);
    const float u = fmaxf(-10.0f, fminf(10.0f, up[i]));
    output[i] = g / (1.0f + expf(-g)) * u;
}

__global__ void scale_kernel(float * values, float scale) {
    const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    values[index] *= scale;
}

__global__ void quantize_q8_1_kernel(const float * input, quant::block_q8_1 * output,
                                     size_t n, uint32_t nt) {
    const size_t token = blockIdx.x;
    const size_t block = blockIdx.y;
    const size_t base = token * n + block * 32;
    const float value = base + threadIdx.x < token * n + n ? input[base + threadIdx.x] : 0.0f;
    __shared__ float maximum[32];
    maximum[threadIdx.x] = fabsf(value);
    __syncthreads();
    for (size_t offset = 16; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) maximum[threadIdx.x] = fmaxf(maximum[threadIdx.x],
                                                               maximum[threadIdx.x + offset]);
        __syncthreads();
    }
    const float d = maximum[0] / 127.0f;
    const int q = maximum[0] == 0.0f ? 0 : static_cast<int>(roundf(value / d));
    __shared__ int sum[32];
    sum[threadIdx.x] = q;
    __syncthreads();
    for (size_t offset = 16; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) sum[threadIdx.x] += sum[threadIdx.x + offset];
        __syncthreads();
    }
    output[token * (n / 32) + block].qs[threadIdx.x] = static_cast<int8_t>(q);
    if (threadIdx.x == 0) {
        auto & target = output[token * (n / 32) + block];
        target.d = __half_as_ushort(__float2half(d));
        target.s = __half_as_ushort(__float2half(d * sum[0]));
    }
    (void) nt;
}

__global__ void quantize_q8_K_kernel(const float * input, quant::block_q8_K * output,
                                     size_t n, uint32_t nt) {
    const size_t token = blockIdx.x;
    const size_t block = blockIdx.y;
    const float * values = input + token * n + block * 256;
    __shared__ float magnitudes[256];
    __shared__ float values_shared[256];
    __shared__ float signed_maximum;
    const float value = values[threadIdx.x];
    values_shared[threadIdx.x] = value;
    magnitudes[threadIdx.x] = fabsf(value);
    __syncthreads();
    for (size_t offset = 128; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) magnitudes[threadIdx.x] = fmaxf(magnitudes[threadIdx.x],
                                                                  magnitudes[threadIdx.x + offset]);
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const float amax = magnitudes[0];
        float maximum = 0.0f;
        bool found = false;
        for (size_t i = 0; i < 256; ++i) {
            if (!found && fabsf(values_shared[i]) == amax) {
                maximum = values_shared[i];
                found = true;
            }
        }
        signed_maximum = maximum;
    }
    __syncthreads();
    auto & target = output[token * (n / 256) + block];
    if (signed_maximum == 0.0f) {
        if (threadIdx.x == 0) {
            target.d = 0.0f;
            for (size_t i = 0; i < 256; ++i) target.qs[i] = 0;
            for (size_t i = 0; i < 16; ++i) target.bsums[i] = 0;
        }
        return;
    }
    const float iscale = -127.0f / signed_maximum;
    int q = static_cast<int>(nearbyintf(iscale * value));
    q = q > 127 ? 127 : q;
    target.qs[threadIdx.x] = static_cast<int8_t>(q);
    __syncthreads();
    if (threadIdx.x < 16) {
        int sum = 0;
        for (size_t i = 0; i < 16; ++i) sum += target.qs[threadIdx.x * 16 + i];
        target.bsums[threadIdx.x] = static_cast<int16_t>(sum);
    }
    if (threadIdx.x == 0) target.d = 1.0f / iscale;
    (void) nt;
}

__global__ void gemv_q8_K_kernel(const uint8_t * weight, size_t row_bytes,
                                 const quant::block_q8_K * input, float * output,
                                 size_t n_input, size_t n_output, uint32_t nt,
                                 size_t block_bytes, quant::QuantType type) {
    const size_t token = blockIdx.x / n_output;
    const size_t row = blockIdx.x % n_output;
    const size_t blocks = n_input / 256;
    const uint8_t * row_data = weight + row * row_bytes;
    float sum = 0.0f;
    for (size_t block = 0; block < blocks; ++block) {
        const uint8_t * data = row_data + block * block_bytes;
        const quant::block_q8_K & quantized = input[token * blocks + block];
        for (size_t k = threadIdx.x; k < 256; k += blockDim.x) {
            sum += quant_element(type, data, k) * quantized.qs[k] * quantized.d;
        }
    }
    __shared__ float partial[256];
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (size_t offset = 128; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) partial[threadIdx.x] += partial[threadIdx.x + offset];
        __syncthreads();
    }
    if (threadIdx.x == 0) output[token * n_output + row] = partial[0];
}

__global__ void gemv_q8_1_kernel(const uint8_t * weight, size_t row_bytes,
                                 const quant::block_q8_1 * input, float * output,
                                 size_t n_input, size_t n_output, uint32_t nt,
                                 size_t block_size, size_t block_bytes,
                                 quant::QuantType type) {
    const size_t token = blockIdx.x / n_output;
    const size_t row = blockIdx.x % n_output;
    const size_t blocks = n_input / block_size;
    const uint8_t * row_data = weight + row * row_bytes;
    float sum = 0.0f;
    for (size_t block = 0; block < blocks; ++block) {
        const uint8_t * data = row_data + block * block_bytes;
        const quant::block_q8_1 * q8 = input + token * (n_input / 32) +
                                      block * (block_size / 32);
        for (size_t k = threadIdx.x; k < block_size; k += blockDim.x) {
            const quant::block_q8_1 & quantized = q8[k / 32];
            sum += quant_element(type, data, k) * quantized.qs[k % 32] *
                   half_to_float(quantized.d);
        }
    }
    __shared__ float partial[256];
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (size_t offset = 128; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) partial[threadIdx.x] += partial[threadIdx.x + offset];
        __syncthreads();
    }
    if (threadIdx.x == 0) output[token * n_output + row] = partial[0];
}

__global__ void gemv_kernel(const uint8_t * weight, size_t row_bytes,
                            const float * input, float * output,
                            size_t n_input, size_t n_output, uint32_t nt,
                            size_t block_size, size_t block_bytes,
                            quant::QuantType type) {
    const size_t token = blockIdx.x / n_output;
    const size_t row = blockIdx.x % n_output;
    const size_t blocks = n_input / block_size;
    const uint8_t * row_data = weight + row * row_bytes;
    const float * x = input + token * n_input;
    float sum = 0.0f;
    for (size_t block = 0; block < blocks; ++block) {
        const uint8_t * data = row_data + block * block_bytes;
        for (size_t k = threadIdx.x; k < block_size; k += blockDim.x) {
            sum += quant_element(type, data, k) * x[block * block_size + k];
        }
    }
    __shared__ float partial[256];
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (size_t offset = 128; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) partial[threadIdx.x] += partial[threadIdx.x + offset];
        __syncthreads();
    }
    if (threadIdx.x == 0) output[token * n_output + row] = partial[0];
}


template <quant::QuantType T>
__global__ void gemv_q8_K_kernel_typed(const uint8_t * weight, size_t row_bytes,
                                       const quant::block_q8_K * input, float * output,
                                       size_t n_input, size_t n_output, uint32_t nt,
                                       size_t block_bytes) {
    const size_t token = blockIdx.x / n_output;
    const size_t row = blockIdx.x % n_output;
    const size_t blocks = n_input / 256;
    const uint8_t * row_data = weight + row * row_bytes;
    float sum = 0.0f;
    for (size_t block = 0; block < blocks; ++block) {
        const uint8_t * data = row_data + block * block_bytes;
        const quant::block_q8_K & quantized = input[token * blocks + block];
        for (size_t k = threadIdx.x; k < 256; k += blockDim.x) {
            sum += quant_element(T, data, k) * quantized.qs[k] * quantized.d;
        }
    }
    __shared__ float partial[256];
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (size_t offset = 128; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) partial[threadIdx.x] += partial[threadIdx.x + offset];
        __syncthreads();
    }
    if (threadIdx.x == 0) output[token * n_output + row] = partial[0];
}

template <quant::QuantType T>
__global__ void gemv_q8_1_kernel_typed(const uint8_t * weight, size_t row_bytes,
                                       const quant::block_q8_1 * input, float * output,
                                       size_t n_input, size_t n_output, uint32_t nt,
                                       size_t block_size, size_t block_bytes) {
    const size_t token = blockIdx.x / n_output;
    const size_t row = blockIdx.x % n_output;
    const size_t blocks = n_input / block_size;
    const uint8_t * row_data = weight + row * row_bytes;
    float sum = 0.0f;
    for (size_t block = 0; block < blocks; ++block) {
        const uint8_t * data = row_data + block * block_bytes;
        const quant::block_q8_1 * q8 = input + token * (n_input / 32) + block * (block_size / 32);
        for (size_t k = threadIdx.x; k < block_size; k += blockDim.x) {
            const quant::block_q8_1 & quantized = q8[k / 32];
            sum += quant_element(T, data, k) * quantized.qs[k % 32] * half_to_float(quantized.d);
        }
    }
    __shared__ float partial[256];
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (size_t offset = 128; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) partial[threadIdx.x] += partial[threadIdx.x + offset];
        __syncthreads();
    }
    if (threadIdx.x == 0) output[token * n_output + row] = partial[0];
}

template <quant::QuantType T>
__global__ void gemv_kernel_typed(const uint8_t * weight, size_t row_bytes,
                                  const float * input, float * output,
                                  size_t n_input, size_t n_output, uint32_t nt,
                                  size_t block_size, size_t block_bytes) {
    const size_t token = blockIdx.x / n_output;
    const size_t row = blockIdx.x % n_output;
    const size_t blocks = n_input / block_size;
    const uint8_t * row_data = weight + row * row_bytes;
    const float * x = input + token * n_input;
    float sum = 0.0f;
    for (size_t block = 0; block < blocks; ++block) {
        const uint8_t * data = row_data + block * block_bytes;
        for (size_t k = threadIdx.x; k < block_size; k += blockDim.x) {
            sum += quant_element(T, data, k) * x[block * block_size + k];
        }
    }
    __shared__ float partial[256];
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (size_t offset = 128; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) partial[threadIdx.x] += partial[threadIdx.x + offset];
        __syncthreads();
    }
    if (threadIdx.x == 0) output[token * n_output + row] = partial[0];
}

#define DS41_TYPED_DISPATCH(KERNEL, GRID, ...)                                            \
    switch (type) {                                                                       \
        case quant::QuantType::F32: KERNEL<quant::QuantType::F32><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case quant::QuantType::F16: KERNEL<quant::QuantType::F16><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case quant::QuantType::BF16: KERNEL<quant::QuantType::BF16><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case quant::QuantType::Q8_0: KERNEL<quant::QuantType::Q8_0><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case quant::QuantType::Q6_K: KERNEL<quant::QuantType::Q6_K><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case quant::QuantType::Q5_K: KERNEL<quant::QuantType::Q5_K><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case quant::QuantType::IQ4_NL: KERNEL<quant::QuantType::IQ4_NL><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case quant::QuantType::IQ1_S: KERNEL<quant::QuantType::IQ1_S><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case quant::QuantType::IQ1_M: KERNEL<quant::QuantType::IQ1_M><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case quant::QuantType::IQ2_XXS: KERNEL<quant::QuantType::IQ2_XXS><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case quant::QuantType::IQ2_XS: KERNEL<quant::QuantType::IQ2_XS><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case quant::QuantType::IQ2_S: KERNEL<quant::QuantType::IQ2_S><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case quant::QuantType::Q8_K: KERNEL<quant::QuantType::Q8_K><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        default: break;                                                                   \
    }

// ---- warp-per-row の __dp4a GEMV ----
// 1 ブロック 8 warp、1 warp が 1 行を担当し、重み 1 回読みで nt トークンを処理する。
__device__ __forceinline__ int load_i32(const int8_t * p) {
    return static_cast<int>(static_cast<uint8_t>(p[0])) |
           (static_cast<int>(static_cast<uint8_t>(p[1])) << 8) |
           (static_cast<int>(static_cast<uint8_t>(p[2])) << 16) |
           (static_cast<int>(static_cast<uint8_t>(p[3])) << 24);
}
__device__ __forceinline__ int sum_i32_bytes(int v) {
    return __dp4a(0x01010101, v, 0);
}
__device__ __forceinline__ int grid_dot8(uint64_t grid, const int8_t * qs) {
    const int lo = static_cast<int>(static_cast<uint32_t>(grid));
    const int hi = static_cast<int>(static_cast<uint32_t>(grid >> 32));
    return __dp4a(lo, load_i32(qs), 0) + __dp4a(hi, load_i32(qs + 4), 0);
}
__device__ __forceinline__ int grid_sum8(const int8_t * qs) {
    return sum_i32_bytes(load_i32(qs)) + sum_i32_bytes(load_i32(qs + 4));
}

__device__ __forceinline__ double dot_iq1s_lane(const uint8_t * row_data,
                                               const quant::block_q8_K * q8,
                                               size_t blocks, size_t lane) {
    const size_t ib = lane >> 2;
    const size_t sub = lane & 3u;
    double lane_sum = 0.0;
    for (size_t b = 0; b < blocks; ++b) {
        const auto * w = reinterpret_cast<const quant::block_iq1_s *>(row_data + b * 50);
        const uint16_t qh = w->qh[ib];
        const uint32_t index = w->qs[4 * ib + sub] | (((qh >> (3 * sub)) & 7u) << 8);
        const int8_t * qs = q8[b].qs + ib * 32 + sub * 8;
        const int gsum = grid_dot8(__ldg(d_iq1s_grid + index), qs);
        const int qsum = grid_sum8(qs);
        const int scale = 2 * static_cast<int>((qh >> 12) & 7) + 1;
        const int sign = (qh & 0x8000) ? -1 : 1;
        lane_sum += half_to_float(w->d) * q8[b].d *
                    (static_cast<float>(scale * gsum) +
                     0.125f * static_cast<float>(scale * sign * qsum));
    }
    return lane_sum;
}

__global__ void gemv_q8k_iq1s_warp(const uint8_t * weight, size_t row_bytes,
                                   const quant::block_q8_K * input, float * output,
                                   size_t n_input, size_t n_output, uint32_t nt) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warps = blockDim.x >> 5;
    const size_t row = static_cast<size_t>(blockIdx.x) * warps + (threadIdx.x >> 5);
    if (row >= n_output) return;
    const size_t blocks = n_input / 256;
    const uint8_t * row_data = weight + row * row_bytes;
    for (uint32_t t = 0; t < nt; ++t) {
        const double lane_sum = dot_iq1s_lane(row_data, input + static_cast<size_t>(t) * blocks,
                                              blocks, lane);
        const float total = static_cast<float>(warp_sum_d(lane_sum));
        if (lane == 0) output[static_cast<size_t>(t) * n_output + row] = total;
    }
}

__device__ __forceinline__ uint64_t signed_grid64(uint64_t grid, uint8_t signs) {
    // バイト単位の符号反転を __vsub4 (バイト毎減算, 桁上がりなし) で行う。
    // (x^mask)-mask は 64-bit 減算のボローが隣接バイトへ伝播するため不可。
    const uint64_t mask = __ldg(d_signmask8 + signs);
    const uint32_t lo = static_cast<uint32_t>(grid);
    const uint32_t hi = static_cast<uint32_t>(grid >> 32);
    const uint32_t mlo = static_cast<uint32_t>(mask);
    const uint32_t mhi = static_cast<uint32_t>(mask >> 32);
    const uint32_t rlo = __vsub4(lo ^ mlo, mlo);
    const uint32_t rhi = __vsub4(hi ^ mhi, mhi);
    return (static_cast<uint64_t>(rhi) << 32) | rlo;
}

template <int IQ2Kind>
__device__ __forceinline__ double dot_iq2_lane(const uint8_t * row_data,
                                              const quant::block_q8_K * q8,
                                              size_t blocks, size_t lane) {
    const size_t ib = lane >> 2;
    const size_t sub = lane & 3u;
    double lane_sum = 0.0;
    for (size_t b = 0; b < blocks; ++b) {
        const uint8_t * base = row_data + b * (IQ2Kind == 0 ? 66 : (IQ2Kind == 1 ? 74 : 82));
        int8_t sign_byte = 0;
        uint32_t gidx = 0;
        float db = 0.0f;
        uint64_t grid = 0;
        if constexpr (IQ2Kind == 0) {
            const auto * w = reinterpret_cast<const quant::block_iq2_xxs *>(base);
            const uint32_t high = static_cast<uint32_t>(w->qs[4 * ib + 2]) |
                                  (static_cast<uint32_t>(w->qs[4 * ib + 3]) << 16);
            gidx = (w->qs[4 * ib + (sub >> 1)] >> (8 * (sub & 1))) & 0xffu;
            sign_byte = static_cast<int8_t>(__ldg(d_ksigns_iq2xs + ((high >> (7 * sub)) & 127)));
            db = half_to_float(w->d) * (0.5f + static_cast<float>(high >> 28)) * 0.25f;
            grid = __ldg(d_iq2xxs_grid + gidx);
        } else if constexpr (IQ2Kind == 1) {
            const auto * w = reinterpret_cast<const quant::block_iq2_xs *>(base);
            const uint16_t packed = w->qs[4 * ib + sub];
            sign_byte = static_cast<int8_t>(__ldg(d_ksigns_iq2xs + (packed >> 9)));
            db = half_to_float(w->d) *
                 (0.5f + static_cast<float>(sub < 2 ? (w->scales[ib] & 0xf) : (w->scales[ib] >> 4))) * 0.25f;
            grid = __ldg(d_iq2xs_grid + (packed & 511));
        } else {
            const auto * w = reinterpret_cast<const quant::block_iq2_s *>(base);
            gidx = w->qs[ib * 4 + sub] | ((static_cast<uint32_t>(w->qh[ib]) << (8 - 2 * sub)) & 0x300);
            sign_byte = static_cast<int8_t>(w->qs[32 + ib * 4 + sub]);
            db = half_to_float(w->d) *
                 (0.5f + static_cast<float>(sub < 2 ? (w->scales[ib] & 0xf) : (w->scales[ib] >> 4))) * 0.25f;
            grid = __ldg(d_iq2s_grid + gidx);
        }
        const uint64_t sg = signed_grid64(grid, static_cast<uint8_t>(sign_byte));
        const int8_t * qs = q8[b].qs + ib * 32 + sub * 8;
        lane_sum += db * q8[b].d * static_cast<float>(grid_dot8(sg, qs));
    }
    return lane_sum;
}

template <int IQ2Kind>
__global__ void gemv_q8k_iq2_warp(const uint8_t * weight, size_t row_bytes,
                                  const quant::block_q8_K * input, float * output,
                                  size_t n_input, size_t n_output, uint32_t nt) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warps = blockDim.x >> 5;
    const size_t row = static_cast<size_t>(blockIdx.x) * warps + (threadIdx.x >> 5);
    if (row >= n_output) return;
    const size_t blocks = n_input / 256;
    const uint8_t * row_data = weight + row * row_bytes;
    for (uint32_t t = 0; t < nt; ++t) {
        const double lane_sum = dot_iq2_lane<IQ2Kind>(row_data,
            input + static_cast<size_t>(t) * blocks, blocks, lane);
        const float total = static_cast<float>(warp_sum_d(lane_sum));
        if (lane == 0) output[static_cast<size_t>(t) * n_output + row] = total;
    }
}

__device__ __forceinline__ double dot_q6k_lane(const uint8_t * row_data,
                                              const quant::block_q8_1 * q8,
                                              size_t blocks, size_t n_input, size_t lane) {
    const size_t sec = lane >> 2;          // 0..7
    const size_t sub = lane & 3u;          // 0..3
    const size_t group = sec >> 2;         // 0..1
    const size_t sec_in_group = sec & 3u;  // 0..3
    (void) n_input;
    double lane_sum = 0.0;
    for (size_t b = 0; b < blocks; ++b) {
        const auto * w = reinterpret_cast<const quant::block_q6_K *>(row_data + b * 210);
        int acc = 0;
        const int8_t * qsb = q8[b * 8 + sec].qs + sub * 8;
        const int qa = load_i32(qsb);
        const int qb = load_i32(qsb + 4);
        int packed_lo = 0;
        int packed_hi = 0;
        for (int j = 0; j < 8; ++j) {
            const size_t l32 = sub * 8 + j;
            const uint8_t packed = w->ql[group * 64 + (sec_in_group % 2) * 32 + l32];
            const uint8_t low = sec_in_group < 2 ? (packed & 0xf) : (packed >> 4);
            const uint8_t high = (w->qh[group * 32 + l32] >> (2 * sec_in_group)) & 3;
            const int value = static_cast<int>(low | (high << 4)) - 32;
            if (j < 4) packed_lo |= (value & 0xff) << (8 * j);
            else packed_hi |= (value & 0xff) << (8 * (j - 4));
        }
        acc = __dp4a(packed_lo, qa, 0) + __dp4a(packed_hi, qb, 0);
        const int scale = w->scales[group * 8 + sec_in_group * 2 + (sub * 8) / 16];
        lane_sum += half_to_float(w->d) * half_to_float(q8[b * 8 + sec].d) *
                    static_cast<float>(scale) * static_cast<float>(acc);
    }
    return lane_sum;
}

__global__ void gemv_q81_q6k_warp(const uint8_t * weight, size_t row_bytes,
                                  const quant::block_q8_1 * input, float * output,
                                  size_t n_input, size_t n_output, uint32_t nt) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warps = blockDim.x >> 5;
    const size_t row = static_cast<size_t>(blockIdx.x) * warps + (threadIdx.x >> 5);
    if (row >= n_output) return;
    const size_t blocks = n_input / 256;
    const uint8_t * row_data = weight + row * row_bytes;
    for (uint32_t t = 0; t < nt; ++t) {
        const double lane_sum = dot_q6k_lane(row_data,
            input + static_cast<size_t>(t) * (n_input / 32), blocks, n_input, lane);
        const float total = static_cast<float>(warp_sum_d(lane_sum));
        if (lane == 0) output[static_cast<size_t>(t) * n_output + row] = total;
    }
}

__device__ __forceinline__ double dot_q80_lane(const uint8_t * row_data,
                                              const quant::block_q8_1 * q8,
                                              size_t blocks, size_t lane) {
    double lane_sum = 0.0;
    for (size_t b = lane; b < blocks; b += 32) {
        const auto * w = reinterpret_cast<const quant::block_q8_0 *>(row_data + b * 34);
        int acc = 0;
        for (int j = 0; j < 8; ++j) acc = __dp4a(load_i32(w->qs + j * 4), load_i32(q8[b].qs + j * 4), acc);
        lane_sum += half_to_float(w->d) * half_to_float(q8[b].d) * static_cast<float>(acc);
    }
    return lane_sum;
}

__global__ void gemv_q81_q80_warp(const uint8_t * weight, size_t row_bytes,
                                  const quant::block_q8_1 * input, float * output,
                                  size_t n_input, size_t n_output, uint32_t nt) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warps = blockDim.x >> 5;
    const size_t row = static_cast<size_t>(blockIdx.x) * warps + (threadIdx.x >> 5);
    if (row >= n_output) return;
    const size_t blocks = n_input / 32;
    const uint8_t * row_data = weight + row * row_bytes;
    for (uint32_t t = 0; t < nt; ++t) {
        const double lane_sum = dot_q80_lane(row_data,
            input + static_cast<size_t>(t) * blocks, blocks, lane);
        const float total = static_cast<float>(warp_sum_d(lane_sum));
        if (lane == 0) output[static_cast<size_t>(t) * n_output + row] = total;
    }
}

__device__ __forceinline__ double dot_q5k_lane(const uint8_t * row_data,
                                              const quant::block_q8_1 * q8,
                                              size_t blocks, size_t lane) {
    const size_t group = lane >> 3;         // 0..3
    const size_t sub_hi = (lane >> 2) & 1u; // 0/1
    const size_t sub = lane & 3u;
    double lane_sum = 0.0;
    for (size_t b = 0; b < blocks; ++b) {
        const auto * w = reinterpret_cast<const quant::block_q5_K *>(row_data + b * 176);
        uint8_t scale, minimum;
        const uint32_t sidx = static_cast<uint32_t>(group * 2 + sub_hi);
        if (sidx < 4) {
            scale = w->scales[sidx] & 63;
            minimum = w->scales[sidx + 4] & 63;
        } else {
            scale = (w->scales[sidx + 4] & 0xf) | ((w->scales[sidx - 4] >> 6) << 4);
            minimum = (w->scales[sidx + 4] >> 4) | ((w->scales[sidx] >> 6) << 4);
        }
        int vals_lo = 0, vals_hi = 0;
        const uint8_t bit = static_cast<uint8_t>((sub_hi ? 2u : 1u) << (2 * group));
        for (int j = 0; j < 8; ++j) {
            const size_t l = sub * 8 + j;
            const uint8_t packed = w->qs[group * 32 + l];
            const uint8_t high_bit = (w->qh[l] & bit) ? 16 : 0;
            const int value = static_cast<int>(sub_hi ? (packed >> 4) : (packed & 0xf)) + high_bit;
            if (j < 4) vals_lo |= (value & 0xff) << (8 * j);
            else vals_hi |= (value & 0xff) << (8 * (j - 4));
        }
        const int qa = load_i32(q8[b * 8 + group * 2 + sub_hi].qs + sub * 8);
        const int qb = load_i32(q8[b * 8 + group * 2 + sub_hi].qs + sub * 8 + 4);
        const int acc = __dp4a(vals_lo, qa, 0) + __dp4a(vals_hi, qb, 0);
        const int qsum = sum_i32_bytes(qa) + sum_i32_bytes(qb);
        const float wd = half_to_float(w->d);
        const float qd = half_to_float(q8[b * 8 + group * 2 + sub_hi].d);
        lane_sum += qd * (wd * static_cast<float>(scale) * static_cast<float>(acc) -
                          half_to_float(w->dmin) * static_cast<float>(minimum) *
                              static_cast<float>(qsum));
    }
    return lane_sum;
}

__global__ void gemv_q81_q5k_warp(const uint8_t * weight, size_t row_bytes,
                                  const quant::block_q8_1 * input, float * output,
                                  size_t n_input, size_t n_output, uint32_t nt) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warps = blockDim.x >> 5;
    const size_t row = static_cast<size_t>(blockIdx.x) * warps + (threadIdx.x >> 5);
    if (row >= n_output) return;
    const size_t blocks = n_input / 256;
    const uint8_t * row_data = weight + row * row_bytes;
    for (uint32_t t = 0; t < nt; ++t) {
        const double lane_sum = dot_q5k_lane(row_data,
            input + static_cast<size_t>(t) * (n_input / 32), blocks, lane);
        const float total = static_cast<float>(warp_sum_d(lane_sum));
        if (lane == 0) output[static_cast<size_t>(t) * n_output + row] = total;
    }
}

__global__ void gemv_bf16_warp(const uint8_t * weight, size_t row_bytes,
                               const float * input, float * output,
                               size_t n_input, size_t n_output, uint32_t nt) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warps = blockDim.x >> 5;
    const size_t row = static_cast<size_t>(blockIdx.x) * warps + (threadIdx.x >> 5);
    if (row >= n_output) return;
    const uint16_t * wrow = reinterpret_cast<const uint16_t *>(weight + row * row_bytes);
    for (uint32_t t = 0; t < nt; ++t) {
        const float * x = input + static_cast<size_t>(t) * n_input;
        double lane_sum = 0.0;
        for (size_t i = lane; i < n_input; i += 32) {
            const uint16_t bits = __ldg(wrow + i);
            const float w = __uint_as_float(static_cast<uint32_t>(bits) << 16);
            lane_sum += w * x[i];
        }
        const float total = static_cast<float>(warp_sum_d(lane_sum));
        if (lane == 0) output[static_cast<size_t>(t) * n_output + row] = total;
    }
}

// ---- MoE GPU ルーティング用のデバイス側ヘルパー ----
__device__ __forceinline__ bool moe_warp_type(uint8_t type) {
    switch (static_cast<quant::QuantType>(type)) {
        case quant::QuantType::IQ1_S:
        case quant::QuantType::IQ2_XXS:
        case quant::QuantType::IQ2_XS:
        case quant::QuantType::IQ2_S:
        case quant::QuantType::Q6_K:
        case quant::QuantType::Q5_K:
        case quant::QuantType::Q8_0:
            return true;
        default:
            return false;
    }
}

__device__ __forceinline__ bool moe_type_uses_q81(uint8_t type) {
    const auto t = static_cast<quant::QuantType>(type);
    return t == quant::QuantType::Q6_K || t == quant::QuantType::Q5_K ||
           t == quant::QuantType::Q8_0;
}

__device__ __forceinline__ double dot_q8k_any(uint8_t type, const uint8_t * row_data,
                                              size_t n_input,
                                              const quant::block_q8_K * q8,
                                              size_t lane) {
    const size_t blocks = n_input / 256;
    switch (static_cast<quant::QuantType>(type)) {
        case quant::QuantType::IQ1_S:
            return dot_iq1s_lane(row_data, q8, blocks, lane);
        case quant::QuantType::IQ2_XXS:
            return dot_iq2_lane<0>(row_data, q8, blocks, lane);
        case quant::QuantType::IQ2_XS:
            return dot_iq2_lane<1>(row_data, q8, blocks, lane);
        case quant::QuantType::IQ2_S:
            return dot_iq2_lane<2>(row_data, q8, blocks, lane);
        default:
            return 0.0;
    }
}

__device__ __forceinline__ double dot_q81_any(uint8_t type, const uint8_t * row_data,
                                              size_t n_input,
                                              const quant::block_q8_1 * q8,
                                              size_t lane) {
    switch (static_cast<quant::QuantType>(type)) {
        case quant::QuantType::Q6_K:
            return dot_q6k_lane(row_data, q8, n_input / 256, n_input, lane);
        case quant::QuantType::Q5_K:
            return dot_q5k_lane(row_data, q8, n_input / 256, lane);
        case quant::QuantType::Q8_0:
            return dot_q80_lane(row_data, q8, n_input / 32, lane);
        default:
            return 0.0;
    }
}

__global__ void moe_gate_up_kernel(const int32_t * top_ids,
                                   const ExpertDeviceEntry * table, int rank,
                                   uint32_t token, uint32_t slot,
                                   const quant::block_q8_K * hidden_q8k,
                                   const quant::block_q8_1 * hidden_q81,
                                   float * gate_out, float * up_out) {
    const int32_t id = top_ids[token * kMoeSlotCount + slot];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warps = blockDim.x >> 5;
    const size_t row = static_cast<size_t>(blockIdx.x) * warps + (threadIdx.x >> 5);
    if (row >= kExpertFfnDim) return;
    bool active = id >= 0;
    ExpertDeviceEntry entry;
    if (active) {
        entry = table[id];
        active = static_cast<int>(entry.owner_rank) == rank &&
                 moe_warp_type(entry.gate_type) && moe_warp_type(entry.up_type);
    }
    if (!active) {
        if (lane == 0) {
            gate_out[row] = 0.0f;
            up_out[row] = 0.0f;
        }
        return;
    }
    const uint8_t * gate_row = entry.gate + row * entry.gate_row_bytes;
    const uint8_t * up_row = entry.up + row * entry.up_row_bytes;
    const double gate_lane = moe_type_uses_q81(entry.gate_type)
        ? dot_q81_any(entry.gate_type, gate_row, kEmbeddingDim, hidden_q81, lane)
        : dot_q8k_any(entry.gate_type, gate_row, kEmbeddingDim, hidden_q8k, lane);
    const double up_lane = moe_type_uses_q81(entry.up_type)
        ? dot_q81_any(entry.up_type, up_row, kEmbeddingDim, hidden_q81, lane)
        : dot_q8k_any(entry.up_type, up_row, kEmbeddingDim, hidden_q8k, lane);
    const float gate_total = static_cast<float>(warp_sum_d(gate_lane));
    const float up_total = static_cast<float>(warp_sum_d(up_lane));
    if (lane == 0) {
        gate_out[row] = gate_total;
        up_out[row] = up_total;
    }
}

__global__ void moe_down_kernel(const int32_t * top_ids,
                                const ExpertDeviceEntry * table, int rank,
                                uint32_t token, uint32_t slot,
                                const quant::block_q8_K * act_q8k,
                                const quant::block_q8_1 * act_q81,
                                float * down_out) {
    const int32_t id = top_ids[token * kMoeSlotCount + slot];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warps = blockDim.x >> 5;
    const size_t row = static_cast<size_t>(blockIdx.x) * warps + (threadIdx.x >> 5);
    if (row >= kEmbeddingDim) return;
    bool active = id >= 0;
    ExpertDeviceEntry entry;
    if (active) {
        entry = table[id];
        active = static_cast<int>(entry.owner_rank) == rank && moe_warp_type(entry.down_type);
    }
    if (!active) {
        if (lane == 0) down_out[row] = 0.0f;
        return;
    }
    const uint8_t * down_row = entry.down + row * entry.down_row_bytes;
    const double lane_sum = moe_type_uses_q81(entry.down_type)
        ? dot_q81_any(entry.down_type, down_row, kExpertFfnDim, act_q81, lane)
        : dot_q8k_any(entry.down_type, down_row, kExpertFfnDim, act_q8k, lane);
    const float total = static_cast<float>(warp_sum_d(lane_sum));
    if (lane == 0) down_out[row] = total;
}

__global__ void moe_accumulate_kernel(const float * down,
                                      const float * top_weights, uint32_t index,
                                      float * partial, size_t n) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    partial[i] += top_weights[index] * down[i];
}

#define DS41_WARP_Q8K_DISPATCH(GRID, ...)                                                  \
    do {                                                                                   \
        if (type == quant::QuantType::IQ1_S) {                                             \
            gemv_q8k_iq1s_warp<<<GRID, 256, 0, stream>>>(__VA_ARGS__);                     \
        } else if (type == quant::QuantType::IQ2_XXS) {                                    \
            gemv_q8k_iq2_warp<0><<<GRID, 256, 0, stream>>>(__VA_ARGS__);                   \
        } else if (type == quant::QuantType::IQ2_XS) {                                     \
            gemv_q8k_iq2_warp<1><<<GRID, 256, 0, stream>>>(__VA_ARGS__);                   \
        } else if (type == quant::QuantType::IQ2_S) {                                      \
            gemv_q8k_iq2_warp<2><<<GRID, 256, 0, stream>>>(__VA_ARGS__);                   \
        } else {                                                                           \
            gemv_q8_K_kernel<<<static_cast<unsigned int>(n_output * nt), 256, 0, stream>>>(__VA_ARGS__, traits.block_bytes, type); \
        }                                                                                  \
    } while (0)

#define DS41_WARP_Q81_DISPATCH(GRID, ...)                                                  \
    do {                                                                                   \
        if (type == quant::QuantType::Q6_K) {                                              \
            gemv_q81_q6k_warp<<<GRID, 256, 0, stream>>>(__VA_ARGS__);                      \
        } else if (type == quant::QuantType::Q8_0) {                                       \
            gemv_q81_q80_warp<<<GRID, 256, 0, stream>>>(__VA_ARGS__);                      \
        } else if (type == quant::QuantType::Q5_K) {                                       \
            gemv_q81_q5k_warp<<<GRID, 256, 0, stream>>>(__VA_ARGS__);                      \
        } else {                                                                           \
            gemv_q8_1_kernel<<<static_cast<unsigned int>(n_output * nt), 256, 0, stream>>>(__VA_ARGS__, traits.block_size, traits.block_bytes, type); \
        }                                                                                  \
    } while (0)

__global__ void cpu_dispatch_kernel(uint64_t * request, uint64_t sequence) {
    if (threadIdx.x == 0) {
        *request = sequence;
        __threadfence_system();
    }
}

__global__ void cpu_combine_kernel(const volatile uint64_t * done, uint64_t sequence,
                                   int32_t * timeout_flag, uint64_t timeout_cycles) {
    if (threadIdx.x != 0) return;
    const uint64_t started = clock64();
    while (*done < sequence) {
        if (clock64() - started > timeout_cycles) {
            atomicAdd(timeout_flag, 1);
            return;
        }
#if __CUDA_ARCH__ >= 700
        __nanosleep(20);
#endif
    }
}

bool ensure_tables(int rank) {
    if (rank != 0 && rank != 1) return false;
    std::call_once(table_once[rank], [rank]() {
        cudaSetDevice(rank);
        cudaMemcpyToSymbol(d_iq1s_grid, quant::iq1s_grid, sizeof(d_iq1s_grid));
        cudaMemcpyToSymbol(d_iq2s_grid, quant::iq2s_grid, sizeof(d_iq2s_grid));
        cudaMemcpyToSymbol(d_iq2xxs_grid, quant::iq2xxs_grid, sizeof(d_iq2xxs_grid));
        cudaMemcpyToSymbol(d_iq2xs_grid, quant::iq2xs_grid, sizeof(d_iq2xs_grid));
        cudaMemcpyToSymbol(d_ksigns_iq2xs, quant::ksigns_iq2xs, sizeof(d_ksigns_iq2xs));
        cudaMemcpyToSymbol(d_kmask_iq2xs, quant::kmask_iq2xs, sizeof(d_kmask_iq2xs));
        cudaMemcpyToSymbol(d_kvalues_iq4nl, quant::kvalues_iq4nl, sizeof(d_kvalues_iq4nl));
        uint64_t signmask[256];
        for (int s = 0; s < 256; ++s) {
            uint64_t mask = 0;
            for (int j = 0; j < 8; ++j) {
                if (s & (1 << j)) mask |= 0xffULL << (8 * j);
            }
            signmask[s] = mask;
        }
        cudaMemcpyToSymbol(d_signmask8, signmask, sizeof(signmask));
        cudaDeviceSynchronize();
    });
    return true;
}

__global__ void indexer_score_kernel(const float * iq, const __half * ik,
                                     const float * iw, const float * mask,
                                     float * score, size_t n_comp, uint32_t nt) {
    const size_t comp = blockIdx.x;
    const size_t token = blockIdx.y;
    __shared__ float head_scores[32];
    const size_t head = threadIdx.x;
    float dot = 0.0f;
    if (head < 32) {
        for (size_t dim = 0; dim < 128; ++dim) {
            dot += iq[(token * 32 + head) * 128 + dim] * __half2float(ik[comp * 640 + 512 + dim]);
        }
        head_scores[head] = fmaxf(0.0f, dot) * iw[token * 32 + head];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = mask[comp * nt + token];
        for (size_t h = 0; h < 32; ++h) sum += head_scores[h];
        score[comp * nt + token] = sum;
    }
    (void) n_comp;
}

__global__ void candidate_blocks_kernel(const float * score, uint32_t n_visible,
                                        uint32_t block_size, uint32_t top_blocks,
                                        int32_t * ids, uint8_t * mask, uint32_t nt) {
    if (threadIdx.x != 0) return;
    const size_t token = blockIdx.x;
    const uint32_t n_blocks = (n_visible + block_size - 1) / block_size;
    const uint32_t newest = (n_visible - 1) / block_size;
    int32_t selected[2048];
    float selected_score[2048];
    uint32_t count = 0;
    for (uint32_t block = 0; block < n_blocks; ++block) {
        float value = -INFINITY;
        for (uint32_t i = 0; i < block_size && block * block_size + i < n_visible; ++i) {
            value = fmaxf(value, score[(block * block_size + i) * nt + token]);
        }
        if (block == newest) value += 1e30f;
        if (count < top_blocks) {
            uint32_t position = count;
            while (position > 0 && selected_score[position - 1] < value) {
                selected_score[position] = selected_score[position - 1];
                selected[position] = selected[position - 1];
                --position;
            }
            selected_score[position] = value;
            selected[position] = static_cast<int32_t>(block);
            ++count;
        } else if (value > selected_score[count - 1]) {
            uint32_t position = count - 1;
            while (position > 0 && selected_score[position - 1] < value) {
                selected_score[position] = selected_score[position - 1];
                selected[position] = selected[position - 1];
                --position;
            }
            selected_score[position] = value;
            selected[position] = static_cast<int32_t>(block);
        }
    }
    for (uint32_t block = 0; block < n_blocks; ++block) mask[block * nt + token] = 0;
    for (uint32_t i = 0; i < count; ++i) {
        ids[i * nt + token] = selected[i];
        mask[selected[i] * nt + token] = 1;
    }
    for (uint32_t i = 1; i < count; ++i) {
        const int32_t value = selected[i];
        uint32_t j = i;
        while (j > 0 && selected[j - 1] > value) {
            selected[j] = selected[j - 1];
            --j;
        }
        selected[j] = value;
    }
    for (uint32_t i = 0; i < count; ++i) ids[i * nt + token] = selected[i];
}

__global__ void topk_rows_kernel(const float * score, const uint8_t * candidate_mask,
                                 uint32_t n_visible, uint32_t k, uint32_t block_size,
                                 int32_t * ids, uint32_t nt) {
    if (threadIdx.x != 0) return;
    const size_t token = blockIdx.x;
    int32_t selected[512];
    float selected_score[512];
    uint32_t count = 0;
    const uint32_t wanted = k < n_visible ? k : n_visible;
    for (uint32_t i = 0; i < k; ++i) ids[i * nt + token] = -1;
    for (uint32_t row = 0; row < n_visible; ++row) {
        if (candidate_mask != nullptr &&
            candidate_mask[(row / block_size) * nt + token] == 0) continue;
        const float value = score[row * nt + token];
        if (!isfinite(value)) continue;
        if (count < wanted) {
            uint32_t position = count;
            while (position > 0 && selected_score[position - 1] < value) {
                selected_score[position] = selected_score[position - 1];
                selected[position] = selected[position - 1];
                --position;
            }
            selected_score[position] = value;
            selected[position] = static_cast<int32_t>(row);
            ++count;
        } else if (value > selected_score[count - 1]) {
            uint32_t position = count - 1;
            while (position > 0 && selected_score[position - 1] < value) {
                selected_score[position] = selected_score[position - 1];
                selected[position] = selected[position - 1];
                --position;
            }
            selected_score[position] = value;
            selected[position] = static_cast<int32_t>(row);
        }
    }
    for (uint32_t i = 0; i < count; ++i) ids[i * nt + token] = -1;
    for (uint32_t i = 1; i < count; ++i) {
        const int32_t value = selected[i];
        uint32_t j = i;
        while (j > 0 && selected[j - 1] > value) {
            selected[j] = selected[j - 1];
            --j;
        }
        selected[j] = value;
    }
    for (uint32_t i = 0; i < count; ++i) ids[i * nt + token] = selected[i];
}

__global__ void gather_compressed_k_kernel(const __half * cache, const int32_t * ids,
                                           float * output, size_t n_comp,
                                           uint32_t nt, uint32_t k) {
    const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<size_t>(nt) * k * 512) return;
    const size_t dim = index % 512;
    const size_t slot = (index / 512) % k;
    const size_t token = index / (k * 512);
    const int32_t id = ids[slot * nt + token];
    if (id >= 0 && static_cast<size_t>(id) < n_comp) {
        output[index] = __half2float(cache[static_cast<size_t>(id) * 640 + dim]);
    } else {
        output[index] = 0.0f;
    }
}

__global__ void hadamard_rotate_kernel(float * data, size_t n) {
    float * row = data + static_cast<size_t>(blockIdx.x) * n;
    for (size_t stride = 1; stride < n; stride <<= 1) {
        const size_t half = stride;
        for (size_t i = threadIdx.x; i < n / 2; i += blockDim.x) {
            const size_t base = (i / half) * (half * 2) + (i % half);
            const float a = row[base];
            const float b = row[base + half];
            row[base] = a + b;
            row[base + half] = a - b;
        }
        __syncthreads();
    }
    const float scale = rsqrtf(static_cast<float>(n));
    for (size_t i = threadIdx.x; i < n; i += blockDim.x) row[i] *= scale;
}

// キー単位で並列化する。ドット積は warp 単位で __half2/float2 のベクター
// ロード + __shfl_down_sync 縮約、出力は float4 ロードで FP32 累積する。
__global__ void flash_attention_kernel(const float * q, const __half * k,
                                       const float * mask, const float * sinks,
                                       float * output, uint32_t n_heads,
                                       uint32_t n_kv, uint32_t nt) {
    const size_t token = blockIdx.x;
    const size_t head = blockIdx.y;
    const float * qrow = q + (token * n_heads + head) * 512;
    __shared__ float weights[768];
    for (uint32_t key = threadIdx.x; key < n_kv; key += blockDim.x) {
        float dot = 0.0f;
        for (size_t dim = 0; dim < 512; ++dim) {
            dot += qrow[dim] * __half2float(k[(token * n_kv + key) * 512 + dim]);
        }
        weights[key] = dot * 0.044194173824159216f + mask[key * nt + token];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float maximum = -INFINITY;
        for (uint32_t key = 0; key < n_kv; ++key) maximum = fmaxf(maximum, weights[key]);
        maximum = fmaxf(maximum, sinks[head]);
        float denominator = expf(sinks[head] - maximum);
        for (uint32_t key = 0; key < n_kv; ++key) {
            weights[key] = expf(weights[key] - maximum);
            denominator += weights[key];
        }
        for (uint32_t key = 0; key < n_kv; ++key) weights[key] /= denominator;
    }
    __syncthreads();
    for (size_t dim = threadIdx.x; dim < 512; dim += blockDim.x) {
        float sum = 0.0f;
        for (uint32_t key = 0; key < n_kv; ++key) {
            sum += weights[key] * __half2float(k[(token * n_kv + key) * 512 + dim]);
        }
        output[(token * n_heads + head) * 512 + dim] = sum;
    }
}

__global__ void token_embedding_kernel(const uint8_t * first, size_t first_row_bytes,
                                       const uint8_t * second, size_t second_row_bytes,
                                       size_t first_vocab, const uint32_t * tokens,
                                       float * output, size_t n, uint32_t nt) {
    const size_t token = blockIdx.x;
    const size_t dim = blockIdx.y;
    const uint32_t id = tokens[token];
    const bool use_first = id < first_vocab;
    const uint8_t * row = (use_first ? first : second) +
        (use_first ? id : id - first_vocab) * (use_first ? first_row_bytes : second_row_bytes);
    const size_t block = dim / 32;
    const size_t lane = dim % 32;
    const auto * q = reinterpret_cast<const quant::block_q8_0 *>(row + block * sizeof(quant::block_q8_0));
    output[token * n + dim] = half_to_float(q->d) * q->qs[lane];
}

__global__ void hc_activation_kernel(const float * mixes, const float * scale,
                                     const float * base, float * pre, float * post,
                                     uint32_t nt) {
    const size_t token = blockIdx.x;
    if (threadIdx.x != 0) return;
    const float * m = mixes + token * 24;
    for (size_t stream = 0; stream < 4; ++stream) {
        pre[token * 4 + stream] = 1.0f / (1.0f + expf(-(m[stream] * scale[0] + base[stream]))) + 1e-6f;
        post[token * 4 + stream] = 2.0f /
            (1.0f + expf(-(m[4 + stream] * scale[1] + base[4 + stream])));
    }
    (void) nt;
}

__global__ void router_top6_kernel(const float * logits, const float * bias,
                                   float * probs, int32_t * ids, float * weights,
                                   uint32_t nt) {
    const size_t token = blockIdx.x;
    if (threadIdx.x != 0) return;
    const float * row = logits + token * 384;
    float p[384];
    int32_t selected[6];
    float selection[6];
    for (uint32_t expert = 0; expert < 384; ++expert) {
        const float value = row[expert] > 20.0f ? row[expert] : log1pf(expf(row[expert]));
        p[expert] = sqrtf(value);
        probs[token * 384 + expert] = p[expert];
    }
    for (uint32_t slot = 0; slot < 6; ++slot) {
        selected[slot] = -1;
        selection[slot] = -INFINITY;
    }
    for (uint32_t expert = 0; expert < 384; ++expert) {
        const float score = p[expert] + bias[expert];
        uint32_t slot = 6;
        while (slot > 0 && (selection[slot - 1] < score ||
               (selection[slot - 1] == score && selected[slot - 1] > static_cast<int32_t>(expert)))) {
            if (slot < 6) {
                selection[slot] = selection[slot - 1];
                selected[slot] = selected[slot - 1];
            }
            --slot;
        }
        if (slot < 6) {
            selection[slot] = score;
            selected[slot] = static_cast<int32_t>(expert);
        }
    }
    float sum = 0.0f;
    for (uint32_t slot = 0; slot < 6; ++slot) sum += p[selected[slot]];
    for (uint32_t slot = 0; slot < 6; ++slot) {
        ids[token * 6 + slot] = selected[slot];
        weights[token * 6 + slot] = 1.5f * p[selected[slot]] / (sum + 1e-20f);
    }
    (void) nt;
}

__global__ void accumulate_weighted_kernel(const float * values, const float * weights,
                                           float * output, size_t n, uint32_t nt) {
    const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<size_t>(nt) * n) return;
    const size_t token = index / n;
    output[index] += values[index] * weights[token];
}

__global__ void write_raw_k_kernel(const float * values, __half * cache,
                                   const int64_t * positions, uint32_t nt) {
    const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<size_t>(nt) * 512) return;
    const size_t token = index / 512;
    const size_t dim = index % 512;
    const size_t cell = static_cast<size_t>(positions[token]) & 255u;
    cache[cell * 512 + dim] = __float2half(values[index]);
}

__global__ void gather_raw_k_kernel(const __half * cache, const int64_t * positions,
                                    __half * output, float * mask, uint32_t nt,
                                    uint32_t cells) {
    const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<size_t>(nt) * cells * 512) return;
    const size_t dim = index % 512;
    const size_t cell = (index / 512) % cells;
    const size_t token = index / (cells * 512);
    const int64_t position = positions[token];
    int64_t key_position = static_cast<int64_t>((position / cells) * cells + cell);
    if (key_position > position) key_position -= cells;
    const bool valid = key_position >= 0 && key_position <= position && position - key_position < 128;
    if (valid) {
        output[index] = cache[cell * 512 + dim];
        mask[cell * nt + token] = 0.0f;
    } else {
        output[index] = __float2half(0.0f);
        mask[cell * nt + token] = -INFINITY;
    }
}

__global__ void engram_apply_kernel(float * inp_l, const float * engram_output,
                                    const float * gate_weight, size_t n,
                                    uint32_t nt) {
    const size_t token = blockIdx.x;
    const size_t stream = blockIdx.y;
    float * x = inp_l + (token * 4 + stream) * n;
    const float * key = engram_output + token * 25600 + stream * n;
    const float * value = engram_output + token * 25600 + 20480;
    float sum_x = 0.0f;
    float sum_k = 0.0f;
    for (size_t i = threadIdx.x; i < n; i += blockDim.x) {
        sum_x += x[i] * x[i];
        sum_k += key[i] * key[i];
    }
    __shared__ float partial_x[256];
    __shared__ float partial_k[256];
    partial_x[threadIdx.x] = sum_x;
    partial_k[threadIdx.x] = sum_k;
    __syncthreads();
    for (size_t offset = 128; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) {
            partial_x[threadIdx.x] += partial_x[threadIdx.x + offset];
            partial_k[threadIdx.x] += partial_k[threadIdx.x + offset];
        }
        __syncthreads();
    }
    const float scale_x = rsqrtf(partial_x[0] / n + 1e-20f);
    const float scale_k = rsqrtf(partial_k[0] / n + 1e-20f);
    float dot = 0.0f;
    for (size_t i = threadIdx.x; i < n; i += blockDim.x) {
        dot += x[i] * scale_x * key[i] * scale_k * gate_weight[i + stream * n];
    }
    __shared__ float partial_dot[256];
    partial_dot[threadIdx.x] = dot;
    __syncthreads();
    for (size_t offset = 128; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) partial_dot[threadIdx.x] += partial_dot[threadIdx.x + offset];
        __syncthreads();
    }
    const float score = partial_dot[0] * rsqrtf(static_cast<float>(n));
    const float magnitude = sqrtf(fmaxf(fabsf(score), 1e-6f));
    const float signed_magnitude = score < 0.0f ? -magnitude : magnitude;
    const float gate = 1.0f / (1.0f + expf(-signed_magnitude));
    for (size_t i = threadIdx.x; i < n; i += blockDim.x) x[i] += value[i] * gate;
    (void) nt;
}

__global__ void compressor_state_kernel(const float * values, const float * scores,
                                        const int64_t * positions, float * state_values,
                                        float * state_scores, uint32_t state_size,
                                        uint32_t ratio, float * compressed,
                                        uint8_t * valid, uint32_t nt) {
    // 状態スロット数は ratio（CSA=2 / HCA=1）しかない。nt>1 でトークンごとに
    // 別ブロックから同じスロットへ書き込むと、隣接トークンが前のスロットを読む
    // タイミングが競合し、実行ごとに compressed K が変わる。
    // 1 ブロックでトークンを順番に処理し、スロット更新後に同期して解決する。
    for (uint32_t token = 0; token < nt; ++token) {
        const int64_t position = positions[token];
        const size_t state_index = static_cast<size_t>(position) % state_size;
        const size_t previous = (state_index + state_size - 1) % state_size;
        for (size_t dim = threadIdx.x; dim < 512; dim += blockDim.x) {
            state_values[state_index * 512 + dim] = values[token * 512 + dim];
            state_scores[state_index * 512 + dim] = scores[token * 512 + dim];
        }
        __syncthreads();
        for (size_t dim = threadIdx.x; dim < 512; dim += blockDim.x) {
            if (ratio == 1 || (position + 1) % 2 != 0) {
                compressed[token * 512 + dim] = values[token * 512 + dim];
            } else {
                const float s0 = state_scores[previous * 512 + dim];
                const float s1 = state_scores[state_index * 512 + dim];
                const float maximum = fmaxf(s0, s1);
                const float e0 = expf(s0 - maximum);
                const float e1 = expf(s1 - maximum);
                compressed[token * 512 + dim] =
                    (e0 * state_values[previous * 512 + dim] +
                     e1 * state_values[state_index * 512 + dim]) / (e0 + e1 + 1e-20f);
            }
        }
        if (threadIdx.x == 0) valid[token] = ratio == 1 || (position + 1) % 2 == 0;
        __syncthreads();
    }
}

__global__ void write_compressed_k_kernel(const float * compressed,
                                          const float * index_key,
                                          const int64_t * positions,
                                          const uint8_t * valid, uint32_t ratio,
                                          __half * cache, uint32_t nt) {
    const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<size_t>(nt) * 640) return;
    const size_t token = index / 640;
    const size_t dim = index % 640;
    if (!valid[token]) return;
    const size_t row = ratio == 1 ? static_cast<size_t>(positions[token])
                                  : static_cast<size_t>(positions[token]) / 2;
    cache[row * 640 + dim] = __float2half(dim < 512 ? compressed[token * 512 + dim]
                                                    : index_key[token * 128 + dim - 512]);
}

__global__ void indexer_rope_kernel(const float * input, float * output,
                                    const int64_t * positions,
                                    RopeParams params, uint32_t heads,
                                    uint32_t nt) {
    const size_t token = blockIdx.x;
    const size_t head = blockIdx.y;
    const size_t pair = blockIdx.z;
    const size_t i0 = params.offset + 2 * pair;
    if (i0 + 1 >= params.dimension_count + params.offset) return;
    const float theta_scale = powf(params.freq_base, -2.0f / params.dimension_count);
    const float theta_extrap = static_cast<float>(positions[token]) *
                               powf(theta_scale, static_cast<float>(pair));
    float theta = params.freq_scale * theta_extrap;
    float mscale = params.attn_factor;
    if (params.ext_factor != 0.0f) {
        const float corr_low = fmaxf(0.0f, params.dimension_count *
            logf(static_cast<float>(params.n_ctx_orig) /
                 (params.beta_fast * 2.0f * static_cast<float>(M_PI))) /
            (2.0f * logf(params.freq_base)));
        const float corr_high = fminf(static_cast<float>(params.dimension_count - 1),
            params.dimension_count *
            logf(static_cast<float>(params.n_ctx_orig) /
                 (params.beta_slow * 2.0f * static_cast<float>(M_PI))) /
            (2.0f * logf(params.freq_base)));
        const float y = (static_cast<float>(pair) - corr_low) /
                        fmaxf(0.001f, corr_high - corr_low);
        const float ramp = (1.0f - fminf(1.0f, fmaxf(0.0f, y))) * params.ext_factor;
        theta = params.freq_scale * theta_extrap * (1.0f - ramp) + theta_extrap * ramp;
        mscale *= 1.0f + 0.1f * logf(1.0f / params.freq_scale);
    }
    const float cosine = cosf(theta) * mscale;
    const float sine = sinf(theta) * mscale;
    const size_t base = (token * heads + head) * 128;
    const float x0 = input[base + i0];
    const float x1 = input[base + i0 + 1];
    output[base + i0] = x0 * cosine - x1 * sine;
    output[base + i0 + 1] = x0 * sine + x1 * cosine;
    (void) nt;
}

__global__ void combine_attention_k_kernel(const __half * raw, const float * selected,
                                           const int32_t * topk_ids, __half * output,
                                           const float * raw_mask, float * output_mask,
                                           uint32_t nt, uint32_t selected_count) {
    const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<size_t>(nt) * 768 * 512) return;
    const size_t dim = index % 512;
    const size_t row = (index / 512) % 768;
    const size_t token = index / (768 * 512);
    if (row < 256) {
        output[index] = raw[(token * 256 + row) * 512 + dim];
        output_mask[row * nt + token] = raw_mask[row * nt + token];
    } else {
        const uint32_t slot = row - 256;
        const int32_t id = slot < selected_count ? topk_ids[slot * nt + token] : -1;
        output[index] = id >= 0 ? __float2half(selected[(token * selected_count + slot) * 512 + dim])
                                : __float2half(0.0f);
        output_mask[row * nt + token] = id >= 0 ? 0.0f : -INFINITY;
    }
}

} // namespace

bool initialize_decode_kernels(int rank) {
    return ensure_tables(rank);
}

bool launch_rms_norm(const float * input, const float * weight, float * output,
                     size_t n, uint32_t nt, float eps, cudaStream_t stream) {
    if (input == nullptr || weight == nullptr || output == nullptr || n == 0 || nt == 0) return false;
    rms_norm_kernel<<<nt, 256, 0, stream>>>(input, weight, output, n, eps);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_hc_mixes(const float * input, const DeviceTensor & weight,
                     const float * scale, const float * base, float * mixes,
                     uint32_t nt, cudaStream_t stream) {
    if (input == nullptr || weight.data == nullptr || weight.source == nullptr ||
        weight.source->type != 0 || scale == nullptr || base == nullptr ||
        mixes == nullptr || nt == 0) return false;
    const size_t n = static_cast<size_t>(weight.source->ne[0]);
    const dim3 grid(nt, 24);
    hc_mixes_kernel<<<grid, 256, 0, stream>>>(input, reinterpret_cast<const float *>(weight.data),
                                              scale, base, mixes, n, nt);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_hc_sinkhorn(const float * mixes, const float * scale,
                        const float * base, float * comb, uint32_t nt,
                        float eps, cudaStream_t stream) {
    if (mixes == nullptr || scale == nullptr || base == nullptr || comb == nullptr || nt == 0) return false;
    hc_sinkhorn_kernel<<<nt, 32, 0, stream>>>(mixes, scale, base, comb, nt, eps);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_hc_pre(const float * input, const float * pre, float * output,
                   size_t n, uint32_t nt, cudaStream_t stream) {
    if (input == nullptr || pre == nullptr || output == nullptr || n == 0 || nt == 0) return false;
    hc_pre_kernel<<<nt, 256, 0, stream>>>(input, pre, output, n, nt);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_hc_post(const float * current, const float * residual,
                    const float * post, const float * comb, float * output,
                    size_t n, uint32_t nt, cudaStream_t stream) {
    if (current == nullptr || residual == nullptr || post == nullptr || comb == nullptr ||
        output == nullptr || n == 0 || nt == 0) return false;
    hc_post_kernel<<<nt, 256, 0, stream>>>(current, residual, post, comb, output, n, nt);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_rope(const float * input, float * output, size_t n, uint32_t nt,
                 const int64_t * positions, const RopeParams & params,
                 cudaStream_t stream) {
    if (input == nullptr || output == nullptr || positions == nullptr || nt == 0 ||
        params.dimension_count == 0 || params.offset + params.dimension_count > n) return false;
    if (input != output &&
        cudaMemcpyAsync(output, input, n * nt * sizeof(float), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) return false;
    const dim3 grid(nt, params.dimension_count / 2);
    rope_kernel<false><<<grid, 32, 0, stream>>>(input, output, n, nt, positions, params);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_derope(const float * input, float * output, size_t n, uint32_t nt,
                   const int64_t * positions, const RopeParams & params,
                   cudaStream_t stream) {
    if (input == nullptr || output == nullptr || positions == nullptr || nt == 0 ||
        params.dimension_count == 0 || params.offset + params.dimension_count > n) return false;
    if (input != output &&
        cudaMemcpyAsync(output, input, n * nt * sizeof(float), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) return false;
    const dim3 grid(nt, params.dimension_count / 2);
    rope_kernel<true><<<grid, 32, 0, stream>>>(input, output, n, nt, positions, params);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_rope_heads(const float * input, float * output, uint32_t heads,
                       size_t head_dim, uint32_t nt, const int64_t * positions,
                       const RopeParams & params, cudaStream_t stream) {
    if (input == nullptr || output == nullptr || heads == 0 || head_dim == 0 ||
        nt == 0 || positions == nullptr || params.dimension_count == 0 ||
        params.offset + params.dimension_count > head_dim) return false;
    if (input != output &&
        cudaMemcpyAsync(output, input, static_cast<size_t>(nt) * heads * head_dim * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream) != cudaSuccess) return false;
    const dim3 grid(nt, heads, params.dimension_count / 2);
    rope_heads_kernel<false><<<grid, 32, 0, stream>>>(input, output, heads, head_dim,
                                                     nt, positions, params);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_derope_heads(const float * input, float * output, uint32_t heads,
                         size_t head_dim, uint32_t nt, const int64_t * positions,
                         const RopeParams & params, cudaStream_t stream) {
    if (input == nullptr || output == nullptr || heads == 0 || head_dim == 0 ||
        nt == 0 || positions == nullptr || params.dimension_count == 0 ||
        params.offset + params.dimension_count > head_dim) return false;
    if (input != output &&
        cudaMemcpyAsync(output, input, static_cast<size_t>(nt) * heads * head_dim * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream) != cudaSuccess) return false;
    const dim3 grid(nt, heads, params.dimension_count / 2);
    rope_heads_kernel<true><<<grid, 32, 0, stream>>>(input, output, heads, head_dim,
                                                    nt, positions, params);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_q2_swiglu(const float * gate, const float * up, float * output,
                      size_t count, cudaStream_t stream) {
    if (gate == nullptr || up == nullptr || output == nullptr || count == 0) return false;
    q2_kernel<<<static_cast<unsigned int>((count + 255) / 256), 256, 0, stream>>>(gate, up, output);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_gemv(const DeviceTensor & weight, const float * input, float * output,
                 uint32_t nt, cudaStream_t stream, bool specialized) {
    if (weight.data == nullptr || weight.source == nullptr || input == nullptr ||
        output == nullptr || nt == 0 || weight.source->ne[0] <= 0) return false;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || !ensure_tables(device)) return false;
    const auto type = static_cast<quant::QuantType>(weight.source->type);
    const auto traits = quant::traits(type);
    const size_t n_input = static_cast<size_t>(weight.ne[0]);
    if (n_input % traits.block_size != 0 || weight.row_bytes == 0) return false;
    const size_t n_output = static_cast<size_t>(weight.ne[1]) *
                            static_cast<size_t>(weight.ne[2]) *
                            static_cast<size_t>(weight.ne[3]);
    const size_t grid_size = static_cast<size_t>(nt) * n_output;
    if (specialized) {
        if (type == quant::QuantType::BF16) {
            const unsigned int warp_grid = static_cast<unsigned int>((n_output + 7) / 8);
            gemv_bf16_warp<<<warp_grid, 256, 0, stream>>>(
                weight.data, weight.row_bytes, input, output, n_input, n_output, nt);
        } else {
            gemv_kernel<<<static_cast<unsigned int>(grid_size), 256, 0, stream>>>(
                weight.data, weight.row_bytes, input, output, n_input, n_output, nt,
                traits.block_size, traits.block_bytes, type);
        }
    } else {
        gemv_kernel<<<static_cast<unsigned int>(grid_size), 256, 0, stream>>>(
            weight.data, weight.row_bytes, input, output, n_input, n_output, nt,
            traits.block_size, traits.block_bytes, type);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_quantize_q8_1(const float * input, quant::block_q8_1 * output,
                          size_t n, uint32_t nt, cudaStream_t stream) {
    if (input == nullptr || output == nullptr || n == 0 || n % 32 != 0 || nt == 0) return false;
    const dim3 grid(nt, static_cast<unsigned int>(n / 32));
    quantize_q8_1_kernel<<<grid, 32, 0, stream>>>(input, output, n, nt);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_gemv_q8_1(const DeviceTensor & weight, const float * input,
                      quant::block_q8_1 * quantized_input, float * output,
                      uint32_t nt, cudaStream_t stream, bool specialized) {
    if (weight.data == nullptr || weight.source == nullptr || input == nullptr ||
        quantized_input == nullptr || output == nullptr || nt == 0 || weight.ne[0] <= 0) return false;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || !ensure_tables(device)) return false;
    const auto type = static_cast<quant::QuantType>(weight.source->type);
    const auto traits = quant::traits(type);
    const size_t n_input = static_cast<size_t>(weight.ne[0]);
    if (n_input % traits.block_size != 0 || traits.block_size % 32 != 0 ||
        weight.row_bytes == 0) return false;
    const size_t n_output = static_cast<size_t>(weight.ne[1]) *
                            static_cast<size_t>(weight.ne[2]) *
                            static_cast<size_t>(weight.ne[3]);
    const size_t grid_size = static_cast<size_t>(nt) * n_output;
    if (specialized) {
        const unsigned int warp_grid = static_cast<unsigned int>((n_output + 7) / 8);
        DS41_WARP_Q81_DISPATCH(warp_grid, weight.data, weight.row_bytes, quantized_input,
                               output, n_input, n_output, nt);
    } else {
        gemv_q8_1_kernel<<<static_cast<unsigned int>(grid_size), 256, 0, stream>>>(
            weight.data, weight.row_bytes, quantized_input, output, n_input, n_output,
            nt, traits.block_size, traits.block_bytes, type);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_quantize_q8_K(const float * input, quant::block_q8_K * output,
                          size_t n, uint32_t nt, cudaStream_t stream) {
    if (input == nullptr || output == nullptr || n == 0 || n % 256 != 0 || nt == 0) return false;
    const dim3 grid(nt, static_cast<unsigned int>(n / 256));
    quantize_q8_K_kernel<<<grid, 256, 0, stream>>>(input, output, n, nt);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_gemv_q8_K(const DeviceTensor & weight, const float * input,
                      quant::block_q8_K * quantized_input, float * output,
                      uint32_t nt, cudaStream_t stream, bool specialized) {
    if (weight.data == nullptr || weight.source == nullptr || input == nullptr ||
        quantized_input == nullptr || output == nullptr || nt == 0 || weight.ne[0] <= 0) return false;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || !ensure_tables(device)) return false;
    const auto type = static_cast<quant::QuantType>(weight.source->type);
    const auto traits = quant::traits(type);
    const size_t n_input = static_cast<size_t>(weight.ne[0]);
    if (n_input % 256 != 0 || traits.block_size != 256 || weight.row_bytes == 0) return false;
    const size_t n_output = static_cast<size_t>(weight.ne[1]) *
                            static_cast<size_t>(weight.ne[2]) *
                            static_cast<size_t>(weight.ne[3]);
    const size_t grid_size = static_cast<size_t>(nt) * n_output;
    if (specialized) {
        const unsigned int warp_grid = static_cast<unsigned int>((n_output + 7) / 8);
        DS41_WARP_Q8K_DISPATCH(warp_grid, weight.data, weight.row_bytes, quantized_input,
                               output, n_input, n_output, nt);
    } else {
        gemv_q8_K_kernel<<<static_cast<unsigned int>(grid_size), 256, 0, stream>>>(
            weight.data, weight.row_bytes, quantized_input, output, n_input, n_output,
            nt, traits.block_bytes, type);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_cpu_dispatch(uint64_t * request_sequence, uint64_t sequence,
                         cudaStream_t stream) {
    if (request_sequence == nullptr) return false;
    cpu_dispatch_kernel<<<1, 1, 0, stream>>>(request_sequence, sequence);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_cpu_combine(const uint64_t * done_sequence, uint64_t sequence,
                        int32_t * timeout_flag, uint64_t timeout_cycles,
                        cudaStream_t stream) {
    if (done_sequence == nullptr || timeout_flag == nullptr) return false;
    cpu_combine_kernel<<<1, 1, 0, stream>>>(done_sequence, sequence, timeout_flag, timeout_cycles);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_engram_gather(const uint8_t * table, const int32_t * ids,
                          float * host_rows, size_t rows, size_t dim,
                          float * device_rows, cudaStream_t stream) {
    if (table == nullptr || ids == nullptr || host_rows == nullptr || device_rows == nullptr ||
        rows == 0 || dim == 0 || dim % 32 != 0) return false;
    const size_t blocks = dim / 32;
    for (size_t row = 0; row < rows; ++row) {
        if (ids[row] < 0) return false;
        const auto * source = reinterpret_cast<const quant::block_iq4_nl *>(
            table + static_cast<size_t>(ids[row]) * blocks * sizeof(quant::block_iq4_nl));
        for (size_t block = 0; block < blocks; ++block) {
            const float d = _cvtsh_ss(source[block].d);
            for (size_t i = 0; i < 16; ++i) {
                host_rows[row * dim + block * 32 + i] =
                    d * quant::kvalues_iq4nl[source[block].qs[i] & 0xf];
                host_rows[row * dim + block * 32 + 16 + i] =
                    d * quant::kvalues_iq4nl[source[block].qs[i] >> 4];
            }
        }
    }
    // Synchronous: the host row buffer is shared by both ranks and must be
    // consumed before the next rank overwrites it.
    (void) stream;
    return cudaMemcpy(device_rows, host_rows, rows * dim * sizeof(float),
                      cudaMemcpyHostToDevice) == cudaSuccess;
}

bool launch_indexer_score(const float * iq, const __half * ik,
                          const float * iw, const float * mask,
                          float * score, size_t n_comp, uint32_t nt,
                          cudaStream_t stream) {
    if (iq == nullptr || ik == nullptr || iw == nullptr || mask == nullptr ||
        score == nullptr || n_comp == 0 || nt == 0) return false;
    const dim3 grid(static_cast<unsigned int>(n_comp), nt);
    indexer_score_kernel<<<grid, 32, 0, stream>>>(iq, ik, iw, mask, score, n_comp, nt);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_candidate_blocks(const float * score, uint32_t n_visible,
                             uint32_t block_size, uint32_t top_blocks,
                             int32_t * ids, uint8_t * mask, uint32_t nt,
                             cudaStream_t stream) {
    if (score == nullptr || ids == nullptr || mask == nullptr || n_visible == 0 ||
        block_size == 0 || top_blocks == 0 || top_blocks > 2048 || nt == 0) return false;
    candidate_blocks_kernel<<<nt, 1, 0, stream>>>(score, n_visible, block_size,
                                                  top_blocks, ids, mask, nt);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_topk_rows(const float * score, const uint8_t * candidate_mask,
                      uint32_t n_visible, uint32_t k, uint32_t block_size,
                      int32_t * ids, uint32_t nt, cudaStream_t stream) {
    if (score == nullptr || ids == nullptr || n_visible == 0 || k == 0 || k > 512 ||
        (candidate_mask != nullptr && block_size == 0) || nt == 0) return false;
    topk_rows_kernel<<<nt, 1, 0, stream>>>(score, candidate_mask, n_visible, k, block_size,
                                          ids, nt);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_gather_compressed_k(const __half * cache, const int32_t * ids,
                                float * output, size_t n_comp, uint32_t nt,
                                uint32_t k, cudaStream_t stream) {
    if (cache == nullptr || ids == nullptr || output == nullptr || n_comp == 0 ||
        nt == 0 || k == 0 || k > 512) return false;
    const size_t count = static_cast<size_t>(nt) * k * 512;
    gather_compressed_k_kernel<<<static_cast<unsigned int>((count + 255) / 256), 256, 0, stream>>>(
        cache, ids, output, n_comp, nt, k);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_hadamard_rotate(float * data, uint32_t rows, size_t n, cudaStream_t stream) {
    if (data == nullptr || rows == 0 || n == 0 || (n & (n - 1)) != 0) return false;
    hadamard_rotate_kernel<<<rows, 256, 0, stream>>>(data, n);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_flash_attention(const float * q, const __half * k,
                            const float * mask, const float * sinks,
                            float * output, uint32_t n_heads, uint32_t n_kv,
                            uint32_t nt, cudaStream_t stream) {
    if (q == nullptr || k == nullptr || mask == nullptr || sinks == nullptr ||
        output == nullptr || n_heads == 0 || n_kv == 0 || n_kv > 768 || nt == 0) return false;
    const dim3 grid(nt, n_heads);
    flash_attention_kernel<<<grid, 256, 0, stream>>>(q, k, mask, sinks, output,
                                                     n_heads, n_kv, nt);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_token_embedding(const DeviceTensor & first, const DeviceTensor & second,
                            const uint32_t * tokens, float * output,
                            uint32_t nt, cudaStream_t stream) {
    if (first.data == nullptr || second.data == nullptr || first.source == nullptr ||
        second.source == nullptr || tokens == nullptr || output == nullptr || nt == 0 ||
        first.source->type != static_cast<uint32_t>(quant::QuantType::Q8_0) ||
        second.source->type != static_cast<uint32_t>(quant::QuantType::Q8_0)) return false;
    const size_t n = static_cast<size_t>(first.ne[0]);
    const dim3 grid(nt, static_cast<unsigned int>(n));
    token_embedding_kernel<<<grid, 32, 0, stream>>>(
        first.data, first.row_bytes, second.data, second.row_bytes,
        static_cast<size_t>(first.ne[1]), tokens, output, n, nt);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_hc_activation(const float * mixes, const float * scale,
                          const float * base, float * pre, float * post,
                          uint32_t nt, cudaStream_t stream) {
    if (mixes == nullptr || scale == nullptr || base == nullptr || pre == nullptr ||
        post == nullptr || nt == 0) return false;
    hc_activation_kernel<<<nt, 1, 0, stream>>>(mixes, scale, base, pre, post, nt);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_router_top6(const float * logits, const float * bias, float * probs,
                        int32_t * ids, float * weights, uint32_t nt,
                        cudaStream_t stream) {
    if (logits == nullptr || bias == nullptr || probs == nullptr || ids == nullptr ||
        weights == nullptr || nt == 0) return false;
    router_top6_kernel<<<nt, 1, 0, stream>>>(logits, bias, probs, ids, weights, nt);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_accumulate_weighted(const float * values, const float * weights,
                                float * output, size_t n, uint32_t nt,
                                cudaStream_t stream) {
    if (values == nullptr || weights == nullptr || output == nullptr || n == 0 || nt == 0) return false;
    const size_t count = n * nt;
    accumulate_weighted_kernel<<<static_cast<unsigned int>((count + 255) / 256), 256, 0, stream>>>(
        values, weights, output, n, nt);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_scale(float * values, float scale, size_t count, cudaStream_t stream) {
    if (values == nullptr || count == 0) return false;
    scale_kernel<<<static_cast<unsigned int>((count + 255) / 256), 256, 0, stream>>>(values, scale);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_write_raw_k(const float * values, __half * cache,
                        const int64_t * positions, uint32_t nt,
                        cudaStream_t stream) {
    if (values == nullptr || cache == nullptr || positions == nullptr || nt == 0) return false;
    const size_t count = static_cast<size_t>(nt) * 512;
    write_raw_k_kernel<<<static_cast<unsigned int>((count + 255) / 256), 256, 0, stream>>>(
        values, cache, positions, nt);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_gather_raw_k(const __half * cache, const int64_t * positions,
                         __half * output, float * mask, uint32_t nt,
                         uint32_t cells, cudaStream_t stream) {
    if (cache == nullptr || positions == nullptr || output == nullptr || mask == nullptr ||
        nt == 0 || cells == 0) return false;
    const size_t count = static_cast<size_t>(nt) * cells * 512;
    gather_raw_k_kernel<<<static_cast<unsigned int>((count + 255) / 256), 256, 0, stream>>>(
        cache, positions, output, mask, nt, cells);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_engram_apply(float * inp_l, const float * engram_output,
                         const float * gate_weight, size_t n, uint32_t nt,
                         cudaStream_t stream) {
    if (inp_l == nullptr || engram_output == nullptr || gate_weight == nullptr ||
        n != 5120 || nt == 0) return false;
    const dim3 grid(nt, 4);
    engram_apply_kernel<<<grid, 256, 0, stream>>>(inp_l, engram_output, gate_weight, n, nt);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_compressor_state(const float * values, const float * scores,
                             const int64_t * positions, float * state_values,
                             float * state_scores, uint32_t state_size,
                             uint32_t ratio, float * compressed,
                             uint8_t * valid, uint32_t nt, cudaStream_t stream) {
    if (values == nullptr || scores == nullptr || positions == nullptr ||
        state_values == nullptr || state_scores == nullptr || compressed == nullptr ||
        valid == nullptr || (ratio != 1 && ratio != 2) || nt == 0) return false;
    compressor_state_kernel<<<1, 256, 0, stream>>>(values, scores, positions,
                                                    state_values, state_scores,
                                                    state_size, ratio, compressed,
                                                    valid, nt);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_write_compressed_k(const float * compressed, const float * index_key,
                               const int64_t * positions, const uint8_t * valid,
                               uint32_t ratio, __half * cache,
                               uint32_t nt, cudaStream_t stream) {
    if (compressed == nullptr || index_key == nullptr || positions == nullptr ||
        valid == nullptr || (ratio != 1 && ratio != 2) || cache == nullptr || nt == 0) return false;
    const size_t count = static_cast<size_t>(nt) * 640;
    write_compressed_k_kernel<<<static_cast<unsigned int>((count + 255) / 256), 256, 0, stream>>>(
        compressed, index_key, positions, valid, ratio, cache, nt);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_indexer_rope(const float * input, float * output,
                         const int64_t * positions, const RopeParams & params,
                         uint32_t heads, uint32_t nt, cudaStream_t stream) {
    if (input == nullptr || output == nullptr || positions == nullptr || heads == 0 ||
        nt == 0 || params.dimension_count != 64 || params.offset + params.dimension_count > 128) return false;
    if (input != output &&
        cudaMemcpyAsync(output, input, static_cast<size_t>(nt) * heads * 128 * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream) != cudaSuccess) return false;
    const dim3 grid(nt, heads, params.dimension_count / 2);
    indexer_rope_kernel<<<grid, 32, 0, stream>>>(input, output, positions, params, heads, nt);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_combine_attention_k(const __half * raw, const float * selected,
                                const int32_t * topk_ids, __half * output,
                                const float * raw_mask, float * output_mask,
                                uint32_t nt, uint32_t selected_count,
                                cudaStream_t stream) {
    if (raw == nullptr || selected == nullptr || topk_ids == nullptr || output == nullptr ||
        raw_mask == nullptr || output_mask == nullptr || nt == 0 || selected_count > 512) return false;
    const size_t count = static_cast<size_t>(nt) * 768 * 512;
    combine_attention_k_kernel<<<static_cast<unsigned int>((count + 255) / 256), 256, 0, stream>>>(
        raw, selected, topk_ids, output, raw_mask, output_mask, nt, selected_count);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_moe_gpu_routed(const int32_t * d_top_ids, const float * d_top_weights,
                           const float * d_hidden, quant::block_q8_K * d_q8k,
                           const ExpertDeviceEntry * d_table, float * d_moe_partial,
                           uint32_t nt, int rank, cudaStream_t stream) {
    if (d_top_ids == nullptr || d_top_weights == nullptr || d_hidden == nullptr ||
        d_table == nullptr || d_moe_partial == nullptr || nt == 0) return false;
    if (rank != 0 && rank != 1) return false;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || !ensure_tables(device)) return false;

    constexpr size_t act_q8k_blocks = kExpertFfnDim / 256;   // 9
    constexpr size_t act_q81_blocks = kExpertFfnDim / 32;    // 72
    constexpr size_t hidden_q81_blocks = kEmbeddingDim / 32; // 160
    constexpr size_t hidden_q8k_blocks = kEmbeddingDim / 256;// 20

    auto align = [](size_t value) { return (value + 255u) & ~size_t(255u); };
    size_t offset = 0;
    const size_t off_gate = offset; offset += align(kExpertFfnDim * sizeof(float));
    const size_t off_up = offset; offset += align(kExpertFfnDim * sizeof(float));
    const size_t off_act = offset; offset += align(kExpertFfnDim * sizeof(float));
    const size_t off_down = offset; offset += align(kEmbeddingDim * sizeof(float));
    const size_t off_act_q8k = offset;
    offset += align(act_q8k_blocks * sizeof(quant::block_q8_K));
    const size_t off_act_q81 = offset;
    offset += align(act_q81_blocks * sizeof(quant::block_q8_1));
    const size_t off_hidden_q81 = offset;
    offset += align(static_cast<size_t>(nt) * hidden_q81_blocks * sizeof(quant::block_q8_1));
    const size_t off_hidden_q8k = offset;
    offset += align(static_cast<size_t>(nt) * hidden_q8k_blocks * sizeof(quant::block_q8_K));

    void * raw = nullptr;
    if (cudaMallocAsync(&raw, offset, stream) != cudaSuccess) return false;
    uint8_t * base = static_cast<uint8_t *>(raw);
    float * gate = reinterpret_cast<float *>(base + off_gate);
    float * up = reinterpret_cast<float *>(base + off_up);
    float * act = reinterpret_cast<float *>(base + off_act);
    float * down = reinterpret_cast<float *>(base + off_down);
    auto * act_q8k = reinterpret_cast<quant::block_q8_K *>(base + off_act_q8k);
    auto * act_q81 = reinterpret_cast<quant::block_q8_1 *>(base + off_act_q81);
    auto * hidden_q81 = reinterpret_cast<quant::block_q8_1 *>(base + off_hidden_q81);
    auto * hidden_q8k = reinterpret_cast<quant::block_q8_K *>(base + off_hidden_q8k);

    cudaError_t status = cudaMemsetAsync(gate, 0, kExpertFfnDim * sizeof(float), stream);
    if (status == cudaSuccess) status = cudaMemsetAsync(up, 0, kExpertFfnDim * sizeof(float), stream);
    if (status == cudaSuccess) status = cudaMemsetAsync(act, 0, kExpertFfnDim * sizeof(float), stream);
    if (status == cudaSuccess) status = cudaMemsetAsync(down, 0, kEmbeddingDim * sizeof(float), stream);
    if (status != cudaSuccess) {
        cudaFreeAsync(raw, stream);
        return false;
    }
    if (launch_quantize_q8_1(d_hidden, hidden_q81, kEmbeddingDim, nt, stream) == false) {
        cudaFreeAsync(raw, stream);
        return false;
    }
    const quant::block_q8_K * hidden_q8k_ptr = d_q8k;
    if (hidden_q8k_ptr == nullptr) {
        if (!launch_quantize_q8_K(d_hidden, hidden_q8k, kEmbeddingDim, nt, stream)) {
            cudaFreeAsync(raw, stream);
            return false;
        }
        hidden_q8k_ptr = hidden_q8k;
    }

    const unsigned int ffn_grid = static_cast<unsigned int>((kExpertFfnDim + 7) / 8);
    const unsigned int emb_grid = static_cast<unsigned int>((kEmbeddingDim + 7) / 8);
    const unsigned int emb_blocks = static_cast<unsigned int>((kEmbeddingDim + 255) / 256);
    const dim3 q8k_grid(1, static_cast<unsigned int>(act_q8k_blocks));
    const dim3 q81_grid(1, static_cast<unsigned int>(act_q81_blocks));

    for (uint32_t token = 0; token < nt; ++token) {
        const quant::block_q8_K * token_q8k =
            hidden_q8k_ptr + static_cast<size_t>(token) * hidden_q8k_blocks;
        const quant::block_q8_1 * token_q81 =
            hidden_q81 + static_cast<size_t>(token) * hidden_q81_blocks;
        for (uint32_t slot = 0; slot < kMoeSlotCount; ++slot) {
            moe_gate_up_kernel<<<ffn_grid, 256, 0, stream>>>(
                d_top_ids, d_table, rank, token, slot, token_q8k, token_q81, gate, up);
            q2_kernel<<<static_cast<unsigned int>((kExpertFfnDim + 255) / 256), 256, 0, stream>>>(
                gate, up, act);
            quantize_q8_K_kernel<<<q8k_grid, 256, 0, stream>>>(act, act_q8k, kExpertFfnDim, 1);
            quantize_q8_1_kernel<<<q81_grid, 32, 0, stream>>>(act, act_q81, kExpertFfnDim, 1);
            moe_down_kernel<<<emb_grid, 256, 0, stream>>>(
                d_top_ids, d_table, rank, token, slot, act_q8k, act_q81, down);
            moe_accumulate_kernel<<<emb_blocks, 256, 0, stream>>>(
                down, d_top_weights, token * kMoeSlotCount + slot,
                d_moe_partial + static_cast<size_t>(token) * kEmbeddingDim, kEmbeddingDim);
        }
    }
    if (cudaGetLastError() != cudaSuccess) {
        cudaFreeAsync(raw, stream);
        return false;
    }
    return cudaFreeAsync(raw, stream) == cudaSuccess;
}

} // namespace ds41
