#include "decode_kernels.cuh"

#include "quant_types.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <mutex>

namespace ds41 {
namespace {

__device__ __constant__ uint64_t d_iq1s_grid[2048];
__device__ __constant__ uint64_t d_iq2s_grid[1024];
__device__ __constant__ uint64_t d_iq2xxs_grid[256];
__device__ __constant__ uint64_t d_iq2xs_grid[512];
__device__ __constant__ uint8_t d_ksigns_iq2xs[128];
__device__ __constant__ uint8_t d_kmask_iq2xs[8];
__device__ __constant__ int8_t d_kvalues_iq4nl[16];

std::array<std::once_flag, 2> table_once;

__device__ float half_to_float(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

__device__ int8_t grid_byte(const uint64_t * grid, uint32_t index, size_t lane) {
    return static_cast<int8_t>((grid[index] >> (8 * lane)) & 0xffu);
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
            return half_to_float(q->d) * d_kvalues_iq4nl[index];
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
            uint32_t aux[2];
            *reinterpret_cast<uint64_t *>(aux) = *reinterpret_cast<const uint64_t *>(q->qs + 4 * ib);
            const auto * bytes = reinterpret_cast<const uint8_t *>(aux);
            const float db = half_to_float(q->d) * (0.5f + (aux[1] >> 28)) * 0.25f;
            const uint8_t signs = d_ksigns_iq2xs[(aux[1] >> (7 * l)) & 127];
            const auto * grid = reinterpret_cast<const uint8_t *>(d_iq2xxs_grid + bytes[l]);
            return db * grid[j] * ((signs & d_kmask_iq2xs[j]) ? -1.0f : 1.0f);
        }
        case quant::QuantType::IQ2_XS: {
            const auto * q = reinterpret_cast<const quant::block_iq2_xs *>(block);
            const size_t ib = k / 32;
            const size_t l = (k % 32) / 8;
            const size_t j = k % 8;
            const uint16_t packed = q->qs[4 * ib + l];
            const float db = half_to_float(q->d) *
                (0.5f + ((l < 2 ? q->scales[ib] & 0xf : q->scales[ib] >> 4))) * 0.25f;
            const uint8_t signs = d_ksigns_iq2xs[packed >> 9];
            const auto * grid = reinterpret_cast<const uint8_t *>(d_iq2xs_grid + (packed & 511));
            return db * grid[j] * ((signs & d_kmask_iq2xs[j]) ? -1.0f : 1.0f);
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
            return db * grid[j] * ((signs & d_kmask_iq2xs[j]) ? -1.0f : 1.0f);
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
    for (size_t dst = 0; dst < 4; ++dst) {
        float maximum = matrix[dst];
        for (size_t src = 1; src < 4; ++src) maximum = fmaxf(maximum, matrix[dst + 4 * src]);
        float denom = 0.0f;
        for (size_t src = 0; src < 4; ++src) denom += expf(matrix[dst + 4 * src] - maximum);
        for (size_t src = 0; src < 4; ++src) {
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
        const float y = (static_cast<float>(params.offset + 2 * pair) / 2.0f - corr_low) /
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

__global__ void q2_kernel(const float * gate, const float * up, float * output) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const float g = fminf(gate[i], 10.0f);
    const float u = fmaxf(-10.0f, fminf(10.0f, up[i]));
    output[i] = g / (1.0f + expf(-g)) * u;
}

__global__ void gemv_kernel(const uint8_t * weight, size_t row_bytes,
                            const float * input, float * output,
                            size_t n_input, size_t n_output, uint32_t nt,
                            size_t block_size, size_t block_bytes,
                            quant::QuantType type) {
    const size_t token = blockIdx.x;
    const size_t row = blockIdx.y;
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

__global__ void cpu_dispatch_kernel(uint64_t * request, uint64_t sequence) {
    if (threadIdx.x == 0) {
        *request = sequence;
        __threadfence_system();
    }
}

__global__ void cpu_combine_kernel(const uint64_t * done, uint64_t sequence,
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
        cudaDeviceSynchronize();
    });
    return true;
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
    const dim3 grid(nt, params.dimension_count / 2);
    rope_kernel<false><<<grid, 32, 0, stream>>>(input, output, n, nt, positions, params);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_derope(const float * input, float * output, size_t n, uint32_t nt,
                   const int64_t * positions, const RopeParams & params,
                   cudaStream_t stream) {
    if (input == nullptr || output == nullptr || positions == nullptr || nt == 0 ||
        params.dimension_count == 0 || params.offset + params.dimension_count > n) return false;
    const dim3 grid(nt, params.dimension_count / 2);
    rope_kernel<true><<<grid, 32, 0, stream>>>(input, output, n, nt, positions, params);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_q2_swiglu(const float * gate, const float * up, float * output,
                      size_t count, cudaStream_t stream) {
    if (gate == nullptr || up == nullptr || output == nullptr || count == 0) return false;
    q2_kernel<<<static_cast<unsigned int>((count + 255) / 256), 256, 0, stream>>>(gate, up, output);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_gemv(const DeviceTensor & weight, const float * input, float * output,
                 uint32_t nt, cudaStream_t stream) {
    if (weight.data == nullptr || weight.source == nullptr || input == nullptr ||
        output == nullptr || nt == 0 || weight.source->ne[0] <= 0) return false;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || !ensure_tables(device)) return false;
    const auto type = static_cast<quant::QuantType>(weight.source->type);
    const auto traits = quant::traits(type);
    const size_t n_input = static_cast<size_t>(weight.source->ne[0]);
    if (n_input % traits.block_size != 0 || weight.row_bytes == 0) return false;
    const size_t n_output = static_cast<size_t>(weight.source->ne[1]) *
                            static_cast<size_t>(weight.source->ne[2]) *
                            static_cast<size_t>(weight.source->ne[3]);
    const dim3 grid(nt, static_cast<unsigned int>(n_output));
    gemv_kernel<<<grid, 256, 0, stream>>>(weight.data, weight.row_bytes, input, output,
                                          n_input, n_output, nt, traits.block_size,
                                          traits.block_bytes, type);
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

} // namespace ds41
