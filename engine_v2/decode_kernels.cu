#include "decode_kernels.cuh"

#include "mmvq_dense.cuh"
#include "quant_types.hpp"

#include <cuda_fp16.h>
#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <string>

namespace ds41 {
namespace {

// T7: dense MMVQ 専用の実行時オプション（環境変数 V2_MMVQ_DENSE で有効化）。
// 無効時は従来通り warp-per-row GEMV へフォールバックする。
// V2_MMVQ_DENSE は値を持たず存在で有効になる "all" のほか、
// "q6_k" / "q5_k" / "q8_0" / "q8_1" で型単位に限定して有効化できる。
// 型単位の評価・採否（T7）で他型を混ぜないために値付きを区別する。
// Q6_K（T7 採用済み）も env var で選べるが既定で有効。
enum MmvqDenseMode : uint8_t {
    MMVQ_DENSE_OFF = 0,
    MMVQ_DENSE_Q6_K = 1,
    MMVQ_DENSE_Q5_K = 2,
    MMVQ_DENSE_Q8_0 = 3,
    MMVQ_DENSE_ALL = 4,
};
static MmvqDenseMode mmvq_dense_mode() {
    // Read fresh each call: no caching so env changes take effect immediately.
    const char * v = std::getenv("V2_MMVQ_DENSE");
    if (v == nullptr) return MMVQ_DENSE_OFF;
    if (std::string(v) == "q6_k") return MMVQ_DENSE_Q6_K;
    if (std::string(v) == "q5_k") return MMVQ_DENSE_Q5_K;
    if (std::string(v) == "q8_0") return MMVQ_DENSE_Q8_0;
    return MMVQ_DENSE_ALL;
}
static bool mmvq_dense_enabled_for(quant::QuantType type) {
    // T7 Q6_K / Q5_K / Q8_0 は採用済み（既定で MMVQ 経路）。
    // env var V2_MMVQ_DENSE（all）は Q8_0 までの旧路を退回する際のデバッグ用逃げ道として残る。
    if (type == quant::QuantType::Q6_K || type == quant::QuantType::Q5_K ||
        type == quant::QuantType::Q8_0) return true;
    const auto mode = mmvq_dense_mode();
    if (mode == MMVQ_DENSE_OFF) return false;
    if (mode == MMVQ_DENSE_ALL) return true;
    if (mode == MMVQ_DENSE_Q6_K) return type == quant::QuantType::Q6_K;
    if (mode == MMVQ_DENSE_Q5_K) return type == quant::QuantType::Q5_K;
    return type == quant::QuantType::Q8_0;
}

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


// 入力ブロック列を共有メモリへ 1 回だけ stage する。
// warp-per-row GEMV では 1 ブロックの全ワープが同一入力を読み直すため、
// グローバルからの重複読出しを 1/warps に減らす。
// ブロックが全スレッドで到達することを前提とし、全スレッドが __syncthreads()
// に来るように呼び出し後に早期 return すること。
template <typename BlockType>
__device__ __forceinline__ const BlockType * stage_q8_input_smem(const BlockType * input,
                                                                 size_t blocks_per_token,
                                                                 size_t nt) {
    extern __shared__ uint8_t smem_buf[];
    const size_t total = sizeof(BlockType) * blocks_per_token * nt;
    const uint8_t * src = reinterpret_cast<const uint8_t *>(input);
    uint8_t * dst = smem_buf;
    for (size_t i = threadIdx.x; i < total; i += blockDim.x) dst[i] = src[i];
    __syncthreads();
    return reinterpret_cast<const BlockType *>(dst);
}

// Kahan 補正付き FP32 加算。fp64 を使わずにスカラー参考値への誤差を抑える。
__device__ __forceinline__ void kahan_add(float & sum, float & compensation, float term) {
    const float adjusted = term - compensation;
    const float next = sum + adjusted;
    compensation = (next - sum) - adjusted;
    sum = next;
}

// 2 つの (値, 誤差) ペアを TwoSum で合成する。ワープ縮約用。
__device__ __forceinline__ void compensated_add(float & high, float & low,
                                                float other_high, float other_low) {
    const float s = high + other_high;
    const float v = s - high;
    const float error = (high - (s - v)) + (other_high - v) + low + other_low;
    high = s + error;
    low = error - (high - s);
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

#if defined(DS41_RMS_F4) && DS41_RMS_F4
// float4 版: 各スレッドが consecutive 4 要素ずつ読み、ワープ内 FP32 部分和を
// 共有メモリの木で結合する。累積順が変わるためビット一致ではない。
__global__ void rms_norm_kernel(const float * input, const float * weight,
                                float * output, size_t n, float eps) {
    const size_t token = blockIdx.x;
    const float * x = input + token * n;
    const size_t nv = n / 4;
    const float4 * x4 = reinterpret_cast<const float4 *>(x);
    float sum = 0.0f;
    for (size_t j = threadIdx.x; j < nv; j += blockDim.x) {
        const float4 v = x4[j];
        sum += v.x * v.x;
        sum += v.y * v.y;
        sum += v.z * v.z;
        sum += v.w * v.w;
    }
    for (size_t i = nv * 4 + threadIdx.x; i < n; i += blockDim.x) sum += x[i] * x[i];
    __shared__ float partial[256];
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (size_t offset = 128; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) partial[threadIdx.x] += partial[threadIdx.x + offset];
        __syncthreads();
    }
    const float scale = rsqrtf(partial[0] / static_cast<float>(n) + eps);
    float4 * out4 = reinterpret_cast<float4 *>(output + token * n);
    const float4 * w4 = reinterpret_cast<const float4 *>(weight);
    for (size_t j = threadIdx.x; j < nv; j += blockDim.x) {
        const float4 v = x4[j];
        const float4 w = w4[j];
        float4 o;
        o.x = v.x * scale * w.x;
        o.y = v.y * scale * w.y;
        o.z = v.z * scale * w.z;
        o.w = v.w * scale * w.w;
        out4[j] = o;
    }
    for (size_t i = nv * 4 + threadIdx.x; i < n; i += blockDim.x) {
        output[token * n + i] = x[i] * scale * weight[i];
    }
}
#else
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
#endif

// HC 混合ドットは「スレッド t が i = t, t+256, t+512, ... を順に FP32 蓄積し、
// 256 個の部分和を offset=128..1 の木で足す」という順序を実モデルで使っている。
// 順序を変えると CE-PPL が悪化したため、split-K でもこの順序をビット単位で再現する。
// 4 ブロック x 64 スレッドが旧 256 スレッドのスレッド index を分割担当し、
// 第 2 カーネルが旧カーネルと同じ木で結合する。float4 ロードは 1 スレッドの
// 添字序列を変えてしまうため使わず、連続スレッドが連続アドレスを読む
// コアレスなストライド 256 ロードを維持する。
constexpr uint32_t kHcMixSplits = 4;
constexpr uint32_t kHcMixThreads = 64;
constexpr uint32_t kHcMixMaxTokens = 16;
__device__ float d_hc_mix_partials[kHcMixMaxTokens * 24 * 256];

// デバイスシンボルのホスト側アドレスを GPU 単位でキャッシュする。
float * hc_mix_partial_address() {
    static float * addresses[2] = {nullptr, nullptr};
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 2) return nullptr;
    if (addresses[device] == nullptr &&
        cudaGetSymbolAddress(reinterpret_cast<void **>(&addresses[device]),
                             d_hc_mix_partials) != cudaSuccess) return nullptr;
    return addresses[device];
}

__global__ void hc_mixes_split_kernel(const float * input, const float * weight,
                                      float * partials, size_t n) {
    const size_t token = blockIdx.x;
    const size_t row = blockIdx.y;
    const uint32_t split = blockIdx.z;
    const uint32_t thread_index = split * kHcMixThreads + threadIdx.x;
    const float * x = input + token * n;
    const float * w = weight + row * n;
    float sum = 0.0f;
    for (size_t i = thread_index; i < n; i += 256) sum += w[i] * x[i];
    partials[((token * 24 + row) * kHcMixSplits + split) * kHcMixThreads + threadIdx.x] = sum;
}

__global__ void hc_mixes_combine_kernel(const float * partials, float * mixes) {
    const size_t token = blockIdx.x;
    const size_t row = blockIdx.y;
    __shared__ float partial[256];
    // partials[(token, row)] は kHcMixSplits x kHcMixThreads = 256 個の FP32 部分和で、
    // split=0..3 の j 番目のスレッドの和は base + split*64 + j に格納される。
    // index が 256 を超える書き込みは __shared__ 越境となるため、1 回の読み替えにする。
    partial[threadIdx.x] = partials[(token * 24 + row) * (kHcMixSplits * kHcMixThreads) + threadIdx.x];
    __syncthreads();
    for (size_t offset = 128; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) partial[threadIdx.x] += partial[threadIdx.x + offset];
        __syncthreads();
    }
    if (threadIdx.x == 0) mixes[token * 24 + row] = partial[0];
}

// nt が作業領域上限を超える場合のフォールバック (旧カーネルと同一順序)。
__global__ void hc_mixes_kernel(const float * input, const float * weight,
                                float * mixes, size_t n) {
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

// hc_activation + hc_sinkhorn を 1 カーネルへ融合する。両方とも thread 0 のみで
// 単スレッド計算なので、関数呼び出しではなく同じ演算を同じ順序で実行する。
// 結果はビット単位で一致する (数値順が変わらないため)。
__global__ void hc_activation_sinkhorn_kernel(const float * mixes, const float * scale,
                                              const float * base, float * pre, float * post,
                                              float * comb, uint32_t nt, float eps) {
    if (threadIdx.x != 0) return;
    const size_t token = blockIdx.x;
    const float * m = mixes + token * 24;
    for (size_t stream = 0; stream < 4; ++stream) {
        pre[token * 4 + stream] = 1.0f / (1.0f + expf(-(m[stream] * scale[0] + base[stream]))) + 1e-6f;
        post[token * 4 + stream] = 2.0f /
            (1.0f + expf(-(m[4 + stream] * scale[1] + base[4 + stream])));
    }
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

// float4 で 4 次元ずつ読み書きする。各要素の 4 ストリーム加算は旧カーネルと
// 同じ順 (stream 0 -> 3) で行うため、結果はビット単位で一致する。FP32 のみ。
__global__ void hc_pre_kernel(const float * input, const float * pre,
                              float * output, size_t n, uint32_t nt) {
    const size_t token = blockIdx.x;
    const float * base = input + token * 4 * n;
    float * out = output + token * n;
    const float p0 = pre[token * 4 + 0];
    const float p1 = pre[token * 4 + 1];
    const float p2 = pre[token * 4 + 2];
    const float p3 = pre[token * 4 + 3];
    const size_t vec = n / 4;
    const uint32_t chunk = blockIdx.y;
    const uint32_t chunks = gridDim.y;
    for (size_t j = threadIdx.x + static_cast<size_t>(chunk) * blockDim.x; j < vec;
         j += static_cast<size_t>(blockDim.x) * chunks) {
        const size_t i = j * 4;
        const float4 x0 = *reinterpret_cast<const float4 *>(base + i);
        const float4 x1 = *reinterpret_cast<const float4 *>(base + n + i);
        const float4 x2 = *reinterpret_cast<const float4 *>(base + 2 * n + i);
        const float4 x3 = *reinterpret_cast<const float4 *>(base + 3 * n + i);
        float4 result;
        float s = 0.0f;
        s += x0.x * p0;
        s += x1.x * p1;
        s += x2.x * p2;
        s += x3.x * p3;
        result.x = s;
        s = 0.0f;
        s += x0.y * p0;
        s += x1.y * p1;
        s += x2.y * p2;
        s += x3.y * p3;
        result.y = s;
        s = 0.0f;
        s += x0.z * p0;
        s += x1.z * p1;
        s += x2.z * p2;
        s += x3.z * p3;
        result.z = s;
        s = 0.0f;
        s += x0.w * p0;
        s += x1.w * p1;
        s += x2.w * p2;
        s += x3.w * p3;
        result.w = s;
        *reinterpret_cast<float4 *>(out + i) = result;
    }
    if (chunk == 0) {
        for (size_t i = vec * 4 + threadIdx.x; i < n; i += blockDim.x) {
            float s = 0.0f;
            s += base[i] * p0;
            s += base[n + i] * p1;
            s += base[2 * n + i] * p2;
            s += base[3 * n + i] * p3;
            out[i] = s;
        }
    }
    (void) nt;
}

// 1 要素分の 4 出力を旧カーネルと同じ加算順で求める。
__device__ __forceinline__ void hc_post_element(float current_value,
                                                float r0, float r1, float r2, float r3,
                                                float p0, float p1, float p2, float p3,
                                                const float * comb,
                                                float & o0, float & o1,
                                                float & o2, float & o3) {
    float s = p0 * current_value;
    s += comb[0] * r0;
    s += comb[4] * r1;
    s += comb[8] * r2;
    s += comb[12] * r3;
    o0 = s;
    s = p1 * current_value;
    s += comb[1] * r0;
    s += comb[5] * r1;
    s += comb[9] * r2;
    s += comb[13] * r3;
    o1 = s;
    s = p2 * current_value;
    s += comb[2] * r0;
    s += comb[6] * r1;
    s += comb[10] * r2;
    s += comb[14] * r3;
    o2 = s;
    s = p3 * current_value;
    s += comb[3] * r0;
    s += comb[7] * r1;
    s += comb[11] * r2;
    s += comb[15] * r3;
    o3 = s;
}

__global__ void hc_post_kernel(const float * current, const float * residual,
                               const float * post, const float * comb,
                               float * output, size_t n, uint32_t nt) {
    const size_t token = blockIdx.x;
    const float * cur = current + token * n;
    const float * res = residual + token * 4 * n;
    float * out = output + token * 4 * n;
    const float p0 = post[token * 4 + 0];
    const float p1 = post[token * 4 + 1];
    const float p2 = post[token * 4 + 2];
    const float p3 = post[token * 4 + 3];
    const float * c = comb + token * 16;
    const size_t vec = n / 4;
    const uint32_t chunk = blockIdx.y;
    const uint32_t chunks = gridDim.y;
    for (size_t j = threadIdx.x + static_cast<size_t>(chunk) * blockDim.x; j < vec;
         j += static_cast<size_t>(blockDim.x) * chunks) {
        const size_t i = j * 4;
        const float4 cur4 = *reinterpret_cast<const float4 *>(cur + i);
        const float4 r0 = *reinterpret_cast<const float4 *>(res + i);
        const float4 r1 = *reinterpret_cast<const float4 *>(res + n + i);
        const float4 r2 = *reinterpret_cast<const float4 *>(res + 2 * n + i);
        const float4 r3 = *reinterpret_cast<const float4 *>(res + 3 * n + i);
        float4 o0, o1, o2, o3;
        hc_post_element(cur4.x, r0.x, r1.x, r2.x, r3.x, p0, p1, p2, p3, c,
                        o0.x, o1.x, o2.x, o3.x);
        hc_post_element(cur4.y, r0.y, r1.y, r2.y, r3.y, p0, p1, p2, p3, c,
                        o0.y, o1.y, o2.y, o3.y);
        hc_post_element(cur4.z, r0.z, r1.z, r2.z, r3.z, p0, p1, p2, p3, c,
                        o0.z, o1.z, o2.z, o3.z);
        hc_post_element(cur4.w, r0.w, r1.w, r2.w, r3.w, p0, p1, p2, p3, c,
                        o0.w, o1.w, o2.w, o3.w);
        *reinterpret_cast<float4 *>(out + i) = o0;
        *reinterpret_cast<float4 *>(out + n + i) = o1;
        *reinterpret_cast<float4 *>(out + 2 * n + i) = o2;
        *reinterpret_cast<float4 *>(out + 3 * n + i) = o3;
    }
    if (chunk == 0) {
        for (size_t i = vec * 4 + threadIdx.x; i < n; i += blockDim.x) {
            float o0, o1, o2, o3;
            hc_post_element(cur[i], res[i], res[n + i], res[2 * n + i], res[3 * n + i],
                            p0, p1, p2, p3, c, o0, o1, o2, o3);
            out[i] = o0;
            out[n + i] = o1;
            out[2 * n + i] = o2;
            out[3 * n + i] = o3;
        }
    }
    (void) nt;
}

template <bool Inverse>
__global__ void rope_kernel(const float * input, float * output, size_t n,
                            uint32_t nt, const int64_t * positions,
                            RopeParams params) {
    const size_t token = blockIdx.x;
    const size_t pair = blockIdx.y * blockDim.x + threadIdx.x;
    if (pair >= params.dimension_count / 2) return;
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
    const size_t pair = blockIdx.z * blockDim.x + threadIdx.x;
    if (pair >= params.dimension_count / 2) return;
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

// 256 スレッド前提の q8_K 1 ブロック量子化。quantize_q8_K_kernel と MoE の
// moe_quantize_q8k_kernel の双方から使う。
__device__ __forceinline__ void quantize_q8k_block_256(const float * values,
                                                       quant::block_q8_K * target) {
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
    if (signed_maximum == 0.0f) {
        if (threadIdx.x == 0) {
            target->d = 0.0f;
            for (size_t i = 0; i < 256; ++i) target->qs[i] = 0;
            for (size_t i = 0; i < 16; ++i) target->bsums[i] = 0;
        }
        return;
    }
    const float iscale = -127.0f / signed_maximum;
    int q = static_cast<int>(nearbyintf(iscale * value));
    q = q > 127 ? 127 : q;
    target->qs[threadIdx.x] = static_cast<int8_t>(q);
    __syncthreads();
    if (threadIdx.x < 16) {
        int sum = 0;
        for (size_t i = 0; i < 16; ++i) sum += target->qs[threadIdx.x * 16 + i];
        target->bsums[threadIdx.x] = static_cast<int16_t>(sum);
    }
    if (threadIdx.x == 0) target->d = 1.0f / iscale;
}

__global__ void quantize_q8_K_kernel(const float * input, quant::block_q8_K * output,
                                     size_t n, uint32_t nt) {
    const size_t token = blockIdx.x;
    const size_t block = blockIdx.y;
    quantize_q8k_block_256(input + token * n + block * 256,
                           output + token * (n / 256) + block);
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
    // q8_K / q8_1 の qs は 4 バイト境界に整列しているので、その場合は
    // 32-bit ロード 1 回にまとめる。Q8_0 の重み qs は offset 2 で整列しない
    // ため、整列していないポインタでは安全なバイト組み立てにフォールバックする
    // (PTX の b32 ロードは自然整列が前提)。
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
        return *reinterpret_cast<const int *>(p);
    }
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

__device__ __forceinline__ float dot_iq1s_lane(const uint8_t * row_data,
                                               const quant::block_q8_K * q8,
                                               size_t blocks, size_t lane,
                                               size_t block_stride = 50) {
    const size_t ib = lane >> 2;
    const size_t sub = lane & 3u;
    float lane_sum = 0.0f;
#pragma unroll 2
    for (size_t b = 0; b < blocks; ++b) {
        const auto * w = reinterpret_cast<const quant::block_iq1_s *>(row_data + b * block_stride);
        const float wd = half_to_float(w->d);
        const uint16_t qh = __ldg(&w->qh[ib]);
        const uint32_t index = __ldg(&w->qs[4 * ib + sub]) | (((qh >> (3 * sub)) & 7u) << 8);
        const int8_t * qs = q8[b].qs + ib * 32 + sub * 8;
        const int gsum = grid_dot8(__ldg(d_iq1s_grid + index), qs);
        const int qsum = grid_sum8(qs);
        const int scale = 2 * static_cast<int>((qh >> 12) & 7) + 1;
        const int sign = (qh & 0x8000) ? -1 : 1;
        lane_sum += wd * q8[b].d *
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
    const size_t blocks = n_input / 256;
    const size_t block_stride = row_bytes / blocks;
    const quant::block_q8_K * input_s = stage_q8_input_smem(input, blocks, nt);
    const size_t row = static_cast<size_t>(blockIdx.x) * warps + (threadIdx.x >> 5);
    if (row >= n_output) return;
    const uint8_t * row_data = weight + row * row_bytes;
    for (uint32_t t = 0; t < nt; ++t) {
        const float lane_sum = dot_iq1s_lane(row_data, input_s + static_cast<size_t>(t) * blocks,
                                              blocks, lane, block_stride);
        const float total = static_cast<float>(warp_sum_f(lane_sum));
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
__device__ __forceinline__ float dot_iq2_lane(const uint8_t * row_data,
                                              const quant::block_q8_K * q8,
                                              size_t blocks, size_t lane,
                                              size_t block_stride = 66) {
    const size_t ib = lane >> 2;
    const size_t sub = lane & 3u;
    float lane_sum = 0.0f;
#pragma unroll 2
    for (size_t b = 0; b < blocks; ++b) {
        const uint8_t * base = row_data + b * block_stride;
        int8_t sign_byte = 0;
        uint32_t gidx = 0;
        float db = 0.0f;
        uint64_t grid = 0;
        if constexpr (IQ2Kind == 0) {
            const auto * w = reinterpret_cast<const quant::block_iq2_xxs *>(base);
            const uint32_t high = static_cast<uint32_t>(__ldg(&w->qs[4 * ib + 2])) |
                                  (static_cast<uint32_t>(__ldg(&w->qs[4 * ib + 3])) << 16);
            gidx = (__ldg(&w->qs[4 * ib + (sub >> 1)]) >> (8 * (sub & 1))) & 0xffu;
            sign_byte = static_cast<int8_t>(__ldg(d_ksigns_iq2xs + ((high >> (7 * sub)) & 127)));
            db = half_to_float(w->d) * (0.5f + static_cast<float>(high >> 28)) * 0.25f;
            grid = __ldg(d_iq2xxs_grid + gidx);
        } else if constexpr (IQ2Kind == 1) {
            const auto * w = reinterpret_cast<const quant::block_iq2_xs *>(base);
            const uint16_t packed = __ldg(&w->qs[4 * ib + sub]);
            sign_byte = static_cast<int8_t>(__ldg(d_ksigns_iq2xs + (packed >> 9)));
            const uint8_t scale_nibble = __ldg(&w->scales[ib]);
            db = half_to_float(w->d) *
                 (0.5f + static_cast<float>(sub < 2 ? (scale_nibble & 0xf) : (scale_nibble >> 4))) * 0.25f;
            grid = __ldg(d_iq2xs_grid + (packed & 511));
        } else {
            const auto * w = reinterpret_cast<const quant::block_iq2_s *>(base);
            gidx = __ldg(&w->qs[ib * 4 + sub]) | ((static_cast<uint32_t>(__ldg(&w->qh[ib])) << (8 - 2 * sub)) & 0x300);
            sign_byte = static_cast<int8_t>(__ldg(&w->qs[32 + ib * 4 + sub]));
            const uint8_t scale_nibble = __ldg(&w->scales[ib]);
            db = half_to_float(w->d) *
                 (0.5f + static_cast<float>(sub < 2 ? (scale_nibble & 0xf) : (scale_nibble >> 4))) * 0.25f;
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
    const size_t blocks = n_input / 256;
    const size_t block_stride = row_bytes / blocks;
    const quant::block_q8_K * input_s = stage_q8_input_smem(input, blocks, nt);
    const size_t row = static_cast<size_t>(blockIdx.x) * warps + (threadIdx.x >> 5);
    if (row >= n_output) return;
    const uint8_t * row_data = weight + row * row_bytes;
    for (uint32_t t = 0; t < nt; ++t) {
        const float lane_sum = dot_iq2_lane<IQ2Kind>(row_data,
            input_s + static_cast<size_t>(t) * blocks, blocks, lane, block_stride);
        const float total = static_cast<float>(warp_sum_f(lane_sum));
        if (lane == 0) output[static_cast<size_t>(t) * n_output + row] = total;
    }
}

template <bool Aligned8>
__device__ __forceinline__ float dot_q6k_lane(const uint8_t * row_data,
                                              const quant::block_q8_1 * q8,
                                              size_t blocks, size_t n_input, size_t lane,
                                              size_t block_stride = 210) {
    const size_t sec = lane >> 2;          // 0..7
    const size_t sub = lane & 3u;          // 0..3
    const size_t group = sec >> 2;         // 0..1
    const size_t sec_in_group = sec & 3u;  // 0..3
    (void) n_input;
    float lane_sum = 0.0f;
    const size_t ql_off = group * 64 + (sec_in_group % 2) * 32 + sub * 8;
    const size_t qh_off = group * 32 + sub * 8;
    // 末尾パディングで 8 バイト境界に揃った後なので、8 バイトロードで 8 バイトを 1 回で得る。
    // 非パディング（テスト等）では 8 バイト境界に揃わないことがあるため、フォールバックを残す。
#pragma unroll 2
    for (size_t b = 0; b < blocks; ++b) {
        const auto * w = reinterpret_cast<const quant::block_q6_K *>(row_data + b * block_stride);
        const float wd = half_to_float(w->d);
        int acc = 0;
        const int8_t * qsb = q8[b * 8 + sec].qs + sub * 8;
        const int qa = load_i32(qsb);
        const int qb = load_i32(qsb + 4);
        uint8_t ql_bytes[8];
        uint8_t qh_bytes[8];
        if (Aligned8) {
            const uint2 qv = *reinterpret_cast<const uint2 *>(&w->ql[ql_off]);
            const uint2 hv = *reinterpret_cast<const uint2 *>(&w->qh[qh_off]);
            ql_bytes[0] = (uint8_t)(qv.x & 0xffu); ql_bytes[1] = (uint8_t)(qv.x >> 8);
            ql_bytes[2] = (uint8_t)(qv.x >> 16); ql_bytes[3] = (uint8_t)(qv.x >> 24);
            ql_bytes[4] = (uint8_t)(qv.y & 0xffu); ql_bytes[5] = (uint8_t)(qv.y >> 8);
            ql_bytes[6] = (uint8_t)(qv.y >> 16); ql_bytes[7] = (uint8_t)(qv.y >> 24);
            qh_bytes[0] = (uint8_t)(hv.x & 0xffu); qh_bytes[1] = (uint8_t)(hv.x >> 8);
            qh_bytes[2] = (uint8_t)(hv.x >> 16); qh_bytes[3] = (uint8_t)(hv.x >> 24);
            qh_bytes[4] = (uint8_t)(hv.y & 0xffu); qh_bytes[5] = (uint8_t)(hv.y >> 8);
            qh_bytes[6] = (uint8_t)(hv.y >> 16); qh_bytes[7] = (uint8_t)(hv.y >> 24);
        } else {
            const auto * qlp = reinterpret_cast<const uint16_t *>(&w->ql[ql_off]);
            const uint16_t qlo0 = __ldg(qlp + 0);
            const uint16_t qlo1 = __ldg(qlp + 1);
            const uint16_t qlo2 = __ldg(qlp + 2);
            const uint16_t qlo3 = __ldg(qlp + 3);
            const auto * qhp = reinterpret_cast<const uint16_t *>(&w->qh[qh_off]);
            const uint16_t qh0 = __ldg(qhp + 0);
            const uint16_t qh1 = __ldg(qhp + 1);
            const uint16_t qh2 = __ldg(qhp + 2);
            const uint16_t qh3 = __ldg(qhp + 3);
            ql_bytes[0] = (uint8_t)(qlo0 & 0xffu); ql_bytes[1] = (uint8_t)(qlo0 >> 8);
            ql_bytes[2] = (uint8_t)(qlo1 & 0xffu); ql_bytes[3] = (uint8_t)(qlo1 >> 8);
            ql_bytes[4] = (uint8_t)(qlo2 & 0xffu); ql_bytes[5] = (uint8_t)(qlo2 >> 8);
            ql_bytes[6] = (uint8_t)(qlo3 & 0xffu); ql_bytes[7] = (uint8_t)(qlo3 >> 8);
            qh_bytes[0] = (uint8_t)(qh0 & 0xffu); qh_bytes[1] = (uint8_t)(qh0 >> 8);
            qh_bytes[2] = (uint8_t)(qh1 & 0xffu); qh_bytes[3] = (uint8_t)(qh1 >> 8);
            qh_bytes[4] = (uint8_t)(qh2 & 0xffu); qh_bytes[5] = (uint8_t)(qh2 >> 8);
            qh_bytes[6] = (uint8_t)(qh3 & 0xffu); qh_bytes[7] = (uint8_t)(qh3 >> 8);
        }
        int packed_lo = 0;
        int packed_hi = 0;
        for (int j = 0; j < 4; ++j) {
            const uint8_t low = sec_in_group < 2 ? (ql_bytes[j] & 0xf) : (ql_bytes[j] >> 4);
            const uint8_t high = (qh_bytes[j] >> (2 * sec_in_group)) & 3;
            const int value = static_cast<int>(low | (high << 4)) - 32;
            packed_lo |= (value & 0xff) << (8 * j);
        }
        for (int j = 4; j < 8; ++j) {
            const uint8_t low = sec_in_group < 2 ? (ql_bytes[j] & 0xf) : (ql_bytes[j] >> 4);
            const uint8_t high = (qh_bytes[j] >> (2 * sec_in_group)) & 3;
            const int value = static_cast<int>(low | (high << 4)) - 32;
            packed_hi |= (value & 0xff) << (8 * (j - 4));
        }
        acc = __dp4a(packed_lo, qa, 0) + __dp4a(packed_hi, qb, 0);
        const int scale = __ldg(&w->scales[group * 8 + sec_in_group * 2 + (sub * 8) / 16]);
        lane_sum += wd * half_to_float(q8[b * 8 + sec].d) *
                    static_cast<float>(scale) * static_cast<float>(acc);
    }
    return lane_sum;
}

__global__ void gemv_q81_q6k_warp(const uint8_t * weight, size_t row_bytes,
                                  const quant::block_q8_1 * input, float * output,
                                  size_t n_input, size_t n_output, uint32_t nt) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warps = blockDim.x >> 5;
    const size_t blocks = n_input / 256;
    const size_t block_stride = row_bytes / blocks;
    const quant::block_q8_1 * input_s = stage_q8_input_smem(input, n_input / 32, nt);
    const size_t row = static_cast<size_t>(blockIdx.x) * warps + (threadIdx.x >> 5);
    if (row >= n_output) return;
    const uint8_t * row_data = weight + row * row_bytes;
    const bool aligned8 = (block_stride % 8u) == 0u &&
                          (reinterpret_cast<uintptr_t>(row_data) & 7u) == 0u;
    if (aligned8) {
        for (uint32_t t = 0; t < nt; ++t) {
            const float lane_sum = dot_q6k_lane<true>(row_data,
                input_s + static_cast<size_t>(t) * (n_input / 32), blocks, n_input, lane, block_stride);
            const float total = static_cast<float>(warp_sum_f(lane_sum));
            if (lane == 0) output[static_cast<size_t>(t) * n_output + row] = total;
        }
    } else {
        for (uint32_t t = 0; t < nt; ++t) {
            const float lane_sum = dot_q6k_lane<false>(row_data,
                input_s + static_cast<size_t>(t) * (n_input / 32), blocks, n_input, lane, block_stride);
            const float total = static_cast<float>(warp_sum_f(lane_sum));
            if (lane == 0) output[static_cast<size_t>(t) * n_output + row] = total;
        }
    }
}

__device__ __forceinline__ float dot_q80_lane(const uint8_t * row_data,
                                              const quant::block_q8_1 * q8,
                                              size_t blocks, size_t lane,
                                              size_t block_stride = 34) {
    float lane_sum = 0.0f;
#pragma unroll 2
    for (size_t b = lane; b < blocks; b += 32) {
        const auto * w = reinterpret_cast<const quant::block_q8_0 *>(row_data + b * block_stride);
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
    const size_t blocks = n_input / 32;
    const size_t block_stride = row_bytes / blocks;
    const quant::block_q8_1 * input_s = stage_q8_input_smem(input, blocks, nt);
    const size_t row = static_cast<size_t>(blockIdx.x) * warps + (threadIdx.x >> 5);
    if (row >= n_output) return;
    const uint8_t * row_data = weight + row * row_bytes;
    for (uint32_t t = 0; t < nt; ++t) {
        const float lane_sum = dot_q80_lane(row_data,
            input_s + static_cast<size_t>(t) * blocks, blocks, lane, block_stride);
        const float total = static_cast<float>(warp_sum_f(lane_sum));
        if (lane == 0) output[static_cast<size_t>(t) * n_output + row] = total;
    }
}

__device__ __forceinline__ float dot_q5k_lane(const uint8_t * row_data,
                                              const quant::block_q8_1 * q8,
                                              size_t blocks, size_t lane,
                                              size_t block_stride = 176) {
    const size_t group = lane >> 3;         // 0..3
    const size_t sub_hi = (lane >> 2) & 1u; // 0/1
    const size_t sub = lane & 3u;
    const uint8_t bit = static_cast<uint8_t>((sub_hi ? 2u : 1u) << (2 * group));
    const bool aligned8 = (block_stride % 8u) == 0u &&
                          (reinterpret_cast<uintptr_t>(row_data) & 7u) == 0u;
    float lane_sum = 0.0f;
    for (size_t b = 0; b < blocks; ++b) {
        const auto * w = reinterpret_cast<const quant::block_q5_K *>(row_data + b * block_stride);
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
        if (aligned8) {
            const uint2 qp = *reinterpret_cast<const uint2 *>(&w->qs[group * 32 + sub * 8]);
            const uint2 qp_hi = *reinterpret_cast<const uint2 *>(&w->qh[sub * 8]);
            uint8_t qs_bytes[8], qh_bytes[8];
            qs_bytes[0] = (uint8_t)(qp.x & 0xffu); qs_bytes[1] = (uint8_t)(qp.x >> 8);
            qs_bytes[2] = (uint8_t)(qp.x >> 16); qs_bytes[3] = (uint8_t)(qp.x >> 24);
            qs_bytes[4] = (uint8_t)(qp.y & 0xffu); qs_bytes[5] = (uint8_t)(qp.y >> 8);
            qs_bytes[6] = (uint8_t)(qp.y >> 16); qs_bytes[7] = (uint8_t)(qp.y >> 24);
            qh_bytes[0] = (uint8_t)(qp_hi.x & 0xffu); qh_bytes[1] = (uint8_t)(qp_hi.x >> 8);
            qh_bytes[2] = (uint8_t)(qp_hi.x >> 16); qh_bytes[3] = (uint8_t)(qp_hi.x >> 24);
            qh_bytes[4] = (uint8_t)(qp_hi.y & 0xffu); qh_bytes[5] = (uint8_t)(qp_hi.y >> 8);
            qh_bytes[6] = (uint8_t)(qp_hi.y >> 16); qh_bytes[7] = (uint8_t)(qp_hi.y >> 24);
            for (int j = 0; j < 8; ++j) {
                const uint8_t packed = qs_bytes[j];
                const uint8_t high_bit = (qh_bytes[j] & bit) ? 16 : 0;
                const int value = static_cast<int>(sub_hi ? (packed >> 4) : (packed & 0xf)) + high_bit;
                if (j < 4) vals_lo |= (value & 0xff) << (8 * j);
                else vals_hi |= (value & 0xff) << (8 * (j - 4));
            }
        } else {
            for (int j = 0; j < 8; ++j) {
                const size_t l = sub * 8 + j;
                const uint8_t packed = w->qs[group * 32 + l];
                const uint8_t high_bit = (w->qh[l] & bit) ? 16 : 0;
                const int value = static_cast<int>(sub_hi ? (packed >> 4) : (packed & 0xf)) + high_bit;
                if (j < 4) vals_lo |= (value & 0xff) << (8 * j);
                else vals_hi |= (value & 0xff) << (8 * (j - 4));
            }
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
    const size_t blocks = n_input / 256;
    const size_t block_stride = row_bytes / blocks;
    const quant::block_q8_1 * input_s = stage_q8_input_smem(input, n_input / 32, nt);
    const size_t row = static_cast<size_t>(blockIdx.x) * warps + (threadIdx.x >> 5);
    if (row >= n_output) return;
    const uint8_t * row_data = weight + row * row_bytes;
    for (uint32_t t = 0; t < nt; ++t) {
        const float lane_sum = dot_q5k_lane(row_data,
            input_s + static_cast<size_t>(t) * (n_input / 32), blocks, lane, block_stride);
        const float total = static_cast<float>(warp_sum_f(lane_sum));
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
        float lane_sum = 0.0f;
        for (size_t i = lane; i < n_input; i += 32) {
            const uint16_t bits = __ldg(wrow + i);
            const float w = __uint_as_float(static_cast<uint32_t>(bits) << 16);
            lane_sum += w * x[i];
        }
        const float total = static_cast<float>(warp_sum_f(lane_sum));
        if (lane == 0) output[static_cast<size_t>(t) * n_output + row] = total;
    }
}

// F32 重み用の warp-per-row GEMV。float4 ロード + FP32 アキューム。
// n_input が 4 の倍数で、各行頭が 16 バイト整列していることを前提にする
// (launch_gemv 側で条件を満たさない場合は汎用カーネルへフォールバックする)。
__global__ void gemv_f32_warp(const uint8_t * weight, size_t row_bytes,
                              const float * input, float * output,
                              size_t n_input, size_t n_output, uint32_t nt) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warps = blockDim.x >> 5;
    const size_t row = static_cast<size_t>(blockIdx.x) * warps + (threadIdx.x >> 5);
    if (row >= n_output) return;
    const float * wrow = reinterpret_cast<const float *>(weight + row * row_bytes);
    const size_t vec = n_input / 4;
    for (uint32_t t = 0; t < nt; ++t) {
        const float * x = input + static_cast<size_t>(t) * n_input;
        float acc = 0.0f;
        for (size_t i = lane; i < vec; i += 32) {
            const float4 w4 = *reinterpret_cast<const float4 *>(wrow + i * 4);
            const float4 x4 = *reinterpret_cast<const float4 *>(x + i * 4);
            acc += w4.x * x4.x + w4.y * x4.y + w4.z * x4.z + w4.w * x4.w;
        }
        for (size_t i = vec * 4 + lane; i < n_input; i += 32) {
            acc += wrow[i] * x[i];
        }
        const float total = warp_sum_f(acc);
        if (lane == 0) output[static_cast<size_t>(t) * n_output + row] = total;
    }
}

// ---- MoE GPU ルーティング用のデバイス側ヘルパー ----
// 3 カーネル経路は hidden / activation を q8_K で持つため、dot_q8k_any が
// 扱える IQ 系 (block_size == 256) のみ対応する。それ以外はスロットごと
// 何も書かずに離脱する (ゼロ埋めもしない)。
__device__ __forceinline__ bool moe_q8k_type(uint8_t type) {
    switch (static_cast<quant::QuantType>(type)) {
        case quant::QuantType::IQ1_S:
        case quant::QuantType::IQ2_XXS:
        case quant::QuantType::IQ2_XS:
        case quant::QuantType::IQ2_S:
            return true;
        default:
            return false;
    }
}

__device__ __forceinline__ float dot_q8k_any(uint8_t type, const uint8_t * row_data,
                                              size_t row_stride, size_t n_input,
                                              const quant::block_q8_K * q8,
                                              size_t lane) {
    const size_t blocks = n_input / 256;
    const size_t block_stride = row_stride / blocks;
    switch (static_cast<quant::QuantType>(type)) {
        case quant::QuantType::IQ1_S:
            return dot_iq1s_lane(row_data, q8, blocks, lane, block_stride);
        case quant::QuantType::IQ2_XXS:
            return dot_iq2_lane<0>(row_data, q8, blocks, lane, block_stride);
        case quant::QuantType::IQ2_XS:
            return dot_iq2_lane<1>(row_data, q8, blocks, lane, block_stride);
        case quant::QuantType::IQ2_S:
            return dot_iq2_lane<2>(row_data, q8, blocks, lane, block_stride);
        default:
            return 0.0;
    }
}

// ① gate+up GEMV + SwiGLU を融合し、スロット単位の moe_act へ書く。
// grid.y = token * 6 + slot、1 ブロックが 8 行 (8 warp) を担当する。
__global__ void moe_gate_up_swiglu_kernel(const int32_t * top_ids,
                                          const ExpertDeviceEntry * table, int rank,
                                          const quant::block_q8_K * hidden_q8k,
                                          float * moe_act, uint32_t nt) {
    const uint32_t slot_index = blockIdx.y;
    const uint32_t token = slot_index / kMoeSlotCount;
    if (token >= nt) return;
    const int32_t id = top_ids[slot_index];
    if (id < 0) return;
    const ExpertDeviceEntry entry = table[id];
    // 非所有スロットは計算前に離脱する。
    if (static_cast<int>(entry.owner_rank) != rank) return;
    if (!moe_q8k_type(entry.gate_type) || !moe_q8k_type(entry.up_type)) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warps = blockDim.x >> 5;
    const quant::block_q8_K * q8 = stage_q8_input_smem(
        hidden_q8k + static_cast<size_t>(token) * (kEmbeddingDim / 256),
        kEmbeddingDim / 256, 1);
    const size_t row = static_cast<size_t>(blockIdx.x) * warps + (threadIdx.x >> 5);
    if (row >= kExpertFfnDim) return;
    const uint8_t * gate_row = entry.gate + row * entry.gate_row_bytes;
    const uint8_t * up_row = entry.up + row * entry.up_row_bytes;
    const float gate_total = warp_sum_f(
        dot_q8k_any(entry.gate_type, gate_row, entry.gate_row_bytes, kEmbeddingDim, q8, lane));
    const float up_total = warp_sum_f(
        dot_q8k_any(entry.up_type, up_row, entry.up_row_bytes, kEmbeddingDim, q8, lane));
    if (lane == 0) {
        const float g = fminf(gate_total, 10.0f);
        const float u = fmaxf(-10.0f, fminf(10.0f, up_total));
        moe_act[static_cast<size_t>(slot_index) * kExpertFfnDim + row] =
            g / (1.0f + expf(-g)) * u;
    }
}

// ② 所有スロットの moe_act (2304 = 9 x 256) を moe_act_q8k へ量子化する。
// grid = (9, token * 6)、1 ブロックが 256 値 1 ブロックを担当する。
__global__ void moe_quantize_q8k_kernel(const int32_t * top_ids,
                                        const ExpertDeviceEntry * table, int rank,
                                        const float * moe_act,
                                        quant::block_q8_K * moe_act_q8k,
                                        uint32_t nt) {
    const uint32_t slot_index = blockIdx.y;
    const uint32_t token = slot_index / kMoeSlotCount;
    if (token >= nt) return;
    const int32_t id = top_ids[slot_index];
    if (id < 0) return;
    const ExpertDeviceEntry entry = table[id];
    if (static_cast<int>(entry.owner_rank) != rank) return;
    if (!moe_q8k_type(entry.gate_type) || !moe_q8k_type(entry.up_type) ||
        !moe_q8k_type(entry.down_type)) return;
    const size_t block = blockIdx.x;
    quantize_q8k_block_256(
        moe_act + static_cast<size_t>(slot_index) * kExpertFfnDim + block * 256,
        moe_act_q8k + static_cast<size_t>(slot_index) * (kExpertFfnDim / 256) + block);
    (void) nt;
}

// ③ 所有スロットの down GEMV を k=0..5 の固定順で加算する。
// grid = (token, 出力行タイル)。1 warp が 1 出力行を担当し、その行の
// 6 スロットを順に足す。1 要素を書くのは常に 1 warp だけなので
// atomic なしでも順序が固定され、決定的になる。
__global__ void moe_down_accumulate_kernel(const int32_t * top_ids,
                                           const float * top_weights,
                                           const ExpertDeviceEntry * table, int rank,
                                           const quant::block_q8_K * act_q8k,
                                           float * moe_partial, uint32_t nt) {
    const uint32_t token = blockIdx.x;
    // ブロック内で一様な early return は許可。
    if (token >= nt) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warps = blockDim.x >> 5;
    // variant B: smem ステージングなし — グローバル act_q8k を直接読み直す（キャッシュ経由）。
    const quant::block_q8_K * act_s =
        act_q8k + static_cast<size_t>(token) * (kMoeSlotCount * (kExpertFfnDim / 256));
    const size_t row = static_cast<size_t>(blockIdx.y) * warps + (threadIdx.x >> 5);
    if (row >= kEmbeddingDim) return;
    float acc = 0.0f;
    for (uint32_t k = 0; k < kMoeSlotCount; ++k) {
        const uint32_t slot_index = token * kMoeSlotCount + k;
        const int32_t id = top_ids[slot_index];
        if (id < 0) continue;
        const ExpertDeviceEntry entry = table[id];
        if (static_cast<int>(entry.owner_rank) != rank) continue;
        if (!moe_q8k_type(entry.down_type)) continue;
        const uint8_t * down_row = entry.down + row * entry.down_row_bytes;
        const quant::block_q8_K * q8 =
            act_s + static_cast<size_t>(k) * (kExpertFfnDim / 256);
        const float lane_sum =
            dot_q8k_any(entry.down_type, down_row, entry.down_row_bytes, kExpertFfnDim, q8, lane);
        const float total = warp_sum_f(lane_sum);
        if (lane == 0) acc += top_weights[slot_index] * total;
    }
    if (lane == 0) {
        moe_partial[static_cast<size_t>(token) * kEmbeddingDim + row] += acc;
    }
    (void) nt;
}

#define DS41_WARP_Q8K_DISPATCH(GRID, ...)                                                  \
    do {                                                                                   \
        const unsigned int smem_bytes_q8k =                                                \
            static_cast<unsigned int>((n_input / 256) * sizeof(quant::block_q8_K) * nt);    \
        if (type == quant::QuantType::IQ1_S) {                                             \
            gemv_q8k_iq1s_warp<<<GRID, 512, smem_bytes_q8k, stream>>>(__VA_ARGS__);        \
        } else if (type == quant::QuantType::IQ2_XXS) {                                    \
            gemv_q8k_iq2_warp<0><<<GRID, 512, smem_bytes_q8k, stream>>>(__VA_ARGS__);       \
        } else if (type == quant::QuantType::IQ2_XS) {                                     \
            gemv_q8k_iq2_warp<1><<<GRID, 512, smem_bytes_q8k, stream>>>(__VA_ARGS__);       \
        } else if (type == quant::QuantType::IQ2_S) {                                      \
            gemv_q8k_iq2_warp<2><<<GRID, 512, smem_bytes_q8k, stream>>>(__VA_ARGS__);       \
        } else {                                                                           \
            gemv_q8_K_kernel<<<static_cast<unsigned int>(n_output * nt), 256, 0, stream>>>(__VA_ARGS__, block_stride, type); \
        }                                                                                  \
    } while (0)

#define DS41_WARP_Q81_DISPATCH(GRID, ...)                                                  \
    do {                                                                                   \
        const unsigned int smem_bytes_q81 =                                                \
            static_cast<unsigned int>((n_input / 32) * sizeof(quant::block_q8_1) * nt);    \
        if (type == quant::QuantType::Q6_K) {                                              \
            gemv_q81_q6k_warp<<<GRID, 512, smem_bytes_q81, stream>>>(__VA_ARGS__);         \
        } else if (type == quant::QuantType::Q8_0) {                                       \
            gemv_q81_q80_warp<<<GRID, 512, smem_bytes_q81, stream>>>(__VA_ARGS__);         \
        } else if (type == quant::QuantType::Q5_K) {                                       \
            gemv_q81_q5k_warp<<<GRID, 512, smem_bytes_q81, stream>>>(__VA_ARGS__);         \
        } else {                                                                           \
            gemv_q8_1_kernel<<<static_cast<unsigned int>(n_output * nt), 256, 0, stream>>>(__VA_ARGS__, traits.block_size, block_stride, type); \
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

__global__ void candidate_blocks_kernel(const float * score, const int64_t * positions,
                                        uint32_t ratio, uint32_t cells,
                                        uint32_t block_size, uint32_t top_blocks,
                                        int32_t * ids, uint8_t * mask, uint32_t nt) {
    if (threadIdx.x != 0) return;
    const size_t token = blockIdx.x;
    // 可視範囲は token ごとに異なる（nt>1 では先行 token の範囲が狭い）。
    const int64_t position = positions[token];
    uint32_t n_visible = ratio == 2
        ? static_cast<uint32_t>((position + 1) / 2)
        : static_cast<uint32_t>(position + 1);
    n_visible = n_visible < cells ? n_visible : cells;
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

// キー単位で並列化する高速 FA。fp64 は使わず全て FP32。
// Pass1: 1 warp = 1 key。q は共有メモリへコアレスコピーし、k は __half2 で
// コアレスロードする。各レーンが 16 次元を Kahan 補正で蓄積し、TwoSum で
// ワープ縮約する。木の順序がスカラー参考値と異なっても差は 1e-5 未満。
// 無効キー (mask が非有限) はドット計算を省略して -inf を置く。
// Pass2: キー順を保つ決定的な 2 パス softmax (sinks 込み、thread 0 が処理)。
// Pass3: 次元並列、重み 0 のキーを飛ばしてキー順に FP32 累積。
// Layer 2: warp = 1 key。Pass 1 の内積は shared q_s と half2 コアレスロード、
// シンプル FP32 __shfl_down_sync 縮約（Kahan 不使用）。Pass 2（thread 0 の
// キー順 softmax）と Pass 3（dim 並列・重み 0 スキップ）は既存のまま。
// FP32 加算順が変わるためビット一致ではない。実モデル評価で採否を決める。
__global__ void flash_attention_kernel_warp(const float * q, const __half * k,
                                            const float * mask, const float * sinks,
                                            float * output, uint32_t n_heads,
                                            uint32_t n_kv, uint32_t nt) {
    const size_t token = blockIdx.x;
    const size_t head = blockIdx.y;
    const float * qrow = q + (token * n_heads + head) * 512;
    __shared__ float q_s[512];
    __shared__ float weights[768];
    __shared__ float reduce_buf[512];
    __shared__ float denom_accum[1];
    for (size_t dim = threadIdx.x; dim < 512; dim += blockDim.x) q_s[dim] = qrow[dim];
    __syncthreads();
    const uint32_t warps = blockDim.x >> 5;
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    for (uint32_t key = wid; key < n_kv; key += warps) {
        const float mask_value = mask[key * nt + token];
        if (!isfinite(mask_value)) {
            if (lane == 0) weights[key] = -INFINITY;
            continue;
        }
        const __half * drow = k + (token * n_kv + key) * 512;
        float acc = 0.0f;
        const __half2 * d2 = reinterpret_cast<const __half2 *>(drow);
        for (uint32_t j = lane; j < 256; j += 32) {
            const float2 hv = __half22float2(d2[j]);
            acc += q_s[2 * j] * hv.x + q_s[2 * j + 1] * hv.y;
        }
        for (uint32_t offset = 16; offset > 0; offset >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, offset);
        if (lane == 0) weights[key] = acc * 0.044194173824159216f + mask_value;
    }
    __syncthreads();
    // 最大値は fmaxf で順序不変なので木で並列に取れる（ビット一致）。
    float local_max = -INFINITY;
    for (uint32_t key = threadIdx.x; key < n_kv; key += blockDim.x)
        local_max = fmaxf(local_max, weights[key]);
    reduce_buf[threadIdx.x] = local_max;
    __syncthreads();
    for (size_t offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset)
            reduce_buf[threadIdx.x] = fmaxf(reduce_buf[threadIdx.x], reduce_buf[threadIdx.x + offset]);
        __syncthreads();
    }
    const float maximum = fmaxf(reduce_buf[0], sinks[head]);
    // expf はキーごとに同一式なのでスレッド並列でもビット一致する。
    for (uint32_t key = threadIdx.x; key < n_kv; key += blockDim.x)
        weights[key] = expf(weights[key] - maximum);
    __syncthreads();
    // denominator のみ逐次左からの加算を維持する（加算順はビット一致条件）。
    if (threadIdx.x == 0) {
        float denominator = expf(sinks[head] - maximum);
        for (uint32_t key = 0; key < n_kv; ++key) denominator += weights[key];
        denom_accum[0] = denominator;
    }
    __syncthreads();
    const float denominator = denom_accum[0];
    for (uint32_t key = threadIdx.x; key < n_kv; key += blockDim.x) weights[key] /= denominator;
    __syncthreads();
    for (size_t dim = threadIdx.x; dim < 512; dim += blockDim.x) {
        float sum = 0.0f;
        for (uint32_t key = 0; key < n_kv; ++key) {
            const float w = weights[key];
            if (w == 0.0f) continue;
            sum += w * __half2float(k[(token * n_kv + key) * 512 + dim]);
        }
        output[(token * n_heads + head) * 512 + dim] = sum;
    }
}

__global__ void flash_attention_kernel(const float * q, const __half * k,
                                       const float * mask, const float * sinks,
                                       float * output, uint32_t n_heads,
                                       uint32_t n_kv, uint32_t nt) {
    const size_t token = blockIdx.x;
    const size_t head = blockIdx.y;
    // q は 1 ブロック (1 token, 1 head) で共有される。Pass 1 の内積で全キーが
    // 同じ q を読むため、共有メモリへ 1 回だけロードして全スレッドで共有する。
    // 数値順（各キー: dim 0..511 の逐次 FP32 加算）は変更しないためビット一致。
    __shared__ float q_s[512];
    __shared__ float weights[768];
    const float * qrow = q + (token * n_heads + head) * 512;
    for (size_t dim = threadIdx.x; dim < 512; dim += blockDim.x) {
        q_s[dim] = qrow[dim];
    }
    __syncthreads();
    for (uint32_t key = threadIdx.x; key < n_kv; key += blockDim.x) {
        const float mask_value = mask[key * nt + token];
        if (!isfinite(mask_value)) {
            // 無効キー（padding / unselected）は dot を compute せず -INFINITY にする。
            // 旧実装では isfinite でない mask を素通していたが、-INFINITY を通すと
            // exp 飽和しても結局 0（無効キーは寄与ゼロ）なので結果は不変。
            weights[key] = -INFINITY;
            continue;
        }
        float dot = 0.0f;
        const __half * drow = k + (token * n_kv + key) * 512;
        // 2 キー分の .x/.y を half2 ロードで同時に取り、FP32 加算順は dim 0→511 の
        // 逐次順を維持する（__half2float と同じ値・同じ順でビット一致）。
        const __half2 * drow2 = reinterpret_cast<const __half2 *>(drow);
        for (size_t j = 0; j < 256; ++j) {
            const float2 hv = __half22float2(drow2[j]);
            dot += q_s[2 * j] * hv.x;
            dot += q_s[2 * j + 1] * hv.y;
        }
        weights[key] = dot * 0.044194173824159216f + mask_value;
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
            const float w = weights[key];
            if (w == 0.0f) continue;
            sum += w * __half2float(k[(token * n_kv + key) * 512 + dim]);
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
    const size_t row_bytes = use_first ? first_row_bytes : second_row_bytes;
    const uint8_t * row = (use_first ? first : second) +
        (use_first ? id : id - first_vocab) * row_bytes;
    const size_t block = dim / 32;
    const size_t lane = dim % 32;
    // Q8_0 ブロックはデバイスレイアウト上パディングされているため、
    // row_bytes からブロックストライドを導出する。
    const size_t blocks_per_row = n / 32;
    const size_t block_stride = row_bytes / blocks_per_row;
    const auto * q = reinterpret_cast<const quant::block_q8_0 *>(row + block * block_stride);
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
    const uint32_t token = blockIdx.x;
    if (token >= nt) return;
    __shared__ float p_shared[384];
    __shared__ float score_shared[384];
    __shared__ int rank_shared[384];
    const float * row = logits + token * 384;
    // phase 1: 384 スコア計算（並列。probs/スコアのビット一致維持）
    for (uint32_t expert = threadIdx.x; expert < 384; expert += blockDim.x) {
        const float value = row[expert] > 20.0f ? row[expert] : log1pf(expf(row[expert]));
        p_shared[expert] = sqrtf(value);
        probs[token * 384 + expert] = p_shared[expert];
        score_shared[expert] = p_shared[expert] + bias[expert];
    }
    __syncthreads();
    // phase 2: 各エキスパートのランク（スコア降順・同点は expert ID 昇順で正しい並び順。
    // 挿入ソートと等価であることを検証済み）
    for (uint32_t expert = threadIdx.x; expert < 384; expert += blockDim.x) {
        const float my_score = score_shared[expert];
        int rank = 0;
        for (uint32_t f = 0; f < 384; ++f) {
            const float sf = score_shared[f];
            if (sf > my_score || (sf == my_score && f < expert)) ++rank;
        }
        rank_shared[expert] = rank;
    }
    __syncthreads();
    // phase 3: rank < 6 のエキスパートが slot 位置へ書き込む
    for (uint32_t expert = threadIdx.x; expert < 384; expert += blockDim.x) {
        const int rank = rank_shared[expert];
        if (rank < 6) ids[token * 6 + rank] = static_cast<int32_t>(expert);
    }
    __syncthreads();
    // phase 4: slot 順で p を足して重みを書く（順序・丸め維持）
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (uint32_t slot = 0; slot < 6; ++slot) sum += p_shared[ids[token * 6 + slot]];
        for (uint32_t slot = 0; slot < 6; ++slot) {
            weights[token * 6 + slot] = 1.5f * p_shared[ids[token * 6 + slot]] / (sum + 1e-20f);
        }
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
    const size_t pair = blockIdx.z * blockDim.x + threadIdx.x;
    if (pair >= params.dimension_count / 2) return;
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
    const float * w = reinterpret_cast<const float *>(weight.data);
    float * partials = hc_mix_partial_address();
    if (partials != nullptr && nt <= kHcMixMaxTokens) {
        const dim3 split_grid(nt, 24, kHcMixSplits);
        hc_mixes_split_kernel<<<split_grid, kHcMixThreads, 0, stream>>>(input, w, partials, n);
        const dim3 grid(nt, 24);
        hc_mixes_combine_kernel<<<grid, 256, 0, stream>>>(partials, mixes);
    } else {
        const dim3 grid(nt, 24);
        hc_mixes_kernel<<<grid, 256, 0, stream>>>(input, w, mixes, n);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_hc_sinkhorn(const float * mixes, const float * scale,
                        const float * base, float * comb, uint32_t nt,
                        float eps, cudaStream_t stream) {
    if (mixes == nullptr || scale == nullptr || base == nullptr || comb == nullptr || nt == 0) return false;
    hc_sinkhorn_kernel<<<nt, 32, 0, stream>>>(mixes, scale, base, comb, nt, eps);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_hc_activation_sinkhorn(const float * mixes, const float * scale,
                                      const float * base, float * pre, float * post,
                                      float * comb, uint32_t nt, float eps,
                                      cudaStream_t stream) {
    if (mixes == nullptr || scale == nullptr || base == nullptr || pre == nullptr ||
        post == nullptr || comb == nullptr || nt == 0) return false;
    hc_activation_sinkhorn_kernel<<<nt, 32, 0, stream>>>(mixes, scale, base, pre, post,
                                                          comb, nt, eps);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_hc_pre(const float * input, const float * pre, float * output,
                   size_t n, uint32_t nt, cudaStream_t stream) {
    if (input == nullptr || pre == nullptr || output == nullptr || n == 0 || nt == 0) return false;
    const size_t vec = n / 4;
    const unsigned int chunks = static_cast<unsigned int>((vec + 255) / 256);
    const dim3 grid(nt, chunks > 0 ? chunks : 1);
    hc_pre_kernel<<<grid, 256, 0, stream>>>(input, pre, output, n, nt);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_hc_post(const float * current, const float * residual,
                    const float * post, const float * comb, float * output,
                    size_t n, uint32_t nt, cudaStream_t stream) {
    if (current == nullptr || residual == nullptr || post == nullptr || comb == nullptr ||
        output == nullptr || n == 0 || nt == 0) return false;
    const size_t vec = n / 4;
    const unsigned int chunks = static_cast<unsigned int>((vec + 255) / 256);
    const dim3 grid(nt, chunks > 0 ? chunks : 1);
    hc_post_kernel<<<grid, 256, 0, stream>>>(current, residual, post, comb, output, n, nt);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_rope(const float * input, float * output, size_t n, uint32_t nt,
                 const int64_t * positions, const RopeParams & params,
                 cudaStream_t stream) {
    if (input == nullptr || output == nullptr || positions == nullptr || nt == 0 ||
        params.dimension_count == 0 || params.offset + params.dimension_count > n) return false;
    if (input != output &&
        cudaMemcpyAsync(output, input, n * nt * sizeof(float), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) return false;
    const unsigned int pairs = params.dimension_count / 2;
    const dim3 grid(nt, (pairs + 31) / 32);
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
    const unsigned int pairs = params.dimension_count / 2;
    const dim3 grid(nt, (pairs + 31) / 32);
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
    const unsigned int pairs = params.dimension_count / 2;
    const dim3 grid(nt, heads, (pairs + 31) / 32);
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
    const unsigned int pairs = params.dimension_count / 2;
    const dim3 grid(nt, heads, (pairs + 31) / 32);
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
    const size_t block_stride = weight.row_bytes / (n_input / traits.block_size);
    if (specialized) {
        const unsigned int warp_grid = static_cast<unsigned int>((n_output + 15) / 16);
        if (type == quant::QuantType::BF16) {
            gemv_bf16_warp<<<warp_grid, 512, 0, stream>>>(
                weight.data, weight.row_bytes, input, output, n_input, n_output, nt);
        } else if (type == quant::QuantType::F32 && n_input % 4 == 0 &&
                   weight.row_bytes % (4 * sizeof(float)) == 0 &&
                   (reinterpret_cast<uintptr_t>(weight.data) & 15u) == 0u &&
                   (reinterpret_cast<uintptr_t>(input) & 15u) == 0u) {
            gemv_f32_warp<<<warp_grid, 512, 0, stream>>>(
                weight.data, weight.row_bytes, input, output, n_input, n_output, nt);
        } else {
            gemv_kernel<<<static_cast<unsigned int>(grid_size), 256, 0, stream>>>(
                weight.data, weight.row_bytes, input, output, n_input, n_output, nt,
                traits.block_size, block_stride, type);
        }
    } else {
        gemv_kernel<<<static_cast<unsigned int>(grid_size), 256, 0, stream>>>(
            weight.data, weight.row_bytes, input, output, n_input, n_output, nt,
            traits.block_size, block_stride, type);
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
    const size_t block_stride = weight.row_bytes / (n_input / traits.block_size);
    if (specialized) {
        // T7: Q6_K / Q5_K / Q8_0 の dense MMVQ パス（自己完結移植）。
        // 失敗した場合は従来の warp-per-row カーネルへフォールバックする。
        if (nt <= 8 && mmvq_dense_enabled_for(type) &&
            (type == quant::QuantType::Q6_K || type == quant::QuantType::Q5_K ||
             type == quant::QuantType::Q8_0)) {
            bool launched = false;
            switch (type) {
                case quant::QuantType::Q6_K:
                    launched = ds41::mmvq_dense::launch_mmvq_typed<quant::QuantType::Q6_K>(
                        weight.data, weight.row_bytes, quantized_input, output,
                        n_input, n_output, nt, stream);
                    break;
                case quant::QuantType::Q5_K:
                    launched = ds41::mmvq_dense::launch_mmvq_typed<quant::QuantType::Q5_K>(
                        weight.data, weight.row_bytes, quantized_input, output,
                        n_input, n_output, nt, stream);
                    break;
                case quant::QuantType::Q8_0:
                    launched = ds41::mmvq_dense::launch_mmvq_typed<quant::QuantType::Q8_0>(
                        weight.data, weight.row_bytes, quantized_input, output,
                        n_input, n_output, nt, stream);
                    break;
                default:
                    break;
            }
            if (launched) return true;
            // MMVQ 不適合な場合は従来経路へフォールバック
        }
        const unsigned int warp_grid = static_cast<unsigned int>((n_output + 15) / 16);
        DS41_WARP_Q81_DISPATCH(warp_grid, weight.data, weight.row_bytes, quantized_input,
                               output, n_input, n_output, nt);
    } else {
        gemv_q8_1_kernel<<<static_cast<unsigned int>(grid_size), 256, 0, stream>>>(
            weight.data, weight.row_bytes, quantized_input, output, n_input, n_output,
            nt, traits.block_size, block_stride, type);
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
    const size_t block_stride = weight.row_bytes / (n_input / 256);
    if (specialized) {
        const unsigned int warp_grid = static_cast<unsigned int>((n_output + 15) / 16);
        DS41_WARP_Q8K_DISPATCH(warp_grid, weight.data, weight.row_bytes, quantized_input,
                               output, n_input, n_output, nt);
    } else {
        gemv_q8_K_kernel<<<static_cast<unsigned int>(grid_size), 256, 0, stream>>>(
            weight.data, weight.row_bytes, quantized_input, output, n_input, n_output,
            nt, block_stride, type);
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


// 圧縮 IQ4_NL ブロックを GPU から直接デコードして浮動小数点 row を作る。
// ホスト上での同期コピーを排除し、H2D 転送量を (24 * 8 * 18B = 3.4KB) に
// 圧縮するための GPU 側デコード。数値はホストの dequant と同一（half_to_float
// と kvalues_iq4nl による乗算は GPU カーネルで同じ手順）。
__global__ void engram_dequant_kernel(const uint8_t * blk, float * out,
                                      int rows, int dim) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int blocks = dim >> 5;
    const int b = threadIdx.x >> 5;
    const int off = threadIdx.x & 31;
    if (b >= blocks) return;
    const auto * src = reinterpret_cast<const quant::block_iq4_nl *>(
        blk + static_cast<size_t>(row) * blocks * sizeof(quant::block_iq4_nl));
    const auto & block = src[b];
    const float d = half_to_float(block.d);
    const int i = off < 16 ? off : off - 16;
    const uint8_t nibble = off < 16 ? (block.qs[i] & 0x0f) : (block.qs[i] >> 4);
    out[static_cast<size_t>(row) * dim + threadIdx.x] = d * __ldg(d_kvalues_iq4nl + nibble);
}

bool launch_engram_dequant(const uint8_t * compressed, float * out, size_t rows,
                           size_t dim, cudaStream_t stream) {
    if (compressed == nullptr || out == nullptr || rows == 0 || dim == 0 ||
        dim % 32 != 0 || dim > 256) return false;
    (void) cudaGetLastError();  // 古い sticky エラー（初回 peer 有効化）を消去し、
                               // この起動由来のエラーだけを検出する
    engram_dequant_kernel<<<static_cast<unsigned int>(rows), static_cast<unsigned int>(dim),
                            0, stream>>>(compressed, out, static_cast<int>(rows),
                                         static_cast<int>(dim));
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

bool launch_candidate_blocks(const float * score, const int64_t * positions,
                             uint32_t ratio, uint32_t cells,
                             uint32_t block_size, uint32_t top_blocks,
                             int32_t * ids, uint8_t * mask, uint32_t nt,
                             cudaStream_t stream) {
    if (score == nullptr || positions == nullptr || ids == nullptr || mask == nullptr ||
        block_size == 0 || top_blocks == 0 || top_blocks > 2048 || nt == 0) return false;
    candidate_blocks_kernel<<<nt, 1, 0, stream>>>(score, positions, ratio, cells,
                                                  block_size, top_blocks, ids, mask, nt);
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
#if defined(DS41_FA_WARP) && DS41_FA_WARP
    flash_attention_kernel_warp<<<grid, 512, 0, stream>>>(q, k, mask, sinks, output,
                                                          n_heads, n_kv, nt);
#else
    flash_attention_kernel<<<grid, 256, 0, stream>>>(q, k, mask, sinks, output,
                                                     n_heads, n_kv, nt);
#endif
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
    router_top6_kernel<<<nt, 256, 0, stream>>>(logits, bias, probs, ids, weights, nt);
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
    const unsigned int pairs = params.dimension_count / 2;
    const dim3 grid(nt, heads, (pairs + 31) / 32);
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
                           float * moe_act, quant::block_q8_K * moe_act_q8k,
                           uint32_t nt, int rank, cudaStream_t stream,
                           cudaEvent_t * sub_events) {
    if (d_top_ids == nullptr || d_top_weights == nullptr || d_hidden == nullptr ||
        d_q8k == nullptr || d_table == nullptr || d_moe_partial == nullptr ||
        moe_act == nullptr || moe_act_q8k == nullptr || nt == 0) return false;
    if (rank != 0 && rank != 1) return false;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || !ensure_tables(device)) return false;

    // 呼び出し側が用意した作業領域だけを使う。device malloc / memset はしない。
    // moe_act      : nt * 6 * 2304 float
    // moe_act_q8k  : nt * 6 * 9 block_q8_K
    constexpr unsigned int kWarps = 32;
    const unsigned int emb_tiles =
        static_cast<unsigned int>((kEmbeddingDim + kWarps - 1) / kWarps);
    const unsigned int act_blocks = static_cast<unsigned int>(kExpertFfnDim / 256);
    const unsigned int slots = static_cast<unsigned int>(nt) * kMoeSlotCount;

    // ① gate+up GEMV + SwiGLU -> moe_act (スロット単位)
    //   1 ブロック (8 warp) は 1 スロット = 同一 token の入力を 1 回だけ stage する。
    const unsigned int moe_smem_gate =
        static_cast<unsigned int>((kEmbeddingDim / 256) * sizeof(quant::block_q8_K));
    const dim3 gate_grid((kExpertFfnDim + kWarps - 1) / kWarps, slots);
    moe_gate_up_swiglu_kernel<<<gate_grid, kWarps * 32, moe_smem_gate, stream>>>(
        d_top_ids, d_table, rank, d_q8k, moe_act, nt);
    if (sub_events != nullptr) cudaEventRecord(sub_events[0], stream);
    // ② moe_act -> moe_act_q8k (所有スロットのみ)
    const dim3 quant_grid(act_blocks, slots);
    moe_quantize_q8k_kernel<<<quant_grid, 256, 0, stream>>>(
        d_top_ids, d_table, rank, moe_act, moe_act_q8k, nt);
    if (sub_events != nullptr) cudaEventRecord(sub_events[1], stream);
    // ③ down GEMV を k=0..5 の固定順で d_moe_partial へ加算（smem ステージングなし）
    const unsigned int moe_smem_down = 0;
    const dim3 down_grid(nt, emb_tiles);
    moe_down_accumulate_kernel<<<down_grid, kWarps * 32, moe_smem_down, stream>>>(
        d_top_ids, d_top_weights, d_table, rank, moe_act_q8k, d_moe_partial, nt);
    if (sub_events != nullptr) cudaEventRecord(sub_events[2], stream);

    return cudaGetLastError() == cudaSuccess;
}

} // namespace ds41
