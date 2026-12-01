#include "cpu_moe_avx2.hpp"

#include <immintrin.h>

#include <algorithm>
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

DS41_AVX2 __m128i signed_grid(uint64_t grid_value, uint8_t signs) {
    const __m128i grid = _mm_cvtsi64_si128(static_cast<long long>(grid_value));
    const __m128i masks = _mm_loadl_epi64(
        reinterpret_cast<const __m128i *>(quant::kmask_iq2xs));
    const __m128i sign_bits = _mm_set1_epi8(static_cast<char>(signs));
    const __m128i sign_mask = _mm_cmpeq_epi8(_mm_and_si128(sign_bits, masks), masks);
    return _mm_sub_epi8(_mm_xor_si128(grid, sign_mask), sign_mask);
}

DS41_AVX2 void dequant_iq1_s(const quant::block_iq1_s & block, float * output) {
    const float d = half_to_float(block.d);
    for (size_t ib = 0; ib < 8; ++ib) {
        const uint16_t qh = block.qh[ib];
        const int scale = 2 * ((qh >> 12) & 7) + 1;
        const float delta = (qh & 0x8000) ? -quant::kIq1Delta : quant::kIq1Delta;
        for (size_t l = 0; l < 4; ++l) {
            const uint32_t index = block.qs[4 * ib + l] | (((qh >> (3 * l)) & 7u) << 8);
            const __m128i packed = _mm_cvtsi64_si128(static_cast<long long>(quant::iq1s_grid[index]));
            const __m256 values = _mm256_add_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(packed)), _mm256_set1_ps(delta));
            _mm256_storeu_ps(output + ib * 32 + l * 8,
                             _mm256_mul_ps(values, _mm256_set1_ps(d * scale)));
        }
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
            const __m128i packed = _mm_cvtsi64_si128(static_cast<long long>(quant::iq1s_grid[index]));
            const __m256 values = _mm256_add_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(packed)), _mm256_set1_ps(delta));
            _mm256_storeu_ps(output + 16 * g + 8 * p,
                             _mm256_mul_ps(values, _mm256_set1_ps(d * scale)));
        }
    }
}

DS41_AVX2 void dequant_iq2_xxs(const quant::block_iq2_xxs & block, float * output) {
    const float d = half_to_float(block.d);
    for (size_t ib = 0; ib < 8; ++ib) {
        const uint32_t high = static_cast<uint32_t>(block.qs[4 * ib + 2]) |
                              (static_cast<uint32_t>(block.qs[4 * ib + 3]) << 16);
        const float db = d * (0.5f + (high >> 28)) * 0.25f;
        for (size_t l = 0; l < 4; ++l) {
            const uint8_t grid_index = static_cast<uint8_t>(block.qs[4 * ib + l / 2] >>
                                                            (8 * (l % 2)));
            const uint8_t signs = quant::ksigns_iq2xs[(high >> (7 * l)) & 127];
            const __m256 values = _mm256_cvtepi32_ps(
                _mm256_cvtepi8_epi32(signed_grid(quant::iq2xxs_grid[grid_index], signs)));
            _mm256_storeu_ps(output + ib * 32 + l * 8,
                             _mm256_mul_ps(values, _mm256_set1_ps(db)));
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
            const uint8_t signs = quant::ksigns_iq2xs[packed >> 9];
            const __m256 values = _mm256_cvtepi32_ps(
                _mm256_cvtepi8_epi32(signed_grid(quant::iq2xs_grid[packed & 511], signs)));
            _mm256_storeu_ps(output + ib * 32 + l * 8,
                             _mm256_mul_ps(values, _mm256_set1_ps(l < 2 ? db0 : db1)));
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
            const __m256 values = _mm256_cvtepi32_ps(
                _mm256_cvtepi8_epi32(signed_grid(quant::iq2s_grid[index], signs[l])));
            _mm256_storeu_ps(output + ib * 32 + l * 8,
                             _mm256_mul_ps(values, _mm256_set1_ps(l < 2 ? db0 : db1)));
        }
        qs += 4;
        signs += 4;
    }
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

struct CpuMoePool::Impl {
    std::mutex mutex;
    std::condition_variable work_cv;
    std::condition_variable done_cv;
    std::deque<CpuMoeRequest> queue;
    std::vector<std::thread> workers;
    std::atomic<bool> stop{false};
    std::atomic<size_t> pending{0};
    bool failed = false;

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
        const size_t gate_stride = request.input_blocks * quant::block_bytes(request.gate_type);
        const size_t up_stride = request.input_blocks * quant::block_bytes(request.up_type);
        for (size_t row = (!chunked || request.phase == 0) ? begin : end; row < end; ++row) {
            const float gate = dot_by_type(request.gate_type, request.gate + row * gate_stride,
                                           request.input, request.input_blocks);
            const float up = dot_by_type(request.up_type, request.up + row * up_stride,
                                         request.input, request.input_blocks);
            const float clamped_gate = std::min(gate, 10.0f);
            const float clamped_up = std::max(-10.0f, std::min(10.0f, up));
            activation[row] = clamped_gate / (1.0f + std::exp(-clamped_gate)) * clamped_up;
        }
        if (chunked && request.phase == 0) return;
        quantize_q8_k(activation, request.mid, request.mid_blocks);
        const size_t down_stride = request.mid_blocks * quant::block_bytes(request.down_type);
        const size_t down_begin = chunked ? std::min(request.row_begin, request.down_rows) : 0;
        const size_t down_end = chunked ? std::min(request.row_end, request.down_rows)
                                        : request.down_rows;
        for (size_t row = down_begin; row < down_end; ++row) {
            const float value = dot_by_type(request.down_type, request.down + row * down_stride,
                                            request.mid, request.mid_blocks);
            request.output[row] = request.weight * value;
        }
    }

    void worker_main() {
        while (!stop.load(std::memory_order_acquire)) {
            for (size_t spin = 0; spin < 1024 && pending.load(std::memory_order_relaxed) == 0;
                 ++spin) {
                _mm_pause();
            }
            CpuMoeRequest request;
            {
                std::unique_lock<std::mutex> lock(mutex);
                work_cv.wait(lock, [&]() { return stop.load(std::memory_order_acquire) ||
                                                   !queue.empty(); });
                if (stop.load(std::memory_order_acquire)) {
                    return;
                }
                request = std::move(queue.front());
                queue.pop_front();
            }
            process(request);
            // 完了カウントの更新と通知を同じ mutex 下で行う。
            // ロック外での更新では待機側の予測評価と競合し通知を取りこぼせる。
            {
                std::lock_guard<std::mutex> lock(mutex);
                pending.fetch_sub(1, std::memory_order_acq_rel);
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
        impl_->queue.push_back(request);
        impl_->pending.fetch_add(1, std::memory_order_release);
    }
    impl_->work_cv.notify_one();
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
