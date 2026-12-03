#pragma once

#include "quant_types.hpp"

#include <atomic>
#include <cstddef>
#include <memory>
#include <vector>

namespace ds41::cpu {

void quantize_q8_k(const float * input, quant::block_q8_K * output, size_t blocks);

float dot_iq1_s(const uint8_t * weights, const quant::block_q8_K * input, size_t blocks);
float dot_iq1_m(const uint8_t * weights, const quant::block_q8_K * input, size_t blocks);
float dot_iq2_xxs(const uint8_t * weights, const quant::block_q8_K * input, size_t blocks);
float dot_iq2_xs(const uint8_t * weights, const quant::block_q8_K * input, size_t blocks);
float dot_iq2_s(const uint8_t * weights, const quant::block_q8_K * input, size_t blocks);

void dot_iq2_xxs_dual_1(const uint8_t * gate, const uint8_t * up,
                        const quant::block_q8_K * input, size_t blocks,
                        float * gate_out, float * up_out);
void dot_iq2_xs_dual_1(const uint8_t * gate, const uint8_t * up,
                       const quant::block_q8_K * input, size_t blocks,
                       float * gate_out, float * up_out);
void dot_iq2_s_dual_1(const uint8_t * gate, const uint8_t * up,
                      const quant::block_q8_K * input, size_t blocks,
                      float * gate_out, float * up_out);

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

struct CpuPoolTiming {
    // 計時が有効な場合に累積する値。エンジンが取得する。
    int64_t gate_ns = 0;          // gate/up + SwiGLU（全ワーカー合算）
    int64_t mid_ns = 0;           // mid 量子化（全ワーカー合算）
    int64_t down_ns = 0;          // down（全ワーカー合算）
    int64_t first_claim_ns = 0;   // 直近バッチ: 投入 → 最初のワーカー取得（ns）
};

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
    // 従来の 2 段階投入（phase 0 / phase 1）用。後方互換のため残す。
    void submit(const CpuMoeRequest & request);
    // エキスパート全体（gate/up + SwiGLU → quantize → down）を 1 回の呼び出しで
    // 非同期に完走させる。各要素は row_begin=row_end=0, phase=0 のフル指定で、
    // activation / mid / output / gate_rows / down_rows が有効であること。
    // 完了は wait_idle() で判定する。k=0..5 の加算は呼び出し側（エンジン）が行う。
    void submit_full_experts(const std::vector<CpuMoeRequest> & experts);
    bool wait_idle();
    void stop();

    // 計時は既定で無効。有効にすると run_gate/量子化/run_down の所要時間を累積する。
    void set_timing_enabled(bool enabled);
    void reset_timing();
    CpuPoolTiming timing() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ds41::cpu

namespace ds41 {
using cpu::CpuMoePool;
using cpu::CpuMoeRequest;
} // namespace ds41
