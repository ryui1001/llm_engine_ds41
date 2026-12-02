#pragma once

#include "gguf_loader.hpp"
#include "model_weights.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ds41 {

struct DecodeOptions {
    size_t max_seq_len = 204800;
    // 選択 KV ID のエクスポート（厳密検証テスト用・opt-in）。有効時は forward 後に
    // rank 0 の topk_cache を result.selected_kv_ids へコピーする（実行は同期後）。
    bool export_selected = false;
    // GPU のみの構成（enable_cpu_moe=false かつ V2_HOST_MOE 未設定）では、
    // token embedding → 40 層 → 出力ヘッドを 1 つの CUDA Graph にまとめて
    // キャプチャ／再実行する。CPU MoE 有効時・ホスト MoE 時・profile 有効時・
    // ダンプ/注入時は従来どおり（出力ヘッド単体のグラフのみ）になる。
    bool use_graph = true;
    bool enable_cpu_moe = true;
    uint32_t cpu_threads = 32;
    bool profile = false;
};

enum class ProfileSection : size_t {
    EMB = 0,
    ENG,
    HC,
    QKV,
    COMP,
    FA,
    WO,
    AR1,
    MOE_GPU_GEMV,
    MOE_GPU_TOP6,
    MOE_GPU_HIDEQ,
    MOE_GPU_GATE_UP,
    MOE_GPU_MID_Q,
    MOE_GPU_DOWN,
    MOE_CPU,
    SHEXP,
    AR2,
    OUT,
    MOE_CPU_EXPOSURE,
    COUNT
};

constexpr size_t kProfileSectionCount = static_cast<size_t>(ProfileSection::COUNT);
extern const char * const kProfileSectionNames[kProfileSectionCount];

struct ProfileData {
    std::array<double, kProfileSectionCount> gpu0{};
    std::array<double, kProfileSectionCount> gpu1{};
    uint64_t tokens = 0;
    uint64_t overflow = 0;
};

struct DecodeResult {
    std::vector<uint32_t> token_ids;
    std::vector<float> logits;
    double forward_ms = 0.0;
    // export_selected が有効な場合のみ: [layer] -> 平坦配列（slot * nt + token）。
    // 未使用の層（layer<2 は indexer 未実行）は空配列。
    std::vector<std::vector<int32_t>> selected_kv_ids;
};

class DecodeEngine {
public:
    DecodeEngine();
    ~DecodeEngine();
    DecodeEngine(const DecodeEngine &) = delete;
    DecodeEngine & operator=(const DecodeEngine &) = delete;

    bool initialize(const GgufLoader & loader, const ModelWeights & weights,
                    const DecodeOptions & options);
    bool forward(const std::vector<uint32_t> & tokens, uint32_t position,
                 DecodeResult & result);
    bool reset_sequence();
    const ProfileData & profile() const;
    bool reset_profile();
    const std::string & error() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ds41
