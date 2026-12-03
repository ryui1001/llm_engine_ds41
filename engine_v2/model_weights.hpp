#pragma once

#include "gguf_loader.hpp"
#include "placement.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace ds41 {

constexpr uint32_t kGlobalLayer = std::numeric_limits<uint32_t>::max();

enum class ExpertLocation {
    Cpu,
    Gpu0,
    Gpu1,
};

struct ExpertRef {
    const uint8_t * host_gate = nullptr;
    const uint8_t * host_up = nullptr;
    const uint8_t * host_down = nullptr;
    uint8_t * device_gate = nullptr;
    uint8_t * device_up = nullptr;
    uint8_t * device_down = nullptr;
    ExpertLocation location = ExpertLocation::Cpu;
    uint32_t slot = 0;
};

struct DeviceTensor {
    const TensorInfo * source = nullptr;
    uint8_t * data = nullptr;
    std::array<int64_t, 4> ne = {1, 1, 1, 1};
    size_t row_bytes = 0;
    size_t nbytes = 0;
    uint32_t rank = 0;
};

struct LoadOptions {
    size_t kv_bytes = 645ULL * 1024 * 1024;
    size_t workspace_bytes = 320ULL * 1024 * 1024;
    size_t safety_bytes = 1536ULL * 1024 * 1024;
    uint64_t ram_guard_bytes = 16ULL * 1024 * 1024 * 1024;
    std::string placement_json;
    // ホット優先配置（routing ログから頻度降順順序を生成）。
    // 既定では logs/routing_train_mixed.json を使用。無効化するには
    // hot_placement_enabled = false（または環境変数 V2_HOT_PLACEMENT=0）。
    // パス切替は hot_placement_json（または V2_HOT_PLACEMENT_PATH）。
    std::string hot_placement_json;
    bool hot_round_robin = true;  // GPU0/GPU1 へ交互配分（V2_HOT_ROUND_ROBIN=0 で無効）
    bool hot_placement_enabled = true;
    bool apply_huge_pages = true;
};

struct LoadStats {
    double load_seconds = 0.0;
    double fixed_seconds = 0.0;
    double expert_seconds = 0.0;
    std::array<uint32_t, 2> resident_counts = {0, 0};
    std::array<size_t, 2> free_bytes = {0, 0};
    std::array<size_t, 2> fixed_bytes = {0, 0};
    std::array<size_t, 2> mirror_bytes = {0, 0};
    std::array<size_t, 2> expert_bytes = {0, 0};
    size_t mem_available_bytes = 0;
    size_t min_mem_available_bytes = 0;
    uint64_t missing_expert_refs = 0;
};

class ModelWeights {
public:
    ModelWeights() = default;
    ~ModelWeights();
    ModelWeights(const ModelWeights &) = delete;
    ModelWeights & operator=(const ModelWeights &) = delete;

    bool load(const GgufLoader & loader, const LoadOptions & options);
    const std::string & error() const { return error_; }

    const ExpertRef & expert(uint32_t layer, uint32_t id) const;
    const DeviceTensor * fixed_tensor(uint32_t layer, uint32_t rank,
                                      const std::string & name) const;
    const DeviceTensor * global_tensor(uint32_t rank, const std::string & name) const;
    const TensorInfo * cpu_tensor(const std::string & name) const;

    std::array<size_t, 2> free_bytes() const;
    std::array<uint32_t, 2> resident_counts() const { return stats_.resident_counts; }
    const LoadStats & stats() const { return stats_; }

private:
    void release();
    bool check_ram_guard(uint64_t minimum, size_t & available);

    std::array<void *, 2> fixed_arena_ = {nullptr, nullptr};
    void * mirror_arena_ = nullptr;  // GPU0 ローカルのホット固定重み複製
    std::array<void *, 2> expert_arena_ = {nullptr, nullptr};
    std::array<std::vector<ExpertRef>, kLayerCount> experts_;
    std::map<std::string, std::array<DeviceTensor, 2>> fixed_;
    std::map<std::string, const TensorInfo *> cpu_;
    LoadStats stats_;
    mutable std::mutex ram_mutex_;
    std::string error_;
};

} // namespace ds41
