#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ds41 {

constexpr size_t kLayerCount = 40;
constexpr uint32_t kExpertCount = 384;

struct PlacementPlan {
    std::array<std::vector<uint32_t>, kLayerCount> hot_order;
    std::array<std::vector<uint32_t>, kLayerCount> gpu0;
    std::array<std::vector<uint32_t>, kLayerCount> gpu1;
};

PlacementPlan load_placement_json(const std::string & path);
void assign_placement(PlacementPlan & plan, uint32_t gpu0_count, uint32_t gpu1_count);

struct CapacityInput {
    std::array<size_t, 2> free_bytes = {0, 0};
    std::array<size_t, 2> fixed_bytes = {0, 0};
    // free_bytes を取得した後に確保する追加の固定重み（GPU0 のホットミラー）。
    // 既定値 0 なので既存の呼び出し・単体テストの挙動は変わらない。
    std::array<size_t, 2> mirror_bytes = {0, 0};
    std::array<size_t, 2> reserve_bytes = {0, 0};
    size_t expert_bytes = 0;
};

struct CapacityResult {
    std::array<uint32_t, 2> counts = {0, 0};
};

CapacityResult compute_capacities(const CapacityInput & input);

} // namespace ds41
