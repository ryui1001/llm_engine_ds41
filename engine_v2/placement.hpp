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
// 学習ログ（layer ごとのエキスパート頻度カウント）からホット順序を生成する。
// 順位は頻度降順・同点は ID 昇順（scripts/ds41_profile_experts.py の並びと一致）。
// ファイルは 40 層すべてを 384 個 ID 分持つことを要する。
PlacementPlan load_hot_routing_json(const std::string & path);
// 静的配置: ホット順位 0→GPU0, 1→GPU1, ...（交互）。各 GPU 上限に達した後は
// 残り枠へ配分し、超過分は CPU。空のホット順序では ID 昇順にフォールバックする。
void assign_placement(PlacementPlan & plan, uint32_t gpu0_count, uint32_t gpu1_count);
// ラウンドロビン配置: 順位 0→GPU0, 2→GPU0, .../順位 1→GPU1, 3→GPU1, ...（各 GPU の上限に達した後は残り枠へ配分）。
void assign_placement_round_robin(PlacementPlan & plan, uint32_t gpu0_count, uint32_t gpu1_count);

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
