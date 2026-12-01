#pragma once

#include <cuda_runtime_api.h>
#include <cuda_fp16.h>

#include <array>
#include <cstddef>
#include <cstdint>

namespace ds41 {

struct Dsv4KvConfig {
    uint32_t max_seq_len = 204800;
};

struct Dsv4KvLayout {
    uint32_t raw_cells = 0;
    uint32_t csa_cells = 0;
    uint32_t hca_cells = 0;
    size_t k_bytes = 0;
    size_t state_bytes = 0;
    size_t total_bytes = 0;
    std::array<size_t, 40> raw_offsets{};
    std::array<size_t, 3> csa_offsets{};
    std::array<size_t, 3> csa_state_kv_offsets{};
    std::array<size_t, 3> csa_state_score_offsets{};
    size_t hca_offset = 0;
    size_t hca_state_kv_offset = 0;
    size_t hca_state_score_offset = 0;
};

Dsv4KvLayout kv_layout(const Dsv4KvConfig & config);
bool is_csa_owner(uint32_t layer);
bool is_hca_owner(uint32_t layer);

class Dsv4KvCache {
public:
    Dsv4KvCache() = default;
    ~Dsv4KvCache();
    Dsv4KvCache(const Dsv4KvCache &) = delete;
    Dsv4KvCache & operator=(const Dsv4KvCache &) = delete;

    bool initialize(int rank, const Dsv4KvConfig & config);
    bool clear();
    size_t bytes() const { return layout_.total_bytes; }
    cudaStream_t stream() const { return stream_; }

    __half * raw_k(uint32_t layer);
    __half * csa_k(uint32_t owner);
    __half * hca_k();
    float * csa_state_kv(uint32_t owner);
    float * csa_state_score(uint32_t owner);
    float * hca_state_kv();
    float * hca_state_score();

private:
    int rank_ = -1;
    Dsv4KvLayout layout_{};
    uint8_t * storage_ = nullptr;
    cudaStream_t stream_ = nullptr;
};

} // namespace ds41
