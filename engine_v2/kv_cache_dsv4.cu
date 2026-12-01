#include "kv_cache_dsv4.hpp"

#include <algorithm>
#include <limits>

namespace ds41 {
namespace {

constexpr std::array<uint32_t, 3> kCsaOwners = {2, 8, 14};
constexpr uint32_t kHcaOwner = 20;
constexpr size_t kAlignment = 256;

size_t align_up(size_t value) {
    return (value + kAlignment - 1) / kAlignment * kAlignment;
}

size_t owner_index(uint32_t layer) {
    for (size_t i = 0; i < kCsaOwners.size(); ++i) {
        if (kCsaOwners[i] == layer) {
            return i;
        }
    }
    return kCsaOwners.size();
}

} // namespace

Dsv4KvLayout kv_layout(const Dsv4KvConfig & config) {
    Dsv4KvLayout layout;
    if (config.max_seq_len == 0) {
        return layout;
    }
    layout.raw_cells = 256;
    layout.csa_cells = align_up((static_cast<size_t>(config.max_seq_len) + 1) / 2);
    layout.hca_cells = align_up(config.max_seq_len);

    size_t offset = 0;
    const size_t raw_layer_bytes = static_cast<size_t>(layout.raw_cells) * 512 * sizeof(__half);
    for (size_t layer = 0; layer < layout.raw_offsets.size(); ++layer) {
        layout.raw_offsets[layer] = offset;
        offset += raw_layer_bytes;
    }
    const size_t csa_owner_bytes = static_cast<size_t>(layout.csa_cells) * 640 * sizeof(__half);
    for (size_t i = 0; i < layout.csa_offsets.size(); ++i) {
        layout.csa_offsets[i] = offset;
        offset += csa_owner_bytes;
    }
    const size_t hca_bytes = static_cast<size_t>(layout.hca_cells) * 640 * sizeof(__half);
    layout.hca_offset = offset;
    offset += hca_bytes;
    layout.k_bytes = offset;

    const size_t csa_state_layer_bytes = 2 * 512 * sizeof(float);
    for (size_t i = 0; i < kCsaOwners.size(); ++i) {
        layout.csa_state_kv_offsets[i] = offset;
        offset += csa_state_layer_bytes;
        layout.csa_state_score_offsets[i] = offset;
        offset += csa_state_layer_bytes;
    }
    const size_t hca_state_layer_bytes = 512 * sizeof(float);
    layout.hca_state_kv_offset = offset;
    offset += hca_state_layer_bytes;
    layout.hca_state_score_offset = offset;
    offset += hca_state_layer_bytes;
    layout.state_bytes = offset - layout.k_bytes;
    layout.total_bytes = offset;
    return layout;
}

bool is_csa_owner(uint32_t layer) {
    return owner_index(layer) < kCsaOwners.size();
}

bool is_hca_owner(uint32_t layer) {
    return layer == kHcaOwner;
}

Dsv4KvCache::~Dsv4KvCache() {
    if (storage_ != nullptr) {
        cudaSetDevice(rank_);
        cudaFree(storage_);
        storage_ = nullptr;
    }
    if (stream_ != nullptr) {
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
}

bool Dsv4KvCache::initialize(int rank, const Dsv4KvConfig & config) {
    if ((rank != 0 && rank != 1) || storage_ != nullptr ||
        config.max_seq_len == 0 || config.max_seq_len > 204800) {
        return false;
    }
    layout_ = kv_layout(config);
    if (layout_.total_bytes == 0 || cudaSetDevice(rank) != cudaSuccess ||
        cudaStreamCreate(&stream_) != cudaSuccess ||
        cudaMalloc(&storage_, layout_.total_bytes) != cudaSuccess) {
        return false;
    }
    rank_ = rank;
    if (cudaMemsetAsync(storage_, 0, layout_.total_bytes, stream_) != cudaSuccess ||
        cudaStreamSynchronize(stream_) != cudaSuccess) {
        return false;
    }
    return true;
}

bool Dsv4KvCache::clear() {
    if (storage_ == nullptr || stream_ == nullptr) return false;
    if (cudaSetDevice(rank_) != cudaSuccess) return false;
    if (cudaMemsetAsync(storage_, 0, layout_.total_bytes, stream_) != cudaSuccess) return false;
    return cudaStreamSynchronize(stream_) == cudaSuccess;
}

__half * Dsv4KvCache::raw_k(uint32_t layer) {
    return layer < layout_.raw_offsets.size() && storage_ != nullptr
        ? reinterpret_cast<__half *>(storage_ + layout_.raw_offsets[layer]) : nullptr;
}

__half * Dsv4KvCache::csa_k(uint32_t owner) {
    const size_t index = owner_index(owner);
    return index < layout_.csa_offsets.size() && storage_ != nullptr
        ? reinterpret_cast<__half *>(storage_ + layout_.csa_offsets[index]) : nullptr;
}

__half * Dsv4KvCache::hca_k() {
    return storage_ != nullptr ? reinterpret_cast<__half *>(storage_ + layout_.hca_offset) : nullptr;
}

float * Dsv4KvCache::csa_state_kv(uint32_t owner) {
    const size_t index = owner_index(owner);
    return index < layout_.csa_state_kv_offsets.size() && storage_ != nullptr
        ? reinterpret_cast<float *>(storage_ + layout_.csa_state_kv_offsets[index]) : nullptr;
}

float * Dsv4KvCache::csa_state_score(uint32_t owner) {
    const size_t index = owner_index(owner);
    return index < layout_.csa_state_score_offsets.size() && storage_ != nullptr
        ? reinterpret_cast<float *>(storage_ + layout_.csa_state_score_offsets[index]) : nullptr;
}

float * Dsv4KvCache::hca_state_kv() {
    return storage_ != nullptr
        ? reinterpret_cast<float *>(storage_ + layout_.hca_state_kv_offset) : nullptr;
}

float * Dsv4KvCache::hca_state_score() {
    return storage_ != nullptr
        ? reinterpret_cast<float *>(storage_ + layout_.hca_state_score_offset) : nullptr;
}

} // namespace ds41
