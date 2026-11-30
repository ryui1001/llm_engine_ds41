#pragma once

#include "model_weights.hpp"

#include <cuda_runtime_api.h>
#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>

namespace ds41 {

struct RopeParams {
    uint32_t dimension_count = 64;
    uint32_t offset = 448;
    float freq_base = 10000.0f;
    float freq_scale = 1.0f;
    float ext_factor = 0.0f;
    float attn_factor = 1.0f;
    float beta_fast = 0.0f;
    float beta_slow = 0.0f;
    uint32_t n_ctx_orig = 0;
};

bool initialize_decode_kernels(int rank);

bool launch_rms_norm(const float * input, const float * weight, float * output,
                     size_t n, uint32_t nt, float eps, cudaStream_t stream);
bool launch_hc_mixes(const float * input, const DeviceTensor & weight,
                     const float * scale, const float * base, float * mixes,
                     uint32_t nt, cudaStream_t stream);
bool launch_hc_sinkhorn(const float * mixes, const float * scale,
                        const float * base, float * comb, uint32_t nt,
                        float eps, cudaStream_t stream);
bool launch_hc_pre(const float * input, const float * pre, float * output,
                   size_t n, uint32_t nt, cudaStream_t stream);
bool launch_hc_post(const float * current, const float * residual,
                    const float * post, const float * comb, float * output,
                    size_t n, uint32_t nt, cudaStream_t stream);
bool launch_rope(const float * input, float * output, size_t n, uint32_t nt,
                 const int64_t * positions, const RopeParams & params,
                 cudaStream_t stream);
bool launch_derope(const float * input, float * output, size_t n, uint32_t nt,
                   const int64_t * positions, const RopeParams & params,
                   cudaStream_t stream);
bool launch_q2_swiglu(const float * gate, const float * up, float * output,
                      size_t count, cudaStream_t stream);
bool launch_gemv(const DeviceTensor & weight, const float * input, float * output,
                 uint32_t nt, cudaStream_t stream);

bool launch_cpu_dispatch(uint64_t * request_sequence, uint64_t sequence,
                         cudaStream_t stream);
bool launch_cpu_combine(const uint64_t * done_sequence, uint64_t sequence,
                        int32_t * timeout_flag, uint64_t timeout_cycles,
                        cudaStream_t stream);

bool launch_engram_gather(const uint8_t * table, const int32_t * ids,
                          float * host_rows, size_t rows, size_t dim,
                          float * device_rows, cudaStream_t stream);
bool launch_indexer_score(const float * iq, const __half * ik,
                          const float * iw, const float * mask,
                          float * score, size_t n_comp, uint32_t nt,
                          cudaStream_t stream);
bool launch_candidate_blocks(const float * score, uint32_t n_visible,
                             uint32_t block_size, uint32_t top_blocks,
                             int32_t * ids, uint8_t * mask, uint32_t nt,
                             cudaStream_t stream);
bool launch_topk_rows(const float * score, const uint8_t * candidate_mask,
                      uint32_t n_visible, uint32_t k, int32_t * ids,
                      uint32_t nt, cudaStream_t stream);
bool launch_gather_compressed_k(const __half * cache, const int32_t * ids,
                                float * output, size_t n_comp, uint32_t nt,
                                uint32_t k, cudaStream_t stream);
bool launch_flash_attention(const float * q, const __half * k,
                            const float * mask, const float * sinks,
                            float * output, uint32_t n_heads, uint32_t n_kv,
                            uint32_t nt, cudaStream_t stream);

bool launch_token_embedding(const DeviceTensor & first, const DeviceTensor & second,
                            const uint32_t * tokens, float * output,
                            uint32_t nt, cudaStream_t stream);
bool launch_hc_activation(const float * mixes, const float * scale,
                          const float * base, float * pre, float * post,
                          uint32_t nt, cudaStream_t stream);
bool launch_router_top6(const float * logits, const float * bias, float * probs,
                        int32_t * ids, float * weights, uint32_t nt,
                        cudaStream_t stream);
bool launch_accumulate_weighted(const float * values, const float * weights,
                                float * output, size_t n, uint32_t nt,
                                cudaStream_t stream);
bool launch_write_raw_k(const float * values, __half * cache,
                        const int64_t * positions, uint32_t nt,
                        cudaStream_t stream);
bool launch_gather_raw_k(const __half * cache, const int64_t * positions,
                         __half * output, float * mask, uint32_t nt,
                         uint32_t cells, cudaStream_t stream);

} // namespace ds41
