#pragma once

#include "model_weights.hpp"

#include <cuda_runtime_api.h>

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

} // namespace ds41
