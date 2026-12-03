// MIT License
//
// Copyright (c) 2026 ggml-org
// This file is a self-contained port of llama.cpp's ggml-cuda/mmvq.cu and
// ggml-cuda/vecdotq.cuh (https://github.com/ggml-org/llama.cpp) for DS41's
// dense MMVQ path (no MoE, no fusion, no ids, no shared expert), sm_86 /
// GENERIC parameter table only. All constants are inline, self-contained,
// and never link libllama/libggml.
//
// Conversion notes:
// - llama.cpp block_q8_1 / block_q6_K / block_q5_K / block_q8_0 layouts are
//   byte-identical to DS41's quant::block_q8_1 / block_q6_K / block_q5_K / block_q8_0.
// - DS41 replaces ggml_cuda_dp4a with __dp4a and ggml_cuda_get_physical_warp_size()
//   with 32.
// - ggml_half2 reinterpretations are replaced by ushort reads + __ushort_as_half
//   so no 4-byte-aligned access is required on DS41's 2-byte-aligned structs.
// - The multi-row/rows_per_block logic is specialized to DS41's fixed output
//   layout (token-major, output[t * n_output + row]) with no padding regions
//   (rows are dense 210-byte blocks with no padding).

#pragma once

#include "quant_types.hpp"

#include <cuda_runtime_api.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <cstddef>

namespace ds41::mmvq_dense {

// ---- ported primitives (vecdotq.cuh) ----
__device__ __forceinline__ int get_int_b2(const void * x, const int & i32) {
    const uint16_t * x16 = (const uint16_t *) x;
    int x32 = x16[2*i32 + 0] << 0;
    x32    |= x16[2*i32 + 1] << 16;
    return x32;
}

__device__ __forceinline__ int get_int_b4(const void * x, const int & i32) {
    return ((const int *) x)[i32]; // assumes at least 4 byte alignment
}

#define MMVQ_VDR_Q6_K 2
#define MMVQ_VDR_Q5_K 2
#define MMVQ_VDR_Q8_0 2
#define MMVQ_QR5_K     2
#define MMVQ_QR6_K     2
#define MMVQ_QR8_0     1
// QI = QK / (4*QR) from ggml-common.h
#define MMVQ_QI5_K (256 / (4 * MMVQ_QR5_K))  // 32
#define MMVQ_QI6_K (256 / (4 * MMVQ_QR6_K))  // 32
#define MMVQ_QI8_0 (32  / (4 * MMVQ_QR8_0))  // 8
#define MMVQ_QI8_1 (32  / (4 * 1))          // 8 (QR8_1 = 1)
#define MMVQ_QK8_1 32

__host__ __device__ constexpr int mmvq_nwarps_generic(int ncols_dst) {
    return ncols_dst <= 4 ? 4 : (ncols_dst <= 8 ? 2 : 1);
}

__host__ __device__ constexpr int mmvq_qk(ds41::quant::QuantType type) {
    switch (type) {
        case ds41::quant::QuantType::Q8_0: return 32;
        default: return 256;
    }
}

__host__ __device__ constexpr int mmvq_qi(ds41::quant::QuantType type) {
    switch (type) {
        case ds41::quant::QuantType::Q8_0: return MMVQ_QI8_0;
        default: return MMVQ_QI6_K;
    }
}

__host__ __device__ constexpr size_t mmvq_block_bytes(ds41::quant::QuantType type) {
    switch (type) {
        case ds41::quant::QuantType::Q8_0: return 34;
        case ds41::quant::QuantType::Q5_K: return 176;
        default: return 210; // Q6_K
    }
}

template <int warp_size>
__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = warp_size / 2; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset, warp_size);
    }
    return v;
}

// low half of the q8_1 delta pair (d @ offset 0, s @ offset 2); the high half
// (s) is unused on this path, mirroring llama.cpp's __low2float(bq8_1->ds).
__device__ __forceinline__ float q81_d(const ds41::quant::block_q8_1 * bq) {
    return __half2float(__ushort_as_half(bq->d));
}

// ---- Q8_0 (vec_dot_q8_0_q8_1) ----
__device__ __forceinline__ float vec_dot_q8_0_q8_1(
    const ds41::quant::block_q8_0 * bq8_0,
    const ds41::quant::block_q8_1 * bq8_1, const int & iqs) {
    int v[MMVQ_VDR_Q8_0];
    int u[MMVQ_VDR_Q8_0];
#pragma unroll
    for (int i = 0; i < MMVQ_VDR_Q8_0; ++i) {
        v[i] = get_int_b2(bq8_0->qs, iqs + i);
        u[i] = get_int_b4(bq8_1->qs, iqs + i);
    }
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < MMVQ_VDR_Q8_0; ++i) {
        sumi = __dp4a(v[i], u[i], sumi);
    }
    return __half2float(__ushort_as_half(bq8_0->d)) * q81_d(bq8_1) * sumi;
}

// ---- Q5_K (vec_dot_q5_K_q8_1) ----
__device__ __forceinline__ float vec_dot_q5_K_q8_1_impl_vmmq(
    const int * __restrict__ vl, const int * __restrict__ vh, const int * __restrict__ u,
    const uint8_t * __restrict__ sc, const uint8_t * __restrict__ m,
    const float dm5_d, const float dm5_m, const float * __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < MMVQ_QR5_K; ++i) {
        const int vl0i = (vl[0] >> (4*i)) & 0x0F0F0F0F;
        const int vl1i = (vl[1] >> (4*i)) & 0x0F0F0F0F;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = __dp4a(v0i, u[2*i+0], __dp4a(v1i, u[2*i+1], 0));
        const int dot2 = __dp4a(0x01010101, u[2*i+0], __dp4a(0x01010101, u[2*i+1], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    return dm5_d * sumf_d - dm5_m * sumf_m;
}

__device__ __forceinline__ float vec_dot_q5_K_q8_1(
    const ds41::quant::block_q5_K * bq5_K,
    const ds41::quant::block_q8_1 * bq8_1, const int & iqs) {
    int vl[2];
    int vh[2];
    int u[2*MMVQ_QR5_K];
    float d8[MMVQ_QR5_K];

    const int bq8_offset = MMVQ_QR5_K * ((iqs/2) / (MMVQ_QI8_1/2));
    const int * ql = (const int *)(bq5_K->qs + 16 * bq8_offset + 4 * ((iqs/2)%4));
    const int * qh = (const int *)(bq5_K->qh + 4 * ((iqs/2)%4));

    vl[0] = ql[0];
    vl[1] = ql[4];

    vh[0] = qh[0] >> bq8_offset;
    vh[1] = qh[4] >> bq8_offset;

    // same as q4_K
    const uint16_t * scales = (const uint16_t *)bq5_K->scales;
    const int j  = bq8_offset/2;
    const int jm = j & 1;

    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];

    const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);

    uint16_t aux[2];
    aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));

    const uint8_t * sc = (const uint8_t *)aux;
    const uint8_t * m  = sc + 2;

#pragma unroll
    for (int i = 0; i < MMVQ_QR5_K; ++i) {
        const ds41::quant::block_q8_1 * bq8i = bq8_1 + bq8_offset + i;
        d8[i] = q81_d(bq8i);

        const int * q8 = (const int *)bq8i->qs + ((iqs/2)%4);
        u[2*i+0] = q8[0];
        u[2*i+1] = q8[4];
    }

    const float dm5_d = __half2float(__ushort_as_half(bq5_K->d));
    const float dm5_m = __half2float(__ushort_as_half(bq5_K->dmin));
    return vec_dot_q5_K_q8_1_impl_vmmq(vl, vh, u, sc, m, dm5_d, dm5_m, d8);
}

// ---- Q6_K (vec_dot_q6_K_q8_1) ----
__device__ __forceinline__ float vec_dot_q6_K_q8_1_impl_mmvq(
    const int * __restrict__ vl, const int * __restrict__ vh, const int * __restrict__ u,
    const int8_t * __restrict__ scales, const float & d, const float * __restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < MMVQ_QR6_K; ++i) {
        const int sc = scales[4*i];
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < MMVQ_VDR_Q6_K; ++j) {
            const int vil = (vl[j] >> (4*i)) & 0x0F0F0F0F;
            const int vih = ((vh[j] >> (4*i)) << 4) & 0x30303030;

            // (vil | vih) - 32 for each byte, the - 32 is done by the second dp4a
            sumi = __dp4a(vil | vih, u[MMVQ_VDR_Q6_K*i + j], sumi);
            sumi = __dp4a((int)0xE0E0E0E0, u[MMVQ_VDR_Q6_K*i + j], sumi);
        }
        sumf += d8[i] * (sumi * sc);
    }
    return d*sumf;
}

__device__ __forceinline__ float vec_dot_q6_K_q8_1(
    const ds41::quant::block_q6_K * bq6_K,
    const ds41::quant::block_q8_1 * bq8_1, const int & iqs) {
    const int bq8_offset = 2 * MMVQ_QR6_K * (iqs / (MMVQ_QI6_K/2)) +
                          (iqs % (MMVQ_QI6_K/2)) / (MMVQ_QI6_K/4);
    const int scale_offset = (MMVQ_QI6_K/4) * (iqs / (MMVQ_QI6_K/2)) +
                             (iqs % (MMVQ_QI6_K/2)) / (MMVQ_QI6_K/8);
    const int vh_shift = 2 * ((iqs % (MMVQ_QI6_K/2)) / (MMVQ_QI6_K/4));

    int vl[MMVQ_VDR_Q6_K];
    int vh[MMVQ_VDR_Q6_K];
#pragma unroll
    for (int j = 0; j < MMVQ_VDR_Q6_K; ++j) {
        vl[j] = get_int_b2(bq6_K->ql, iqs + j);
        vh[j] = get_int_b2(bq6_K->qh,
                           (MMVQ_QI6_K/4) * (iqs / (MMVQ_QI6_K/2)) +
                           iqs % (MMVQ_QI6_K/4) + j) >> vh_shift;
    }

    const int8_t * scales = bq6_K->scales + scale_offset;

    int u[MMVQ_VDR_Q6_K*MMVQ_QR6_K];
    float d8[MMVQ_QR6_K];

#pragma unroll
    for (int i = 0; i < MMVQ_QR6_K; ++i) {
#pragma unroll
        for (int j = 0; j < MMVQ_VDR_Q6_K; ++j) {
            u[MMVQ_VDR_Q6_K*i + j] = get_int_b4(bq8_1[bq8_offset + 2*i].qs,
                                               iqs % MMVQ_QI8_1 + j);
        }
        d8[i] = q81_d(&bq8_1[bq8_offset + 2*i]);
    }

    return vec_dot_q6_K_q8_1_impl_mmvq(vl, vh, u, scales,
                                       __half2float(__ushort_as_half(bq6_K->d)), d8);
}

// ---- type-specific vec_dot dispatcher (dense, no fusion/ids) ----
__device__ __forceinline__ float vec_dot_q(ds41::quant::QuantType type,
                                           const uint8_t * block_bytes,
                                           const ds41::quant::block_q8_1 * bq8_1,
                                           const int & iqs) {
    switch (type) {
        case ds41::quant::QuantType::Q6_K:
            return vec_dot_q6_K_q8_1(reinterpret_cast<const ds41::quant::block_q6_K *>(block_bytes), bq8_1, iqs);
        case ds41::quant::QuantType::Q5_K:
            return vec_dot_q5_K_q8_1(reinterpret_cast<const ds41::quant::block_q5_K *>(block_bytes), bq8_1, iqs);
        case ds41::quant::QuantType::Q8_0:
            return vec_dot_q8_0_q8_1(reinterpret_cast<const ds41::quant::block_q8_0 *>(block_bytes), bq8_1, iqs);
        default:
            return 0.0f;
    }
}

// ---- dense MMVQ kernel ----
// grid: (ceil(n_output / rpb), 1, 1)
// block: (32, nwarps)
// vx: raw weight bytes (all rows), row-major, stride_row_bytes per row
// vy: q8_1 input blocks, nt tokens, blocks per token = ncols_x / 32
// dst: token-major output: dst[j * n_output + row]
template <ds41::quant::QuantType T, int nt_, int rpb_>
__launch_bounds__((nt_ <= 4 ? 4 : 2) * 32, 1)
__global__ void mmvq_dense_kernel(
        const uint8_t * __restrict__ vx,
        const ds41::quant::block_q8_1 * __restrict__ vy,
        float * __restrict__ dst,
        const uint32_t ncols_x,
        const uint32_t n_output,
        const uint32_t stride_row_bytes,
        const uint32_t blocks_row_x) {
    constexpr int qk = mmvq_qk(T);
    constexpr int qi = mmvq_qi(T);
    constexpr int vdr = 2;
    constexpr int nwarps = nt_ <= 4 ? 4 : 2;
    constexpr int warp_size = 32;
    constexpr int blocks_per_iter = vdr * nwarps * warp_size / qi;

    const int tid = warp_size * threadIdx.y + threadIdx.x;
    const int row0 = rpb_ * blockIdx.x;

    float tmp[nt_][rpb_] = {{0.0f}};

    const int kbx_base = tid / (qi / vdr);
    const int kqs = vdr * (tid % (qi / vdr));
    const size_t row0_off = static_cast<size_t>(row0) * stride_row_bytes;

    for (int kbx = kbx_base; kbx < blocks_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / MMVQ_QK8_1);
        for (int j = 0; j < nt_; ++j) {
            const ds41::quant::block_q8_1 * y =
                vy + static_cast<size_t>(j) * (ncols_x / MMVQ_QK8_1) + kby;
            for (int i = 0; i < rpb_; ++i) {
                if (row0 + i < n_output) {
                    const uint8_t * block_bytes =
                        vx + row0_off + static_cast<size_t>(i) * stride_row_bytes +
                        static_cast<size_t>(kbx) * mmvq_block_bytes(T);
                    tmp[j][i] += vec_dot_q(T, block_bytes, y, kqs);
                }
            }
        }
    }

    __shared__ float tmp_shared[nwarps - 1 > 0 ? nwarps - 1 : 1][nt_][rpb_][warp_size];

    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < nt_; ++j) {
#pragma unroll
            for (int i = 0; i < rpb_; ++i) {
                tmp_shared[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) return;

#pragma unroll
    for (int j = 0; j < nt_; ++j) {
#pragma unroll
        for (int i = 0; i < rpb_; ++i) {
#pragma unroll
            for (int l = 0; l < nwarps - 1; ++l) {
                tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
            }
            tmp[j][i] = warp_reduce_sum<warp_size>(tmp[j][i]);
            if (threadIdx.x == i && (rpb_ == 1 || uint32_t(row0 + i) < n_output)) {
                dst[static_cast<uint32_t>(j) * n_output + row0 + i] = tmp[j][i];
            }
        }
    }
}

// ---- typed launcher ----
// Returns false when the config is unsupported (no padding, ncols>0, nt 1..8).
template <ds41::quant::QuantType T>
bool launch_mmvq_typed(const uint8_t * weight, size_t row_bytes,
                       const ds41::quant::block_q8_1 * quantized_input,
                       float * output, size_t n_input, size_t n_output,
                       uint32_t nt, cudaStream_t stream) {
    constexpr int qk = mmvq_qk(T);
    constexpr int qi = mmvq_qi(T);
    constexpr int vdr = 2;
    if (n_input % qk != 0 || row_bytes == 0 || nt == 0 || nt > 8 || n_output == 0) return false;
    if (row_bytes != (n_input / qk) * mmvq_block_bytes(T)) return false;

    const int nwarps = (nt <= 4) ? 4 : 2;
    const int blocks_per_iter_1warp = vdr * 32 / qi;
    const int rpb = (nt == 1)
        ? (n_input / qk < nwarps * blocks_per_iter_1warp ? nwarps : 1)
        : 2;
    dim3 grid((n_output + rpb - 1) / rpb, 1, 1);
    dim3 block(32, nwarps, 1);
    const uint32_t blocks_row_x = static_cast<uint32_t>(n_input / qk);

    switch (nt) {
        case 1:
            if (rpb == nwarps) {
                mmvq_dense_kernel<T, 1, 4><<<grid, block, 0, stream>>>(
                    weight, quantized_input, output, n_input, n_output,
                    row_bytes, blocks_row_x);
            } else {
                mmvq_dense_kernel<T, 1, 1><<<grid, block, 0, stream>>>(
                    weight, quantized_input, output, n_input, n_output,
                    row_bytes, blocks_row_x);
            }
            break;
        case 2:
            mmvq_dense_kernel<T, 2, 2><<<grid, block, 0, stream>>>(
                weight, quantized_input, output, n_input, n_output,
                row_bytes, blocks_row_x);
            break;
        case 3:
            mmvq_dense_kernel<T, 3, 2><<<grid, block, 0, stream>>>(
                weight, quantized_input, output, n_input, n_output,
                row_bytes, blocks_row_x);
            break;
        case 4:
            mmvq_dense_kernel<T, 4, 2><<<grid, block, 0, stream>>>(
                weight, quantized_input, output, n_input, n_output,
                row_bytes, blocks_row_x);
            break;
        case 5:
            mmvq_dense_kernel<T, 5, 2><<<grid, block, 0, stream>>>(
                weight, quantized_input, output, n_input, n_output,
                row_bytes, blocks_row_x);
            break;
        case 6:
            mmvq_dense_kernel<T, 6, 2><<<grid, block, 0, stream>>>(
                weight, quantized_input, output, n_input, n_output,
                row_bytes, blocks_row_x);
            break;
        case 7:
            mmvq_dense_kernel<T, 7, 2><<<grid, block, 0, stream>>>(
                weight, quantized_input, output, n_input, n_output,
                row_bytes, blocks_row_x);
            break;
        case 8:
            mmvq_dense_kernel<T, 8, 2><<<grid, block, 0, stream>>>(
                weight, quantized_input, output, n_input, n_output,
                row_bytes, blocks_row_x);
            break;
        default:
            return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

} // namespace ds41::mmvq_dense
