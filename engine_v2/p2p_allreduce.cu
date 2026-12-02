#include "p2p_allreduce.hpp"

#include <algorithm>

namespace ds41 {
namespace {

constexpr uint32_t kSlots = 4;
constexpr uint64_t kTimeoutCycles = 3500000000ULL;

__global__ void allreduce_kernel(
    int rank,
    size_t max_elems,
    size_t n_elems,
    uint32_t call_index,
    const float * __restrict__ partial,
    float * __restrict__ output,
    float * __restrict__ buffer0,
    float * __restrict__ buffer1,
    volatile uint32_t * __restrict__ sync_self,
    const volatile uint32_t * __restrict__ sync_peer,
    const uint32_t * __restrict__ step_base,
    int32_t * __restrict__ timeout_flag) {
    const uint32_t sequence = *step_base + call_index + 1u;
    const size_t offset = static_cast<size_t>(sequence & (kSlots - 1)) * max_elems;
    float * self = (rank == 0 ? buffer0 : buffer1) + offset;
    const size_t vectors = n_elems / 4;
    const float4 * input4 = reinterpret_cast<const float4 *>(partial);
    float4 * self4 = reinterpret_cast<float4 *>(self);
    for (size_t i = threadIdx.x; i < vectors; i += blockDim.x) {
        self4[i] = input4[i];
    }
    for (size_t i = vectors * 4 + threadIdx.x; i < n_elems; i += blockDim.x) {
        self[i] = partial[i];
    }
    __syncthreads();
    __threadfence_system();
    if (threadIdx.x == 0) {
        *sync_self = sequence;
        __threadfence_system();
        const uint64_t started = clock64();
        while (*sync_peer < sequence) {
            if (clock64() - started > kTimeoutCycles) {
                atomicAdd(timeout_flag, 1);
                break;
            }
#if __CUDA_ARCH__ >= 700
            __nanosleep(20);
#endif
        }
    }
    __syncthreads();

    const float * first = buffer0 + offset;
    const float * second = buffer1 + offset;
    const float4 * first4 = reinterpret_cast<const float4 *>(first);
    const float4 * second4 = reinterpret_cast<const float4 *>(second);
    float4 * output4 = reinterpret_cast<float4 *>(output);
    for (size_t i = threadIdx.x; i < vectors; i += blockDim.x) {
        const float4 a = first4[i];
        const float4 b = second4[i];
        float4 sum;
        sum.x = a.x + b.x;
        sum.y = a.y + b.y;
        sum.z = a.z + b.z;
        sum.w = a.w + b.w;
        output4[i] = sum;
    }
    for (size_t i = vectors * 4 + threadIdx.x; i < n_elems; i += blockDim.x) {
        output[i] = first[i] + second[i];
    }
}

bool enable_peer(int source, int destination) {
    int accessible = 0;
    if (cudaDeviceCanAccessPeer(&accessible, source, destination) != cudaSuccess || !accessible) {
        return false;
    }
    if (cudaSetDevice(source) != cudaSuccess) {
        return false;
    }
    const cudaError_t status = cudaDeviceEnablePeerAccess(destination, 0);
    return status == cudaSuccess || status == cudaErrorPeerAccessAlreadyEnabled;
}

} // namespace

P2pAllReduceRing::P2pAllReduceRing(int rank, int peer, size_t max_elems,
                                   uint32_t calls_per_step)
    : rank_(rank), peer_(peer), max_elems_(max_elems), calls_per_step_(calls_per_step) {}

P2pAllReduceRing::~P2pAllReduceRing() {
    if (rank_ < 0) {
        return;
    }
    cudaSetDevice(rank_);
    if (timeout_ != nullptr) cudaFree(timeout_);
    if (step_base_ != nullptr) cudaFree(step_base_);
    if (sync_ != nullptr) cudaFree(sync_);
    if (buffer_ != nullptr) cudaFree(buffer_);
}

bool P2pAllReduceRing::initialize() {
    if ((rank_ != 0 && rank_ != 1) || peer_ != 1 - rank_ ||
        max_elems_ == 0 || calls_per_step_ == 0 || buffer_ != nullptr) {
        return false;
    }
    if (!enable_peer(rank_, peer_)) {
        return false;
    }
    const size_t buffer_bytes = kSlots * max_elems_ * sizeof(float);
    if (cudaMalloc(&buffer_, buffer_bytes) != cudaSuccess ||
        cudaMalloc(&sync_, sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&step_base_, sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&timeout_, sizeof(int32_t)) != cudaSuccess) {
        return false;
    }
    if (cudaMemset(buffer_, 0, buffer_bytes) != cudaSuccess ||
        cudaMemset(sync_, 0, sizeof(uint32_t)) != cudaSuccess ||
        cudaMemset(step_base_, 0, sizeof(uint32_t)) != cudaSuccess ||
        cudaMemset(timeout_, 0, sizeof(int32_t)) != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess) {
        return false;
    }
    return true;
}

void P2pAllReduceRing::connect(P2pAllReduceRing & peer) {
    if (peer.rank_ != peer_ || peer.peer_ != rank_ || peer.max_elems_ != max_elems_) {
        return;
    }
    peer_buffer_ = peer.buffer_;
    peer_sync_ = peer.sync_;
}

bool P2pAllReduceRing::launch(float * partial, float * output, size_t n_elems,
                              uint32_t call_index, cudaStream_t stream) {
    if (partial == nullptr || output == nullptr || peer_buffer_ == nullptr ||
        peer_sync_ == nullptr || n_elems == 0 || n_elems > max_elems_ ||
        call_index >= calls_per_step_ || cudaSetDevice(rank_) != cudaSuccess) {
        return false;
    }
    float * buffer0 = rank_ == 0 ? buffer_ : peer_buffer_;
    float * buffer1 = rank_ == 0 ? peer_buffer_ : buffer_;
    allreduce_kernel<<<1, 512, 0, stream>>>(
        rank_, max_elems_, n_elems, call_index, partial, output,
        buffer0, buffer1, sync_, peer_sync_, step_base_, timeout_);
    return cudaGetLastError() == cudaSuccess;
}

bool P2pAllReduceRing::set_step(uint32_t step, cudaStream_t stream) {
    if (step_base_ == nullptr || cudaSetDevice(rank_) != cudaSuccess) {
        return false;
    }
    (void) stream;
    return cudaMemcpy(step_base_, &step, sizeof(uint32_t),
                      cudaMemcpyHostToDevice) == cudaSuccess;
}

bool P2pAllReduceRing::timeout_flag() {
    if (timeout_ == nullptr || cudaSetDevice(rank_) != cudaSuccess) {
        return true;
    }
    int32_t value = 0;
    if (cudaMemcpy(&value, timeout_, sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return true;
    }
    return value != 0;
}

} // namespace ds41
