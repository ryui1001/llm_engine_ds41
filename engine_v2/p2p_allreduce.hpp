#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace ds41 {

class P2pAllReduceRing {
public:
    P2pAllReduceRing(int rank, int peer, size_t max_elems, uint32_t calls_per_step);
    ~P2pAllReduceRing();
    P2pAllReduceRing(const P2pAllReduceRing &) = delete;
    P2pAllReduceRing & operator=(const P2pAllReduceRing &) = delete;

    bool initialize();
    void connect(P2pAllReduceRing & peer);
    bool launch(float * partial, float * output, size_t n_elems,
                uint32_t call_index, cudaStream_t stream);
    // step is the absolute sequence base. It must equal the number of launches
    // already issued, so the peer wait counter stays monotonic across steps.
    bool set_step(uint32_t step, cudaStream_t stream);
    bool timeout_flag();

private:
    int rank_ = -1;
    int peer_ = -1;
    size_t max_elems_ = 0;
    uint32_t calls_per_step_ = 0;
    float * buffer_ = nullptr;
    uint32_t * sync_ = nullptr;
    uint32_t * step_base_ = nullptr;
    int32_t * timeout_ = nullptr;
    float * peer_buffer_ = nullptr;
    const uint32_t * peer_sync_ = nullptr;
};

} // namespace ds41
