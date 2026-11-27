// scripts/p2p_bench.cu
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err = (call);                                             \
        if (err != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,  \
                    cudaGetErrorString(err));                                 \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while (0)

int main() {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    printf("=== Detected GPUs (%d) ===\n", count);
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, i));
        printf("  GPU %d: %s (sm_%d%d, %.1f GB)\n",
               i, prop.name, prop.major, prop.minor,
               prop.totalGlobalMem / 1e9);
    }

    const size_t bytes = 256ULL * 1024 * 1024; // 256 MB
    const int warmup = 5;
    const int iters = 50;

    printf("\n=== Unidirectional P2P Bandwidth (256 MB x %d iters) ===\n", iters);
    for (int src = 0; src < count; ++src) {
        for (int dst = 0; dst < count; ++dst) {
            if (src == dst) continue;

            int canAccess = 0;
            CUDA_CHECK(cudaDeviceCanAccessPeer(&canAccess, src, dst));

            CUDA_CHECK(cudaSetDevice(src));
            if (canAccess) {
                cudaError_t e = cudaDeviceEnablePeerAccess(dst, 0);
                if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
                    CUDA_CHECK(e);
                }
                cudaGetLastError(); // clear already-enabled error
            }

            void *d_src = nullptr, *d_dst = nullptr;
            CUDA_CHECK(cudaSetDevice(src));
            CUDA_CHECK(cudaMalloc(&d_src, bytes));
            CUDA_CHECK(cudaSetDevice(dst));
            CUDA_CHECK(cudaMalloc(&d_dst, bytes));

            CUDA_CHECK(cudaSetDevice(src));
            cudaStream_t stream;
            cudaEvent_t start, stop;
            CUDA_CHECK(cudaStreamCreate(&stream));
            CUDA_CHECK(cudaEventCreate(&start));
            CUDA_CHECK(cudaEventCreate(&stop));

            bool failed = false;
            for (int k = 0; k < warmup; ++k) {
                cudaError_t err = cudaMemcpyPeerAsync(d_dst, dst, d_src, src, bytes, stream);
                if (err != cudaSuccess) {
                    failed = true;
                    cudaGetLastError();
                    break;
                }
            }
            if (failed) {
                // If P2P memcpy is not supported, fallback to cudaMemcpyAsync (device-to-device via host)
                for (int k = 0; k < warmup; ++k) {
                    CUDA_CHECK(cudaMemcpyAsync(d_dst, d_src, bytes, cudaMemcpyDeviceToDevice, stream));
                }
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaEventRecord(start, stream));
                for (int k = 0; k < iters; ++k) {
                    CUDA_CHECK(cudaMemcpyAsync(d_dst, d_src, bytes, cudaMemcpyDeviceToDevice, stream));
                }
                CUDA_CHECK(cudaEventRecord(stop, stream));
                CUDA_CHECK(cudaEventSynchronize(stop));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
                double gbps = (static_cast<double>(bytes) * iters / 1e9) / (ms / 1e3);
                printf("  GPU %d -> GPU %d | P2P=NO (Host-fallback) | %.2f GB/s\n",
                       src, dst, gbps);
            } else {
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaEventRecord(start, stream));
                for (int k = 0; k < iters; ++k) {
                    CUDA_CHECK(cudaMemcpyPeerAsync(d_dst, dst, d_src, src, bytes, stream));
                }
                CUDA_CHECK(cudaEventRecord(stop, stream));
                CUDA_CHECK(cudaEventSynchronize(stop));

                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
                double gbps = (static_cast<double>(bytes) * iters / 1e9) / (ms / 1e3);

                printf("  GPU %d -> GPU %d | P2P=%s | %.2f GB/s\n",
                       src, dst, canAccess ? "YES" : "NO ", gbps);
            }

            CUDA_CHECK(cudaEventDestroy(start));
            CUDA_CHECK(cudaEventDestroy(stop));
            CUDA_CHECK(cudaStreamDestroy(stream));
            CUDA_CHECK(cudaSetDevice(src));
            CUDA_CHECK(cudaFree(d_src));
            CUDA_CHECK(cudaSetDevice(dst));
            CUDA_CHECK(cudaFree(d_dst));
        }
    }

    printf("\n=== Bidirectional P2P Bandwidth (Simultaneous) ===\n");
    for (int a = 0; a < count; ++a) {
        for (int b = a + 1; b < count; ++b) {
            int p2p_ab = 0, p2p_ba = 0;
            CUDA_CHECK(cudaDeviceCanAccessPeer(&p2p_ab, a, b));
            CUDA_CHECK(cudaDeviceCanAccessPeer(&p2p_ba, b, a));
            if (!p2p_ab || !p2p_ba) {
                printf("  GPU %d <-> GPU %d | P2P=NO (skipped)\n", a, b);
                continue;
            }

            void *a_src, *a_dst, *b_src, *b_dst;
            cudaStream_t sa, sb;
            cudaEvent_t start_a, stop_a, stop_b;

            CUDA_CHECK(cudaSetDevice(a));
            CUDA_CHECK(cudaMalloc(&a_src, bytes));
            CUDA_CHECK(cudaMalloc(&a_dst, bytes));
            CUDA_CHECK(cudaStreamCreate(&sa));
            CUDA_CHECK(cudaEventCreate(&start_a));
            CUDA_CHECK(cudaEventCreate(&stop_a));

            CUDA_CHECK(cudaSetDevice(b));
            CUDA_CHECK(cudaMalloc(&b_src, bytes));
            CUDA_CHECK(cudaMalloc(&b_dst, bytes));
            CUDA_CHECK(cudaStreamCreate(&sb));
            CUDA_CHECK(cudaEventCreate(&stop_b));

            for (int k = 0; k < warmup; ++k) {
                CUDA_CHECK(cudaMemcpyPeerAsync(b_dst, b, a_src, a, bytes, sa));
                CUDA_CHECK(cudaMemcpyPeerAsync(a_dst, a, b_src, b, bytes, sb));
            }
            CUDA_CHECK(cudaStreamSynchronize(sa));
            CUDA_CHECK(cudaStreamSynchronize(sb));

            CUDA_CHECK(cudaSetDevice(a));
            CUDA_CHECK(cudaEventRecord(start_a, sa));
            for (int k = 0; k < iters; ++k) {
                CUDA_CHECK(cudaMemcpyPeerAsync(b_dst, b, a_src, a, bytes, sa));
                CUDA_CHECK(cudaMemcpyPeerAsync(a_dst, a, b_src, b, bytes, sb));
            }
            CUDA_CHECK(cudaEventRecord(stop_a, sa));
            CUDA_CHECK(cudaSetDevice(b));
            CUDA_CHECK(cudaEventRecord(stop_b, sb));
            CUDA_CHECK(cudaEventSynchronize(stop_a));
            CUDA_CHECK(cudaEventSynchronize(stop_b));

            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, start_a, stop_a));
            double total_gbps = (2.0 * static_cast<double>(bytes) * iters / 1e9) / (ms / 1e3);
            printf("  GPU %d <-> GPU %d | P2P=YES | %.2f GB/s (total)\n", a, b, total_gbps);

            CUDA_CHECK(cudaSetDevice(a));
            CUDA_CHECK(cudaEventDestroy(start_a));
            CUDA_CHECK(cudaEventDestroy(stop_a));
            CUDA_CHECK(cudaStreamDestroy(sa));
            CUDA_CHECK(cudaFree(a_src));
            CUDA_CHECK(cudaFree(a_dst));

            CUDA_CHECK(cudaSetDevice(b));
            CUDA_CHECK(cudaEventDestroy(stop_b));
            CUDA_CHECK(cudaStreamDestroy(sb));
            CUDA_CHECK(cudaFree(b_src));
            CUDA_CHECK(cudaFree(b_dst));
        }
    }
    return 0;
}
