// scripts/mem_bench.c
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <omp.h>
#include <string.h>

#define ARRAY_SIZE (1024ULL * 1024 * 8) // 8M elements per thread * 8 bytes = 64 MB per thread
#define NUM_ITERS 10

int main() {
    int num_threads = omp_get_max_threads();
    printf("=== CPU RAM Memory Bandwidth Benchmark (STREAM Copy/Triad) ===\n");
    printf("OpenMP Threads: %d\n", num_threads);

    size_t total_elements = (size_t)ARRAY_SIZE * num_threads;
    size_t total_bytes = total_elements * sizeof(double);
    printf("Allocating %.2f GB per array (total 3 arrays = %.2f GB)...\n",
           (double)total_bytes / 1e9, (double)total_bytes * 3 / 1e9);

    double *a = (double *)aligned_alloc(64, total_bytes);
    double *b = (double *)aligned_alloc(64, total_bytes);
    double *c = (double *)aligned_alloc(64, total_bytes);

    if (!a || !b || !c) {
        fprintf(stderr, "Allocation failed!\n");
        return 1;
    }

    // Initialize (first touch in parallel for NUMA page distribution across 4 nodes)
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < total_elements; ++i) {
        a[i] = 1.0;
        b[i] = 2.0;
        c[i] = 0.5;
    }

    // Warmup
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < total_elements; ++i) {
        c[i] = a[i] + b[i];
    }

    // Copy: c[i] = a[i] (Read a, Write c -> 2 * sizeof(double))
    double start = omp_get_wtime();
    for (int iter = 0; iter < NUM_ITERS; ++iter) {
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < total_elements; ++i) {
            c[i] = a[i];
        }
    }
    double copy_time = (omp_get_wtime() - start) / NUM_ITERS;
    double copy_bw = (2.0 * total_bytes / 1e9) / copy_time;

    // Triad: a[i] = b[i] + scalar * c[i] (Read b, c, Write a -> 3 * sizeof(double))
    double scalar = 3.141592;
    start = omp_get_wtime();
    for (int iter = 0; iter < NUM_ITERS; ++iter) {
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < total_elements; ++i) {
            a[i] = b[i] + scalar * c[i];
        }
    }
    double triad_time = (omp_get_wtime() - start) / NUM_ITERS;
    double triad_bw = (3.0 * total_bytes / 1e9) / triad_time;

    printf("Copy Bandwidth:  %.2f GB/s (Avg time: %.4f s)\n", copy_bw, copy_time);
    printf("Triad Bandwidth: %.2f GB/s (Avg time: %.4f s)\n", triad_bw, triad_time);

    free(a);
    free(b);
    free(c);
    return 0;
}
