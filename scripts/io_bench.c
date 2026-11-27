// scripts/io_bench.c
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <string.h>
#include <stdint.h>

#define FILE_SIZE (1024ULL * 1024 * 1024) // 1 GB test file
#define TEST_FILE "bench_test_io.bin"

double get_time_sec() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main() {
    printf("=== SSD Direct I/O Performance Benchmark (O_DIRECT) ===\n");
    printf("Creating 1 GB temporary test file with O_DIRECT...\n");

    int fd = open(TEST_FILE, O_CREAT | O_TRUNC | O_RDWR | O_DIRECT, 0644);
    if (fd < 0) {
        perror("Failed to open test file with O_DIRECT");
        return 1;
    }

    size_t write_bs = 2 * 1024 * 1024; // 2 MB blocks
    void *buf = nullptr;
    if (posix_memalign(&buf, 4096, write_bs) != 0) {
        perror("posix_memalign failed");
        close(fd);
        return 1;
    }
    memset(buf, 0xAB, write_bs);

    size_t written = 0;
    while (written < FILE_SIZE) {
        ssize_t ret = write(fd, buf, write_bs);
        if (ret <= 0) {
            perror("write failed");
            free(buf);
            close(fd);
            unlink(TEST_FILE);
            return 1;
        }
        written += ret;
    }
    fsync(fd);
    close(fd);
    printf("Created 1 GB test file successfully.\n\n");

    // 1. Sequential Read (1 MB block size)
    {
        fd = open(TEST_FILE, O_RDONLY | O_DIRECT);
        if (fd < 0) {
            perror("open for seq read failed");
            unlink(TEST_FILE);
            return 1;
        }
        size_t bs = 1024 * 1024; // 1 MB
        void *rbuf = nullptr;
        posix_memalign(&rbuf, 4096, bs);

        double t0 = get_time_sec();
        size_t total_read = 0;
        while (total_read < FILE_SIZE) {
            ssize_t ret = read(fd, rbuf, bs);
            if (ret <= 0) break;
            total_read += ret;
        }
        double t1 = get_time_sec();
        close(fd);
        free(rbuf);

        double bw_seq = (total_read / 1e9) / (t1 - t0);
        printf("1. Sequential Read (1MB blocks): %.2f GB/s (%.3f s for 1GB)\n", bw_seq, t1 - t0);
    }

    // 2. Random Read (64 KB blocks, 2048 ops = 128 MB total)
    {
        fd = open(TEST_FILE, O_RDONLY | O_DIRECT);
        size_t bs = 64 * 1024; // 64 KB
        void *rbuf = nullptr;
        posix_memalign(&rbuf, 4096, bs);
        int num_ops = 2048;
        size_t max_blocks = (FILE_SIZE - bs) / 4096;

        srand(42);
        double t0 = get_time_sec();
        for (int i = 0; i < num_ops; ++i) {
            off_t offset = (rand() % max_blocks) * 4096;
            pread(fd, rbuf, bs, offset);
        }
        double t1 = get_time_sec();
        close(fd);
        free(rbuf);

        double total_mb = (double)num_ops * bs / 1e6;
        double bw = total_mb / (t1 - t0);
        double iops = num_ops / (t1 - t0);
        double avg_lat_us = ((t1 - t0) / num_ops) * 1e6;
        printf("2. Random Read (64KB blocks, %d ops): %.2f MB/s | %.0f IOPS | Avg Latency: %.2f us\n",
               num_ops, bw, iops, avg_lat_us);
    }

    // 3. Random Read (4 KB blocks, 4096 ops = 16 MB total)
    {
        fd = open(TEST_FILE, O_RDONLY | O_DIRECT);
        size_t bs = 4096; // 4 KB
        void *rbuf = nullptr;
        posix_memalign(&rbuf, 4096, bs);
        int num_ops = 4096;
        size_t max_blocks = (FILE_SIZE - bs) / 4096;

        srand(123);
        double t0 = get_time_sec();
        for (int i = 0; i < num_ops; ++i) {
            off_t offset = (rand() % max_blocks) * 4096;
            pread(fd, rbuf, bs, offset);
        }
        double t1 = get_time_sec();
        close(fd);
        free(rbuf);

        double total_mb = (double)num_ops * bs / 1e6;
        double bw = total_mb / (t1 - t0);
        double iops = num_ops / (t1 - t0);
        double avg_lat_us = ((t1 - t0) / num_ops) * 1e6;
        printf("3. Random Read (4KB blocks, %d ops):  %.2f MB/s | %.0f IOPS | Avg Latency: %.2f us\n",
               num_ops, bw, iops, avg_lat_us);
    }

    unlink(TEST_FILE);
    printf("\nTemporary test file %s safely removed.\n", TEST_FILE);
    return 0;
}
