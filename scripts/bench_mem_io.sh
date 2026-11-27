#!/bin/bash
set -euo pipefail

echo "========================================="
echo "=== Host RAM & SSD Performance Benchmark ==="
echo "========================================="

echo ""
echo "--- Current Disk Space (df -h) ---"
df -h .

echo ""
echo "--- Compiling Benchmarks ---"
gcc -O3 -fopenmp scripts/mem_bench.c -o scripts/mem_bench
gcc -O3 scripts/io_bench.c -o scripts/io_bench

echo ""
echo "--- Running CPU / RAM Memory Bandwidth Benchmark ---"
./scripts/mem_bench

echo ""
echo "--- Running SSD Direct I/O Benchmark ---"
./scripts/io_bench

echo ""
echo "--- Post-Benchmark Disk Space Check ---"
df -h .

rm -f scripts/mem_bench scripts/io_bench
echo ""
echo "RAM & SSD Benchmarks complete."
