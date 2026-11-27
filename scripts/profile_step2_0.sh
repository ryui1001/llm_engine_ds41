#!/bin/bash
# scripts/profile_step2_0.sh
# Step 2-0: Strict time-breakdown profiling of 328 ms/tok baseline + OS page fault / diskstats check
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/setup_env.sh"

CLI_BIN="$PROJECT_ROOT/third_party/llama.cpp/build/bin/llama-cli"
MODEL_PATH="$PROJECT_ROOT/models/UD-IQ1_M/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00001-of-00005.gguf"
LOG_DIR="$PROJECT_ROOT/logs"
mkdir -p "$LOG_DIR"

PROF_LOG="$LOG_DIR/step2_0_profile.log"
VMSTAT_LOG="$LOG_DIR/step2_0_vmstat.log"

get_nvme_sectors() {
    awk '/nvme/ {sum += $6} END {print sum+0}' /proc/diskstats
}

echo "=== Starting Step 2-0 Baseline Time-Breakdown Profiling ==="
NVME_START=$(get_nvme_sectors)

vmstat 1 > "$VMSTAT_LOG" 2>&1 &
VMSTAT_PID=$!

# Run llama-cli with DS41_PROFILE=1 and capture /proc/<pid>/stat minflt/majflt before exit
DS41_PROFILE=1 numactl --interleave=all "$CLI_BIN" \
    -m "$MODEL_PATH" \
    -ngl 30 \
    -ts 42,46,22 \
    -c 4096 \
    -fa on \
    -p "Explain the difference between synchronous and asynchronous execution in 3 sentences." \
    -n 20 \
    --temp 0 \
    -st \
    --no-display-prompt > "$PROF_LOG" 2>&1 &
CLI_PID=$!

# Monitor /proc/$CLI_PID/stat for minflt/majflt while running
MINFLT_END=0
MAJFLT_END=0
while kill -0 "$CLI_PID" 2>/dev/null; do
    if [ -f "/proc/$CLI_PID/stat" ]; then
        STATS=$(awk '{print $10, $12}' "/proc/$CLI_PID/stat" 2>/dev/null || echo "0 0")
        MINFLT_END=$(echo "$STATS" | awk '{print $1}')
        MAJFLT_END=$(echo "$STATS" | awk '{print $2}')
    fi
    sleep 0.5
done

wait "$CLI_PID" || true
kill "$VMSTAT_PID" 2>/dev/null || true

NVME_END=$(get_nvme_sectors)
NVME_DIFF_MB=$(awk -v s="$NVME_START" -v e="$NVME_END" 'BEGIN {printf "%.2f", (e - s) * 512 / (1024*1024)}')

echo "=== Profiling Complete ==="
echo "Total NVMe Read: ${NVME_DIFF_MB} MB"
echo "Process Page Faults: minflt=${MINFLT_END}, majflt=${MAJFLT_END}"
echo ""
echo "=== [DS41_PROFILE] Summary (Last 15 decode steps) ==="
grep "\[DS41_PROFILE\]" "$PROF_LOG" | tail -n 15 || true
echo ""
echo "=== Average of Last 15 Decode Steps ==="
grep "\[DS41_PROFILE\]" "$PROF_LOG" | tail -n 15 | awk '
{
    for (i=1; i<=NF; i++) {
        split($i, kv, "=")
        if (kv[1] == "total_ms") { tot += kv[2]; n++ }
        if (kv[1] == "gpu_ms") { gpu += kv[2] }
        if (kv[1] == "cpu_non_moe_ms") { cnon += kv[2] }
        if (kv[1] == "cpu_moe_exps_ms") { cmoe += kv[2] }
        if (kv[1] == "engram_ms") { eng += kv[2] }
        if (kv[1] == "sync_copy_ms") { sc += kv[2] }
    }
}
END {
    if (n > 0) {
        printf "Samples: %d\n", n
        printf "Total:        %7.2f ms (100.0%%)\n", tot/n
        printf "GPU (30L):    %7.2f ms (%5.1f%%)\n", gpu/n, (gpu/tot)*100
        printf "CPU Non-MoE:  %7.2f ms (%5.1f%%)\n", cnon/n, (cnon/tot)*100
        printf "CPU MoE Exps: %7.2f ms (%5.1f%%)\n", cmoe/n, (cmoe/tot)*100
        printf "Engram:       %7.2f ms (%5.1f%%)\n", eng/n, (eng/tot)*100
        printf "Sync/Copy:    %7.2f ms (%5.1f%%)\n", sc/n, (sc/tot)*100
    } else {
        print "No DS41_PROFILE lines found!"
    }
}'
echo ""
echo "=== llama-cli Timing Output ==="
grep -E "Prompt:|Generation:|eval time" "$PROF_LOG" || true
