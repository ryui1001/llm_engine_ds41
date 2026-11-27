#!/bin/bash
# scripts/bench_step2_1_numa_mem.sh
# Step 2-1 (2) & (3): NUMA policy, thread count (24/32/48), and lazy-mode sweep
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/setup_env.sh"

CLI_BIN="$PROJECT_ROOT/third_party/llama.cpp/build/bin/llama-cli"
MODEL_PATH="$PROJECT_ROOT/models/UD-IQ1_M/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00001-of-00005.gguf"
LOG_DIR="$PROJECT_ROOT/logs"
mkdir -p "$LOG_DIR"

PROMPT="Explain the difference between synchronous and asynchronous execution in 3 sentences."
BASE_OT="per_layer_token_embd\.weight=CPU,blk\.3[1-9]\.ffn_.*_exps\.weight=CPU"

run_case() {
    local name="$1"
    local prefix="$2"
    shift 2
    local logfile="$LOG_DIR/step2_1_${name}.log"
    echo "============================================================"
    echo "=== Running Case: $name ==="
    echo "Prefix: $prefix | Args: $*"
    echo "============================================================"
    DS41_PROFILE=1 $prefix "$CLI_BIN" \
        -m "$MODEL_PATH" \
        -ngl 99 \
        -ts 34,29,37 \
        -ot "$BASE_OT" \
        -c 4096 \
        -fa on \
        -p "$PROMPT" \
        -n 24 \
        --temp 0 \
        -st \
        --no-display-prompt \
        "$@" > "$logfile" 2>&1 || true

    grep -E "Prompt:|Generation:" "$logfile" || true
    grep "\[DS41_PROFILE\]" "$logfile" | tail -n 15 | awk -v cname="$name" '
    {
        for(i=1;i<=NF;i++){
            split($i,kv,"=");
            if(kv[1]=="total_ms"){tot+=kv[2];n++}
            if(kv[1]=="gpu_ms")gpu+=kv[2];
            if(kv[1]=="cpu_non_moe_ms")cnon+=kv[2];
            if(kv[1]=="cpu_moe_exps_ms")cmoe+=kv[2];
            if(kv[1]=="engram_ms")eng+=kv[2];
            if(kv[1]=="sync_copy_ms")sc+=kv[2];
        }
    }
    END {
        if(n>0) printf "SUMMARY[%s]: total=%.2fms (%.2f tok/s) gpu=%.2f cpu_non_moe=%.2f cpu_moe=%.2f engram=%.2f sync=%.2f\n", cname, tot/n, 1000.0/(tot/n), gpu/n, cnon/n, cmoe/n, eng/n, sc/n
    }'
}

run_case "2_interleave_t24_lzm_on" "numactl --interleave=all" -t 24 -lm mmap -lzm on
run_case "2_interleave_t32_lzm_on" "numactl --interleave=all" -t 32 -lm mmap -lzm on
run_case "2_interleave_t48_lzm_on" "numactl --interleave=all" -t 48 -lm mmap -lzm on
run_case "2_numa_dist_t24_lzm_on"  "" --numa distribute -t 24 -lm mmap -lzm on
run_case "3_interleave_t24_lzm_off" "numactl --interleave=all" -t 24 -lm mmap -lzm off
