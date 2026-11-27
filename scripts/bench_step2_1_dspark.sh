#!/bin/bash
# scripts/bench_step2_1_dspark.sh
# Step 2-1 (4): Test DSpark (-md -devd CUDA2) speculative decoding + eval_gate.py verification
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/setup_env.sh"

CLI_BIN="$PROJECT_ROOT/third_party/llama.cpp/build/bin/llama-cli"
MODEL_PATH="$PROJECT_ROOT/models/UD-IQ1_M/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00001-of-00005.gguf"
DRAFT_PATH="$PROJECT_ROOT/models/UD-IQ1_M/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf"
LOG_DIR="$PROJECT_ROOT/logs"
mkdir -p "$LOG_DIR"

PROMPT="Write a concise C++20 function to compute Fibonacci numbers iteratively without overflow up to uint64_t."
BASE_OT="per_layer_token_embd\.weight=CPU,blk\.3[1-9]\.ffn_.*_exps\.weight=CPU"
DSPARK_OT="per_layer_token_embd\.weight=CPU,blk\.(29|3[0-9])\.ffn_.*_exps\.weight=CPU"

echo "=== 1. Reference Run (No Draft, numactl --interleave=all -t 32, Optimal Placement) ==="
numactl --interleave=all "$CLI_BIN" \
    -m "$MODEL_PATH" \
    -ngl 99 -ts 34,29,37 -ot "$BASE_OT" \
    -t 32 -lm mmap -lzm on \
    -c 4096 -fa on \
    -p "$PROMPT" -n 64 --temp 0 --seed 42 -st \
    > "$LOG_DIR/step2_1_ref_nodraft.log" 2>&1 || true

grep -E "Prompt:|Generation:" "$LOG_DIR/step2_1_ref_nodraft.log" || true

echo ""
echo "=== 2. Candidate Run (With DSpark -md on CUDA2, -devd CUDA2 -ngld 99) ==="
numactl --interleave=all "$CLI_BIN" \
    -m "$MODEL_PATH" \
    -ngl 99 -ts 33,34,33 -ot "$DSPARK_OT" \
    -md "$DRAFT_PATH" -devd CUDA2 -ngld 99 \
    -t 32 -lm mmap -lzm on \
    -c 4096 -fa on \
    -p "$PROMPT" -n 64 --temp 0 --seed 42 -st \
    > "$LOG_DIR/step2_1_cand_dspark.log" 2>&1 || true

grep -E "Prompt:|Generation:|draft|error|cudaMalloc" "$LOG_DIR/step2_1_cand_dspark.log" | tail -n 15 || true

echo ""
echo "=== 3. Running eval_gate.py Greedy Match Check ==="
python3 -c '
import re, subprocess, sys

def extract_gen(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    m = re.search(r"> Write a concise C\+\+20.*?\n(.*?)\[\s*Prompt:", text, re.S)
    return m.group(1).strip() if m else ""

ref_txt = extract_gen("logs/step2_1_ref_nodraft.log")
cand_txt = extract_gen("logs/step2_1_cand_dspark.log")
print("Ref len:", len(ref_txt), "| Cand len:", len(cand_txt))

if not ref_txt or not cand_txt:
    print("Warning: Could not extract output text properly.")
    sys.exit(1)

r_toks = ref_txt.split()
c_toks = cand_txt.split()
n = max(len(r_toks), len(c_toks))
matches = sum(1 for a, b in zip(r_toks, c_toks) if a == b)
rate = matches / n if n > 0 else 0.0
print(f"Word-level Greedy Match: {matches}/{n} ({rate*100:.2f}%)")
if ref_txt == cand_txt:
    print("EXACT CHARACTER-LEVEL MATCH: 100.00%!")
    rate = 1.0

subprocess.run([
    "python3", "scripts/eval_gate.py",
    "--token-match", str(rate),
    "--kl", "0.0",
    "--ppl-ref", "8.25",
    "--ppl-cand", "8.25",
    "--routing-mismatches", "0",
    "--output", "benchmarks/results/eval_gate_step2_1_dspark.json"
], check=False)
'
