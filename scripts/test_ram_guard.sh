#!/bin/bash
set -euo pipefail

# Task 2-2a: モデルロード時間・RAM スラッシング（SSD bi / スワップ）監視テスト
# 使い方: bash scripts/test_ram_guard.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/setup_env.sh"
cd "$PROJECT_DIR"

LLAMA_BIN="./third_party/llama.cpp/build/bin/llama-cli"
MODEL_PATH="models/UD-IQ1_M/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00001-of-00005.gguf"
LOG_FILE="logs/test_ram_guard.log"
VMSTAT_LOG="logs/test_ram_guard_vmstat.log"
mkdir -p logs

echo "=== System Limits Check ==="
MEMLOCK_LIMIT=$(ulimit -l)
echo "ulimit -l (max locked memory): ${MEMLOCK_LIMIT} KB"
if [ "$MEMLOCK_LIMIT" != "unlimited" ] && [ "$MEMLOCK_LIMIT" -lt 31457280 ] 2>/dev/null; then
    echo "[WARN] ulimit -l (${MEMLOCK_LIMIT} KB) < 30 GB. mlock(30GB) will fallback to madvise."
    echo "       To allow 30GB+ mlock, configure /etc/security/limits.conf with: * soft/hard memlock unlimited"
fi

echo ""
echo "=== Starting llama-cli with vmstat -t monitoring ==="
# vmstat -t 1 をバックグラウンドで起動
vmstat -t 1 > "$VMSTAT_LOG" 2>&1 &
VMSTAT_PID=$!
trap "kill $VMSTAT_PID 2>/dev/null || true" EXIT

START_TS=$(date +%s.%N)

numactl --interleave=all "$LLAMA_BIN" \
    -m "$MODEL_PATH" \
    -ngl 99 \
    -ts 34,29,37 \
    -ot "per_layer_token_embd\.weight=CPU,blk\.3[1-9]\.ffn_.*_exps\.weight=CPU" \
    -t 32 \
    -lm mmap -lzm on \
    -c 4096 -fa on \
    -v \
    -p "Write a short Python function to compute Fibonacci numbers using dynamic programming." \
    -n 64 --temp 0 --seed 42 \
    -st \
    --no-display-prompt \
    > "$LOG_FILE" 2>&1 || true

END_TS=$(date +%s.%N)
kill $VMSTAT_PID 2>/dev/null || true
trap - EXIT

ELAPSED=$(python3 -c "print(f'{float(${END_TS}) - float(${START_TS}):.2f}')")

# llama-cli のロード完了または総時間から出力を抽出
SPEEDS=$(python3 -c '
import re
with open("'"$LOG_FILE"'", errors="ignore") as f:
    txt = re.sub(r"\x1b\[[0-9;]*m", "", f.read())
pm = re.search(r"Prompt:\s*([0-9.]+)\s*t/s", txt)
gm = re.search(r"Generation:\s*([0-9.]+)\s*t/s", txt)
print(pm.group(1) if pm else "0", gm.group(1) if gm else "0")
')
read -r PROMPT_TPS GEN_TPS <<< "$SPEEDS"
LOAD_TIME_S="$ELAPSED"

# vmstat から最後 6 秒間（Prompt/Generation フェーズ）の bi 平均・最大、so 最大を取得
VM_STATS=$(python3 -c '
with open("'"$VMSTAT_LOG"'") as f:
    lines = [l.split() for l in f if l.strip() and not l.startswith("procs") and not l.strip().startswith("r ")]
# vmstat の1行目は起動来の平均なので除外
lines = lines[1:]
if not lines:
    print("0 0 0 0")
else:
    # 最後の6秒（末尾1秒は終了処理なのでその手前5秒）
    infer = lines[-6:-1] if len(lines) > 6 else lines[-5:]
    swpd_vals = [int(x[2]) for x in lines]
    so_vals = [int(x[7]) for x in infer]
    bi_vals = [int(x[8]) for x in infer]
    swpd_delta = max(swpd_vals) - min(swpd_vals) if swpd_vals else 0
    avg_bi_mb = (sum(bi_vals) / len(bi_vals)) / 1024.0
    max_bi_mb = max(bi_vals) / 1024.0
    max_so = max(so_vals)
    print(f"{avg_bi_mb:.2f} {max_bi_mb:.2f} {max_so} {swpd_delta}")
')

read -r AVG_BI_MB MAX_BI_MB MAX_SO SWPD_DELTA <<< "$VM_STATS"

echo ""
echo "=== Results ==="
echo "Total Wall Time : ${ELAPSED} s"
echo "Prompt Speed    : ${PROMPT_TPS} tok/s"
echo "Generation Speed: ${GEN_TPS} tok/s"
echo "Inference avg bi: ${AVG_BI_MB} MB/s (max: ${MAX_BI_MB} MB/s)"
echo "Inference max so: ${MAX_SO} KB/s (swap delta: ${SWPD_DELTA} KB)"
echo ""
echo "--- RAM Guard / mlock logs ---"
grep -iE "DS41-RAM-GUARD|mlock|madvise" "$LOG_FILE" | head -n 20 || echo "(no custom logs yet)"

# 判定基準: 起動時間 < 90s, 推論中 avg_bi < 10 MB/s, max_so == 0
PASS=1
if python3 -c "exit(0 if float('${LOAD_TIME_S}') > 0 and float('${LOAD_TIME_S}') < 90.0 else 1)"; then
    echo "[PASS] Model Load Time (${LOAD_TIME_S}s) < 90s"
else
    echo "[FAIL] Model Load Time (${LOAD_TIME_S}s) >= 90s (or failed to load)"
    PASS=0
fi

if python3 -c "exit(0 if float('${AVG_BI_MB}') < 10.0 else 1)"; then
    echo "[PASS] Inference avg SSD bi (${AVG_BI_MB} MB/s) < 10 MB/s"
else
    echo "[FAIL] Inference avg SSD bi (${AVG_BI_MB} MB/s) >= 10 MB/s"
    PASS=0
fi

if [ "$MAX_SO" -eq 0 ]; then
    echo "[PASS] Swap out (so) == 0"
else
    echo "[FAIL] Swap out detected (max so = ${MAX_SO} KB/s)"
    PASS=0
fi

exit $((1 - PASS))
