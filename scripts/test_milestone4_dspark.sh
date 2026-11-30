#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/setup_env.sh"
cd "$PROJECT_DIR"

SERVER_BIN="third_party/llama.cpp/build/bin/llama-server"
MODEL_PATH="models/UD-IQ1_M/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00001-of-00005.gguf"
DSPARK_PATH="models/UD-IQ1_M/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf"
GPU_EXPERTS="${DS41_M4_GPU_EXPERTS:-240}"
PLACEMENT_JSON="models/UD-IQ1_M/ds41_expert_placement_${GPU_EXPERTS}.json"
PORT="${DS41_M4_PORT:-8080}"
CTX_SIZE="${DS41_M4_CTX:-204800}"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_DIR="benchmarks/results/milestone4_${RUN_ID}"
SERVER_LOG="logs/milestone4_server_${RUN_ID}.log"

mkdir -p "$OUT_DIR" logs

if [[ ! -x "$SERVER_BIN" ]]; then
    echo "ERROR: $SERVER_BIN is missing; build llama-server before running this benchmark." >&2
    exit 1
fi
for path in "$MODEL_PATH" "$DSPARK_PATH" "$PLACEMENT_JSON"; do
    if [[ ! -f "$path" ]]; then
        echo "ERROR: required file not found: $path" >&2
        exit 1
    fi
done

if pgrep -x llama-server >/dev/null || pgrep -x llama-cli >/dev/null; then
    echo "ERROR: an existing llama-server or llama-cli is running; stop it before this RAM-heavy run." >&2
    exit 1
fi

mem_available_kib="$(awk '/^MemAvailable:/ { print $2 }' /proc/meminfo)"
if (( mem_available_kib < 10 * 1024 * 1024 )); then
    echo "ERROR: MemAvailable is below the project's 10 GiB RAM guard." >&2
    exit 1
fi
if ! nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: NVIDIA driver is unavailable; refusing to start a GPU model run." >&2
    exit 1
fi

gpu2_free_mib() {
    nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits |
        awk -F, '$1 == 2 { gsub(/[[:space:]]/, "", $2); print $2; exit }'
}

gpu2_free="$(gpu2_free_mib)"
if [[ ! "$gpu2_free" =~ ^[0-9]+$ ]] || (( gpu2_free < 22 * 1024 )); then
    echo "ERROR: CUDA2 must have at least 22 GiB free before loading DSpark; found ${gpu2_free:-unknown} MiB." >&2
    exit 1
fi

cat > "$OUT_DIR/c1.json" <<'JSON'
{"prompt":"Explain the fundamental principles of quantum mechanics, including wave-particle duality and entanglement.","n_predict":64,"temperature":0,"cache_prompt":true,"stream":false,"ignore_eos":true,"id_slot":0}
JSON
cat > "$OUT_DIR/warmup_slot0.json" <<'JSON'
{"prompt":"Hello","n_predict":2,"temperature":0,"cache_prompt":true,"stream":false,"ignore_eos":true,"id_slot":0}
JSON
cat > "$OUT_DIR/warmup_slot1.json" <<'JSON'
{"prompt":"Hello","n_predict":2,"temperature":0,"cache_prompt":true,"stream":false,"ignore_eos":true,"id_slot":1}
JSON
cat > "$OUT_DIR/c2_a.json.request" <<'JSON'
{"prompt":"Explain the fundamental principles of quantum mechanics, including wave-particle duality and entanglement.","n_predict":64,"temperature":0,"cache_prompt":true,"stream":false,"ignore_eos":true}
JSON
cat > "$OUT_DIR/c2_b.json.request" <<'JSON'
{"prompt":"Explain the history of computational fluid dynamics, focusing on finite volume methods and turbulence models.","n_predict":64,"temperature":0,"cache_prompt":true,"stream":false,"ignore_eos":true}
JSON

server_pid=""
cleanup() {
    if [[ -n "$server_pid" ]] && kill -0 "$server_pid" 2>/dev/null; then
        kill -TERM "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

# Keep the model's native IQ1_M/IQ1_S expert tensors in RAM. Repacking them
# to Q4_0 exceeds the project's 95 GiB CPU-expert guard at N_gpu=240.
DS41_GPU_EXPERTS="$GPU_EXPERTS" \
DS41_THREADS=32 \
DS41_CPU_QTYPE=none \
DS41_MAX_CPU_EXPS_GB=95 \
DS41_EXPERT_PLACEMENT="$PLACEMENT_JSON" \
DS41_CUSTOM_FORWARD=1 \
DS41_CUSTOM_GRAPH=1 \
DS41_PROFILE=0 \
numactl --interleave=all "$SERVER_BIN" \
    -m "$MODEL_PATH" \
    -dev CUDA0,CUDA1 -sm tensor -ts 40,48 -ngl 99 \
    -ot 'per_layer_token_embd\.weight=CPU' \
    -md "$DSPARK_PATH" -ngld 99 -devd CUDA2 \
    --spec-type draft-dspark --spec-draft-n-max 3 \
    -t 8 --poll 0 -lm mmap -lzm on -c "$CTX_SIZE" -np 2 \
    -b 16 -ub 8 -fa on --host 127.0.0.1 --port "$PORT" -v \
    > "$SERVER_LOG" 2>&1 &
server_pid=$!

ready=0
for (( second = 0; second < 900; second++ )); do
    if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
        ready=1
        break
    fi
    if ! kill -0 "$server_pid" 2>/dev/null; then
        echo "ERROR: llama-server exited during model loading. See $SERVER_LOG." >&2
        tail -n 80 "$SERVER_LOG" >&2
        exit 1
    fi
    mem_available_kib="$(awk '/^MemAvailable:/ { print $2 }' /proc/meminfo)"
    if (( mem_available_kib < 10 * 1024 * 1024 )); then
        echo "ERROR: MemAvailable fell below 10 GiB during loading; stopping the server." >&2
        exit 1
    fi
    sleep 1
done
if (( ready == 0 )); then
    echo "ERROR: server did not become healthy within 900 seconds. See $SERVER_LOG." >&2
    exit 1
fi

gpu2_free="$(gpu2_free_mib)"
if [[ ! "$gpu2_free" =~ ^[0-9]+$ ]] || (( gpu2_free < 14 * 1024 )); then
    echo "ERROR: CUDA2 must retain at least 14 GiB free after loading DSpark; found ${gpu2_free:-unknown} MiB." >&2
    exit 1
fi

echo "Warming both target slots with two-token requests, matching the existing M2 C2 procedure..."
for slot in 0 1; do
    curl --fail --silent --show-error \
        -H 'Content-Type: application/json' \
        --data-binary "@$OUT_DIR/warmup_slot${slot}.json" \
        "http://127.0.0.1:${PORT}/completion" \
        > "$OUT_DIR/warmup_slot${slot}_response.json"
done
if ! grep -Fq '[DS41-CUSTOM] 40-layer TP=2 custom forward engine initialized' "$SERVER_LOG"; then
    echo "ERROR: the existing C2 warmup did not initialize the custom target engine." >&2
    tail -n 80 "$SERVER_LOG" >&2
    exit 1
fi
if ! grep -Fq '[DS41-CUSTOM] 40-layer TP=2 custom forward engine initialized (skip_cpu=0, output_split=1' "$SERVER_LOG"; then
    echo "ERROR: M2's two-GPU split output path was not preserved." >&2
    tail -n 80 "$SERVER_LOG" >&2
    exit 1
fi

echo "Running the existing M2 C=1 DSpark prompt and completion endpoint..."
curl --fail --silent --show-error \
    -H 'Content-Type: application/json' \
    --data-binary "@$OUT_DIR/c1.json" \
    "http://127.0.0.1:${PORT}/completion" \
    > "$OUT_DIR/c1_response.json"
if ! grep -Fq '[DS41-SPEC-CUSTOM] verifier forward=' "$SERVER_LOG"; then
    echo "ERROR: the C=1 DSpark request did not use the custom speculative verifier path. See $SERVER_LOG." >&2
    tail -n 120 "$SERVER_LOG" >&2
    exit 1
fi

echo "Running two overlapping C=2 requests; DSpark should be bypassed..."
c2_wall_start_ns="$(date +%s%N)"
curl --fail --silent --show-error \
    -H 'Content-Type: application/json' \
    --data-binary "@$OUT_DIR/c2_a.json.request" \
    "http://127.0.0.1:${PORT}/completion" \
    > "$OUT_DIR/c2_a_response.json" &
c2_a_pid=$!
curl --fail --silent --show-error \
    -H 'Content-Type: application/json' \
    --data-binary "@$OUT_DIR/c2_b.json.request" \
    "http://127.0.0.1:${PORT}/completion" \
    > "$OUT_DIR/c2_b_response.json" &
c2_b_pid=$!
wait "$c2_a_pid"
wait "$c2_b_pid"
c2_wall_end_ns="$(date +%s%N)"
c2_wall_ms=$(((c2_wall_end_ns - c2_wall_start_ns) / 1000000))

if ! grep -Fq '[DS41-DSPARK] active text requests=2; drafting=bypassed' "$SERVER_LOG"; then
    echo "ERROR: server log did not confirm the C=2 DSpark bypass. See $SERVER_LOG." >&2
    exit 1
fi

echo "Running the target-model quality gate with DSpark enabled at C=1..."
set +e
python3 scripts/eval_step2_3.py --mode eval-cand \
    --url "http://127.0.0.1:${PORT}" \
    --ref-file benchmarks/results/ref_teacher_forced_64tok_pure.json \
    --cand-file "$OUT_DIR/cand_teacher_forced_64tok.json" \
    --gate-out "$OUT_DIR/eval_gate.json" \
    > "$OUT_DIR/quality_gate.log" 2>&1
quality_gate_rc=$?
set -e
cat "$OUT_DIR/quality_gate.log"

gpu2_free="$(gpu2_free_mib)"
if [[ ! "$gpu2_free" =~ ^[0-9]+$ ]] || (( gpu2_free < 14 * 1024 )); then
    echo "ERROR: CUDA2 free VRAM fell below the required 14 GiB after the requests." >&2
    exit 1
fi

python3 - "$OUT_DIR" "$quality_gate_rc" "$c2_wall_ms" <<'PY'
import json
import pathlib
import sys

out_dir = pathlib.Path(sys.argv[1])
quality_gate_rc = int(sys.argv[2])
c2_wall_ms = int(sys.argv[3])
passed = quality_gate_rc == 0
total_c2_tokens = 0
for name in ("c1_response.json", "c2_a_response.json", "c2_b_response.json"):
    payload = json.loads((out_dir / name).read_text())
    timings = payload.get("timings", {})
    rate = timings.get("predicted_per_second")
    accepted = timings.get("draft_n_accepted")
    drafted = timings.get("draft_n")
    print(f"{name}: decode_tok_s={rate}, draft_accepted={accepted}, draft_tokens={drafted}")
    if name in ("c2_a_response.json", "c2_b_response.json"):
        total_c2_tokens += payload.get("tokens_predicted", 0)
    if name == "c1_response.json":
        c1_ok = isinstance(rate, (int, float)) and rate >= 130 and isinstance(drafted, (int, float)) and drafted > 0
        print(f"C=1 DSpark speed/draft gate: {'PASS' if c1_ok else 'FAIL (requires >=130 tok/s and draft_tokens > 0)'}")
        passed = passed and c1_ok
if c2_wall_ms > 0:
    print(f"C=2 measured wall={c2_wall_ms / 1000:.3f}s, aggregate={total_c2_tokens / (c2_wall_ms / 1000):.2f} tok/s")
if not passed:
    print("Milestone 4 benchmark gate: FAIL; inspect the response files and quality_gate.log.")
    sys.exit(1)
print("Milestone 4 benchmark gate: PASS")
PY

echo "Server log: $SERVER_LOG"
echo "Response data: $OUT_DIR"
