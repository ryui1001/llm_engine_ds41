#!/usr/bin/env python3
"""
DeepSeek-V4.1-Flash (UD-IQ1_M) ホットエキスパート統計プロファイラ (Task 2-2c)
- coding / math / summary の複数カテゴリを混合したプロンプトで Top-6 ルーティング頻度を計測
- 過学習を防ぐため、プロファイル用(4k群)と検証用(512群)を分離してヒット率を正直に評価可能
- 上位 N_GPU (デフォルト 312) エキスパートを抽出し、models/UD-IQ1_M/ds41_expert_placement.json を生成
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def build_mixed_prompt(prompt_files: list[str], max_chars_per_file: int = 12000) -> str:
    parts = []
    for pf in prompt_files:
        with open(pf, "r", encoding="utf-8") as f:
            data = json.load(f)
        text = data.get("user_prompt", "")[:max_chars_per_file]
        parts.append(f"### Category: {data.get('category', 'unknown')} ({data.get('name', '')})\n{text}\n")
    return "\n\n".join(parts)


def run_routing_log(
    cli_bin: str,
    model_path: str,
    prompt_text: str,
    out_routing_json: str,
    n_gpu_exp: int = 312,
    n_predict: int = 128,
    record_json: str = "",
    record_doc: str = "mixed",
    ts: str = "40,40,20",
) -> None:
    os.makedirs(os.path.dirname(out_routing_json), exist_ok=True)
    prompt_tmp = out_routing_json + ".prompt.txt"
    with open(prompt_tmp, "w", encoding="utf-8") as f:
        f.write(prompt_text)

    env = os.environ.copy()
    env["DS41_GPU_EXPERTS"] = str(n_gpu_exp)
    env["DS41_THREADS"] = "32"
    env["DS41_LOG_ROUTING"] = out_routing_json
    if record_json:
        env["DS41_LOG_RECORD"] = record_json
        env["DS41_LOG_DOC"] = record_doc

    cmd = [
        "numactl", "--interleave=all",
        cli_bin,
        "-m", model_path,
        "-ngl", "99",
        "-ts", ts,
        "-ot", "per_layer_token_embd\\.weight=CPU",
        "-t", "8", "--poll", "0",
        "-lm", "mmap", "-lzm", "on",
        "-c", "16384", "-fa", "on",
        "-f", prompt_tmp,
        "-n", str(n_predict),
        "--temp", "0", "--seed", "42",
        "-st", "--no-display-prompt",
    ]
    print(f"[ds41_profile_experts] Running: {' '.join(cmd)}")
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout[-2000:])
        print(proc.stderr[-2000:], file=sys.stderr)
        raise RuntimeError(f"llama-cli failed with exit code {proc.returncode}")
    if not os.path.exists(out_routing_json):
        raise RuntimeError(f"Routing log file not created: {out_routing_json}")
    print(f"[ds41_profile_experts] Saved routing log -> {out_routing_json}")


def evaluate_hit_rate(counts_json: str, placement: dict[str, list[int]], n_gpu_exp: int) -> dict:
    with open(counts_json, "r", encoding="utf-8") as f:
        counts = json.load(f)

    total_selections = 0
    baseline_hits = 0
    hot_hits = 0
    per_layer_hot_rate = []

    for il_str, arr in counts.items():
        layer_tot = sum(arr)
        if layer_tot == 0:
            continue
        total_selections += layer_tot
        baseline_hits += sum(arr[:n_gpu_exp])
        hot_set = set(placement[il_str])
        layer_hot = sum(arr[e] for e in hot_set)
        hot_hits += layer_hot
        per_layer_hot_rate.append(layer_hot / layer_tot)

    return {
        "total_selections": total_selections,
        "baseline_hit_rate": baseline_hits / max(total_selections, 1),
        "hot_hit_rate": hot_hits / max(total_selections, 1),
        "min_layer_hit_rate": min(per_layer_hot_rate) if per_layer_hot_rate else 0.0,
        "max_layer_hit_rate": max(per_layer_hot_rate) if per_layer_hot_rate else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cli", default="./third_party/llama.cpp/build/bin/llama-cli")
    parser.add_argument("--model", default="models/UD-IQ1_M/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00001-of-00005.gguf")
    parser.add_argument("--n-gpu-experts", type=int, default=312)
    parser.add_argument("--train-routing-json", default="logs/routing_train_mixed.json")
    parser.add_argument("--val-routing-json", default="logs/routing_val_mixed.json")
    parser.add_argument("--out-placement", default="models/UD-IQ1_M/ds41_expert_placement.json")
    parser.add_argument("--skip-collect", action="store_true")
    parser.add_argument("--train-records-json", default="",
                        help="records JSON output path for train (optional)")
    parser.add_argument("--ts", default="40,40,20",
                        help="tensor-split ratios across GPU0/GPU1/GPU2 (default 40,40,20 = 3-GPU config required for -ngl 99; GPU2 must be free)")
    parser.add_argument("--val-records-json", default="",
                        help="records JSON output path for val (optional)")
    args = parser.parse_args()

    train_files = [
        "benchmarks/prompts/coding_4k.json",
        "benchmarks/prompts/math_4k.json",
        "benchmarks/prompts/summary_4k.json",
    ]
    val_files = [
        "benchmarks/prompts/coding_512.json",
        "benchmarks/prompts/math_512.json",
        "benchmarks/prompts/summary_512.json",
    ]

    if not args.skip_collect:
        train_prompt = build_mixed_prompt(train_files, max_chars_per_file=10000)
        run_routing_log(args.cli, args.model, train_prompt, args.train_routing_json, args.n_gpu_experts, n_predict=128,
                        record_json=args.train_records_json, record_doc="train_mixed", ts=args.ts)

        val_prompt = build_mixed_prompt(val_files, max_chars_per_file=10000)
        run_routing_log(args.cli, args.model, val_prompt, args.val_routing_json, args.n_gpu_experts, n_predict=128,
                        record_json=args.val_records_json, record_doc="val_mixed", ts=args.ts)

    with open(args.train_routing_json, "r", encoding="utf-8") as f:
        train_counts = json.load(f)

    placement: dict[str, list[int]] = {}
    for il_str, arr in train_counts.items():
        ranked = sorted(range(len(arr)), key=lambda e: (-arr[e], e))
        placement[il_str] = ranked[: args.n_gpu_experts]

    os.makedirs(os.path.dirname(args.out_placement), exist_ok=True)
    with open(args.out_placement, "w", encoding="utf-8") as f:
        json.dump(placement, f, indent=2)
    print(f"[ds41_profile_experts] Wrote placement -> {args.out_placement}")

    train_stats = evaluate_hit_rate(args.train_routing_json, placement, args.n_gpu_experts)
    print("\n=== In-Sample (Train: coding_4k + math_4k + summary_4k) ===")
    print(f"Total Routing Selections : {train_stats['total_selections']}")
    print(f"Baseline (0..{args.n_gpu_experts-1}) Hit Rate : {train_stats['baseline_hit_rate']*100:.2f}%")
    print(f"Hot-312 Placement Hit Rate: {train_stats['hot_hit_rate']*100:.2f}% (min={train_stats['min_layer_hit_rate']*100:.2f}%, max={train_stats['max_layer_hit_rate']*100:.2f}%)")

    if os.path.exists(args.val_routing_json):
        val_stats = evaluate_hit_rate(args.val_routing_json, placement, args.n_gpu_experts)
        print("\n=== Out-of-Sample (Val: coding_512 + math_512 + summary_512) ===")
        print(f"Total Routing Selections : {val_stats['total_selections']}")
        print(f"Baseline (0..{args.n_gpu_experts-1}) Hit Rate : {val_stats['baseline_hit_rate']*100:.2f}%")
        print(f"Hot-312 Placement Hit Rate: {val_stats['hot_hit_rate']*100:.2f}% (min={val_stats['min_layer_hit_rate']*100:.2f}%, max={val_stats['max_layer_hit_rate']*100:.2f}%)")


if __name__ == "__main__":
    main()
