#!/usr/bin/env python3
"""
scripts/test_unseen_hitrate.py
データリークのない完全未見テキスト（本リポジトリの実ソースコード + 日本語技術設計書）を使い、
生成済み ds41_expert_placement*.json の真の Out-of-Sample キャッシュヒット率を検証する。
"""

import json
import os
import subprocess
import sys


def build_unseen_prompt() -> str:
    parts = []
    # 1. C++ 実ソース (llama-model.cpp の一部)
    with open("third_party/llama.cpp/src/llama-model.cpp", "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()[1820:1920]
    parts.append("### Task 1: Explain the tensor split logic in this C++ code:\n```cpp\n" + "".join(lines) + "\n```\n")

    # 2. 日本語技術設計書 (docs/phase2_bottleneck.md)
    with open("docs/phase2_bottleneck.md", "r", encoding="utf-8") as f:
        doc = f.read()[:3500]
    parts.append("### Task 2: 以下の技術メモを3点に要約し、改善案を提示してください:\n" + doc + "\n")

    # 3. 数学・物理推論（未見の記述問題）
    parts.append(
        "### Task 3: Prove that for any positive definite symmetric matrix A of size n x n, "
        "all eigenvalues of A are strictly positive, and derive the condition number in terms of "
        "its largest and smallest eigenvalues. Then solve the 2D heat equation with Dirichlet boundary conditions.\n"
    )
    return "\n\n".join(parts)


def eval_placement(counts: dict, placement_path: str, n_gpu: int) -> tuple[float, float]:
    with open(placement_path, "r", encoding="utf-8") as f:
        placement = json.load(f)
    tot = 0
    hot_hits = 0
    base_hits = 0
    for il_str, arr in counts.items():
        tot += sum(arr)
        base_hits += sum(arr[:n_gpu])
        hot_set = set(placement[il_str][:n_gpu])
        hot_hits += sum(arr[e] for e in hot_set)
    return hot_hits / max(tot, 1), base_hits / max(tot, 1)


def main():
    out_routing = "logs/routing_unseen_real.json"
    prompt_file = "logs/unseen_real_prompt.txt"
    os.makedirs("logs", exist_ok=True)
    with open(prompt_file, "w", encoding="utf-8") as f:
        f.write(build_unseen_prompt())

    env = os.environ.copy()
    env["DS41_GPU_EXPERTS"] = "312"
    env["DS41_THREADS"] = "32"
    env["DS41_CPU_QTYPE"] = "q4_0"
    env["DS41_LOG_ROUTING"] = out_routing

    cmd = [
        "numactl", "--interleave=all",
        "./third_party/llama.cpp/build/bin/llama-cli",
        "-m", "models/UD-IQ1_M/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00001-of-00005.gguf",
        "-ngl", "99", "-ts", "40,40,20",
        "-ot", "per_layer_token_embd\\.weight=CPU",
        "-t", "8", "--poll", "0", "-lm", "mmap", "-lzm", "on", "-c", "8192", "-fa", "on",
        "-f", prompt_file, "-n", "64", "--temp", "0", "--seed", "42", "-st", "--no-display-prompt",
    ]
    print("[test_unseen_hitrate] Collecting routing counts on genuinely unseen text...")
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stderr[-1500:], file=sys.stderr)
        sys.exit(1)

    with open(out_routing, "r", encoding="utf-8") as f:
        counts = json.load(f)

    tot_sel = sum(sum(arr) for arr in counts.values())
    print(f"\n=== Genuine Unseen Text Hit Rate (Total Selections: {tot_sel}) ===")
    for n_gpu, ppath in [
        (240, "models/UD-IQ1_M/ds41_expert_placement_240.json"),
        (248, "models/UD-IQ1_M/ds41_expert_placement_248.json"),
        (256, "models/UD-IQ1_M/ds41_expert_placement_256.json"),
        (312, "models/UD-IQ1_M/ds41_expert_placement.json"),
    ]:
        if os.path.exists(ppath):
            hot_r, base_r = eval_placement(counts, ppath, n_gpu)
            print(f"N_gpu={n_gpu}: Hot Placement = {hot_r*100:.2f}% | Baseline (0..{n_gpu-1}) = {base_r*100:.2f}%")


if __name__ == "__main__":
    main()
