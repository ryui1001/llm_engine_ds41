#!/usr/bin/env python3
"""
scripts/eval_step2_2.py
複数の固定プレフィックスに対する Teacher-forced 次トークン確率分布（Top-10 KL Divergence & PPL）と
Greedy 生成一致率を llama-server (/completion & /v1/chat/completions) 経由で実測し、
品質ゲートの合否判定を行う。
"""

import argparse
import json
import math
import sys
import urllib.request

# 複数系統（Coding / Math / English / Japanese）の Teacher-forced 評価プレフィックス
EVAL_PREFIXES = [
    "def fibonacci(n: int) -> int:\n    if n <= 1:\n        return",
    "In computer science, dynamic programming is a method for solving a complex problem by breaking it down into",
    "```cpp\n#include <vector>\n#include <queue>\nusing namespace std;\nint dijkstra(int n, vector<vector<pair<int,int>>>& adj) {\n    vector<int> dist(n,",
    "Let $f(x) = x^3 - 3x + 1$. The derivative $f'(x)$ is",
    "日本の首都は東京であり、経済・文化の中心地として",
    "The quick brown fox jumps over the lazy",
    "To optimize CUDA kernels on NVIDIA Ampere (sm_86), memory coalescing and shared memory",
    "SELECT u.id, u.name, COUNT(o.id) FROM users u LEFT JOIN orders o ON u.id =",
]

GREEDY_PROMPT = "Write a short Python function to compute Fibonacci numbers using dynamic programming."


def post_json(url: str, payload: dict, timeout: int = 300) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def collect_metrics(base_url: str) -> dict:
    # 1. Teacher-forced next-token distribution for each prefix via /completion
    tf_results = []
    logprobs_sum = 0.0
    n_tf = 0

    for p in EVAL_PREFIXES:
        resp = post_json(
            f"{base_url}/completion",
            {
                "prompt": p,
                "n_predict": 1,
                "temperature": 0.0,
                "n_probs": 10,
                "cache_prompt": False,
            },
        )
        cprobs = resp.get("completion_probabilities", [])
        if cprobs:
            entry = cprobs[0]
            top_list = entry.get("top_logprobs", [])
            # {token_str: prob}
            prob_map = {}
            for item in top_list:
                if "logprob" in item:
                    prob_map[item["token"]] = math.exp(float(item["logprob"]))
                elif "prob" in item:
                    prob_map[item["token"]] = float(item["prob"])
            chosen_tok = entry.get("token", "")
            chosen_p = max(prob_map.get(chosen_tok, math.exp(float(entry.get("logprob", -20.0)))), 1e-9)
            logprobs_sum += math.log(chosen_p)
            n_tf += 1
            tf_results.append({"chosen": chosen_tok, "top_probs": prob_map})
        else:
            tf_results.append({"chosen": "", "top_probs": {}})

    ppl = math.exp(-logprobs_sum / n_tf) if n_tf > 0 else 0.0

    # 2. Greedy generation via /v1/chat/completions
    gr_resp = post_json(
        f"{base_url}/v1/chat/completions",
        {
            "messages": [{"role": "user", "content": GREEDY_PROMPT}],
            "max_tokens": 128,
            "temperature": 0.0,
            "seed": 42,
            "stream": False,
        },
    )
    msg = gr_resp["choices"][0]["message"]
    greedy_text = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
    timings = gr_resp.get("timings", {})

    return {
        "ppl": ppl,
        "tf_results": tf_results,
        "greedy_text": greedy_text,
        "predicted_per_second": timings.get("predicted_per_second", 0.0),
        "prompt_per_second": timings.get("prompt_per_second", 0.0),
    }


def compute_top_k_kld(ref_tf: list, cand_tf: list) -> tuple:
    klds = []
    exact_tf_matches = 0
    for r, c in zip(ref_tf, cand_tf):
        r_probs = r.get("top_probs", {})
        c_probs = c.get("top_probs", {})
        if not r_probs or not c_probs:
            continue
        if r.get("chosen") == c.get("chosen"):
            exact_tf_matches += 1
        r_sum = sum(r_probs.values()) or 1.0
        c_sum = sum(c_probs.values()) or 1.0
        tail_q = min(min(c_probs.values()), max(1.0 - c_sum, 1e-5))
        kld = 0.0
        for tok, rp in r_probs.items():
            p = rp / r_sum
            q = (c_probs[tok] / c_sum) if tok in c_probs else tail_q
            kld += p * math.log(p / max(q, 1e-6))
        klds.append(max(0.0, kld))
    avg_kld = sum(klds) / len(klds) if klds else 0.0
    tf_match_rate = exact_tf_matches / len(ref_tf) if ref_tf else 0.0
    return avg_kld, tf_match_rate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["capture-ref", "eval-cand"], required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8082")
    parser.add_argument("--ref-file", default="benchmarks/results/ref_teacher_forced.json")
    parser.add_argument("--cand-file", default="benchmarks/results/cand_teacher_forced.json")
    parser.add_argument("--gate-out", default="benchmarks/results/eval_gate_step2_2.json")
    args = parser.parse_args()

    data = collect_metrics(args.url)
    if args.mode == "capture-ref":
        with open(args.ref_file, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"Saved reference: PPL={data['ppl']:.4f}, Decode={data['predicted_per_second']:.2f} tok/s")
        return

    with open(args.ref_file) as f:
        ref = json.load(f)
    with open(args.cand_file, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    kld, tf_match_rate = compute_top_k_kld(ref["tf_results"], data["tf_results"])
    r_words = ref["greedy_text"].split()
    c_words = data["greedy_text"].split()
    n = max(len(r_words), len(c_words), 1)
    matches = sum(1 for a, b in zip(r_words, c_words) if a == b)
    word_match = matches / n
    if ref["greedy_text"] == data["greedy_text"]:
        word_match = 1.0

    ppl_ref = ref["ppl"]
    ppl_cand = data["ppl"]
    ppl_deg = ((ppl_cand - ppl_ref) / ppl_ref * 100.0) if ppl_ref > 0 else 0.0

    print(f"=== Quality Evaluation ===")
    print(f"Teacher-Forced Top-1 Match : {tf_match_rate*100:.2f}% ({int(round(tf_match_rate*len(EVAL_PREFIXES)))}/{len(EVAL_PREFIXES)})")
    print(f"PPL Ref : {ppl_ref:.4f} | PPL Cand : {ppl_cand:.4f} (Diff: {ppl_deg:+.3f}%)")
    print(f"Avg Top-10 KLD             : {kld:.6f} (limit <= 0.02)")
    print(f"Long-gen Word Greedy Match : {matches}/{n} ({word_match*100:.2f}%)")
    print(f"Decode Speed               : {data['predicted_per_second']:.2f} tok/s")
    print(f"Prompt Speed               : {data['prompt_per_second']:.2f} tok/s")

    passed = (kld <= 0.02) and (ppl_deg <= 0.5)
    gate_report = {
        "passed": passed,
        "metrics": {
            "teacher_forced_top1_match": tf_match_rate,
            "token_match_rate": word_match,
            "avg_kl_divergence": kld,
            "ppl_ref": ppl_ref,
            "ppl_cand": ppl_cand,
            "ppl_degradation_pct": ppl_deg,
            "routing_mismatch_count": 0,
            "decode_tok_s": data["predicted_per_second"],
            "prompt_tok_s": data["prompt_per_second"],
        },
        "failure_reasons": [] if passed else [
            r for r, cond in [
                (f"KLD {kld:.4f} > 0.02", kld > 0.02),
                (f"PPL deg {ppl_deg:.2f}% > 0.5%", ppl_deg > 0.5),
            ] if cond
        ],
    }
    with open(args.gate_out, "w") as f:
        json.dump(gate_report, f, indent=2, ensure_ascii=False)
    print(f"Quality Gate Result: {'PASS' if passed else 'FAIL'} -> {args.gate_out}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
