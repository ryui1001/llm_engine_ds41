#!/usr/bin/env python3
"""
scripts/eval_step2_3.py
Step 2-3 厳密版品質ゲート評価スクリプト（優先修正③適用）
- Coding / Math / Summary の固定正解テキスト（計 64 トークン以上）を /tokenize でトークン列化
- 各ステップ k で固定正解トークン t_k に対する正規の Teacher-forced Cross-Entropy PPL を計算
- 同時に各ステップの Top-10 確率分布から KL Divergence (<= 0.02) と Top-1 一致率を算出
- 長文 Greedy 生成（128 トークン）の一致率も併記
"""

import argparse
import json
import math
import sys
import urllib.request

# 3分野（Coding / Math / Summary）の固定正解テキスト（各 約22トークン × 3 = 64+ トークン）
EVAL_TEXTS = [
    (
        "coding",
        "def fibonacci(n: int) -> int:\n"
        "    if n <= 1:\n"
        "        return n\n"
        "    a, b = 0, 1\n"
        "    for _ in range(2, n + 1):\n"
        "        a, b = b, a + b\n"
        "    return b\n",
    ),
    (
        "math",
        "Let f(x) = x^3 - 3x + 1. The derivative f'(x) = 3x^2 - 3 vanishes at x = 1 and x = -1, "
        "giving local extrema f(1) = -1 and f(-1) = 3.\n",
    ),
    (
        "summary",
        "Distributed systems must balance consistency, availability, and partition tolerance. "
        "In practice, modern databases use consensus protocols such as Raft or Paxos to replicate state.\n",
    ),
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


def collect_metrics(base_url: str, max_eval_tokens: int = 64) -> dict:
    tf_results = []
    logprobs_sum = 0.0
    n_tf = 0

    for domain, full_text in EVAL_TEXTS:
        tok_resp = post_json(f"{base_url}/tokenize", {"content": full_text, "add_special": True})
        tokens = tok_resp.get("tokens", [])
        if len(tokens) < 4:
            continue

        # 先頭3トークンを初期コンテキストとし、残りを1トークンずつ Teacher-forced 評価
        prefix_len = 3
        eval_end = min(len(tokens), prefix_len + max(1, max_eval_tokens // len(EVAL_TEXTS) + 2))
        for k in range(prefix_len, eval_end):
            if n_tf >= max_eval_tokens:
                break
            prefix_tokens = tokens[:k]
            target_tok_id = tokens[k]

            detok_target = post_json(f"{base_url}/detokenize", {"tokens": [target_tok_id]}).get("content", "")

            resp = post_json(
                f"{base_url}/completion",
                {
                    "prompt": prefix_tokens,
                    "n_predict": 1,
                    "temperature": 0.0,
                    "n_probs": 20,
                    "cache_prompt": True,
                },
            )
            cprobs = resp.get("completion_probabilities", [])
            if not cprobs:
                continue

            entry = cprobs[0]
            top_list = entry.get("top_logprobs", [])
            prob_map = {}
            for item in top_list:
                tok_str = item.get("token", "")
                if "logprob" in item:
                    prob_map[tok_str] = math.exp(float(item["logprob"]))
                elif "prob" in item:
                    prob_map[tok_str] = float(item["prob"])

            # 正解トークン (detok_target) の確率を取得（Top-20 外なら残余確率の微小下限）
            c_sum = sum(prob_map.values())
            tail_floor = max(min(prob_map.values()) * 0.5 if prob_map else 1e-6, min(max(1.0 - c_sum, 1e-6) * 0.01, 1e-4))
            target_p = max(prob_map.get(detok_target, tail_floor), 1e-7)
            logprobs_sum += math.log(target_p)
            n_tf += 1

            # Top-10 のみ KLD 用に保持
            top10_map = dict(list(prob_map.items())[:10])
            tf_results.append({
                "domain": domain,
                "target_token": detok_target,
                "target_prob": target_p,
                "chosen": entry.get("token", ""),
                "top_probs": top10_map,
            })

    ppl = math.exp(-logprobs_sum / n_tf) if n_tf > 0 else 0.0

    # 長文 Greedy 生成（/v1/chat/completions）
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
        "n_evaluated_tokens": n_tf,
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


def word_level_match(ref_text: str, cand_text: str) -> float:
    ref_words = ref_text.split()
    cand_words = cand_text.split()
    if not ref_words:
        return 1.0 if not cand_words else 0.0
    matches = sum(1 for rw, cw in zip(ref_words, cand_words) if rw == cw)
    return matches / max(len(ref_words), len(cand_words))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["capture-ref", "eval-cand"], required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8082")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--ref-file", default="benchmarks/results/ref_teacher_forced_64tok.json")
    parser.add_argument("--cand-file", default="benchmarks/results/cand_teacher_forced_64tok.json")
    parser.add_argument("--gate-out", default="benchmarks/results/eval_gate_step2_3.json")
    args = parser.parse_args()

    data = collect_metrics(args.url, max_eval_tokens=args.max_tokens)
    if args.mode == "capture-ref":
        with open(args.ref_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"Saved 64-token CE reference: N={data['n_evaluated_tokens']}, CE-PPL={data['ppl']:.4f}, Decode={data['predicted_per_second']:.2f} tok/s")
        return

    with open(args.cand_file, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    with open(args.ref_file, "r", encoding="utf-8") as f:
        ref_data = json.load(f)

    avg_kld, tf_top1_match = compute_top_k_kld(ref_data["tf_results"], data["tf_results"])
    ppl_ref = ref_data["ppl"]
    ppl_cand = data["ppl"]
    ppl_deg_pct = ((ppl_cand - ppl_ref) / max(ppl_ref, 1e-6)) * 100.0
    w_match = word_level_match(ref_data["greedy_text"], data["greedy_text"])

    ref_words = ref_data["greedy_text"].split()
    cand_words = data["greedy_text"].split()
    match_cnt = sum(1 for rw, cw in zip(ref_words, cand_words) if rw == cw)
    tot_words = max(len(ref_words), len(cand_words))

    print(f"=== Step 2-3 Quality Evaluation (Teacher-Forced CE-PPL, N={data['n_evaluated_tokens']}) ===")
    print(f"Teacher-Forced Top-1 Match : {tf_top1_match*100:.2f}% ({int(round(tf_top1_match*len(ref_data['tf_results'])))}/{len(ref_data['tf_results'])})")
    print(f"CE-PPL Ref : {ppl_ref:.4f} | CE-PPL Cand : {ppl_cand:.4f} (Diff: {ppl_deg_pct:+.3f}%)")
    print(f"Avg Top-10 KLD             : {avg_kld:.6f} (limit <= 0.02)")
    print(f"Long-gen Word Greedy Match : {match_cnt}/{tot_words} ({w_match*100:.2f}%)")
    print(f"Decode Speed               : {data['predicted_per_second']:.2f} tok/s")
    print(f"Prompt Speed               : {data['prompt_per_second']:.2f} tok/s")

    failures = []
    if avg_kld > 0.02:
        failures.append(f"Avg Top-10 KLD {avg_kld:.6f} > 0.02")
    if ppl_deg_pct > 0.5:
        failures.append(f"PPL deg {ppl_deg_pct:.2f}% > 0.5%")

    passed = len(failures) == 0
    gate_result = {
        "passed": passed,
        "metrics": {
            "n_evaluated_tokens": data["n_evaluated_tokens"],
            "teacher_forced_top1_match": tf_top1_match,
            "token_match_rate": w_match,
            "avg_kl_divergence": avg_kld,
            "ppl_ref": ppl_ref,
            "ppl_cand": ppl_cand,
            "ppl_degradation_pct": ppl_deg_pct,
            "decode_tok_s": data["predicted_per_second"],
            "prompt_tok_s": data["prompt_per_second"],
        },
        "failure_reasons": failures,
    }
    with open(args.gate_out, "w", encoding="utf-8") as f:
        json.dump(gate_result, f, indent=2)

    status_str = "PASS" if passed else "FAIL"
    print(f"Quality Gate Result: {status_str} -> {args.gate_out}")
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
