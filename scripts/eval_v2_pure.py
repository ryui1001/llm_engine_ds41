#!/usr/bin/env python3
"""Compare V2 native decode against the Pure TP=1 teacher-forced reference.

Uses the same fixed texts and teacher-forced schedule as scripts/eval_step2_3.py.
V2 logits are produced by `v2-test-decode --eval-seq`.
"""

import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_harness_strict as strict  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models/UD-IQ1_M/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00001-of-00005.gguf"
TOKENIZE = ROOT / "third_party/llama.cpp/build/bin/llama-tokenize"
V2_BIN = Path(os.environ.get("V2_BIN", str(ROOT / "build_v2/v2-test-decode")))
# 参照側の正本は参照 dump 由来の ref_exact.json（全語彙 softmax、ts 50,50、CPU overrides）。
# 詳細は docs/ds41_repro_cpu_opt/final_report.md を参照。old キャプチャ（server 由来）は残すが使わない。
REF_JSON = Path(os.environ.get("EVAL_REF_JSON", str(ROOT / "benchmarks/results/ref_exact.json")))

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

MAX_EVAL_TOKENS = 64
PREFIX_LEN = 3


def tokenize(text: str) -> list[int]:
    path = Path("/tmp/eval_v2_pure_tokenize.txt")
    path.write_text(text, encoding="utf-8")
    proc = subprocess.run(
        [str(TOKENIZE), "-m", str(MODEL), "-f", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    ids = []
    for line in proc.stdout.splitlines():
        match = re.match(r"\s*(\d+)\s*->", line)
        if match:
            ids.append(int(match.group(1)))
    if not ids:
        raise RuntimeError("llama-tokenize produced no tokens")
    return ids


def build_byte_decoder() -> dict:
    bs = list(range(ord("!"), ord("~") + 1)) + \
         list(range(ord("¡"), ord("¬") + 1)) + \
         list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def bos_token_id() -> int:
    sys.path.insert(0, str(ROOT / "third_party/llama.cpp/gguf-py"))
    import gguf  # noqa: PLC0415

    reader = gguf.GGUFReader(str(MODEL))
    value = reader.fields["tokenizer.ggml.bos_token_id"].contents()
    try:
        return int(list(value)[0])
    except TypeError:
        return int(value)


def load_vocab_strings() -> list[str]:
    sys.path.insert(0, str(ROOT / "third_party/llama.cpp/gguf-py"))
    import gguf  # noqa: PLC0415

    reader = gguf.GGUFReader(str(MODEL))
    tokens = list(reader.fields["tokenizer.ggml.tokens"].contents())
    types = list(reader.fields["tokenizer.ggml.token_type"].contents())
    decoder = build_byte_decoder()
    out = []
    for token, token_type in zip(tokens, types):
        # llama-server detokenizes control tokens (type 3) to an empty string.
        if int(token_type) == 3:
            out.append("")
            continue
        raw = bytearray()
        for ch in token:
            raw.append(decoder.get(ch, ord(ch) & 0xFF))
        out.append(raw.decode("utf-8", errors="replace"))
    return out


def calculate_kld(ref_probs: dict[str, float], cand_probs: dict[str, float]) -> float:
    """Official compute_top_k_kld: KL over reference top-k with a tail floor."""
    if not ref_probs or not cand_probs:
        return 0.0
    r_sum = sum(ref_probs.values()) or 1.0
    c_sum = sum(cand_probs.values()) or 1.0
    tail_q = min(min(cand_probs.values()), max(1.0 - c_sum, 1e-5))
    kl = 0.0
    for token, ref_prob in ref_probs.items():
        p = ref_prob / r_sum
        q = (cand_probs[token] / c_sum) if token in cand_probs else tail_q
        kl += p * math.log(p / max(q, 1e-6))
    return max(0.0, kl)


def main() -> int:
    add_bos = os.environ.get("EVAL_ADD_BOS") == "1"
    bos = bos_token_id() if add_bos else None
    suffix = ("_bos" if add_bos else "") + os.environ.get("EVAL_TAG", "")
    ref = json.loads(REF_JSON.read_text())
    ref_results = ref["tf_results"]
    # 旧 capture 由来の PPL（近似値）。厳密比較は ref_exact_ppl を使う。
    ref_ppl = float(ref["ppl"])
    try:
        strict.validate_reference(ref_results)
    except strict.HarnessError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    # 新厳密参照値: ref_exact.json の position ごとの target_nll 由来。
    ref_nlls = [float(entry["target_nll"]) for entry in ref_results]
    ref_exact_nll = sum(ref_nlls) / len(ref_nlls)
    ref_exact_ppl = math.exp(ref_exact_nll)

    sequences = []
    schedule = []  # (global index, sequence index, step index, target token)
    total = 0
    for domain, text in EVAL_TEXTS:
        tokens = tokenize(text)
        if bos is not None:
            tokens = [bos] + tokens
        if len(tokens) < 4:
            continue
        eval_end = min(len(tokens), PREFIX_LEN + max(1, MAX_EVAL_TOKENS // len(EVAL_TEXTS) + 2))
        if total >= MAX_EVAL_TOKENS:
            break
        sequence = tokens[:eval_end]
        seq_index = len(sequences)
        sequences.append(sequence)
        for k in range(PREFIX_LEN, eval_end):
            if total >= MAX_EVAL_TOKENS:
                break
            schedule.append((total, seq_index, k - 1, tokens[k], domain))
            total += 1

    if total != len(ref_results):
        print(f"ERROR: schedule {total} entries but reference has {len(ref_results)}", file=sys.stderr)
        return 1

    input_path = Path(f"/tmp/v2_eval_seq{suffix}.txt")
    input_path.write_text("\n".join(",".join(map(str, s)) for s in sequences) + "\n")
    output_path = Path(f"/tmp/v2_eval_seq{suffix}.json")
    output_prefix = str(output_path)[: -len(".json")] if str(output_path).endswith(".json") else str(output_path)
    try:
        cand, _second_run = strict.run_binary_twice(
            str(V2_BIN), str(input_path), output_prefix, suffix.lstrip("_")
        )
        strict.validate_build_options(
            cand.get("build_options", {}),
            (Path(os.environ.get("V2_BUILD_DIR", str(ROOT / "build_v2"))) / "CMakeCache.txt").read_text(),
        )
    except (strict.HarnessError, OSError, subprocess.CalledProcessError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    cand_sequences = cand["sequences"]
    try:
        strict.validate_candidate([step for _, _, step in strict.flatten_steps(cand_sequences)])
    except strict.HarnessError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    vocab = load_vocab_strings()

    klds = []
    logprobs = []
    nlls = []
    target_ranks = []
    outside_top20 = 0
    top1_matches = 0
    records = []
    for (index, seq_index, step, target, domain), ref_entry in zip(schedule, ref_results):
        step_entry = cand_sequences[seq_index]["steps"][step]
        step_target = step_entry.get("target")
        if step_target is None or int(step_target) != int(target):
            print(f"ERROR: schedule target {target} (seq {seq_index} step {step}) "
                  f"!= candidate target {step_target}", file=sys.stderr)
            return 1
        # 欠落時は上流の validate_candidate ですでにエラー終了している。
        exact_nll = float(step_entry["target_nll"])
        target_rank = int(step_entry["target_rank"])
        nlls.append(exact_nll)
        target_ranks.append(target_rank)
        probs20 = [(int(tid), float(p)) for tid, p in
                   step_entry.get("top20", step_entry.get("top10", []))]
        c_sum = sum(prob for _, prob in probs20)
        tail_floor = max(
            min((prob for _, prob in probs20), default=1e-6) * 0.5,
            min(max(1.0 - c_sum, 1e-6) * 0.01, 1e-4),
        )
        target_prob = max(
            next((prob for tid, prob in probs20 if tid == target), tail_floor), 1e-7)
        logprobs.append(math.log(target_prob))
        cand_top = {}
        top1_text = ""
        for rank, (token_id, prob) in enumerate(probs20[:10]):
            text = vocab[int(token_id)] if int(token_id) < len(vocab) else ""
            cand_top[text] = cand_top.get(text, 0.0) + float(prob)
            if rank == 0:
                top1_text = text
        if target not in {tid for tid, _ in probs20}:
            outside_top20 += 1
        if top1_text == ref_entry.get("chosen", ""):
            top1_matches += 1
        ref_top = {str(k): float(v) for k, v in ref_entry.get("top_probs", {}).items()}
        kld = calculate_kld(ref_top, cand_top)
        klds.append(kld)
        target_logprob = float(step_entry.get("target_logprob", 0.0))
        records.append({
            "index": index,
            "seq_index": seq_index,
            "step": step,
            "domain": domain,
            "target": int(target),
            "target_text": vocab[int(target)] if int(target) < len(vocab) else "",
            "target_nll": exact_nll,
            "target_rank": target_rank,
            "target_prob_v2": math.exp(target_logprob) if target_logprob != 0.0 else None,
            "tail_prob_v2": target_prob,
            "top20_rank_v2": next((i for i, (tid, _) in enumerate(probs20) if tid == target), None),
            "kld": kld,
            "ref_target_prob": float(ref_entry.get("target_prob", 0.0)),
            "ref_target_token": ref_entry.get("target_token", ""),
            "ref_chosen": ref_entry.get("chosen", ""),
            "top1_text": top1_text,
        })

    avg_kld = sum(klds) / len(klds) if klds else 0.0
    cand_ppl = math.exp(-sum(logprobs) / len(logprobs)) if logprobs else 0.0
    ppl_deg = (cand_ppl - ref_ppl) / ref_ppl * 100.0
    exact_mean_nll = sum(nlls) / len(nlls) if nlls else 0.0
    exact_ppl = math.exp(exact_mean_nll) if nlls else 0.0
    exact_ppl_deg_pct = (exact_ppl - ref_exact_ppl) / ref_exact_ppl * 100.0 if ref_exact_ppl else 0.0
    exact_delta_nll = exact_mean_nll - ref_exact_nll
    exact_ppl_delta_pct = exact_ppl_deg_pct
    mean_rank = sum(r for r in target_ranks if r > 0) / max(1, len(target_ranks))
    top1_count = round((top1_matches / len(klds) if klds else 0.0) * 64)
    # V2-M2f 品質ガード: V1 水準（KLD 0.0417〜0.064 / CE-PPL ≤ 2.95 / Top-1 60/64）と同等以上
    passed = avg_kld <= 0.045 and cand_ppl <= 2.95 and top1_count >= 60

    if os.environ.get("EVAL_DUMP_BREAKDOWN") == "1":
        def fmt(rec):
            v2p = rec["target_prob_v2"]
            v2s = f"{v2p:.6f}" if v2p is not None else "n/a"
            rank = rec["target_rank"]
            rnk = f"{rank}" if rank > 0 else "n/a"
            pos_in_seq = rec["step"] + 1
            return (f"idx={rec['index']} seq={rec['seq_index']} ({rec['domain']}) pos={pos_in_seq} "
                    f"target={rec['target']}({rec['target_text']!r}) "
                    f"V2:rank={rnk} prob={v2s} nll={rec['target_nll']:.4f} kld={rec['kld']:.4f} "
                    f"ref_prob={rec['ref_target_prob']:.6f} ref_token={rec['ref_target_token']!r}")
        outside = [r for r in records if r["top20_rank_v2"] is None]
        top_nll = sorted(records, key=lambda r: -r["target_nll"])[:10]
        top_kld = sorted(records, key=lambda r: -r["kld"])[:10]
        print("=== outside_top20 (V2 does not rank target in top20) ===", file=sys.stderr)
        for rec in outside:
            print(fmt(rec), file=sys.stderr)
        print("=== top 10 by target_nll ===", file=sys.stderr)
        for rec in top_nll:
            print(fmt(rec), file=sys.stderr)
        print("=== top 10 by KLD ===", file=sys.stderr)
        for rec in top_kld:
            print(fmt(rec), file=sys.stderr)

    result = {
        "passed": passed,
        "build_options": cand.get("build_options", {}),
        "logits_hash_algo": cand.get("logits_hash_algo"),
        "logits_hash_all": cand.get("logits_hash_all"),
        "outside_top20_details": strict.outside_top20_details(ref_results, cand_sequences, schedule),
        "avg_top10_kld": avg_kld,
        "top1_match": top1_matches / len(klds) if klds else 0.0,
        "top1_count": top1_count,
        "ref_ppl": ref_ppl,
        "ref_exact_nll": ref_exact_nll,
        "ref_exact_ppl": ref_exact_ppl,
        "cand_ppl": cand_ppl,
        "ppl_degradation_pct": ppl_deg,
        "exact_mean_nll": exact_mean_nll,
        "exact_ppl": exact_ppl,
        "exact_ppl_degradation_pct": exact_ppl_deg_pct,
        "exact_delta_nll": exact_delta_nll,
        "exact_ppl_delta_pct": exact_ppl_delta_pct,
        "target_rank_mean": mean_rank,
        "outside_top20": outside_top20,
        "n_evaluated": len(klds),
        "sequences": len(sequences),
        "per_step_kld": klds,
        "records": records,
    }
    print(json.dumps(result, indent=2))
    (ROOT / f"benchmarks/results/v2_pure_eval{suffix}.json").write_text(json.dumps(result, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
