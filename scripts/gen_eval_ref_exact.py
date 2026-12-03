#!/usr/bin/env python3
"""参照側の eval-seq JSON から厳密 target_nll / target_rank / top_probs を生成する。

参照侧で同一 token ID 列を逐次 decode・TP=1 で実行し、全語彙 softmax の
logits を --eval-seq 形式で保存しておく。本书はその JSON を既存 ref JSON へ
マージし、欠落位置があれば非 0 終了する（0.0 補完しない）。
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import eval_harness_strict as strict  # noqa: E402


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", required=True, help="既存の参照 JSON（tf_results を含む）")
    parser.add_argument("--ref-eval-seq", required=True,
                        help="参照侧の eval-seq JSON（target_nll / target_rank / top20）")
    parser.add_argument("--out", required=True, help="出力先 JSON")
    parser.add_argument("--vocab", default=None,
                        help="token ID → 文字列の配列（省略時は ID 文字列を使用）")
    args = parser.parse_args()

    try:
        ref = load_json(args.ref)
        ref_eval = load_json(args.ref_eval_seq)
        vocab = load_json(args.vocab) if args.vocab else None
        entries = strict.merge_exact_fields(
            ref.get("tf_results", []), ref_eval, vocab=vocab
        )
    except (strict.HarnessError, OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    out = dict(ref)
    out["tf_results"] = entries
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n",
                              encoding="utf-8")
    print(f"[gen_eval_ref_exact] wrote {args.out} ({len(entries)} positions)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
