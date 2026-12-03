#!/usr/bin/env python3
"""T1 の再現性確認に使うハーネス厳格化ユーティリティ。

GPU・モデル・外部ライブラリに依存せず、JSON と CMakeCache だけを扱う。
`eval_v2_pure.py` と `gen_eval_ref_exact.py` から共通で利用する。
"""

import math
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

EXACT_FIELDS = ("target_nll", "target_rank")

# eval JSON の build_options キー → CMakeCache.txt の変数名。
CACHE_KEY_MAP = {
    "ds41_rms_f4": "DS41_RMS_F4",
    "ds41_fa_warp": "DS41_FA_WARP",
    "ds41_cuda_fmad": "DS41_CUDA_FMAD",
    "ds41_ptxas_verbose": "DS41_PTXAS_VERBOSE",
    "build_type": "CMAKE_BUILD_TYPE",
    "cuda_architectures": "CMAKE_CUDA_ARCHITECTURES",
    "cxx_standard": "CMAKE_CXX_STANDARD",
    "cuda_standard": "CMAKE_CUDA_STANDARD",
}

_CACHE_LINE = re.compile(r"^([A-Za-z0-9_]+)(?::[A-Za-z]+)?=(.*)$")


class HarnessError(RuntimeError):
    """ハーネスの不備で比較が成立しない場合に送出する。"""


def _has_field(entry: Dict[str, Any], field: str) -> bool:
    return field in entry and entry[field] is not None


def missing_reference_fields(entries: Sequence[Dict[str, Any]]) -> List[int]:
    """厳密 NLL / rank が欠落している位置（0-based）を列挙する。"""
    return [
        index
        for index, entry in enumerate(entries)
        if any(not _has_field(entry, field) for field in EXACT_FIELDS)
    ]


def validate_reference(entries: Sequence[Dict[str, Any]]) -> None:
    missing = missing_reference_fields(entries)
    if missing:
        raise HarnessError(
            "reference exact fields missing at positions: "
            + ", ".join(str(index) for index in missing)
        )


def flatten_steps(sequences: Sequence[Dict[str, Any]]) -> List[Tuple[int, int, Dict[str, Any]]]:
    """eval-seq JSON の sequences を (seq, step, step_entry) へ平坦化する。"""
    flat: List[Tuple[int, int, Dict[str, Any]]] = []
    for seq_index, sequence in enumerate(sequences):
        for step_index, step in enumerate(sequence.get("steps", [])):
            flat.append((seq_index, step_index, step))
    return flat


def validate_candidate(steps: Sequence[Dict[str, Any]]) -> None:
    missing = [
        index
        for index, step in enumerate(steps)
        if any(not _has_field(step, field) for field in EXACT_FIELDS)
    ]
    if missing:
        raise HarnessError(
            "candidate exact fields missing at positions: "
            + ", ".join(str(index) for index in missing)
        )


def parse_cmake_cache(text: str) -> Dict[str, str]:
    result: Dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", "//")):
            continue
        match = _CACHE_LINE.match(stripped)
        if match:
            result[match.group(1)] = match.group(2).strip()
    return result


def check_build_options(
    options: Dict[str, Any], cache_text: str
) -> List[Tuple[str, str, Optional[str]]]:
    """eval JSON の build_options と CMakeCache.txt を照合する。"""
    cache = parse_cmake_cache(cache_text)
    mismatches: List[Tuple[str, str, Optional[str]]] = []
    for json_key, cache_key in CACHE_KEY_MAP.items():
        if json_key not in options:
            continue
        expected = str(options[json_key])
        actual = cache.get(cache_key)
        if actual != expected:
            mismatches.append((json_key, expected, actual))
    return mismatches


def validate_build_options(options: Dict[str, Any], cache_text: str) -> None:
    mismatches = check_build_options(options, cache_text)
    if mismatches:
        details = ", ".join(
            f"{key}: eval={expected} cache={actual}" for key, expected, actual in mismatches
        )
        raise HarnessError("build_options does not match CMakeCache.txt: " + details)


def compare_logits_hashes(
    run_a: Dict[str, Any], run_b: Dict[str, Any]
) -> List[Tuple[int, int, str, str]]:
    """2 実行の logits ハッシュを位置ごとに比較し、差分を列挙する。"""
    flat_a = flatten_steps(run_a.get("sequences", []))
    flat_b = flatten_steps(run_b.get("sequences", []))
    if len(flat_a) != len(flat_b):
        raise HarnessError(
            f"logits hash step count differs: {len(flat_a)} vs {len(flat_b)}"
        )
    diffs: List[Tuple[int, int, str, str]] = []
    for (seq, step, entry_a), (_, _, entry_b) in zip(flat_a, flat_b):
        hash_a = entry_a.get("logits_hash")
        hash_b = entry_b.get("logits_hash")
        if hash_a != hash_b:
            diffs.append((seq, step, str(hash_a), str(hash_b)))
    hash_all_a = run_a.get("logits_hash_all")
    hash_all_b = run_b.get("logits_hash_all")
    if not diffs and hash_all_a != hash_all_b:
        diffs.append((-1, -1, str(hash_all_a), str(hash_all_b)))
    return diffs


def validate_determinism(run_a: Dict[str, Any], run_b: Dict[str, Any]) -> None:
    diffs = compare_logits_hashes(run_a, run_b)
    if diffs:
        details = ", ".join(
            f"seq={seq} step={step}: {a} != {b}" for seq, step, a, b in diffs
        )
        raise HarnessError("logits hash mismatch between processes: " + details)


def outside_top20_details(
    ref_entries: Sequence[Dict[str, Any]],
    cand_sequences: Sequence[Dict[str, Any]],
    schedule: Optional[Sequence] = None,
    limit: int = 4,
) -> List[Dict[str, Any]]:
    """参照が top20 外とする位置の rank と確率を参照・候補の双方で記録する。

    参照エントリーはスケジュール順の schedule に位置ずれなく対応する。
    schedule を渡すと (seq_index, step) で候補ステップを引く。省略した場合は
    フラットインデックスで対応する（単体テスト用。本文では常に schedule を渡す）。
    """
    lookup: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for seq_index, sequence in enumerate(cand_sequences):
        for step_index, step in enumerate(sequence.get("steps", [])):
            lookup[(seq_index, step_index)] = step
    flat = flatten_steps(cand_sequences)
    details: List[Dict[str, Any]] = []
    for index, ref in enumerate(ref_entries):
        rank = ref.get("target_rank")
        outside = rank is not None and int(rank) > 20
        if rank is None:
            outside = ref.get("target_token") not in ref.get("top_probs", {})
        if not outside:
            continue
        if schedule is not None:
            if index >= len(schedule):
                break
            seq_index, step_index = schedule[index][1], schedule[index][2]
            step = lookup.get((seq_index, step_index))
        else:
            if index >= len(flat):
                break
            step = flat[index][2]
        if step is None:
            raise HarnessError(f"outside_top20 position {index}: candidate step not found")
        cand_rank = step.get("target_rank")
        cand_nll = step.get("target_nll")
        if cand_rank is None or cand_nll is None:
            raise HarnessError(f"outside_top20 position {index} lacks exact candidate fields")
        cand_prob = math.exp(-float(cand_nll))
        details.append({
            "position": index,
            "target_token": ref.get("target_token"),
            "ref_rank": int(rank) if rank is not None else None,
            "cand_rank": int(cand_rank),
            "ref_prob": ref.get("target_prob"),
            "cand_prob": cand_prob,
        })
        if limit is not None and len(details) >= limit:
            break
    return details


def merge_exact_fields(
    ref_entries: Sequence[Dict[str, Any]],
    ref_eval: Dict[str, Any],
    vocab: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """参照侧の eval-seq JSON から厳密 NLL / rank / top20 を ref JSON へ移す。"""
    flat = flatten_steps(ref_eval.get("sequences", []))
    if len(flat) != len(ref_entries):
        raise HarnessError(
            f"reference eval has {len(flat)} steps but reference JSON has {len(ref_entries)}"
        )
    missing: List[int] = []
    out: List[Dict[str, Any]] = []
    for index, (ref, (_, _, step)) in enumerate(zip(ref_entries, flat)):
        entry = dict(ref)
        for field in EXACT_FIELDS:
            if _has_field(step, field):
                entry[field] = step[field]
            else:
                missing.append(index)
        top20 = step.get("top20")
        # 既存 ref の top_probs はトークン文字列をキーにしているため、語彙表が
        # 指定されたときだけ上書きする。指定がない場合は既存キーを保持する。
        if top20 and vocab is not None:
            probs: Dict[str, float] = {}
            for item in top20:
                token_id = int(item[0])
                token = vocab[token_id] if token_id < len(vocab) else str(token_id)
                probs[token] = float(item[1])
            entry["top_probs"] = probs
        out.append(entry)
    if missing:
        fields = ", ".join(sorted(set(EXACT_FIELDS)))
        raise HarnessError(
            f"reference eval lacks {fields} at positions: "
            + ", ".join(str(index) for index in missing)
        )
    return out


def run_binary_twice(binary: str, input_path: str, output_prefix: str, tag: str) -> Tuple[Any, Any]:
    """同一バイナリを別プロセスで 2 回実行し、eval JSON を返す（実機側で使用）。"""
    import json
    import subprocess

    results = []
    for suffix in ("det-a", "det-b"):
        output = f"{output_prefix}_{suffix}_{tag}.json"
        subprocess.run([binary, "--eval-seq", input_path, output], check=True)
        with open(output, "r", encoding="utf-8") as handle:
            results.append(json.load(handle))
    validate_determinism(results[0], results[1])
    return results[0], results[1]
