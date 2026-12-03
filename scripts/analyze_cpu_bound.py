#!/usr/bin/env python3
"""T3 の CPU 律速判定をオフラインで行う（GPU・モデルに触れない）。

入力は V2_CPU_TIMING のログ、D2H 待機、router 以前の GPU 区間合計、
cycles/row、smaps のテキストだけ。判定基準は `t3_cpu_bound_criteria.md`
で計測前に固定したものを使用する。
"""

import argparse
import json
import re
from typing import Any, Dict, Optional

GPU_WAIT_TOLERANCE = 0.05  # D2H 待機と GPU 区間の「≈」の許容誤差（5%）
COLD_HOT_RATIO = 1.5       # cold/hot がこれを超えるとメモリ律速の目安
EXPOSED_CPU_LIMIT_MS = 10.0

_LOG_NUMBER = re.compile(r"^\s*(.+?)\s{2,}([0-9]+(?:\.[0-9]+)?)\s*$")
_SMAP_NUMBER = re.compile(r"^([A-Za-z][A-Za-z0-9_]*):\s+([0-9]+)\s+kB\s*$")
_SMAP_HEADER = re.compile(r"^[0-9a-fA-F]+-[0-9a-fA-F]+\s")

LABEL_KEYS = (
    ("router_ready→D2H", "s1_router_to_copy_done"),
    ("(ii) CPU 入力準備", "s2_input_prep"),
    ("(iii) 投入→最初のワーカー開始", "s3_wakeup"),
    ("(iv) gate", "s4_gate_sum"),
    ("(v) mid quantize", "s5_mid_sum"),
    ("(vi-a) down", "s6_down_sum"),
    ("(vi-b) 固定順合算", "s6_host_accumulate_h2d"),
    ("プール壁時計", "wall_span"),
)


def parse_cpu_timing_log(text: str) -> Dict[str, float]:
    result: Dict[str, float] = {}
    for line in text.splitlines():
        match = _LOG_NUMBER.match(line)
        if not match:
            continue
        label, value = match.group(1), float(match.group(2))
        for needle, key in LABEL_KEYS:
            if needle in label:
                result[key] = value
                break
    return result


def parse_smaps(text: str, mapping_hint: str) -> Dict[str, int]:
    """指定したマッピングの直後に続くセクションのページ統計を合計する。"""
    keys = ("Size", "FilePmdMapped", "AnonHugePages")
    target: Dict[str, int] = {f"{key}_kb": 0 for key in keys}
    active = False
    for line in text.splitlines():
        if _SMAP_HEADER.match(line):
            active = mapping_hint in line
            continue
        if not active:
            continue
        match = _SMAP_NUMBER.match(line.strip())
        if match and match.group(1) in keys:
            target[f"{match.group(1)}_kb"] += int(match.group(2))
    return target


def judge(
    d2h_wait_ms: float,
    gpu_before_router_ms: float,
    exposed_cpu_ms: float,
    hot_cycles: Optional[float] = None,
    cold_cycles: Optional[float] = None,
    v1_hot_cycles: Optional[float] = None,
    huge_pages_applied: bool = True,
) -> Dict[str, Any]:
    """固定済みの 4 区分基準に従って判定する（順番は計測前に固定）。"""
    if exposed_cpu_ms > EXPOSED_CPU_LIMIT_MS:
        return {
            "conclusion": "CPU律速",
            "t6_path": None,
            "reason": f"露出 CPU {exposed_cpu_ms} ms > {EXPOSED_CPU_LIMIT_MS} ms",
        }
    if d2h_wait_ms > 0 and gpu_before_router_ms > 0:
        relative = abs(d2h_wait_ms - gpu_before_router_ms) / max(
            d2h_wait_ms, gpu_before_router_ms
        )
        if relative <= GPU_WAIT_TOLERANCE:
            return {
                "conclusion": "GPU側主因・CPU非律速",
                "t6_path": None,
                "reason": f"D2H {d2h_wait_ms} ms ≈ router 以前 GPU {gpu_before_router_ms} ms "
                          f"(差 {relative:.1%})",
            }
    if hot_cycles and cold_cycles and hot_cycles > 0:
        ratio = cold_cycles / hot_cycles
        if ratio > COLD_HOT_RATIO and not huge_pages_applied:
            return {
                "conclusion": "メモリ律速",
                "t6_path": "B",
                "reason": f"cold/hot = {ratio:.2f} > {COLD_HOT_RATIO} かつ hugepage 未適用",
            }
        if ratio <= COLD_HOT_RATIO and v1_hot_cycles and hot_cycles > v1_hot_cycles:
            return {
                "conclusion": "計算律速",
                "t6_path": "A",
                "reason": f"cold/hot = {ratio:.2f} で差が小さく、hot {hot_cycles} > V1 {v1_hot_cycles}",
            }
    return {
        "conclusion": "判定不能",
        "t6_path": None,
        "reason": "固定基準のどの区分にも該当しない。追加計測が必要",
    }


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True, help="V2_CPU_TIMING のログ")
    parser.add_argument("--gpu-before-router", type=float, required=True,
                        help="router 以前の GPU 区間合計 ms")
    parser.add_argument("--exposed-cpu", type=float, required=True,
                        help="露出 CPU 時間 ms/token")
    parser.add_argument("--hot-cycles", type=float, default=None)
    parser.add_argument("--cold-cycles", type=float, default=None)
    parser.add_argument("--v1-hot-cycles", type=float, default=None)
    parser.add_argument("--huge-pages", type=int, choices=(0, 1), default=1)
    parser.add_argument("--smaps", default=None)
    parser.add_argument("--mapping", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    with open(args.log, "r", encoding="utf-8", errors="replace") as handle:
        timings = parse_cpu_timing_log(handle.read())
    d2h = timings.get("s1_router_to_copy_done")
    if d2h is None:
        parser.error("D2H 待機がログから読み取れません")
    smaps_stats = None
    if args.smaps and args.mapping:
        with open(args.smaps, "r", encoding="utf-8", errors="replace") as handle:
            smaps_stats = parse_smaps(handle.read(), args.mapping)
    result = {
        "d2h_wait_ms": d2h,
        "gpu_before_router_ms": args.gpu_before_router,
        "exposed_cpu_ms": args.exposed_cpu,
        **judge(d2h, args.gpu_before_router, args.exposed_cpu,
                args.hot_cycles, args.cold_cycles, args.v1_hot_cycles,
                bool(args.huge_pages)),
        "smaps": smaps_stats,
        "timings": timings,
    }
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(json.dumps(result["conclusion"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
