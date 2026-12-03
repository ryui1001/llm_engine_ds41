#!/usr/bin/env python3
"""T9：投機デコードへの投資判定をオフラインで行う（GPU・モデルに触れない）。

S = τ / (T_verify / T1 + T_draft / T1)
τ = 1 + Σ_{j=1..K} Π_{i=1..j} p_i   （p_i は位置 i の受理率）
"""

import argparse
import json
from typing import Any, Dict, Sequence

T1_TARGET_MS = 30.0
T1_TOLERANCE_MS = 3.0       # 「約 30 ms」の運用上の仮置き。実機側で確定する。
VERIFY_RATIO_MAX = 1.5
NEW_3090_ALLOCATION_LIMIT_MIB = 0  # S2: 3090 への新規割当は 0


def expected_accepted_tokens(accept_rates: Sequence[float]) -> float:
    probability = 1.0
    total = 1.0
    for rate in accept_rates:
        probability *= float(rate)
        total += probability
    return total


def speedup(tau: float, t_verify: float, t1: float, t_draft: float) -> float:
    if t1 <= 0:
        raise ValueError("T1 must be positive")
    return tau / (t_verify / t1 + t_draft / t1)


def investment_gate(
    t1: float,
    t_verify: float,
    t1_target_ms: float = T1_TARGET_MS,
    t1_tolerance_ms: float = T1_TOLERANCE_MS,
    verify_ratio_max: float = VERIFY_RATIO_MAX,
) -> Dict[str, Any]:
    ratio = t_verify / t1 if t1 > 0 else float("inf")
    t1_ok = abs(t1 - t1_target_ms) <= t1_tolerance_ms
    ratio_ok = ratio <= verify_ratio_max
    return {
        "t1_ms": t1,
        "t_verify_ms": t_verify,
        "t_verify_ratio": ratio,
        "t1_ok": t1_ok,
        "verify_ratio_ok": ratio_ok,
        "passed": t1_ok and ratio_ok,
    }


def compare_candidates(
    dfly2: Dict[str, Any], server3090: Dict[str, Any]
) -> Dict[str, Any]:
    """DFly2 を優先し、3090 expert サーバ案は S2 違反なら不採用とする。"""
    allocation = int(server3090.get("new_3090_allocation_mib", 0))
    violation = allocation > NEW_3090_ALLOCATION_LIMIT_MIB
    server_result = dict(server3090)
    server_result["status"] = "S2違反" if violation else "比較可"
    dfly2_result = dict(dfly2)
    dfly2_result["status"] = "比較可"
    if violation:
        preferred = dfly2.get("name", "DFly2")
        reason = "3090 expert サーバ案は新規割当を伴うため S2 を満たさない"
    else:
        preferred = "保留"
        reason = "両案の実測 S が未確定のため、実機側で A/B を実施する"
    return {
        "dfly2": dfly2_result,
        "server3090": server_result,
        "preferred": preferred,
        "reason": reason,
    }


def evaluate(measurements: Dict[str, Any]) -> Dict[str, Any]:
    rates = list(measurements.get("accept_rates", []))
    t1 = float(measurements["t1_ms"])
    t_verify = float(measurements["t_verify4_ms"])
    t_draft = float(measurements["t_draft_ms"])
    tau = expected_accepted_tokens(rates)
    return {
        "T1": t1,
        "T_verify(4)": t_verify,
        "T_draft": t_draft,
        "accept_rates": rates,
        "tau": tau,
        "S": speedup(tau, t_verify, t1, t_draft),
        "gate": investment_gate(t1, t_verify),
        "comparison": compare_candidates(
            measurements.get("dfly2", {"name": "DFly2"}),
            measurements.get("server3090", {"name": "3090 expert server"}),
        ),
    }


def main(argv: list = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="実測値を入れた JSON")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    with open(args.input, "r", encoding="utf-8") as handle:
        measurements = json.load(handle)
    result = evaluate(measurements)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(result["S"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
