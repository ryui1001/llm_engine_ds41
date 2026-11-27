#!/usr/bin/env python3
"""
scripts/eval_gate.py - Automated Quality Gate Enforcement for local-engine_ds41

Rules from GEMINI.md Section 5:
- STRICT FORBIDDEN: Residency-level MoE routing hack (routing_mismatch_count must be 0)
- Greedy token match rate (temp=0) == 100% (min_match_rate = 1.0)
- Perplexity degradation <= +0.5% vs baseline
- Average KL Divergence <= 0.02 vs baseline
"""

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class QualityGateResult:
    passed: bool
    token_match_rate: float
    avg_kl_divergence: float
    ppl_ref: float
    ppl_cand: float
    ppl_degradation_pct: float
    routing_mismatch_count: int
    failure_reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "metrics": {
                "token_match_rate": self.token_match_rate,
                "avg_kl_divergence": self.avg_kl_divergence,
                "ppl_ref": self.ppl_ref,
                "ppl_cand": self.ppl_cand,
                "ppl_degradation_pct": self.ppl_degradation_pct,
                "routing_mismatch_count": self.routing_mismatch_count,
            },
            "failure_reasons": self.failure_reasons,
        }


def calculate_token_match_rate(ref_tokens: List[str], cand_tokens: List[str]) -> float:
    """Calculates position-wise exact token match rate between reference and candidate."""
    if not ref_tokens and not cand_tokens:
        return 1.0
    if not ref_tokens or not cand_tokens:
        return 0.0

    total = max(len(ref_tokens), len(cand_tokens))
    min_len = min(len(ref_tokens), len(cand_tokens))
    matches = sum(1 for i in range(min_len) if ref_tokens[i] == cand_tokens[i])
    return matches / total


def calculate_kl_divergence(
    ref_logprobs: Dict[str, float],
    cand_logprobs: Dict[str, float],
    epsilon: float = 1e-12,
) -> float:
    """
    Computes KL Divergence D_KL(P_ref || P_cand) = sum P_ref(x) * (log P_ref(x) - log P_cand(x)).
    Input dicts map token string to log-probability (natural log or base e).
    """
    if not ref_logprobs:
        return 0.0

    # Collect all vocab items in either distribution
    all_keys = set(ref_logprobs.keys()).union(set(cand_logprobs.keys()))

    # Convert logprobs to probabilities with fallback for missing tokens
    p_ref_raw = {k: math.exp(ref_logprobs[k]) if k in ref_logprobs else epsilon for k in all_keys}
    p_cand_raw = {k: math.exp(cand_logprobs[k]) if k in cand_logprobs else epsilon for k in all_keys}

    # Normalize distributions
    sum_ref = sum(p_ref_raw.values())
    sum_cand = sum(p_cand_raw.values())

    p_ref = {k: v / sum_ref for k, v in p_ref_raw.items()}
    p_cand = {k: v / sum_cand for k, v in p_cand_raw.items()}

    # Compute D_KL
    kl = 0.0
    for k in all_keys:
        pref = p_ref[k]
        pcand = p_cand[k]
        if pref > 0 and pcand > 0:
            kl += pref * (math.log(pref) - math.log(pcand))

    return max(0.0, kl)


def evaluate_quality_gate(
    token_match_rate: float,
    avg_kl_divergence: float,
    ppl_ref: float,
    ppl_cand: float,
    routing_mismatch_count: int = 0,
    max_kl: float = 0.02,
    max_ppl_deg_pct: float = 0.5,
    min_match_rate: float = 1.0,
) -> QualityGateResult:
    """
    Evaluates whether candidate model passes quality gate against baseline.
    """
    failure_reasons = []

    # 1. MoE Routing residency check (Strict 0 mismatch)
    if routing_mismatch_count > 0:
        failure_reasons.append(
            f"Routing residency modification detected: {routing_mismatch_count} expert routing mismatches found (Strictly forbidden by GEMINI.md Rule 5)"
        )

    # 2. Greedy token match rate check
    if token_match_rate < min_match_rate:
        failure_reasons.append(
            f"Greedy token match rate {token_match_rate:.4f} is below threshold {min_match_rate:.4f}"
        )

    # 3. KL Divergence check
    if avg_kl_divergence > max_kl:
        failure_reasons.append(
            f"Average KL Divergence {avg_kl_divergence:.6f} exceeds limit {max_kl:.4f}"
        )

    # 4. Perplexity degradation check
    if ppl_ref > 0:
        ppl_deg_pct = ((ppl_cand - ppl_ref) / ppl_ref) * 100.0
    else:
        ppl_deg_pct = 0.0

    if ppl_deg_pct > max_ppl_deg_pct:
        failure_reasons.append(
            f"Perplexity degradation {ppl_deg_pct:+.2f}% exceeds limit +{max_ppl_deg_pct:.2f}% (Ref: {ppl_ref:.4f}, Cand: {ppl_cand:.4f})"
        )

    passed = len(failure_reasons) == 0

    return QualityGateResult(
        passed=passed,
        token_match_rate=token_match_rate,
        avg_kl_divergence=avg_kl_divergence,
        ppl_ref=ppl_ref,
        ppl_cand=ppl_cand,
        ppl_degradation_pct=ppl_deg_pct,
        routing_mismatch_count=routing_mismatch_count,
        failure_reasons=failure_reasons,
    )


def main():
    parser = argparse.ArgumentParser(description="Evaluate Quality Gate for local-engine_ds41")
    parser.add_argument("--ref-json", help="Path to reference benchmark JSON")
    parser.add_argument("--cand-json", help="Path to candidate benchmark JSON")
    parser.add_argument("--token-match", type=float, default=1.0, help="Explicit token match rate (0.0 - 1.0)")
    parser.add_argument("--kl", type=float, default=0.0, help="Explicit average KL divergence")
    parser.add_argument("--ppl-ref", type=float, default=8.0, help="Baseline reference PPL")
    parser.add_argument("--ppl-cand", type=float, default=8.0, help="Candidate PPL")
    parser.add_argument("--routing-mismatches", type=int, default=0, help="Expert routing mismatches")
    parser.add_argument("--output", help="Path to write quality gate evaluation report JSON")
    args = parser.parse_args()

    # Determine metrics from input files or arguments
    token_match = args.token_match
    kl = args.kl
    ppl_ref = args.ppl_ref
    ppl_cand = args.ppl_cand
    routing_mismatches = args.routing_mismatches

    if args.ref_json and args.cand_json:
        with open(args.ref_json, "r", encoding="utf-8") as f:
            ref_data = json.load(f)
        with open(args.cand_json, "r", encoding="utf-8") as f:
            cand_data = json.load(f)

        # Compare outputs if present
        ref_runs = {r.get("name", ""): r for r in ref_data.get("runs", [])}
        cand_runs = {r.get("name", ""): r for r in cand_data.get("runs", [])}

        match_rates = []
        for name, r_run in ref_runs.items():
            if name in cand_runs:
                c_run = cand_runs[name]
                r_text = r_run.get("output_text", "")
                c_text = c_run.get("output_text", "")
                r_toks = r_text.split()
                c_toks = c_text.split()
                match_rates.append(calculate_token_match_rate(r_toks, c_toks))

        if match_rates:
            token_match = sum(match_rates) / len(match_rates)

    result = evaluate_quality_gate(
        token_match_rate=token_match,
        avg_kl_divergence=kl,
        ppl_ref=ppl_ref,
        ppl_cand=ppl_cand,
        routing_mismatch_count=routing_mismatches,
    )

    print("============================================================")
    print("=== Quality Gate Evaluation Report ===")
    print("============================================================")
    print(f"Overall Result: {'PASS (PASSED)' if result.passed else 'FAIL (REJECTED)'}")
    print(f"- Greedy Token Match Rate: {result.token_match_rate * 100:.2f}% (Threshold: 100.0%)")
    print(f"- Average KL Divergence:   {result.avg_kl_divergence:.6f} (Threshold: <= 0.020000)")
    print(f"- Reference PPL:           {result.ppl_ref:.4f}")
    print(f"- Candidate PPL:           {result.ppl_cand:.4f}")
    print(f"- PPL Degradation:         {result.ppl_degradation_pct:+.2f}% (Threshold: <= +0.50%)")
    print(f"- Routing Bias Violations: {result.routing_mismatch_count} (Threshold: == 0)")

    if not result.passed:
        print("\n[CRITICAL QUALITY GATE VIOLATIONS]:")
        for reason in result.failure_reasons:
            print(f"  ❌ {reason}")
    print("============================================================")

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result.to_dict(), f, indent=2, ensure_ascii=False)
        print(f"Report saved to: {args.output}")

    sys.exit(0 if result.passed else 1)


if __name__ == "__main__":
    main()
