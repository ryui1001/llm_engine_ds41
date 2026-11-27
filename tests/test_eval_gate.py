#!/usr/bin/env python3
"""
tests/test_eval_gate.py - Quality Gate verification tests for local-engine_ds41

Verifies the gate criteria defined in GEMINI.md Section 5:
- Greedy (temp=0) token match rate == 100%
- Average KL Divergence <= 0.02 vs baseline
- Perplexity degradation <= +0.5% vs baseline
- Zero routing bias / residency hack
"""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from scripts.eval_gate import (
    calculate_kl_divergence,
    calculate_token_match_rate,
    evaluate_quality_gate,
    QualityGateResult,
)


class TestEvalGate(unittest.TestCase):
    def test_calculate_token_match_rate(self):
        ref_tokens = ["Hello", "world", "this", "is", "a", "test"]
        cand_tokens_identical = ["Hello", "world", "this", "is", "a", "test"]
        cand_tokens_diff = ["Hello", "there", "this", "is", "a", "test"]

        self.assertAlmostEqual(calculate_token_match_rate(ref_tokens, cand_tokens_identical), 1.0)
        self.assertAlmostEqual(calculate_token_match_rate(ref_tokens, cand_tokens_diff), 5 / 6)
        self.assertAlmostEqual(calculate_token_match_rate([], []), 1.0)

    def test_calculate_kl_divergence(self):
        # Identical probability distributions -> KL = 0
        ref_logprobs = {"apple": math.log(0.6), "banana": math.log(0.4)}
        cand_logprobs = {"apple": math.log(0.6), "banana": math.log(0.4)}
        self.assertAlmostEqual(calculate_kl_divergence(ref_logprobs, cand_logprobs), 0.0, places=5)

        # Slight shift -> small positive KL
        cand_logprobs_slight = {"apple": math.log(0.58), "banana": math.log(0.42)}
        kl = calculate_kl_divergence(ref_logprobs, cand_logprobs_slight)
        self.assertGreater(kl, 0.0)
        self.assertLess(kl, 0.01)

    def test_evaluate_quality_gate_all_pass(self):
        result = evaluate_quality_gate(
            token_match_rate=1.0,
            avg_kl_divergence=0.012,  # <= 0.02
            ppl_ref=8.50,
            ppl_cand=8.53,  # (8.53 - 8.50) / 8.50 = +0.35% (<= +0.5%)
            routing_mismatch_count=0,
        )
        self.assertTrue(result.passed)
        self.assertAlmostEqual(result.ppl_degradation_pct, 0.352941, places=3)
        self.assertEqual(len(result.failure_reasons), 0)

    def test_evaluate_quality_gate_fail_kl(self):
        result = evaluate_quality_gate(
            token_match_rate=1.0,
            avg_kl_divergence=0.028,  # > 0.02 -> FAIL
            ppl_ref=8.50,
            ppl_cand=8.52,
            routing_mismatch_count=0,
        )
        self.assertFalse(result.passed)
        self.assertTrue(any("KL Divergence" in r for r in result.failure_reasons))

    def test_evaluate_quality_gate_fail_ppl(self):
        result = evaluate_quality_gate(
            token_match_rate=1.0,
            avg_kl_divergence=0.010,
            ppl_ref=8.50,
            ppl_cand=8.60,  # (8.60 - 8.50) / 8.50 = +1.18% (> +0.5%) -> FAIL
            routing_mismatch_count=0,
        )
        self.assertFalse(result.passed)
        self.assertTrue(any("Perplexity" in r for r in result.failure_reasons))

    def test_evaluate_quality_gate_fail_greedy_mismatch(self):
        result = evaluate_quality_gate(
            token_match_rate=0.98,  # < 1.0 -> FAIL
            avg_kl_divergence=0.005,
            ppl_ref=8.50,
            ppl_cand=8.51,
            routing_mismatch_count=0,
        )
        self.assertFalse(result.passed)
        self.assertTrue(any("Greedy token match" in r for r in result.failure_reasons))

    def test_evaluate_quality_gate_fail_routing_bias(self):
        result = evaluate_quality_gate(
            token_match_rate=1.0,
            avg_kl_divergence=0.005,
            ppl_ref=8.50,
            ppl_cand=8.51,
            routing_mismatch_count=3,  # > 0 -> FAIL
        )
        self.assertFalse(result.passed)
        self.assertTrue(any("Routing" in r for r in result.failure_reasons))


if __name__ == "__main__":
    unittest.main()
