"""T1 の評価ハーネス厳格化に対する単体テスト（実機・モデルを使用しない）。"""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import eval_harness_strict as strict  # noqa: E402


class HarnessStrictTest(unittest.TestCase):
    def test_missing_reference_fields_are_listed_with_positions(self):
        entries = [
            {"target_token": "a", "target_nll": 1.0, "target_rank": 2},
            {"target_token": "b", "target_rank": 1},
            {"target_token": "c", "target_nll": 3.0},
        ]
        self.assertEqual(strict.missing_reference_fields(entries), [1, 2])
        with self.assertRaises(strict.HarnessError) as ctx:
            strict.validate_reference(entries)
        self.assertIn("1", str(ctx.exception))
        self.assertIn("2", str(ctx.exception))

    def test_candidate_missing_exact_fields_are_rejected(self):
        steps = [{"target_nll": 1.0, "target_rank": 2}, {"target_rank": 1}]
        with self.assertRaises(strict.HarnessError) as ctx:
            strict.validate_candidate(steps)
        self.assertIn("1", str(ctx.exception))

    def test_build_options_match_cmake_cache(self):
        cache = (
            "DS41_RMS_F4:BOOL=ON\n"
            "DS41_FA_WARP:BOOL=OFF\n"
            "DS41_CUDA_FMAD:BOOL=ON\n"
            "CMAKE_BUILD_TYPE:STRING=Release\n"
            "CMAKE_CUDA_ARCHITECTURES:STRING=86\n"
        )
        options = {
            "ds41_rms_f4": "ON",
            "ds41_fa_warp": "OFF",
            "ds41_cuda_fmad": "ON",
            "build_type": "Release",
            "cuda_architectures": "86",
        }
        self.assertEqual(strict.check_build_options(options, cache), [])

    def test_build_options_mismatch_is_reported(self):
        cache = "DS41_RMS_F4:BOOL=OFF\n"
        options = {"ds41_rms_f4": "ON"}
        self.assertEqual(
            strict.check_build_options(options, cache),
            [("ds41_rms_f4", "ON", "OFF")],
        )

    def test_determinism_compares_per_position_and_all_hash(self):
        run_a = {
            "sequences": [{"steps": [{"logits_hash": "aa"}, {"logits_hash": "bb"}]}],
            "logits_hash_all": "aabb",
        }
        run_b = {
            "sequences": [{"steps": [{"logits_hash": "aa"}, {"logits_hash": "cc"}]}],
            "logits_hash_all": "aacc",
        }
        self.assertEqual(
            strict.compare_logits_hashes(run_a, run_b),
            [(0, 1, "bb", "cc")],
        )
        with self.assertRaises(strict.HarnessError):
            strict.validate_determinism(run_a, run_b)

    def test_determinism_passes_when_hashes_match(self):
        run = {
            "sequences": [{"steps": [{"logits_hash": "aa"}]}],
            "logits_hash_all": "aa",
        }
        self.assertEqual(strict.compare_logits_hashes(run, dict(run)), [])
        strict.validate_determinism(run, dict(run))

    def test_outside_top20_details_use_exact_ranks_and_probabilities(self):
        ref = [
            {
                "target_token": "z",
                "target_nll": 4.0,
                "target_rank": 137,
                "target_prob": 0.0001,
                "top_probs": {"a": 0.7, "b": 0.2},
            },
            {
                "target_token": "a",
                "target_nll": 0.4,
                "target_rank": 1,
                "target_prob": 0.67,
                "top_probs": {"a": 0.67},
            },
        ]
        cand_sequences = [{"steps": [
            {"target_nll": 4.2, "target_rank": 129},
            {"target_nll": 0.4, "target_rank": 1},
        ]}]
        details = strict.outside_top20_details(ref, cand_sequences)
        self.assertEqual(len(details), 1)
        detail = details[0]
        self.assertEqual(detail["position"], 0)
        self.assertEqual(detail["ref_rank"], 137)
        self.assertEqual(detail["cand_rank"], 129)
        self.assertAlmostEqual(detail["ref_prob"], 0.0001)
        self.assertAlmostEqual(detail["cand_prob"], math.exp(-4.2))

    def test_outside_top20_cap_at_four_positions(self):
        ref = [{"target_token": "z", "target_rank": 100, "target_prob": 0.001}] * 6
        cand = {"sequences": [{"steps": [{"target_nll": 5.0, "target_rank": 99}] * 6}]}
        details = strict.outside_top20_details(ref, cand["sequences"])
        self.assertEqual(len(details), 4)
        self.assertEqual([d["position"] for d in details], [0, 1, 2, 3])

    def test_reference_generator_merges_exact_fields_and_reports_missing(self):
        ref = [
            {"target_token": "a", "top_probs": {"a": 0.5}},
            {"target_token": "b", "top_probs": {}},
        ]
        ref_eval = {"sequences": [{"steps": [
            {"target_nll": 0.7, "target_rank": 1, "top20": [[0, 0.5]]},
            {"target_nll": 2.1, "target_rank": 33, "top20": [[1, 0.4]]},
        ]}]}
        out = strict.merge_exact_fields(ref, ref_eval, vocab=["a", "b", "c"])
        self.assertEqual(out[0]["target_nll"], 0.7)
        self.assertEqual(out[0]["target_rank"], 1)
        self.assertEqual(out[1]["top_probs"], {"b": 0.4})
        # 語彙表なしでは既存の top_probs キーを保持する。
        kept = strict.merge_exact_fields(ref[:1], {"sequences": [{"steps": [
            {"target_nll": 0.7, "target_rank": 1, "top20": [[0, 0.5]]},
        ]}]})
        self.assertEqual(kept[0]["top_probs"], {"a": 0.5})

        bad_eval = {"sequences": [{"steps": [{"target_rank": 1, "top20": []}]}]}
        with self.assertRaises(strict.HarnessError) as ctx:
            strict.merge_exact_fields(ref[:1], bad_eval)
        self.assertIn("target_nll", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
