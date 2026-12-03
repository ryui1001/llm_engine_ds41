"""オフライン解析スクリプトの単体テスト（GPU・モデルを使用しない）。"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import analyze_cpu_bound as cpu  # noqa: E402
import analyze_layer_placement as placement  # noqa: E402
import analyze_speculative_gate as spec_gate  # noqa: E402
import gen_layer_hot_placement as gen_placement  # noqa: E402


LOG = """[cpu-moe-breakdown] mode=hybrid nt=1 tokens=8
  (i) router_ready→D2H 完了        9.4843
  (iii) 投入→最初のワーカー開始     0.9767
  プール壁時計（submit→wait_idle）  26.3850
"""


class OfflineAnalysisTest(unittest.TestCase):
    def test_parse_cpu_timing_log(self):
        parsed = cpu.parse_cpu_timing_log(LOG)
        self.assertAlmostEqual(parsed["s1_router_to_copy_done"], 9.4843)
        self.assertAlmostEqual(parsed["s3_wakeup"], 0.9767)
        self.assertAlmostEqual(parsed["wall_span"], 26.3850)

    def test_judge_gpu_side_wait(self):
        result = cpu.judge(d2h_wait_ms=9.48, gpu_before_router_ms=9.50,
                           exposed_cpu_ms=5.0, hot_cycles=100.0,
                           cold_cycles=105.0, v1_hot_cycles=90.0,
                           huge_pages_applied=True)
        self.assertEqual(result["conclusion"], "GPU側主因・CPU非律速")
        self.assertIsNone(result["t6_path"])

    def test_judge_cpu_bound(self):
        result = cpu.judge(d2h_wait_ms=9.48, gpu_before_router_ms=9.50,
                           exposed_cpu_ms=22.5, hot_cycles=100.0,
                           cold_cycles=105.0, v1_hot_cycles=90.0,
                           huge_pages_applied=True)
        self.assertEqual(result["conclusion"], "CPU律速")

    def test_judge_memory_bound(self):
        result = cpu.judge(d2h_wait_ms=9.48, gpu_before_router_ms=5.00,
                           exposed_cpu_ms=5.0, hot_cycles=100.0,
                           cold_cycles=170.0, v1_hot_cycles=90.0,
                           huge_pages_applied=False)
        self.assertEqual(result["conclusion"], "メモリ律速")
        self.assertEqual(result["t6_path"], "B")

    def test_judge_compute_bound(self):
        result = cpu.judge(d2h_wait_ms=9.48, gpu_before_router_ms=5.00,
                           exposed_cpu_ms=5.0, hot_cycles=120.0,
                           cold_cycles=125.0, v1_hot_cycles=90.0,
                           huge_pages_applied=True)
        self.assertEqual(result["conclusion"], "計算律速")
        self.assertEqual(result["t6_path"], "A")

    def test_parse_smaps_sums_selected_mapping(self):
        text = """7f0000000000-7f0000400000 rw-s 00000000 00:01 1 /models/w.gguf
Size:              4096 kB
FilePmdMapped:     2048 kB
AnonHugePages:     1024 kB
7f1000000000-7f1000100000 rw-p 00000000 00:00 0
Size:              1024 kB
AnonHugePages:     1024 kB
"""
        result = cpu.parse_smaps(text, "w.gguf")
        self.assertEqual(result["Size_kb"], 4096)
        self.assertEqual(result["FilePmdMapped_kb"], 2048)
        self.assertEqual(result["AnonHugePages_kb"], 1024)

    def test_layer_frequencies_and_hot_sets(self):
        records = [
            {"doc": "train-a", "token": 0, "layers": {"0": [5, 7], "1": [2]}},
            {"doc": "train-a", "token": 1, "layers": {"0": [5, 9], "1": [2]}},
            {"doc": "train-b", "token": 0, "layers": {"0": [5], "1": [3]}},
        ]
        freq = placement.layer_frequencies(records)
        self.assertEqual(freq[0][5], 3)
        self.assertEqual(freq[1][2], 2)
        hot = placement.hot_sets(freq, {0: 1, 1: 1})
        self.assertEqual(hot[0], {5})
        self.assertEqual(hot[1], {2})

    def test_expected_cpu_hits_and_union_sizes(self):
        records = [
            {"doc": "eval-a", "token": 0, "layers": {"0": [5, 6], "1": [2]}},
            {"doc": "eval-a", "token": 1, "layers": {"0": [5, 7], "1": [3]}},
            {"doc": "eval-a", "token": 2, "layers": {"0": [6, 7], "1": [2]}},
        ]
        hot = {0: {5}, 1: {2}}
        hits = placement.expected_cpu_hits(records, hot)
        self.assertEqual(hits["per_layer_cpu_hits"][0], 4)
        self.assertEqual(hits["per_layer_cpu_hits"][1], 1)
        self.assertAlmostEqual(hits["cpu_hits_per_token"], 5 / 3)

        unions = placement.union_sizes(records, hot, ks=(0, 1, 3))
        self.assertEqual(unions[0][0], {6})
        self.assertEqual(unions[0][1], set())
        self.assertEqual(unions[1][0], {6, 7})
        self.assertEqual(unions[1][1], {3})
        self.assertEqual(unions[3][0], {6, 7})
        self.assertEqual(unions[3][1], {3})

    def test_train_eval_series_must_be_independent(self):
        train = [{"doc": "train-a", "token": 0, "layers": {}},
                 {"doc": "eval-a", "token": 0, "layers": {}}]
        eval_records = [{"doc": "eval-a", "token": 0, "layers": {}}]
        with self.assertRaises(placement.SampleOverlapError):
            placement.assert_independent(train, eval_records)

    def test_build_placement_uses_frequency_order(self):
        freq = {0: {5: 3, 9: 2, 7: 2}, 1: {2: 4}}
        plan = gen_placement.build_placement(freq, gpu_per_layer={0: 2, 1: 1}, layers=2)
        self.assertEqual(plan["0"], [5, 7])
        self.assertEqual(plan["1"], [2])
        legacy = gen_placement.build_placement({}, gpu_per_layer={0: 2}, layers=2, legacy=True)
        self.assertEqual(legacy, {"0": [], "1": []})

    def test_speculative_tau_and_speedup(self):
        rates = [0.8, 0.5, 0.25, 0.1]
        tau = spec_gate.expected_accepted_tokens(rates)
        self.assertAlmostEqual(tau, 1 + 0.8 + 0.4 + 0.1 + 0.01)
        speedup = spec_gate.speedup(tau, t_verify=40.0, t1=30.0, t_draft=5.0)
        self.assertAlmostEqual(speedup, tau / (40.0 / 30.0 + 5.0 / 30.0))

    def test_speculative_gate_and_s2_comparison(self):
        gate = spec_gate.investment_gate(t1=30.0, t_verify=42.0)
        self.assertTrue(gate["passed"])
        gate_fail = spec_gate.investment_gate(t1=48.0, t_verify=72.0)
        self.assertFalse(gate_fail["passed"])
        comparison = spec_gate.compare_candidates(
            {"name": "DFly2", "new_3090_allocation_mib": 0},
            {"name": "3090 expert server", "new_3090_allocation_mib": 2048},
        )
        self.assertEqual(comparison["server3090"]["status"], "S2違反")

    def test_cli_writes_json_without_touching_gpu(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log = root / "timing.log"
            log.write_text(LOG, encoding="utf-8")
            out = root / "out.json"
            code = cpu.main([
                "--log", str(log), "--gpu-before-router", "9.50",
                "--exposed-cpu", "5.0", "--hot-cycles", "100",
                "--cold-cycles", "105", "--v1-hot-cycles", "90",
                "--huge-pages", "1", "--out", str(out),
            ])
            self.assertEqual(code, 0)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(data["conclusion"], "GPU側主因・CPU非律速")


if __name__ == "__main__":
    unittest.main()
