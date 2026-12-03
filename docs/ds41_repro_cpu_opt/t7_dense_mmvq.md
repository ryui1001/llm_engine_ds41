# T7：Dense MMVQ の自己完結移植ノート（Phase 3 → Phase 4 完了）

- 実施日：2026-12-04（Asia/Tokyo）
- 判定：**全 3 型採用（Q6_K / Q5_K / Q8_0）**
- 起点：`f55fee3`（Q8_0 採用コミット）。Phase 3 は `33f1be7`（Q6_K）・`39898e1`（Q5_K）・`f55fee3`（Q8_0）で逐段コミット済み。

## 移植したもの

- `engine_v2/mmvq_dense.cuh`（新規、423 行、MIT 表記保持）: llama.cpp `ggml-cuda/mmvq.cu` + `vecdotq.cuh`（GENERIC テーブルの SIMT パス）を DS41 layout（token-major output `dst[j*n_output + row]`、`ncols_dst = nt`、dense no fusion/ids）に特化・自己完結したカーネル。
  - 定数：QK_K=256 / QK8_1=32 / QK8_0=32 / VDR_Q5_K=VDR_Q6_K=VDR_Q8_0=2 / QI6_K=QI5_K=32 / QI8_0=QI8_1=8 / K_SCALE_SIZE=12 / QK8_1=32。
  - `warp_reduce_sum` は `__shfl_xor_sync` 版（llama.cpp 同一）。
  - Q6_K: `get_int_b2`+`get_int_b4`+`__dp4a`+低半精度 float 評価。Q5_K: `vec_dot_q5_K_q8_1_impl_vmmq` 同形（hash/scale 復元）。Q8_0: `vec_dot_q8_0_q8_1_impl_vmmq`（d/s 2 半精度）。
  - kernel: `mmvq_dense_kernel<T, nt, rpb>`。grid (⌈n_output/rpb⌉,1,1)、block (32,nwarps)。shared リダクション（nwarps 1–4）、warp 0 のみ出力。
  - GENERIC nwarps テーブル（sm_86）: nt 1–4 → 4 / nt 5–8 → 2 / else 1。two_rows_ncols1 は Q1_0/Q2_K/Q3_K/IQ1_S/IQ1_M のみ（Q6_K/Q5_K/Q8_0 は rpb=1、nt=1 non-small_k / rpb=2、nt=2–8）。small_k: nt=1 かつ blocks < nwarps * blocks_per_iter_1warp → rpb=nwarps=4。
- `engine_v2/decode_kernels.cu`: `launch_gemv_q8_1` の specialized 分岐に MMVQ パス（成功例 true 返却、不適合時は従来 warp 注入 fallback）。Q6_K / Q5_K / Q8_0 は**既定 ON**（採用済み）。`V2_MMVQ_DENSE` env var は Q6/5/8 の legacy 相同 — 現在は全型既定 ON のため通常は不要。`--unit` 専用の型単位切替は `test_mmvq_dense_parity` 内で直接 `launch_mmvq_typed` を呼ぶ。
- `engine_v2/tests/test_decode.cu`: `test_mmvq_dense_parity()`（Q6_K/Q5_K/Q8_0 × nt=1,2,4 × rows=1,9、per_row_blocks=1,2）— Q8_0 は n=32/64、Q6_K/Q5_K は n=256/512。max_abs ≤ 1e-3。

## 単体一致（`--unit`）

旧 `gemv_q8_1_kernel` generic path / specialized=false vs new MMVQ 経路（`launch_mmvq_typed`）: Q6_K/Q5_K/Q8_0 × nt=1,2,4 × rows=1,9 — **PASS（max_abs=0）**。非パディング 210B 含む全テストで misaligned address なし。

## 交互計測（control → candidate → control、各 8 サンプル中央値）

### Q6_K（採用）
- hyb1 nt=1: 47.977 → 47.790 → 47.828（|c1−c2|/c1 = 0.15%）。candidate < min 両隣。
- gpu-only nt=1 Graph ON: 27.103 → 27.068 → 27.173（0.26%）。candidate < 両隣。

### Q5_K（採用）
- hyb1 nt=1: 48.398 → 47.904 → 47.665（|c1−c2|/c1 = 1.55%）。candidate は両隣の間（control#1 勝ち・control#2 比 +0.48%）。
- gpu-only nt=1 Graph ON: 27.092 → 26.683 → 27.136（0.16%）。candidate < min 両隣。

### Q8_0（採用）
- hyb1 nt=1: 48.092 → 47.680 → 47.822（|c1−c2|/c1 = 0.56%）。candidate < min 両隣。
- gpu-only nt=1 Graph ON: 26.826 → 26.651 → 26.946（0.45%）。candidate < min 両隣。

### Q6_K + Q5_K + Q8_0（全既定 ON、Phase 4 実測）
- hyb1 nt=1: **47.748 ms/tok**（min 47.126 / max 48.482）
- hyb4 nt=4: **47.576 ms/tok**（min 46.969 / max 48.017）
- gpu-only nt=1 Graph ON: **26.704 ms/tok**（min 26.442 / max 27.062）
- gpu-only nt=1 Graph OFF: **28.840 ms/tok**（min 28.528 / max 29.090）
- MOE_CPU_EXPOSURE（hyb1、profile run ×2）: **21.46 / 21.97 ms/tok**
- プール壁時計 ≈ 26.6–26.9 ms/tok、実効 DRAM 帯域 ≈ 23.4–23.6 GB/s

## 品質・決定性ゲート

### Q6_K
- exact_delta_nll = **7.07e-05**（≤ +0.005）、Top-1 = **62/64**（≥ 61）、avg_top10_kld = **0.0269**（≤ 0.040）。logits_hash_all = `87c3f5650ac410c7`（control と同一 → ビット一致）。
- harness の `passed` は旧式基準（avg_top10_kld ≤ 0.045 & cand_ppl ≤ 2.95）で false — control でも同一の pre-existing 条件（cand_ppl 3.025）であり MMVQ 起因ではない。T7 の厳密基準は PASS。

### Q5_K
- exact_delta_nll = **−0.0009387**（≤ +0.005）、Top-1 = **62/64**、avg_top10_kld = **0.0276**。logits_hash_all = `50bfcdc535f70b4a`（旧路 `87c3f5650ac410c7` とは異なる — Q5_K 重み路に起因、ビット一致ではないが厳密基準内）。

### Q8_0（最終・既定 ON）
- exact_delta_nll = **−0.0009387**（≤ +0.005）、Top-1 = **62/64**、avg_top10_kld = **0.0276**。logits_hash_all = `50bfcdc535f70b4a`。control（Q6_K/Q5_K のみ）と**完全同一**（Q8_0 MMVQ はビット一致）。

### Phase 4 fresh 実行（全既定 ON）
- `ctest`: 3/3 PASS（loader-smoke / unit / verify-nt4、28.7 s）
- unittest（pytest 不在、`python3 -m unittest`）: **31/31 PASS**
- `--unit`: PASS（21 tests + parity）
- `--verify-nt4`: gpu-only/hybrid とも elements=517120 mismatches=0 max_abs=0
- `--verify-nt4-strict`: logits positions=4 elements=517120 mismatches=0 / KV IDs layers=38 positions=4 compared=152 mismatches=0
- `--verify-graph`: nt=1 steps 0-11 max_abs=0
- `ldd`: llama/ggml 依存なし（NEEDED = libcudart.so.13 等のみ）
- 環境: GPU0 43℃ / 48518 MiB free、GPU1 40℃ / 48524 MiB free、GPU2 (maya-ik2) 71℃ / 3908 MiB free、MemAvailable 113 GiB
- eval 2プロセスハッシュ一致: Harness内蔵検査 PASS（JSON 出力時点）

## 採否

| 型 | hyb1 勝ち | gpu-only 勝ち | 他方悪化 ≤ 1.5% | 品質・決定性 | 判定 |
|---|---|---|---|---|---|
| Q6_K | ✅（47.790 < 47.977/47.828） | ✅（27.068 < 27.103/27.173） | 0% / 0% | 全 PASS | **採用** |
| Q5_K | partial（47.904 vs 48.398/47.665、間＝+0.48% vs min） | ✅（26.683 < 27.092/27.136） | hyb1 +0.48% ≤ 1.5% | 全 PASS | **採用** |
| Q8_0 | ✅（47.680 < 48.092/47.822） | ✅（26.651 < 26.826/26.946） | 0% / 0% | 全 PASS | **採用** |

## 制約確認（S4 / S6 / S5）

- S4: `ldd build_v2/v2-test-decode` に libllama / libggml 依存なし。`engine_v2/mmvq_dense.cuh` は MIT 表記保持。`third_party/llama.cpp/` 参照は存在しない（`grep -rn -E '#include .*(llama|ggml)' engine_v2/` 空）。
- S5: Top-6 ルーティング改変なし。
- S6: `-use_fast_math` 未使用、CUDA 内 `double` 未使用。
- S7: 未追跡ファイル（Testing/、benchmarks/results/*.json、logs/*.log 等）は原状維持・コミット除外。
- 温度: 全 GPU < 85℃（ピーク 71℃、measured at final check）。

## 実測 FILL（Phase 4 採否確定の値）

- Q6_K の結果: 採用（ビット一致）
- Q5_K の結果: 採用（厳密基準内、ビット一致ではない）
- Q8_0 の結果: 採用（ビット一致）
- SHEXP 共有可否: 確認していない（T7 は dense GEMV のみ、SHEXP は未着手 — R1–R15 再探索禁止）
- MIT 表記保持ファイル: `engine_v2/mmvq_dense.cuh` 先頭（llama.cpp `mmvq.cu` / `vecdotq.cuh` 由来、ggml-org、MIT）
