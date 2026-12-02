# V1 技術引き継ぎサマリ（`v1-llamacpp-hybrid`）

- **凍結日**: 2026-11-30
- **最終コミット**: `9f9c7f5`（`feat/phase4-custom-forward`）
- **凍結タグ**: `v1-llamacpp-hybrid`
- **位置づけ**: `llama.cpp` ハイブリッド構成（V1）の最終状態。V2 は `llama.cpp` 非依存の完全自立型エンジンとして再実装する。

---

## 1. V1 最終到達点（`9f9c7f5` 時点）

| 項目 | 実測 |
| :--- | :--- |
| C=1 Decode（DSpark OFF） | **40.34〜46.18 tok/s**（プロンプト・N_gpu・CPU ブーストで変動） |
| C=2 集約（DSpark バイパス） | **60.5〜69.5 tok/s**（各 30〜35 tok/s） |
| GPU 単体上限（`DS41_SKIP_CPU=1`） | **57.76〜62.05 tok/s** |
| 200K KV の安定上限 | **`N_gpu=240`**（248/256 は専門家重みで OOM） |
| DSpark ON 最良 | **43.72 tok/s**（`p_min=0.25`, math_512, 128 tokens） |
| DSpark 受理率 | p25 math 45.5%、p50 63〜74%、p65 83〜90%（位置別 1 個目が大半） |
| 品質（KLD） | **0.039〜0.064**（Pure TP=1 基準。TP=2 分割と Prefill 起因） |

### 主要な確定事項
- CPU `IQ1_S` 自作 AVX2 カーネルは純正 `ggml_vec_dot_iq1_s_q8_K` と **`max_err=0`**。4tok 版も一致。
- Q2 の `gate+up+SWIGLU_CLAMP` 融合は `test-ds41-layer` で Layer 0 `max_abs=1.49e-07`, `cos=1.0`。
- Q4 の 4tok はマイクロベンチで 2×2tok 比 **約19%短縮**、Batch-4 **4.014 ms**。
- DSpark の KV rollback（`accept()` の `n+1` 以降削除）は実装済み。累積確度は平均受理長を短縮したため単独 `conf` に戻した。
- DSpark は OFF 比 +20% に届かず、**M3（Prefill 高速化）へ保留**。

---

## 2. V2 へ移植・流用する検証済み資産

| 資産 | パス | 内容 |
| :--- | :--- | :--- |
| NVLink P2P AllReduce | `third_party/llama.cpp/ggml/src/ggml-cuda/ds41-p2p-ar.cu` / `.cuh` | 決定的 FP32、0 ビット誤差、A6000×2 NVLink |
| 40 層フォワード | `third_party/llama.cpp/ggml/src/ggml-cuda/ds41-forward.cu` | 40 層数式、HC Sinkhorn、`float4` HC GEMV、Engram 並列ギャザー、単一 CUDA Graph、Q2 融合、4tok 分岐 |
| CPU MoE | `third_party/llama.cpp/src/ds41-hybrid-moe.cpp` / `.h` | Zen 2 AVX2 `IQ1_S`。`ds41_vec_dot_iq1_s_dual_q8_K`（1tok）、`...dual_2tok_q8_K`、`...dual_4tok_q8_K`、`...2tok_q8_K`、`...4tok_q8_K`。すべて純正と `max_err=0` |
| 品質ゲート | `scripts/eval_step2_3.py` | Teacher-forced CE-PPL / Top-10 KLD / Long-gen Greedy |
| ベンチ基盤 | `scripts/bench_suite.py` | 固定プロンプト・共通ベンチ |
| A/B 基盤 | `scripts/bench_m4_ab.py` | DSpark ON/OFF、p_min/n_max、受理統計、128-token A/B |
| パッチ資産 | `patches/` | Step 2-3c 〜 Step 4-7 の累積差分。`step4_7_q4_4tok_and_pmin_sweep.patch` が最終 |

### 移植時の注意
- パッチは `15fcfc7` からの累積スナップショット。最新状態は `patches/step4_7_q4_4tok_and_pmin_sweep.patch` と `patches/step4_6_dspark_kv_and_cumconf.patch` を参照。
- `third_party/llama.cpp` は独立 Git リポジトリ（メインからは `.gitignore` 対象）。V2 ではこのリポジトリに依存しない。

---

## 3. V2 で排除する `llama.cpp` 依存と既知の落とし穴

| 依存・問題 | 内容 | V2 の方針 |
| :--- | :--- | :--- |
| `ggml-backend-meta` | TP=2 のテンソル分割で KLD 0.04〜0.06。均等配置のため `N_gpu=240` が上限 | 自前の TP/EP 配置と FP32 AllReduce に統一 |
| `common/speculative.cpp` | DSpark が 4.4 ms/回の非 Graph 経路。`has_markov_context=false`、C=2 で draft を丸ごとバイパス | V2 では drafter を常時 Graph 内に置き、C=2 でも限定 draft を許可 |
| `llama-server` の待機 | CPU Mailbox が実質 50 億回スピン（`idle_spins > 5e9`） | ハイブリッド待機（短時間スピン→futex/condvar）を最初から実装 |
| `libllama` / `libggml` リンク | 汎用グラフ・メタバックエンド・大量の Dense カーネル（2,041 nodes/tok） | GGUF ローダーと Tokenizer 以外は自前実装 |
| `ggml` の CUDA Graph 分断 | AllReduce ごとに 121 サブグラフ | 1 トークン 1 Graph、AllReduce を Graph 内に閉じ込める |

### 参考調査レポート
- `docs/tp2_kld_root_cause_research.md`
- `docs/dspark_position_drop_research.md`
- `docs/dspark_exhaustive_audit.md`
- `docs/kv_and_strata_research.md`
- `docs/bottleneck_countermeasures_research.md`
- `docs/infra_and_ram_q4_plan.md`

---

## 4. 確定済みハードウェア・運用定数

| 項目 | 定数 |
| :--- | :--- |
| CPU | AMD EPYC 7402P。`boost=1`、`performance`、**3.35 GHz**、`-t 32`、`numactl --interleave=all` |
| GPU 0/1 | RTX A6000 48GB ×2、NVLink **101.7 GB/s**。GPU 0 は Xorg が約 2.5GB 占有するため非対称配分が必要 |
| GPU 2 | RTX 3090 24GB。**空き 14 GiB 以上を常時維持**、MoE/KV 配置禁止、DSpark 専任 |
| システム RAM | **空き 16 GiB 以上を絶対死守**。`DS41_RAM_GUARD`（6 GiB 停止 / 95 GiB 上限）を維持 |
| 本運用 KV | **200K Unified（`-c 204800 -np 2`、100K × 2 相当）**。FP16 で約 **645 MiB** |
| 200K の `N_gpu` | **240**（248/256 は OOM） |
| RTX 3090 DSpark | `Q8_0` 約 8GB、使用 7,960 MiB、空き 16,167 MiB |

### 禁止・注意
- `-kvu` は使用しない（DSV4 で KV が 2 倍になる）。
- RTX 3090 に MoE を置かない。A6000 の TP グループに混ぜない。
- 品質ゲートを通さずに速度だけを報告しない（KLD ≤ 0.02、CE-PPL ≤ +0.5%）。
- ルーティング改変は禁止。

---

## 5. V2 の開始点

- V1 のコードは `v1-llamacpp-hybrid` タグで凍結。
- V2 は `ds41-p2p-ar.cu` の AllReduce、`ds41-forward.cu` の 40 層数式、`ds41-hybrid-moe.cpp` の AVX2 カーネル、`eval_step2_3.py` / `bench_suite.py` を出発点にする。
- 最初のゲートは「DSpark なし C=1 80+ tok/s」と「KLD ≤ 0.02」。V1 の未達原因（TP=2 KLD、CPU MoE、DSpark 受理長）を V2 で再設計する。
