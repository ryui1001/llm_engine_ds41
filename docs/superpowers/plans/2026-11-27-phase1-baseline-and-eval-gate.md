# Phase 1: ベースライン構築 & 品質ハーネス作成 実装計画

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `UD-IQ2_XXS` の先行実績記録・空き容量確保・CMake準備を行い、自動採点ハーネス `scripts/eval_gate.py` を先行開発した上で、CUDA 13.5 / `sm_86` 対応の `llama.cpp` をビルドし、ターゲットモデル `UD-IQ1_M`（本体 139.8 GB + Engram 110.6 GB + DSpark Q8_0 8 GB）の公式ベースライン性能（Prefill / Decode `tok/s`）および基準出力を確定・固定する。

**Architecture:**
1. **先行実績・リファレンス記録**: 既存の Strata + `UD-IQ2_XXS`（305 GB）の実測値（Prefill 416.6 tok/s, Decode 37.1 tok/s）を記録し、ユーザー確認を経て削除・空き容量 580 GB+ を確保。
2. **ビルド環境準備**: CMake を導入し、Phase 0 で同定した CUDA 13.5 (`cu13`) ツールチェーンと連動。
3. **品質ゲート先行実装 (`eval_gate.py`)**: 今後すべての最適化の合否判定となる基準（Greedy 一致率 100%、PPL 悪化 +0.5% 以内、KL Divergence 0.02 以内、ルーティング改変禁止アサーション）をテスト駆動で開発。
4. **`llama.cpp` 特化ビルド**: CUDA 13.5 / `sm_86` / Ampere 向けに `llama.cpp` をビルド。
5. **モデル配置 & ベースライン計測**: `UD-IQ1_M` + Engram (`IQ4_NL`) + DSpark を配置し、NUMA NPS4（GPU0=NUMA3, GPU1=NUMA2, GPU2=NUMA1）固定のもとでベースライン推論を実行、`benchmarks/log.md` に記録。

**Tech Stack:** C++ / CUDA (`sm_86`, NVCC 13.5), CMake, Python 3 / NumPy / PyTorch (`eval_gate.py`), `llama.cpp`, Hugging Face Hub CLI / `hf` / `download.py`, Linux `numactl` (NPS4)

**Spec:** `GEMINI.md` (Phase 1: ベースライン構築 & 品質ハーネス作成、第4・5条 品質ゲートと禁止事項)

## Global Constraints
- 回答、実装計画、タスクリスト、ベンチマーク記録はすべて **日本語** で記述すること。
- ストレージは SSD 1 TB のため、大容量ファイル操作（`UD-IQ2_XXS` 削除、モデル 250.4 GB DL）の直前には必ず空き容量を確認し、破壊的削除はユーザーの事前確認を得ること。
- すべての最適化ステップは Git コミット単位で再現可能にし、計測結果を `benchmarks/log.md` に記録すること。
- ルーティング改変（VRAM 常駐 Expert への偏向バイアス）は全面禁止。品質ゲートを通過しない高速化は即座に却下。

## Review Focus
1. **品質ゲートの厳格性 (`eval_gate.py`)**: Greedy 完全一致、KLD 0.02 以内、PPL +0.5% 以内の計算ロジックが浮動小数点誤差や数値不安定性を排除して正しく動作するか。
2. **ルーティング改変検出**: エキスパート選択 ID の一致率を検証し、ベースラインと異なるルーティングが行われた場合に確実に FAIL 判定できるか。
3. **NUMA NPS4 バインドの正確性**: GPU 0 (NUMA 3), GPU 1 (NUMA 2), GPU 2 (NUMA 1) と CPU スレッド／メモリ割り当ての整合性。
4. **Strata 先行実績との整合**: `UD-IQ2_XXS` の記録（Prefill 416.6 tok/s, Decode 37.1 tok/s）を失わずにベンチマークログに引き継ぐこと。
5. **SSD 空き容量の安全マージン**: モデル配置後も常に 50 GB 以上の空きを保ち、システムクラッシュを防ぐこと。

---

### Task 1: Strata 先行実績の記録・モデル入れ替え確認と CMake 環境準備

**Files:**
- Modify: `benchmarks/log.md`
- Create: `scripts/setup_env.sh`
- Test: `cmake --version` の確認

**Interfaces:**
- Consumes: `reports/model-comparison-20261108/REPORT.md`, `df -h`
- Produces: 記録済み `benchmarks/log.md`, 拡張された空き容量 (580GB+), 稼働可能な `cmake` コマンド

- [ ] **Step 1: Strata + `UD-IQ2_XXS` の先行実測値を `benchmarks/log.md` に記録**

`REPORT.md` より以下の実測値を `benchmarks/log.md` のリファレンスセクションに記載：
- モデル: DeepSeek-V4.1-Flash UD-IQ2_XXS (305 GB) + Engram Q6_K (161.3 GB)
- エンジン: Strata engine 0.1.58 (`--mmap-experts on`, context 200,000)
- 実測値: 未キャッシュ Prefill 416.6 tok/s / Decode 37.1 tok/s / 継続Prefill 248.1 ms

- [ ] **Step 2: ユーザー承認を得て `UD-IQ2_XXS`（305 GB）を削除し、空き容量を確認**

```bash
# 実行直前にユーザーに最終確認を取り、以下のパスを削除
rm -rf /home/inui/デスクトップ/interests/local_llm/reports/model-comparison-20261108/model-q6k/UD-IQ2_XXS
df -h .
```
期待値: 空き容量が 288 GB から 580 GB+ に拡大すること。

- [ ] **Step 3: `cmake` の導入スクリプト `scripts/setup_env.sh` の作成と実行**

uv / pip またはバイナリ経由で CMake を導入し、CUDA 13.5 への環境変数（`PATH`, `CUDA_HOME`, `LD_LIBRARY_PATH`）を設定するスクリプトを作成：
```bash
bash scripts/setup_env.sh
cmake --version
```
期待値: CMake 3.26+ が正常に実行できること。

- [ ] **Step 4: コミット**

```bash
git add benchmarks/log.md scripts/setup_env.sh
git commit -m "feat(phase1): record Strata reference, free disk space, and prepare CMake environment"
```

---

### Task 2: 自動品質・性能検証スクリプト `scripts/eval_gate.py` の実装

**Files:**
- Create: `scripts/eval_gate.py`
- Create: `tests/test_eval_gate.py`
- Test: `pytest tests/test_eval_gate.py` または `python3 -m unittest`

**Interfaces:**
- Consumes: 基準ロジット／トークン列、候補ロジット／トークン列、Perplexity 評価データ
- Produces: 判定結果（PASS / FAIL）、PPL 悪化率 (%), 平均 KLD, Greedy 一致率 (%)

- [ ] **Step 1: 品質ゲート仕様のテストコード `tests/test_eval_gate.py` を作成**

テストケース:
1. 同一トークン列・同一ロジット: 一致率 100%, KLD 0.0, PPL 差 0.0% -> PASS
2. 許容範囲内の微小誤差 (KLD 0.015, PPL +0.3%): -> PASS
3. KLD 0.02 超過 (KLD 0.025): -> FAIL
4. PPL 悪化 +0.5% 超過 (PPL +0.8%): -> FAIL
5. ルーティング Expert ID の不一致検出: -> FAIL

- [ ] **Step 2: テストを実行して FAIL を確認 (TDD RED)**

```bash
python3 tests/test_eval_gate.py
```
期待値: `eval_gate.py` 未実装による FAIL。

- [ ] **Step 3: `scripts/eval_gate.py` の実装 (TDD GREEN)**

実装内容:
- `compare_logits(base_logits, cand_logits)`: L2距離、Max絶対誤差、コサイン類似度、KL Divergence ($D_{KL}(P \parallel Q) = \sum P \log(P/Q)$) の算出
- `compare_tokens(base_tokens, cand_tokens)`: 完全一致率、先頭不一致トークン位置の特定
- `evaluate_ppl_delta(base_ppl, cand_ppl)`: $\Delta \text{PPL} = (\text{cand} - \text{base}) / \text{base} \times 100\%$ の算出
- `assert_routing_identical(base_routes, cand_routes)`: Top-K Expert ID の完全一致検証
- コマンドライン引数（CLI インターフェース）対応（基準 JSON と候補 JSON の比較レポート出力）

- [ ] **Step 4: テストの実行と PASS 確認 (TDD GREEN)**

```bash
python3 tests/test_eval_gate.py
```
期待値: 全テストケースが PASS すること。

- [ ] **Step 5: コミット**

```bash
git add scripts/eval_gate.py tests/test_eval_gate.py
git commit -m "feat(phase1): implement and verify automatic evaluation gate script"
```

---

### Task 3: `llama.cpp` の CUDA 13.5 / `sm_86` 特化ビルド

**Files:**
- Create: `scripts/build_llamacpp.sh`
- Test: ビルドされた `llama-cli --version` / `llama-bench --help`

**Interfaces:**
- Consumes: NVCC 13.5, CMake, GCC 15, `sm_86`
- Produces: `third_party/llama.cpp/build/bin/llama-cli`, `llama-bench`, `llama-server`

- [ ] **Step 1: ビルド自動化スクリプト `scripts/build_llamacpp.sh` の作成**

- `third_party/llama.cpp` へのクローン（公式 master）
- CMake 設定フラグ:
  - `-DGGML_CUDA=ON`
  - `-DCMAKE_CUDA_ARCHITECTURES=86` (`sm_86` 特化)
  - `-DCMAKE_CUDA_COMPILER=<NVCC_PATH>`
  - `-DCMAKE_BUILD_TYPE=Release`
  - NUMA サポート有効化: `-DGGML_NUMA=ON`
- ビルド実行 (`make -j24` または `cmake --build build -j24`)

- [ ] **Step 2: ビルドの実行とバイナリ検証**

```bash
bash scripts/build_llamacpp.sh
```
期待値: エラーなくビルドが完了し、`llama-cli` が CUDA バックエンド (`sm_86`) を認識してバージョン表示すること。

- [ ] **Step 3: コミット**

```bash
git add scripts/build_llamacpp.sh
git commit -m "feat(phase1): add build script for llama.cpp with CUDA 13.5 and sm_86"
```

---

### Task 4: `UD-IQ1_M` モデル・Engram・DSpark の配置とベースライン確定

**Files:**
- Create: `scripts/download_model.sh`
- Create: `scripts/run_baseline.sh`
- Modify: `benchmarks/log.md`

**Interfaces:**
- Consumes: Hugging Face モデルリポジトリ `unsloth/DeepSeek-V4.1-Flash-1017-GGUF`
- Produces: モデルファイル（`UD-IQ1_M` 本体, Engram `IQ4_NL`, DSpark `Q8_0`）、ベースライン測定値（tok/s, VRAM/RAM, 基準ロジット）

- [ ] **Step 1: ダウンロード自動化スクリプト `scripts/download_model.sh` の作成と実行**

対象ファイル:
- `UD-IQ1_M` 本体 Shard (合計約 139.8 GB)
- Engram テーブル `IQ4_NL` (約 110.6 GB)
- DSpark ドラフター `Q8_0` (約 8 GB)
※ダウンロード前後に必ず `df -h` で残容量を監視。

- [ ] **Step 2: ベースライン実行スクリプト `scripts/run_baseline.sh` の作成**

NUMA NPS4 最適アフィニティを反映：
- GPU 0 (NUMA 3) / GPU 1 (NUMA 2) / GPU 2 (NUMA 1)
- `numactl --interleave=all` または特定ノードバインドでのメモリ配置
- 公式推奨サンプリング（`temp=1.0`, `top_p=1.0`）での推論速度（Prefill / Decode `tok/s`）
- 決定論チェック（`temp=0`）での基準ロジットおよび出力トークン列のファイル保存（`benchmarks/baseline_logits.json`）

- [ ] **Step 3: ベースライン実行と結果の記録**

```bash
bash scripts/run_baseline.sh
```
期待値:
- エラーなく推論が完了すること。
- Prefill / Decode `tok/s`、VRAM 使用量（各 GPU）、RAM 使用量が取得できること。
- 基準ロジットが保存されること。

- [ ] **Step 4: `benchmarks/log.md` へのベースライン記録とコミット**

```bash
git add scripts/download_model.sh scripts/run_baseline.sh benchmarks/log.md
git commit -m "feat(phase1): benchmark official baseline for DeepSeek-V4.1-Flash UD-IQ1_M"
```

---

## Phase 2 以降のアーキテクチャ設計メモ（NUMA NPS4 アフィニティ方針）

Phase 0 の実機診断で判明した NUMA ノード構成（4ノード NPS4）に基づく最適配置戦略：

```
+-----------------------------------------------------------------------------------+
| NUMA Node 0 (CPU 0-5, 24-29)   : OS / I/O スレッド / io_uring (Tier-4 Engram SSD) |
+-----------------------------------------------------------------------------------+
| NUMA Node 1 (CPU 6-11, 30-35)  : RTX 3090 (Tier-2: DSpark 8GB + 隠れ層並列)       |
+-----------------------------------------------------------------------------------+
| NUMA Node 2 (CPU 12-17, 36-41) : RTX A6000 #1 (Tier-1: TP=2 / EP=2 NVLink)      |
+-----------------------------------------------------------------------------------+
| NUMA Node 3 (CPU 18-23, 42-47) : RTX A6000 #0 (Tier-1: TP=2 / EP=2 NVLink)      |
+-----------------------------------------------------------------------------------+
```

- 各 GPU に対応する CPU コアおよびローカルメモリ（各約 32 GB）を完全分離し、NUMA を跨ぐ無駄な PCIe / メモリアクセスを排除する。
- Tier-3 のコールド Expert 計算は各ノードのローカルメモリに分散配置し、該当ノードの 6 コア (12 スレッド) で並行実行する。
