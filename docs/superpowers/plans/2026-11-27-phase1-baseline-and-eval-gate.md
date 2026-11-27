# Phase 1: ベースライン構築 & 品質ハーネス作成 実装計画（改訂版）

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 既存モデル `UD-IQ2_XXS` を削除する前に共通ベンチマークスイート（`scripts/bench_suite.py`）を先行実装して Strata + `UD-IQ2_XXS` の実測ベースラインを完全保存し、ユーザー確認の上で `UD-IQ1_M`（本体 139.8 GB + Engram 110.6 GB + DSpark Q8_0 8 GB）へ安全に入れ替える。その後、CUDA 13.5 / `sm_86` 向けに `llama.cpp` をビルドし、品質ゲート `scripts/eval_gate.py` を整備して、同一ベンチマーク条件での公式ベースラインを確定・比較記録する。

**Architecture:**
1. **共通ベンチマークスイート先行実装**: OpenAI 互換 API（`/v1/chat/completions`, `stream=true`）対応の `scripts/bench_suite.py` と固定プロンプト集（`benchmarks/prompts/`）を作成。コンテキスト長（512/4K/16K/32K/64K）、3系統タスク（コーディング、数学・論理推論 `reasoning_effort=75`、日本語要約・構造化）、Cold/Warm/マルチターン、Concurrency 1/2、決定論/推奨サンプリングを網羅。
2. **Strata + `UD-IQ2_XXS` ベースライン完全保存**: 現在稼働可能な Strata engine で全マトリクスを実測し、`benchmarks/results/strata_iq2xxs.json` に詳細結果（TTFT, tok/s, GPU VRAM, ホストRAM, SSD読込量, 生成テキスト全文）を記録。
3. **安全なモデル入れ替え**: ユーザー承認を得て `UD-IQ2_XXS`（305 GB）を削除、空き容量を 580 GB+ に拡張した上で、`UD-IQ1_M` + Engram (`IQ4_NL`) + DSpark (`Q8_0`) を配置。
4. **ビルド環境準備 & `llama.cpp` 特化ビルド**: CMake を導入し、Phase 0 で確認した CUDA 13.5 (`cu13`) および Ampere `sm_86`、NUMA 有効化（`-DGGML_NUMA=ON`）で `llama.cpp` をビルド。
5. **品質ゲート実装 & `llama.cpp` ベースライン確定**: 今後すべての最適化の合否判定となる `scripts/eval_gate.py`（Greedy一致率、PPL +0.5%以内、KLD 0.02以内、ルーティング改変検出）を整備し、NUMA NPS4 アフィニティ固定のもとで `llama-server` に対して全く同一の `bench_suite.py` を実行。Strata vs `llama.cpp` の直接比較表を `benchmarks/log.md` に生成。

**Tech Stack:** Python 3 (aiohttp / httpx, asyncio, NumPy, PyTorch), OpenAI 互換 API, C++ / CUDA (`sm_86`, NVCC 13.5), CMake, `llama.cpp`, Linux `numactl` (NPS4), `/proc/diskstats`, `nvidia-smi`

**Spec:** `GEMINI.md` (Phase 1: ベースライン構築 & 品質ハーネス作成、第4・5条 品質ゲートと禁止事項)

## Global Constraints
- 回答、実装計画、タスクリスト、ベンチマーク記録はすべて **日本語** で記述すること。
- ストレージは SSD 1 TB のため、大容量ファイル操作（`UD-IQ2_XXS` 削除、モデル 250.4 GB DL）の直前には必ず空き容量を確認し、**破壊的削除はユーザーの事前確認を必須とする**。
- **Strata + `UD-IQ2_XXS` のベンチマーク計測と結果保存が完了するまで、モデル削除を決して実行しないこと**。
- すべての最適化ステップは Git コミット単位で再現可能にし、計測結果を `benchmarks/log.md` に記録すること。
- ルーティング改変（VRAM 常駐 Expert への偏向バイアス）は全面禁止。品質ゲートを通過しない高速化は即座に却下。

## Review Focus
1. **ベンチマークスイートの公平性と網羅性**: TTFT (ms)、Prefill tok/s、Decode tok/s の計測がストリーミングチャンクのタイムスタンプから正確に算出されているか。
2. **キャッシュ分離とマルチターン測定**: Cold（初起動）、Warm（Prefix Cache 外し）、マルチターン（Prefix Cache ヒット時の TTFT）が意図通り測定されているか。
3. **ハードウェア監視の同期精度**: 推論実行中の各 GPU VRAM ピーク、ホスト RAM ピーク、SSD 累積読込量（`/proc/diskstats`）がバックグラウンドで正確にトラッキングされているか。
4. **Strata 実測データの保全**: `UD-IQ2_XXS` 削除前にすべての JSON ログおよび出力テキストが確実にディスクにフラッシュされていること。
5. **NUMA NPS4 アフィニティの整合性**: GPU0 (NUMA3), GPU1 (NUMA2), GPU2 (NUMA1) と CPU コア・メモリのバインドが正しく適用されているか。

---

### Task 1: 共通ベンチマークスイート（`scripts/bench_suite.py` + `benchmarks/prompts/`）の実装

**Files:**
- Create: `benchmarks/prompts/coding_512.json`
- Create: `benchmarks/prompts/coding_4k.json`
- Create: `benchmarks/prompts/coding_16k.json`
- Create: `benchmarks/prompts/coding_32k.json`
- Create: `benchmarks/prompts/math_512.json`
- Create: `benchmarks/prompts/math_4k.json`
- Create: `benchmarks/prompts/math_16k.json`
- Create: `benchmarks/prompts/math_32k.json`
- Create: `benchmarks/prompts/summary_512.json`
- Create: `benchmarks/prompts/summary_4k.json`
- Create: `benchmarks/prompts/summary_16k.json`
- Create: `benchmarks/prompts/summary_32k.json`
- Create: `scripts/bench_suite.py`
- Create: `tests/test_bench_suite.py`

**Interfaces:**
- Consumes: OpenAI 互換 API (`http://127.0.0.1:<port>/v1/chat/completions`)
- Produces: `benchmarks/results/<engine_model>.json`, コンソールレポート, `benchmarks/log.md` 追記フォーマット

- [ ] **Step 1: 固定プロンプト集 `benchmarks/prompts/` の作成**

各コンテキスト長（512, 4K, 16K, 32K）× 3系統タスクの JSON プロンプトを作成：
1. **コーディング (coding)**: Python/C++ のアルゴリズム実装、メモリリーク修正、並列データ構造の設計
2. **数学・論理推論 (math)**: 複雑な代数幾何、確率統計、パズル推論（`reasoning_effort=75` または DeepSeek-R1 思考モード互換プロンプト）
3. **日本語長文要約・構造化 (summary)**: 長文テキストの多角的一括要約、JSON スキーマ抽出、重要論点整理

- [ ] **Step 2: ベンチマークスイート単体テスト `tests/test_bench_suite.py` の作成 (TDD RED)**

モック HTTP サーバー（ストリーミング SSE レスポンスを返す）を立ち上げ、以下の測定精度をテスト：
- TTFT（最初のチャンクまでの所要ミリ秒）の計測
- Prefill tok/s および Decode tok/s の算出
- 決定論サンプリング vs 推奨サンプリングのリクエストパラメータ検証
- VRAM・RAM・SSD I/O 監視スレッドの開始・停止・ピーク取得
- JSON 結果保存と `log.md` テーブル生成

- [ ] **Step 3: テストを実行して FAIL を確認 (TDD RED)**

```bash
python3 tests/test_bench_suite.py
```
期待値: `bench_suite.py` 未実装による FAIL。

- [ ] **Step 4: `scripts/bench_suite.py` の実装 (TDD GREEN)**

実装内容:
- `httpx` または `urllib` / `asyncio` による非同期 OpenAI 互換クライアント
- 計測マトリクス制御:
  - コンテキスト長: 512, 4K, 16K, 32K（オプション 64K 引数 `--include-64k`）
  - サンプリング 2 系統:
    - 決定論: `temperature=0, seed=42, max_tokens=512`
    - 公式推奨: `temperature=1.0, top_p=1.0, max_tokens=1024`
  - キャッシュ条件:
    - Cold: 初回実行
    - Warm: 先頭トークンにランダム UUID を付与して Prefix Cache を外した純粋計測
    - Multi-turn: 同一セッション履歴を送信して Prefix Cache ヒット時の TTFT を実測
  - 並列条件: Concurrency=1 および Concurrency=2
- ハードウェアメトリクスロガー（別スレッドで 100ms 間隔サンプリング）:
  - GPU 0, 1, 2 の VRAM 使用量ピーク (`nvidia-smi --query-gpu=memory.used`)
  - システム RAM ピーク (`/proc/meminfo` の Active/MemTotal)
  - SSD 累積読込セクタ数 (`/proc/diskstats` の該当ディスク read sectors 差分)
- 出力制御:
  - `benchmarks/results/<name>.json` への詳細出力（全メタデータ、出力テキスト全文、統計値）
  - Markdown テーブル形式での標準出力および `benchmarks/log.md` への自動マージ

- [ ] **Step 5: テストの実行と PASS 確認 (TDD GREEN)**

```bash
python3 tests/test_bench_suite.py
```
期待値: 全テストケースが PASS すること。

- [ ] **Step 6: コミット**

```bash
git add benchmarks/prompts/ scripts/bench_suite.py tests/test_bench_suite.py
git commit -m "feat(phase1): implement common benchmark suite and fixed prompt matrix"
```

---

### Task 2: Strata + `UD-IQ2_XXS` の実測ベースライン完全保存

**Files:**
- Create: `scripts/run_strata_iq2xxs.sh`
- Create: `benchmarks/results/strata_iq2xxs.json`
- Modify: `benchmarks/log.md`

**Interfaces:**
- Consumes: `/home/inui/.local/bin/strata`, `/home/inui/デスクトップ/interests/local_llm/reports/model-comparison-20261108/runtime/deepseek/`
- Produces: 完全保存されたベンチマーク結果 JSON、`benchmarks/log.md` の Strata ベースラインレコード

- [ ] **Step 1: Strata 起動・ヘルスチェックスクリプト `scripts/run_strata_iq2xxs.sh` の作成**

- 配置パス・ファイルサイズの確認とログ出力 (`du -sh .../UD-IQ2_XXS`)
- 既存の `runtime/deepseek/config.json` を参照し、ポート 8081 で Strata を起動
- `/v1/models` または `/health` で起動完了（ready）をポーリング待機

- [ ] **Step 2: Strata + `UD-IQ2_XXS` に対する `bench_suite.py` の実行**

```bash
python3 scripts/bench_suite.py \
  --base-url "http://127.0.0.1:8081/v1" \
  --output "benchmarks/results/strata_iq2xxs.json" \
  --engine-name "Strata 0.2.21" \
  --model-name "DeepSeek-V4.1-Flash-UD-IQ2_XXS"
```
期待値:
- 全マトリクス（512/4K/16K/32K, 3系統タスク, Cold/Warm/Multi-turn, Concurrency 1/2, 決定論/推奨）の計測が正常に完了すること。
- 各ケースの TTFT, tok/s, 各GPU VRAM, RAM, SSD読込量が `benchmarks/results/strata_iq2xxs.json` に完全保存されること。

- [ ] **Step 3: Strata サーバーの停止と `benchmarks/log.md` の更新**

Strata プロセスを安全に終了させ、`benchmarks/log.md` に Strata ベースラインのサマリ表を固定記録。

- [ ] **Step 4: コミット**

```bash
git add scripts/run_strata_iq2xxs.sh benchmarks/results/strata_iq2xxs.json benchmarks/log.md
git commit -m "feat(phase1): record complete baseline for Strata + DeepSeek-V4.1 UD-IQ2_XXS"
```

---

### Task 3: ユーザー承認後の `UD-IQ2_XXS` 削除と `UD-IQ1_M` + DSpark の配置

**Files:**
- Create: `scripts/download_model.sh`
- Modify: `docs/hardware_profile.md`, `benchmarks/log.md`

**Interfaces:**
- Consumes: Hugging Face リポジトリ `unsloth/DeepSeek-V4.1-Flash-1017-GGUF`
- Produces: モデルファイル（`UD-IQ1_M` 本体 139.8 GB, Engram `IQ4_NL` 110.6 GB, DSpark `Q8_0` 8 GB）、空き容量 580 GB+

- [ ] **Step 1: ユーザー承認プロンプトの提示と `UD-IQ2_XXS`（305 GB）の削除**

```bash
# ユーザーから明示的な承認を得た後のみ実行
rm -rf /home/inui/デスクトップ/interests/local_llm/reports/model-comparison-20261108/model-q6k/UD-IQ2_XXS
df -h .
```
期待値: 空き容量が 288 GB から **580 GB+** に拡大すること。

- [ ] **Step 2: モデルダウンロードスクリプト `scripts/download_model.sh` の作成と実行**

ダウンロード対象:
1. `UD-IQ1_M` 本体 Shard (`DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00001-of-0000X.gguf` 等、約 139.8 GB)
2. Engram テーブル `IQ4_NL` (`engram-iq4_nl.gguf` 等、約 110.6 GB)
3. DSpark ドラフター `Q8_0` (`dspark-q8_0.gguf` 約 8 GB)
保存先: `models/deepseek-v4.1-flash-ud-iq1_m/`
ダウンロード中および完了後に `df -h` で容量を常時監視。

- [ ] **Step 3: ファイル整合性検証 (SHA256 / GGUF ヘッダ確認)**

ダウンロードされた全ファイルのサイズ・ヘッダが正しく GGUF であることを検証。

- [ ] **Step 4: コミット**

```bash
git add scripts/download_model.sh docs/hardware_profile.md benchmarks/log.md
git commit -m "feat(phase1): safely replace UD-IQ2_XXS with UD-IQ1_M and DSpark models"
```

---

### Task 4: CMake 環境準備 & `llama.cpp` CUDA 13.5 / `sm_86` 特化ビルド

**Files:**
- Create: `scripts/setup_env.sh`
- Create: `scripts/build_llamacpp.sh`
- Test: `llama-server --version`, `llama-cli --help`

**Interfaces:**
- Consumes: NVCC 13.5 (`cu13`), GCC 15, `sm_86`
- Produces: `third_party/llama.cpp/build/bin/llama-server`, `llama-cli`, `llama-bench`

- [ ] **Step 1: CMake 導入スクリプト `scripts/setup_env.sh` の作成と実行**

uv / pip またはスタンドアロンバイナリで CMake 3.26+ を導入し、PATH を設定。
```bash
bash scripts/setup_env.sh
cmake --version
```
期待値: CMake が利用可能になること。

- [ ] **Step 2: `llama.cpp` 特化ビルドスクリプト `scripts/build_llamacpp.sh` の作成とビルド**

- `third_party/llama.cpp` のクローン
- CMake ビルド設定:
  - `-DGGML_CUDA=ON`
  - `-DCMAKE_CUDA_ARCHITECTURES=86` (`sm_86` 特化)
  - `-DCMAKE_CUDA_COMPILER=<NVCC_PATH>`
  - `-DGGML_NUMA=ON` (NUMA サポート有効化)
  - `-DCMAKE_BUILD_TYPE=Release`
- ビルド実行 (`cmake --build build -j24`)

- [ ] **Step 3: ビルド生成物の動作検証**

```bash
./third_party/llama.cpp/build/bin/llama-cli --version
```
期待値: CUDA バックエンド (`sm_86`) を認識して正常に出力されること。

- [ ] **Step 4: コミット**

```bash
git add scripts/setup_env.sh scripts/build_llamacpp.sh
git commit -m "feat(phase1): build llama.cpp with CUDA 13.5 and sm_86 support"
```

---

### Task 5: 品質ゲートスクリプト `scripts/eval_gate.py` 実装 & `llama.cpp` + `UD-IQ1_M` ベースライン確定

**Files:**
- Create: `scripts/eval_gate.py`
- Create: `tests/test_eval_gate.py`
- Create: `scripts/run_llamacpp_iq1m.sh`
- Create: `benchmarks/results/llamacpp_iq1m.json`
- Modify: `benchmarks/log.md`

**Interfaces:**
- Consumes: `llama-server`, `scripts/bench_suite.py`, 基準ロジット・出力
- Produces: `scripts/eval_gate.py`, `benchmarks/results/llamacpp_iq1m.json`, Strata vs llama.cpp 比較表

- [ ] **Step 1: 自動品質ゲートスクリプト `scripts/eval_gate.py` の実装と検証**

GEMINI.md 第5条の要件を実装：
- `evaluate_quality(base_result, cand_result)`:
  - Greedy（`temp=0`）のトークン完全一致率 (100% 必須)
  - ロジット誤差（Cosine 類似度、L2 距離、Max 誤差）
  - Perplexity 悪化率 $\le +0.5\%$
  - 平均 KL Divergence $\le 0.02$
  - **ルーティング改変検出**: Top-K Expert 選択 ID の完全一致アサーション（常駐優先バイアスの排除）
- `tests/test_eval_gate.py` による TDD RED→GREEN 検証

- [ ] **Step 2: `llama-server` 起動スクリプト `scripts/run_llamacpp_iq1m.sh` の作成**

**NUMA NPS4 アフィニティ固定** を反映：
- GPU 0 (NUMA 3) / GPU 1 (NUMA 2) / GPU 2 (NUMA 1)
- `numactl --interleave=all` またはノードバインドによるメモリ配置
- ポート 8080 で `llama-server` を起動（DeepSeek-V4.1 `UD-IQ1_M` + Engram SSD オフロード + DSpark）

- [ ] **Step 3: `llama.cpp` + `UD-IQ1_M` に対する `bench_suite.py` の実行**

```bash
python3 scripts/bench_suite.py \
  --base-url "http://127.0.0.1:8080/v1" \
  --output "benchmarks/results/llamacpp_iq1m.json" \
  --engine-name "llama.cpp (CUDA 13.5 sm_86)" \
  --model-name "DeepSeek-V4.1-Flash-UD-IQ1_M"
```
期待値:
- 全マトリクスの計測が完了し、`benchmarks/results/llamacpp_iq1m.json` に保存されること。
- Strata + `UD-IQ2_XXS` との同一条件での TTFT、Prefill tok/s、Decode tok/s、各GPU VRAM、RAM、SSD読込量が直接比較可能になること。

- [ ] **Step 4: 比較サマリ表の `benchmarks/log.md` への生成とコミット**

Strata (`UD-IQ2_XXS`) vs `llama.cpp` (`UD-IQ1_M`) の直接比較マトリクス表を `benchmarks/log.md` に固定。
```bash
git add scripts/eval_gate.py tests/test_eval_gate.py scripts/run_llamacpp_iq1m.sh benchmarks/results/llamacpp_iq1m.json benchmarks/log.md
git commit -m "feat(phase1): complete official baseline for llama.cpp + UD-IQ1_M with eval gate"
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

- **GPU ↔ CPU 近接性**: GPU 0 は Node 3、GPU 1 は Node 2、GPU 2 は Node 1 に物理直結。
- **PCIe / NUMA 跨ぎ排除**: 各 GPU の通信・データ転送を対応するローカル NUMA ノードに閉じることで、CPU 間インターコネクト（SYS）の帯域浪費とレイテンシ増大を防ぐ。
- **Tier-3 MoE 計算**: コールド Expert 計算（約 35〜40 GB）を 4 ノードのローカルメモリに均等分散（各 9〜10 GB）し、各ノード 6 コア（12 スレッド）でローカルメモリから並列に AVX2 実行して合流する。
- **Tier-4 Engram SSD**: I/O 完了待機・キャッシュ管理スレッドを GPU アフィニティを持たない Node 0（CPU 0-5）に専任配置し、推論計算スレッド（Node 1〜3）のジッターを完全に防止する。
