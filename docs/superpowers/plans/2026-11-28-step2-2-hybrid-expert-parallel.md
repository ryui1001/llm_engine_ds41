# Step 2-2: DeepSeek-V4.1 エキスパート単位非同期 CPU/GPU 並列実行 ＋ Engram RAM スラッシング防止 実装計画

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** DeepSeek-V4.1-Flash (`UD-IQ1_M`) において、直列ボトルネック（CPU MoE 22.33 ms / GPU 19.20 ms）を解消し、Zero PCIe Upload エキスパート単位ハイブリッド並列（GPU 78% / EPYC CPU 22%）＋ CUDA Mailbox 低遅延同期（~3 µs）＋ RAM スラッシング防止により、品質ゲート（Greedy 100% 一致・KLD ≤ 0.02・PPL 悪化 ≤ +0.5%）を維持した上で **目標 35〜45+ tok/s** を達成する。

**Architecture:** 
1. **ロード高速化・メモリ保護**: `MAP_POPULATE` 回避と GPU 転送直後の `POSIX_MADV_DONTNEED` により起動時間を 3〜5 分から 1 分以内に短縮。CPU MoE 領域（約 30 GB）を `mlock` 保護し、Engram テーブル（110.6 GB）アクセスによる RAM スラッシング・SSD 再読込（111〜167 MB/s）を完全抑止。
2. **Zero PCIe Upload エキスパート並列**: 各層 384 エキスパートを「GPU 常駐（約 300 個）」と「NUMA インターリーブ RAM 常駐（約 84 個）」に配分。デコード中の PCIe 重み転送は行わず、ミス分は EPYC CPU（`-t 32`）が RAM 上で直接 GEMV 計算し、数 KB のベクトルのみやり取りする。
3. **Pinned Memory 低遅延 CUDA Mailbox 同期**: `ggml_backend_sched` の重い同期（~180 µs / 層）を廃止し、Pinned RAM 上のフラグ（~3 µs）を介して GPU ストリームと EPYC CPU ワーカーを完全非同期オーバーラップ実行。
4. **ホットエキスパート優先配置**: Top-6 のルーティング選択アルゴリズム自体は一切改変せず、頻度統計に基づきホットな 300 エキスパートを GPU 常駐側に配置して CPU 負荷を最小化。

**Tech Stack:** C++17, CUDA 12.8, POSIX mmap/mlock, NUMA libnuma, `llama.cpp` (custom minimal patch), Python 3.10

**Spec:** `/home/inui/デスクトップ/interests/local_llm/local-engine_ds41/GEMINI.md` および Step 2-2 ユーザー要求仕様

## Global Constraints

- **言語**: 回答、計画書、ログ、コミットメッセージはすべて日本語で記述する。
- **品質ゲート（絶対厳守・GEMINI.md ルール 5）**:
  - MoE の Top-K ルーティング改変（常駐優先バイアス）は全面禁止。ベースラインと全く同一のエキスパートを選択すること。
  - Greedy（`temp=0`）一致率 100%、KL Divergence ≤ 0.02、Perplexity 悪化 ≤ +0.5% を自動検証する（`scripts/eval_gate.py`）。
- **ハードウェア・スレッド制約**:
  - CPU スレッド数は `-t 32` を厳守（48 スレッドは SMT 競合により 3.7 tok/s に暴落するため絶対に使用禁止）。
  - デコード中の PCIe 重み転送は行わない（Zero PCIe Upload）。入出力ベクトル（数 KB）のみを転送。
- **再現性**: 各ステップを Git コミット単位で再現可能にし、`benchmarks/log.md` に記録する。

## Review Focus

1. **モデルロード時のメモリ肥大化**: `MAP_POPULATE` や一括 prefetch により 128 GB RAM が枯渇して起動不能にならないこと。
2. **Engram アクセス時のページスラッシング**: デコード中に `vmstat 1` でスワップアウト（`so`）や SSD 再読込（`bi` > 10 MB/s）が発生しないこと。
3. **Mailbox 同期のデッドロック・レースコンディション**: GPU と CPU ワーカーのスピンウェイトでメモリバリア・アトミック操作が正しく機能し、ハングしないこと。
4. **浮動小数点数値誤差**: GPU と CPU の計算結果を合算した際、配置固定モードで `scripts/eval_gate.py` の Greedy 100% 一致を達成すること。
5. **DSpark 併用時の安定性**: RTX 3090（GPU 2）に DSpark 8 GB を配置した状態でも OOM を起こさず動作すること。

---

### Task 2-2a: モデルロード高速化 ＋ RAM スラッシング防止パッチ

**Files:**
- Create: `patches/step2_2a_fastload_ram_guard.patch`
- Modify: `third_party/llama.cpp/src/llama-mmap.cpp`, `third_party/llama.cpp/src/llama-model-loader.cpp`
- Test: `scripts/test_ram_guard.sh`

**Interfaces:**
- Consumes: `llama_mmap::impl`, `llama_model_loader::load_all_data`
- Produces: 
  - 高速 mmap フラグ制御（`MAP_POPULATE` 回避）
  - GPU ロード完了直後のホスト側 `POSIX_MADV_DONTNEED` 呼び出し
  - CPU MoE 領域の `mlock` 保護機構

- [ ] **Step 1: RAM スラッシング監視テストスクリプト `scripts/test_ram_guard.sh` を作成**
  起動時間（秒）、`vmstat 1` による推論中の `bi`（ブロック入力）および `swpd` 変動を自動記録し、閾値（起動時間 < 90秒、推論中 `bi` < 10 MB/s、スワップ増分 = 0）を検証するスクリプトを作成する。

- [ ] **Step 2: 現行コードで監視スクリプトを実行し、ベースライン（遅延・スラッシング）を確認**
  Run: `bash scripts/test_ram_guard.sh`
  Expected: 起動時間 180〜240秒、推論中 `bi` 111〜167 MB/s、スワップ発生で FAIL。

- [ ] **Step 3: `llama-mmap.cpp` および `llama-model-loader.cpp` にロード高速化・RAM 保護パッチを実装**
  1. `llama-mmap.cpp`: `impl::impl` において、巨大モデルロード時の不要な `MAP_POPULATE` を抑止。
  2. `llama-model-loader.cpp`: GPU バッファへのデータ転送直後、該当テンソルのホスト mmap 領域に対して `posix_madvise(..., POSIX_MADV_DONTNEED)` を発行してホストキャッシュを即時解放。
  3. CPU 常駐 MoE テンソル（`ffn_.*_exps`）および Engram テーブルのページ属性を最適化（MoE 領域を `mlock` 保護）。

- [ ] **Step 4: ビルドおよび監視スクリプトで改善効果を検証**
  Run: `cmake --build third_party/llama.cpp/build -j 32 --target llama-cli && bash scripts/test_ram_guard.sh`
  Expected: 起動時間が大幅短縮（60秒未満）、推論中の `bi` ≒ 0 MB/s、スワップなしで PASS。

- [ ] **Step 5: パッチ作成とコミット**
  Run:
  ```bash
  git diff third_party/llama.cpp/src/llama-mmap.cpp third_party/llama.cpp/src/llama-model-loader.cpp > patches/step2_2a_fastload_ram_guard.patch
  git add patches/step2_2a_fastload_ram_guard.patch scripts/test_ram_guard.sh
  git commit -m "feat(phase2): Task 2-2a 高速ロードと RAM スラッシング防止パッチ実装"
  ```

---

### Task 2-2b: エキスパート単位の静的ハイブリッド配置 ＋ CUDA Mailbox 非同期 CPU/GPU 並列

**Files:**
- Create: 
  - `third_party/llama.cpp/src/ds41-hybrid-moe.h`
  - `third_party/llama.cpp/src/ds41-hybrid-moe.cpp`
  - `patches/step2_2b_hybrid_mailbox.patch`
- Modify: 
  - `third_party/llama.cpp/src/CMakeLists.txt`
  - `third_party/llama.cpp/src/models/deepseek41.cpp`
  - `third_party/llama.cpp/src/llama-graph.cpp`
- Test: `scripts/eval_gate.py`

**Interfaces:**
- Consumes: 
  - `llm_graph_context::build_moe_ffn`
  - Pinned Memory バッファ（Host / Device）
  - EPYC ワーカープール（`-t 32`）
- Produces:
  - `ds41_hybrid_moe_init(...)`: 静的配分（GPU 300 / CPU 84）の初期化
  - `ds41_mailbox_dispatch(...)`: GPU から CPU への非同期ディスパッチ（~3 µs）
  - `ds41_cpu_worker_loop(...)`: CPU ワーカーによる `IQ1_M` GEMV 並列計算
  - `ds41_mailbox_combine(...)`: GPU 出力と CPU 出力のベクトル合算

- [ ] **Step 1: Mailbox ユニットテスト及び検証用ハーネスを作成**
  Pinned Memory を使った GPU-CPU 間のフラグ同期レイテンシ（目標 < 5 µs）と、ベクトル合算の数値一致性を検証するテストを作成。

- [ ] **Step 2: テストを実行して未実装状態を確認**
  Run: `cmake --build third_party/llama.cpp/build -j 32 && ./third_party/llama.cpp/build/bin/test-ds41-mailbox`
  Expected: FAIL（未定義またはシンボル未解決）

- [ ] **Step 3: `ds41-hybrid-moe` モジュールと `deepseek41.cpp` 連携を実装**
  1. `ds41-hybrid-moe.h / .cpp`:
     - Pinned Memory Mailbox（フラグ、レイヤー番号、CPU 担当エキスパート数、ID 配列、重み、数 KB の入出力ベクトル）。
     - EPYC ワーカープール（`-t 32`、NUMA インターリーブメモリ上の `IQ1_M` 重みから直接 GEMV を実行）。
     - Zero PCIe Upload 構造（重み転送は行わず、入出力ベクトルのみ転送）。
  2. `deepseek41.cpp` / `llama-graph.cpp`:
     - DeepSeek-V4.1 の MoE 計算時、Router 出力の Top-6 を GPU 常駐エキスパートと CPU 常駐エキスパートに静的分割。
     - GPU ストリームでヒット分を計算すると同時に、CPU 分を Mailbox 経由で非同期ディスパッチ。
     - 計算完了後に結果ベクトルを合算。
  3. 配置固定モード（Static Split: ID < 300 が GPU、ID >= 300 が CPU）を実装。

- [ ] **Step 4: 品質ゲート `scripts/eval_gate.py` で配置固定モードを検証**
  Run: `python3 scripts/eval_gate.py --reference benchmarks/results/eval_gate_step2_1_dspark.json --test-command "numactl --interleave=all ./third_party/llama.cpp/build/bin/llama-cli -m models/UD-IQ1_M/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00001-of-00005.gguf -ngl 99 -ts 34,29,37 -t 32 -lm mmap -lzm on -c 4096 -fa on --ds41-static-split 300" --output benchmarks/results/eval_gate_step2_2b_static.json`
  Expected:
  - `DS41_PROFILE=1` で CPU MoE の直列待ち時間（22.33 ms）が GPU 時間の裏に隠蔽されることを確認。
  - Greedy 一致率 100.00% で **PASS**。
  - 推論速度が 23.5 tok/s から **32〜38+ tok/s** へ向上。

- [ ] **Step 5: パッチ作成とコミット**
  Run:
  ```bash
  git diff third_party/llama.cpp/src/ > patches/step2_2b_hybrid_mailbox.patch
  git add third_party/llama.cpp/src/ds41-hybrid-moe.* patches/step2_2b_hybrid_mailbox.patch
  git commit -m "feat(phase2): Task 2-2b エキスパート単位ハイブリッド並列＋CUDA Mailbox実装"
  ```

---

### Task 2-2c: ホットエキスパート優先配置 ＋ フルベンチマーク計測

**Files:**
- Create: 
  - `scripts/ds41_profile_experts.py`
  - `models/UD-IQ1_M/ds41_expert_placement.json`
  - `patches/step2_2c_hot_expert_placement.patch`
- Modify: `third_party/llama.cpp/src/ds41-hybrid-moe.cpp`
- Test: `scripts/eval_gate.py`, `scripts/bench_suite.py`

**Interfaces:**
- Consumes:
  - Router 選択ログ（`ffn_moe_topk`）
  - `models/UD-IQ1_M/ds41_expert_placement.json`
- Produces:
  - 最適化された各層 300 ホットエキスパートの VRAM 配置マップ
  - `benchmarks/results/llama_cpp_step2_2_hot.json`
  - `benchmarks/log.md` への実測サマリ追記

- [ ] **Step 1: ホットエキスパート抽出スクリプト `scripts/ds41_profile_experts.py` を作成**
  ベンチマークプロンプト実行時の Router 選択頻度を集計し、各層で最も選択頻度の高い 300 エキスパート（ヒット率 90〜95% 以上）を抽出して `ds41_expert_placement.json` に出力するツールを作成。

- [ ] **Step 2: ルーティング頻度をプロファイリングし配置マップを生成**
  Run: `python3 scripts/ds41_profile_experts.py --output models/UD-IQ1_M/ds41_expert_placement.json`
  Expected: 各層 384 個中 300 個のホットエキスパート ID リストが正常に生成される。

- [ ] **Step 3: `ds41-hybrid-moe.cpp` に配置マップ適用機能を統合**
  起動時に配置マップを読み込み、ホットな 300 エキスパートを GPU VRAM に常駐させ、コールドな 84 エキスパートのみを CPU RAM に割り当てる。
  ※ **GEMINI.md ルール 5 厳守**: Top-6 のルーティング選択ロジック自体は一切改変せず、完全同一の ID を選択すること。

- [ ] **Step 4: 品質ゲート（`eval_gate.py`）およびフルベンチマーク（`bench_suite.py`）を実行**
  Run:
  1. `python3 scripts/eval_gate.py --reference benchmarks/results/eval_gate_step2_1_dspark.json --test-command "..." --output benchmarks/results/eval_gate_step2_2c_hot.json`
  2. `python3 scripts/bench_suite.py --model-name ds41-step2-2-hot ...`
  Expected:
  - Greedy 100% 一致（または動的配置時の許容範囲内）、KLD ≤ 0.02、PPL 悪化 ≤ +0.5% で **PASS**。
  - Decode 速度が **35〜45+ tok/s** を達成。

- [ ] **Step 5: 実測ログ記録とコミット**
  Run:
  ```bash
  git add scripts/ds41_profile_experts.py models/UD-IQ1_M/ds41_expert_placement.json patches/step2_2c_hot_expert_placement.patch benchmarks/results/ benchmarks/log.md
  git commit -m "feat(phase2): Task 2-2c ホットエキスパート優先配置適用とフルベンチマーク記録"
  ```
