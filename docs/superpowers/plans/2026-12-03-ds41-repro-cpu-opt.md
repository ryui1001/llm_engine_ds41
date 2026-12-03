# DS41 再現性・配置・投機事前評価 実装計画

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 実機検証に触れずに、指示書の T1〜T9 のうちコード・解析・文書で済む部分を隔離 worktree で完成させ、実測待ちの項目を明確に分離する。

**Architecture:** C++ 側は既存 `engine_v2` にビルドオプション埋め込み、logits ハッシュ、物理コア割当を追加する。Python 側はスタンドアロン解析スクリプト（参照 NLL 生成、CPU 律速判定、層別配置解析・生成、投機ゲート評価）を追加する。どの変更も既定挙動を変えず、実機計測を伴わない。

**Tech Stack:** CMake 3.24、C++17、CUDA 11+/sm_86、Python 3、pytest

**Spec:** `docs/ds41_repro_cpu_opt/task_extraction.md`（指示書から抽出した作業一覧）

## Global Constraints

- S1: GPU0 / GPU1 の予約領域 2,501 MiB を侵さない。
- S2: 3090 の空きを 14 GiB 以上に保ち、新規割当を 0 にする。
- S3: `MemAvailable ≥ 16 GiB` を維持する。
- S4: libllama / libggml に依存しない。
- S5: Top-6 ルーティングを改変しない。
- S6: `-use_fast_math`（`--use_fast_math`）を使わない。
- S7: 既存の未追跡ファイルを原状維持する。
- 再探索禁止: R1〜R15（R15 の追加分は `task_extraction.md` の C5 を参照）。アンロール段数・スレッド数・単独 RMS_F4/FA_WARP は触らない。
- 数値は実測値のみ。推測値は書かず、未計測のセルは `<>` のまま残す。
- 本計画の実行中は fresh build、モデルロード、ベンチマーク、GPU アクセスを行わない。

## Review Focus

- ビルドオプション埋め込みが CMakeCache と食い違ったときに静かに通らないこと → T1 の照合ステップで不一致時に非 0 を返すテストを置く。
- 欠落した `target_nll` / `target_rank` が 0.0 や -1 で補完されないこと → T1 の参照生成・評価の両方で欠落位置を列挙して終了するテストを置く。
- 配置用データと評価用データが混同されないこと → T4 の入力分離チェックと和集合計算のテストを置く。
- SMT 兄弟が同じ物理コアに二重割当にならないこと → T6 のトポロジ選択のテストを置く。
- 既定挙動が変わらないこと → 各新オプションは既定 OFF、新ツールは明示入力時のみ動作というテストを置く。

---

### Task 1: ビルドオプション埋め込みと logits ハッシュ（T1-4, T1-6）

**Files:**
- Create: `engine_v2/build_options.hpp.in`
- Modify: `engine_v2/CMakeLists.txt`
- Modify: `engine_v2/tests/test_decode.cu`（`test_eval_seq_entry`）

**Interfaces:**
- Produces: eval JSON の `build_options`（`ds41_rms_f4`, `ds41_fa_warp`, `ds41_cuda_fmad`, `build_type`, `cuda_architectures`, `cxx_flags`, `cuda_flags`, `git_commit`）と各 step の `logits_hash`、末尾の `logits_hash_all`。

- [ ] **Step 1: `build_options.hpp.in` を作成する**

`configure_file` で置換する `@DS41_RMS_F4@` 等のトークンを文字列定数として定義する。JSON 文字列は `R"json(...)json"` で埋め込む。

- [ ] **Step 2: CMakeLists に configure_file と include 追加を入れる**

`configure_file(... "${CMAKE_CURRENT_BINARY_DIR}/build_options.hpp" @ONLY)` を追加し、`v2-test-decode` に `${CMAKE_CURRENT_BINARY_DIR}` を include させる。新規オプションは追加しない。

- [ ] **Step 3: eval-seq JSON に build_options とハッシュを出力する**

`),"` で区切られた既存 JSON の先頭に `"build_options":<json>` を追加し、各 step に `logits_hash`、全 step 連結の `logits_hash_all` を追加する。ハッシュは logits のバイト列に対する FNV-1a 64 bit（位置ごと）とその連結（全体）とする。

- [ ] **Step 4: 静的確認**

`grep` で `fast_math` が追加されていないこと、link 対象が変わっていないことを確認する。ビルド・実行はしない。

- [ ] **Step 5: Commit**

```bash
git add engine_v2/build_options.hpp.in engine_v2/CMakeLists.txt engine_v2/tests/test_decode.cu
git commit -m "feat(v2): embed build options and logits hash into eval JSON"
```

### Task 2: 評価ハーネス厳格化（T1-2, T1-3, T1-5, T1-8, T1-9）

**Files:**
- Create: `scripts/gen_eval_ref_exact.py`
- Modify: `scripts/eval_v2_pure.py`
- Modify: `docs/v2_log.md`（+11.66% の注記）
- Test: `tests/test_eval_harness_strict.py`

**Interfaces:**
- Consumes: Task 1 の `build_options` / `logits_hash`。
- Produces: `validate_ref_entries`, `check_build_options`, `compare_logits_hashes`, `outside_top20_details` 関数と CLI。

- [ ] **Step 1: 失敗テストを書く**

`target_nll` 欠落、`target_rank` 欠落、CMakeCache 不一致、ハッシュ不一致、outside_top20 の rank/確率照合の 5 件。

- [ ] **Step 2: テストが失敗することを確認する**

Run: `python3 -m pytest tests/test_eval_harness_strict.py -q`
Expected: FAIL（モジュール未作成）

- [ ] **Step 3: `scripts/gen_eval_ref_exact.py` を実装する**

参照の eval-seq JSON から `target_nll` / `target_rank` / `top_probs`（上位 20）を取り、既存 ref JSON の各 `tf_results` 要素へ移して出力する。欠落位置は列挙して非 0 終了。

- [ ] **Step 4: `scripts/eval_v2_pure.py` を実装する**

参照・候補の欠落時に位置を表示して非 0 終了。`V2_BUILD_DIR` の CMakeCache と `build_options` を照合。別プロセス 2 回実行のハッシュを比較。outside_top20 の詳細を result に追加。

- [ ] **Step 5: テストが通ることを確認する**

Run: `python3 -m pytest tests/test_eval_harness_strict.py -q`
Expected: PASS

- [ ] **Step 6: 注記とコミット**

`docs/v2_log.md` の `+11.66%` 行に無効の注記を付け、コミットする。

### Task 3: 判定表・T2 確認表・キャッシュ判定基準（0.2, T2, T3-5）

**Files:**
- Create: `docs/ds41_repro_cpu_opt/judgement_table.md`
- Create: `docs/ds41_repro_cpu_opt/t2_ab_matrix.md`
- Create: `docs/ds41_repro_cpu_opt/t3_cpu_bound_criteria.md`

**Interfaces:**
- Consumes: `docs/v2_log.md`、`docs/m2e_worklog.md` の既存値。

- [ ] **Step 1: 判定表を作成する**

T1〜T9 の判定、証跡、実施範囲、採用済み付記を記入する。実測が要る項目は「実機検証待ち」と明記する。

- [ ] **Step 2: T2 の 4 セル表を作成する**

既存 worklog の値だけを引用し、未計測セルは `<>` にする。既定値が ON になっている食い違いを記録する。

- [ ] **Step 3: T3 の判定基準を固定する**

4 区分の閾値を実測前に固定した旨を記録する。

- [ ] **Step 4: Commit**

### Task 4: オフライン解析スクリプト（T3-4, T4, T9-1, T9-4）

**Files:**
- Create: `scripts/analyze_cpu_bound.py`
- Create: `scripts/analyze_layer_placement.py`
- Create: `scripts/analyze_speculative_gate.py`
- Create: `scripts/gen_layer_hot_placement.py`
- Test: `tests/test_offline_analysis.py`

**Interfaces:**
- Produces: 各スクリプトの純粋関数（ログ解析・ frequency 集計・和集合・ τ/S/ゲート）と CLI。

- [ ] **Step 1: 失敗テストを書く**

D2H 待機と GPU 区間の突き合わせ、4 区分判定、層別頻度と期待ヒット、和集合サイズの手計算一致、配置用／評価用の分離、τ/S/ゲートの計算。

- [ ] **Step 2: テストが失敗することを確認する**

Run: `python3 -m pytest tests/test_offline_analysis.py -q`
Expected: FAIL

- [ ] **Step 3: 4 スクリプトを実装する**

入力は既存ログ／JSON。途中で GPU・モデルに触れない。推測値は出力しない。

- [ ] **Step 4: テストが通ることを確認する**

Run: `python3 -m pytest tests/test_offline_analysis.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

### Task 5: 物理コア割当（T6-3）

**Files:**
- Create: `engine_v2/cpu_topology.hpp`
- Create: `engine_v2/cpu_topology.cpp`
- Modify: `engine_v2/CMakeLists.txt`
- Modify: `engine_v2/cpu_moe_avx2.cpp`（`worker_main` の affinity 部分）
- Modify: `engine_v2/tests/test_loader.cu`（単体テスト追加）

**Interfaces:**
- Consumes: sysfs（`core_id`, `physical_package_id`, `thread_siblings_list`, `/sys/devices/system/node/`）。
- Produces: `read_cpu_topology(root_cpu, root_node)`, `select_physical_cpus(topology, count)`。既定 OFF の `DS41_PHYSICAL_CORE_PIN` 環境変数で有効化。

- [ ] **Step 1: 失敗テストを書く**

SMT 兄弟の重複なし、NUMA ノード順、ルート指定による合成 sysfs の読み取り。

- [ ] **Step 2: `cpu_topology` を実装する**

`start()` で環境変数が有効なときだけ選択結果を使い、無効なら従来の `% 48` を維持する。スレッド数・アンロールは変更しない。

- [ ] **Step 3: 静的確認**

`grep` で `fast_math`、`48/40/24` の新規探索、ルーティング変更が無いことを確認する。ビルド・実行はしない。

- [ ] **Step 4: Commit**

### Task 6: T7 依存確認と解析ノート（T7-1, T4, T5, T6, T9 の記録）

**Files:**
- Create: `docs/ds41_repro_cpu_opt/t4_placement_analysis.md`
- Create: `docs/ds41_repro_cpu_opt/t5_layer_hot_placement.md`
- Create: `docs/ds41_repro_cpu_opt/t6_bottleneck_path.md`
- Create: `docs/ds41_repro_cpu_opt/t7_dense_mmvq.md`
- Create: `docs/ds41_repro_cpu_opt/t9_speculative_precheck.md`
- Create: `docs/ds41_repro_cpu_opt/t8_deferred.md`

**Interfaces:**
- Consumes: Task 3〜5 の成果。

- [ ] **Step 1: 各ノートに配置仮説・入力識別子・未計測項目を書く**

数値は `<>` のまま。T7 は静的依存確認の結果（libllama / libggml なし）を証跡として記録し、移植本体はビルド検証なしでは行わない旨を明記する。

- [ ] **Step 2: Commit**

### Task 7: 対応表と最終報告（ユーザー要求）

**Files:**
- Create: `docs/ds41_repro_cpu_opt/correspondence.md`
- Create: `docs/ds41_repro_cpu_opt/final_report.md`

**Interfaces:**
- Consumes: 全タスクの成果。

- [ ] **Step 1: 対応表を作成する**

列：タスクID／指示書から抽出したやるべき作業／実機を侵害せずに実施した内容／実施していない内容と理由／判定／証跡。

- [ ] **Step 2: 第 5 章書式で全タスクの報告を書く**

- [ ] **Step 3: 終了時チェックリストを確認し、コミットする**

## Self-Review

- 指示書の全タスク T1〜T9 と共通ルール C1〜C12 は Task 1〜7 のいずれかに割り当てている。
- 実機が必要な手順は「実機検証待ち」として明示し、推測値を入れていない。
- 新規オプションは既定 OFF または既存挙動の維持で、S1〜S7 を変更していない。
- R1〜R15 の再探索は含まれていない。
