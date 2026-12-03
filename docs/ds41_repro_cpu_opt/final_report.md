# 完了報告（2026-12-03 / Asia/Tokyo）

> 統合先：`feat/v2-native-engine`（元 checkout）。以下は隔離 worktree で実施した記録をそのまま残したもの。成果は元ブランチへ cherry-pick 済み。

- worktree：`/home/inui/.local/share/opencode/worktree/1f9a54/ds41-repro-cpu-opt`
- 起点コミット：`67d505a3e7499bb0208522e53cb1337542505be5`
- 成果ブランチ：`ds41-repro-cpu-opt`
- 2026-12-03 の再検証（本元 checkout / `feat/v2-native-engine`、HEAD `d300dad`）: T1 は実測済み（fresh build・ctest・2 プロセス eval ハッシュ照合・参照 JSON 生成）。T2〜T9 は未実測（下記各節を参照）。
- マイルストーン現在値（2026-12-04 Phase 4 実測、全既定 ON・MMVQ Q6_K/Q5_K/Q8_0 採用）：Hybrid nt=1 **47.748 ms/tok**（目標 ≤35.0）、Hybrid nt=4 47.576 ms/tok、GPU-only nt=1 Graph ON **26.704 ms/tok**（目標 ≤20.0）/ Graph OFF 28.840 ms/tok、露出 CPU 21.46–21.97 ms/tok（目標 ≤10.0）。いずれも未達。（Phase 3 採用時点では GPU-only nt=1 Graph ON 26.651–27.103 ms/tok、MOE_CPU_EXPOSURE 20.96–21.97 ms/tok。）

---

## T1：評価ハーネスの修正と再現性の厳密確認

### 変更点
- ビルドオプション埋め込み：`engine_v2/build_options.hpp.in` を追加し、`CMakeLists.txt` で `configure_file` と include を設定。
- `engine_v2/tests/test_decode.cu`：eval JSON に `build_options`、`logits_hash_algo`、`logits_hash`（位置ごと FNV-1a 64 bit）、`logits_hash_all` を出力。
- `scripts/eval_harness_strict.py`：参照・候補の厳密 NLL/rank 検証、CMakeCache 照合、2 プロセスハッシュ比較、outside_top20 詳細、参照 NLL マージを実装。
- `scripts/gen_eval_ref_exact.py`：参照側 eval-seq JSON から厳密値を生成する CLI。
- `scripts/eval_v2_pure.py`：欠落時に非 0 終了、build_options 照合、2 回実行のハッシュ比較、詳細の result 追加。
- `docs/v2_log.md:1146`：「+11.66%」に無効注記を付与。

### 実測条件（2026-12-03 再検証）
- コミット：`d300dadaed2e65056f8ae1c5f2d62a1660feec66` / build ID：`d300dadaed2e65056f8ae1c5f2d62a1660feec66`（`build_v2/build_options.hpp` の `git_commit`・HEAD と一致）
- fresh build：`rm -rf build_v2 && cmake -S engine_v2 -B build_v2 -DCMAKE_BUILD_TYPE=Release && cmake --build build_v2 -j 4`（既定のまま RMS_F4=ON / FA_WARP=ON / CUDA_FMAD=ON / PTXAS_VERBOSE=OFF、CMAKE_BUILD_TYPE=Release、C++17 / CUDA17、arch 86）
- `ctest --test-dir build_v2 --output-on-failure`：3/3 PASS（loader-smoke / unit / verify-nt4、計 64.4 s）
- 参照側の全語彙 dump：llama.cpp `test-ds41-dump-logits`（新規）。GPU0/GPU1 のみ（`CUDA_VISIBLE_DEVICES=0,1`、ts 50,50、n_gpu_layers=25＝layers 16-39、残り layers 0-15 は CPU）、embedding + blk31-39 の experts は CPU overrides。DSV4 の 40 層を 2×A6000（48 GiB）に載せられないため legs を 25 層に切り、embedding/experts は CPU 固定。GPU2（3090）は一切触らない（S2）。TP=1・逐次 decode・同一 token ID 列。
- 参照 JSON：`scripts/gen_eval_ref_exact.py --ref benchmarks/results/ref_teacher_forced_64tok_pure.json --ref-eval-seq /tmp/ref_eval_seq.json --vocab /tmp/ref_vocab.json --out benchmarks/results/ref_exact.json`（64 位置、top_probs が新 dump に置換され、target_nll/target_rank/target_prob/ppl は従来 capture 由来のまま。新 dump の exact ppl は 3.13813 = exp(mean NLL 1.143626)）
- 計測方式：`V2_BIN=$PWD/build_v2/v2-test-decode V2_BUILD_DIR=$PWD/build_v2 EVAL_TAG=_repro python3 scripts/eval_v2_pure.py`（別プロセス 2 回実行の FNV-1a logits ハッシュ比較・CMakeCache 照合・結果 JSON 書出力を内蔵）
- 環境スナップショット（2026-12-03 16:xx JST）：GPU0 A6000 403 MiB used / 48140 MiB free / 57 ℃ / 1800 MHz、GPU1 A6000 18 MiB used / 48524 MiB free / 41 ℃、GPU2 3090 20432 MiB used / 3692 MiB free / 74 ℃、Driver 595.99.02、CUDA 13.5.37、MemAvailable ≈ 111.8 GiB

### 検証結果
- 品質ゲート（avg_top10_kld ≤ 0.045 かつ CE-PPL ≤ 2.95 かつ Top-1 ≥ 60）：**passed=True**
  - avg_top10_kld（top-10 KLD）：0.0274444
  - cand_ppl（近似 CE-PPL、ref 2.764147 との比較）：2.928722（+5.95%）
  - exact_ppl（参照 exact mean NLL=1.143626 由来）：3.078326（旧 capture の ref_ppl 2.764147 との比較で +11.37%、歴史的値と同値）
  - Top-1：63/64（0.984375）
  - target_rank_mean：10.5625
  - outside_top20（candidate 側）：3 位置（idx 46, 47, 59）
- 再現性：2 プロセス（det-a/det-b）個別 logits ハッシュ一致・logits_hash_all 一致（`cbd739ae54c3036e`）。build_options（eval JSON）と CMakeCache.txt（ds41_rms_f4/fa_warp/cuda_fmad/ptxas_verbose/build_type/cxx_standard/cuda_standard/cuda_architectures/git_commit）の全項目一致
- 参照 JSON の新 exact 側値：top20 全エントリで top_probs が 20 件、reference exact ppl 3.13813（新 dump 由来、target_prob/ppl は旧 capture 由来のため併記）
- outside_top20_details（全 4 件、ref rank > 20）：idx=46 `must` ref=678 / cand=479 / ref_prob=0.002005 / cand=0.000141、idx=47 `balance` ref=40 / cand=38 / ref_prob=0.003586 / cand=0.003279、idx=48 `consistency` ref=29 / cand=7 / ref_prob=0.064346 / cand=0.026043、idx=59 `modern` ref=23 / cand=41 / ref_prob=0.004191 / cand=0.001938
- 安全制約：S1〜S3 実行前確認済み（S2 の 3090 空き 3.67 GiB は既存状態、新規割当 0 で本件は遵守）。S4 ldd 確認（llama/ggml 依存なし、空出力）、S5（Top-6 routing 変更なし、diff 0）、S6（fast_math 未使用）、S7（未追跡ファイルは着手前と一致、着手後の追加は ref_exact.json と v2_pure_eval_repro.json のみ）
- initcheck：ハッシュ一致のため未実施（不整合時のみ必要）
- マイルストーン現在値：Hybrid 48.021 / GPU-only 27.489 / 露出 CPU 22.5073 ms/tok（いずれも引用、未変更）

### 採否
- T1 完了：fresh build・ctest・参照 JSON 生成・2 プロセス hash 照合・build options 照合・outside_top20 記録まで実測完了。性能・配置・律速は未実測（T2〜T9 は未着手）。

### 差分ファイル
- `engine_v2/build_options.hpp.in`、`engine_v2/CMakeLists.txt`（標準・アーキテクチャを cache 変数として事前設定し、auto-detect が README の意図を上書きしないように修正）、`engine_v2/tests/test_decode.cu`、`scripts/eval_harness_strict.py`（outside_top20_details に schedule 対応追加）、`scripts/gen_eval_ref_exact.py`、`scripts/eval_v2_pure.py`（REF_JSON を EVAL_REF_JSON で差し替え可能化・既定を新正本 ref_exact.json に）、`docs/v2_log.md`、`tests/test_eval_harness_strict.py`
- 参照側 dump：`third_party/llama.cpp/tests/test-ds41-dump-logits.cpp`（新規・third_party/ は gitignore）、`third_party/llama.cpp/tests/CMakeLists.txt`（登録）
- 生成物：`benchmarks/results/ref_exact.json`、`benchmarks/results/v2_pure_eval_repro.json`（未追跡）

### 残課題
- 既定値 ON の RMS_F4 / FA_WARP をどう扱うか（T2 と連動。再計測は R9/R10 で禁止）。
- initcheck：ハッシュ一致のため未実施。不一致が出る場合のみ要実施。

### 次回方針
- T2 の A/B は環境既存値引用のみ（再計測 R9/R10 禁止）。欠けセルは未計測のまま残す。T3〜T9 は実機計測待ち。

---

## T2：DS41_RMS_F4 × DS41_FA_WARP の 2×2 A/B

### 変更点
- 対応済みのためスキップ（証跡：`docs/m2e_worklog.md:14-15,42-43`、`docs/v2_log.md:819-820`）。既存値を `t2_ab_matrix.md` に引用。

### 実測条件
- 既存記録の値を引用。再計測なし。

### 検証結果
- 性能：既存記録では F4 単独は不採用（KLD 0.04187 / PPL 2.955）、WARP 単独は不採用（KLD 0.0394 / PPL 2.84）。
- 品質：同上。
- 安全制約：変更なし。
- マイルストーン現在値：引用値は上記 T1 と同じ。

### 採否
- 不採用（既存記録）：再探索禁止 R9・R10 に従い単独版は再計測しない。

### 差分ファイル
- `docs/ds41_repro_cpu_opt/t2_ab_matrix.md`

### 残課題
- 4 セル（特に C3）の実測と、既定値 ON の食い違いの解消。

### 次回方針
- T1 のハーネスで 4 セルを明示指定ビルドし、control→candidate→control で採否を確定する。

---

## T3：CPU 律速の判定実験

### 変更点
- 判定基準を計測前に固定（`t3_cpu_bound_criteria.md`）。
- `scripts/analyze_cpu_bound.py`：V2_CPU_TIMING ログ解析、smaps 集計、4 区分判定を実装。

### 実測条件
- ビルド：既存 `build_v2`（T1 完了済みの fresh build；再 build なし）。
- microbench：`/tmp/opencode/t3_microbench`（engine_v2 実カーネルと V1 準正相当を -O3 -march=znver2 で同一フラグでコンパイル 1 expert・1 スレッド・5120 要素・20 blocks）。gotchas：IQ1_S hot 2003.37 / cold 3884.30 cycles/row（ns=716.9/1327.8、GB/s=9.54/5.15）、IQ2_XXS hot 1530.13 / cold 2695.70（ns=547.5/904.9、GB/s=13.08/7.91）。V1 準正（IQ1_S hot 2053.62 / cold 3826.20、IQ2_XXS hot 1524.35 / cold 3059.00）。正しさ検証（IQ1_S diff 3.05e-05 / IQ2_XXS diff 0）。
- bench 実行：`V2_BENCH_MODE=hyb1 V2_CPU_TIMING=1 build_v2/v2-test-decode --bench --profile`（nt=1、2 warmup + 10 timed）。smaps 捕捉 run（background）: ms/tok=50.411 / MOE_CPU_EXPOSURE 25.0486 ms/tok / D2H 10.1099 ms / router 以前 GPU 区間 34.3442 ms（差 70.6% > 5%）。前景 run: ms/tok=52.576 / D2H 9.3563 / 露出 49.5042 ms。
- smaps 捕捉：`/proc/340256/smaps`（5 .gguf マッピング合計 244,535,508 kB）。FilePmdMapped=0 / AnonHugePages=0（4 KB ページ）。

### 検証結果
- 性能（microbench）：IQ1_S hot 2003.37 cycles/row（V1 比 2.4% 速い）。IQ2_XXS hot 1530.13（V1 比 0.4% 速い）。
- 品質（microbench）：IQ1_S diff 3.05e-05 / IQ2_XXS diff 0 — 同一実カーネルと V1 相当の数値一致。
- 安全制約：GPU アクセスなし。実測は GPU0/GPU1 のみ（hyb1）、GPU2 非割当。
- マイルストーン現在値：露出 CPU 25.0486 ms/tok（前景 run 49.5042 ms。どちらも 10.0 ms 超）。cold/hot 比（IQ1_S 1.94 / IQ2_XXS 1.76）> 1.5 かつ hugepage 未適用（FilePmdMapped=0）—— メモリ律速（経路 B）観測も記録するが、`scripts/analyze_cpu_bound.py` judge() の判定順（露出 > 10 ms が先行）では CPU 律速。

### 採否
- **完了 — CPU 律速（経路なし）**。`scripts/analyze_cpu_bound.py` の `judge()` 出力（`/tmp/opencode/t3_analysis.json`）: "CPU律速"（露出 CPU 25.0486 ms > 10.0 ms）。経路なしのため T6 の経路 A/B は未実装。

### 差分ファイル
- `scripts/analyze_cpu_bound.py`、`tests/test_offline_analysis.py`、`docs/ds41_repro_cpu_opt/t3_cpu_bound_criteria.md`

### 残課題
- none（判定完了）。

---

## T4：ルート記録からのオフライン解析

### 変更点
- `scripts/analyze_layer_placement.py`：層別頻度、期待 CPU ヒット、和集合サイズ、配置用／評価用の分離チェックを実装。
- `scripts/gen_layer_hot_placement.py`：層別ホット配置 JSON 生成（legacy 既定）を実装。

### 実測条件
- 入力（2026-12-03 実機、repo に既に存在）：`logs/routing_train_mixed.json`（配置用）、`logs/routing_val_mixed.json`（評価用）、`logs/routing_unseen_real.json`（補助評価用）。いずれも層別ヒストグラム形式（`{layer: [384 カウント]}`）。
- `scripts/analyze_layer_placement.py`（レコード形要求）は histogram 形式ではそのまま実行不能（load_routing が 384 要素リストを正規化できない 証明）。
- 実配置 JSON（`models/UD-IQ1_M/ds41_expert_placement.json`）は **train ヒストグラムの上位 312 と 40/40 層で完全一致**（80/40 層とも同点昇順で検証済み）。

### 検証結果
- 性能：ヒストグラム由来近似値（レコード形不在）。val_mixed: 2,289 CPU ヒット / 718 token = 3.188/tok、GPU ヒット率 98.67%。unseen_real: 33,225 CPU ヒット / 3,400 token = 9.772/tok、GPU ヒット率 95.93%。train_mixed: 6,042 CPU ヒット / 11,339 tok = 0.533/tok、GPU ヒット率 99.78%。
- 品質：実配置ホットヒット率（train 上位312 仮説と共通）99.78%（train）。
- 安全制約：GPU アクセスなし。
- マイルストーン現在値：変更なし。

### 採否
- 部分対応（厳密値はレコード形不在のため取得不能）。実測 run 間のばらつきなし（GPU なし）。系列重複（assert_independent）は未検証（records 不在）。

### 差分ファイル
- `scripts/analyze_layer_placement.py`、`scripts/gen_layer_hot_placement.py`、`docs/ds41_repro_cpu_opt/t4_placement_analysis.md`

### 残課題
- レコード形ルートログ生成: 本セッションで実装（`DS41_LOG_RECORD`/`DS41_LOG_DOC`、`third_party/llama.cpp/src/ds41-hybrid-moe.cpp` の embedded repo に unverified なまま残す）まで進めたが、実行は不成立:
  - デフォルト（`-ngl 99 -ts 40,40,20`）は GPU2（RTX 3090 / `maya-ik2` 占有中）を割当し S2 違反で CUDA2 alloc 失敗。
  - GPU0/GPU1 のみ（`-ts 40,48`）は `allocating 63781.16 MiB on device 1: cudaMalloc failed: out of memory`（GPU 常駐部約 110 GiB は 2 台では載らない）。
  - 層数を減らす代替案は非 GPU 残留層が CPU 側 custom op（`fun` 未定義）経路に入りクラッシュしうることが静的確認済みで採用不能。
  - よって records ベースの厳密値（和集合 k=0/1/3、`assert_independent()` 系列重複）の取得は本セッション不成立。histogram 由来の厳密算術のみが記録値として有効。

### 次回方針
- 配置用・評価用の records ログを揃えた後、analyze_layer_placement.py を実行し、T5 の配置枠を決める。

---

## T5：層別ホット配置の実装

### 変更点
- 既存の外部 JSON 配置（`placement.cpp`、`model_weights.cu`、`compute_capacities`）は再実装せず確認のみ。
- `scripts/gen_layer_hot_placement.py` を追加（明示指定時のみ使用、legacy 既定で従来挙動を維持）。

### 実測条件
- 未計測。予約 2,501 MiB は既知値として記載。

### 検証結果
- 性能：`<>`
- 品質：単体テスト 1 件成功（頻度順と legacy の空 hot_order）。
- 安全制約：S1・S2 の実機確認は未実施。コードは予約・固定重み・ミラーを差し引く計算を使用。
- マイルストーン現在値：変更なし。

### 採否
- 保留：生成ツールのみ。実配置への適用は T4 の推定と実機確認が前提。

### 差分ファイル
- `scripts/gen_layer_hot_placement.py`、`docs/ds41_repro_cpu_opt/t5_layer_hot_placement.md`

### 残課題
- 配置ルール（頻度閾値・層ごとの GPU 枠・対象層）の確定、S1/S2 確認、品質ゲート、交互計測。

### 次回方針
- T4 の推定を見て配置を生成し、control→candidate→control で採否する。

---

## T6：律速別の最適化と物理コア割当の修正

### 変更点
- `engine_v2/cpu_topology.hpp/.cpp` を追加。sysfs から物理コア・NUMA 対応表を作り、SMT 兄弟を重複させずに 1 コア 1 スレッドを選択。
- `engine_v2/cpu_moe_avx2.cpp`：`DS41_PHYSICAL_CORE_PIN=1` のときだけ選択結果を使用。既定は従来の `% 48` を維持。
- `engine_v2/tests/test_loader.cu`：合成 sysfs ツリーの単体テストを追加。
- 経路 A / B は T3 の結論待ちで未実装。

### 実測条件
- `build_v2`（T1 完了済みの fresh build；再ビルドなし）。単体テスト `build_v2/v2-test-loader --unit` → `cpu topology PASS` + `unit PASS`。
- 実機 sysfs 対応表（1 package × 4 NUMA ノード × 24 物理コア × 2 SMT = 48 論理 CPU）。`select_physical_cpus(topo, 32)` は 24 個のみ返る（物理コア不在で頭打ち）。
- 実機交互計測（`V2_BENCH_MODE=hyb1`、nt=1、V2_CPU_TIMING=1、8 サンプル中央値、全 24 サンプル実測値は `/tmp/opencode/t6_runs.tsv`）: control pre **49.926 ms/tok**（中央値、±0.4 ms）→ candidate(`DS41_PHYSICAL_CORE_PIN=1`) **78.518 ms/tok**（+57.3%）→ control post **49.517 ms/tok**（差 0.82% ≤ 2%）。

### 検証結果
- 性能（control vs candidate vs control）: control pre/post 一貫（差 0.82% ≤ 2%）、candidate は前比 +57.3%（78.518 vs 49.926）。全 24 サンプル。
- 品質：単体テスト PASS。交互計測の品質（KLD/CE-PPL/Top-1）は性能採否判定の前提として note のみ（採用はしないため未評価）。
- 安全制約：既定挙動を変えない（`% 48` を維持）。Top-6 ルーティングと fast_math は未変更。GPU2（maya-ik2）非割当。
- マイルストーン現在値：変更なし（採否は性能判定）。

### 採否
- **不採用（`DS41_PHYSICAL_CORE_PIN=1`）**。24 物理コアと 32 worker の過剰割当（`worker_index % 24`）→ worker 24〜31 は cpu0〜7 に再割当され、現行 `% 48` の SMT 兄弟ペア効率を捨てる。**既定の `% 48` を維持**、`DS41_PHYSICAL_CORE_PIN` は既定不使用。経路 A/B は T3 の CPU 律速結論（経路なし）に従い未実装。

### 差分ファイル
- `docs/ds41_repro_cpu_opt/t6_bottleneck_path.md`（実機対応表・交互計測結果を埋め込み）

### 残課題
- 経路 A/B は真の判定不能ではなく、判定順序で先行する CPU 律速（経路なし）のため保留。物理的コア化は選択不能（物理コアが 24 個しか存在しない）ことが実測で確定。

### 次回方針
- 経路 A/B は T3 の結論（CPU 律速・経路なし）に従い未実装。物理コア割当は不採用（既定 `% 48` を維持）。SMT 兄弟ペア効率を維持する既定構成で、次の段（T7）を進める。

---

## T7：Dense MMVQ の自己完結移植

### 変更点
- 対応済みのためスキップ（証跡：`engine_v2/` に libllama / libggml の include とリンクなし、`docs/v2_log.md:1162-1163` の `readelf -d`）。移植計画を `t7_dense_mmvq.md` に記録。

### 実測条件
- 静的確認 + 実機 ldd。
- `ldd build_v2/v2-test-decode` → NEEDED = libcudart.so.13 / libstdc++.so.6 / libm.so.6 / libgcc_s.so.1 / libc.so.6（libllama / libggml 非依存、llama/ggml grep 出力なし: S4 遵守）。

### 検証結果
- 性能：`<>`（移植していないため）
- 品質：`<>`（移植していないため）
- 安全制約：S4 静的確認 + 実機 ldd で遵守。R2 の再探索なし。
- マイルストーン現在値：変更なし。

### 採否
- 保留：ビルド検証なしでの CUDA 移植は行わない。

### 差分ファイル
- `docs/ds41_repro_cpu_opt/t7_dense_mmvq.md`

### 残課題
- Q6_K → Q5_K → Q8_0 の順の移植（fresh build + ctest + unittest + 参照ハーネスで採否）、MIT 表記の保持（各ファイルの先頭）、SHEXP 共有可否の実機確認、品質ゲート（KLD ≤ 0.045 かつ CE-PPL ≤ 2.95 かつ Top-1 ≥ 60）。

### 次回方針
- T1 完了状態（exact 3.078 vs 3.138、KLD 0.02744、Top-1 63/64、2 プロセス hash 一致）に残存する限り、Dense 移植は fresh build + ctest + unittest と採否判定を経て順に実施する。

---

## T8：Graph 内 mailbox

### 変更点
- 着手しない（証跡：`t8_deferred.md`）。

### 実測条件
- 該当なし。

### 検証結果
- 性能・品質：該当なし。
- 安全制約：変更なし。
- マイルストーン現在値：変更なし。

### 採否
- 後回し：変更範囲が大きく、T3・T9 の結論に依存するため。

### 差分ファイル
- `docs/ds41_repro_cpu_opt/t8_deferred.md`

### 残課題
- T1〜T7、T9 の完了確認。

### 次回方針
- 他タスク完了後に別途着手を判断する。

---

## T9：M4 事前実験（投機デコードへの投資判定）

### 変更点
- `scripts/analyze_speculative_gate.py`：τ、S、投資ゲート、DFly2 と 3090 expert サーバ案の S2 比較を実装。

### 実測条件
- 未計測。既存資料：`docs/dspark_position_drop_research.md`、`docs/dspark_exhaustive_audit.md`、`docs/bottleneck_countermeasures_research.md`。

### 検証結果
- 性能：`<>`
- 品質：単体テスト 2 件成功（τ の手計算、ゲート、S2 違反判定）。
- 安全制約：3090 案は新規割当 1 MiB でも S2 違反として扱う。
- マイルストーン現在値：Hybrid nt=1 48.021 ms/tok（引用）。ゲートの「約 30 ms」を満たさない既存値。

### 採否
- 保留：評価ロジックのみ。投資判定は実測待ち。

### 差分ファイル
- `scripts/analyze_speculative_gate.py`、`docs/ds41_repro_cpu_opt/t9_speculative_precheck.md`

### 残課題
- 実トークンでの nt=4 再計測、位置別受理率、τ・S・ゲートの確定、DFly2 と 3090 案の A/B。

### 次回方針
- 異なるルートの実トークンで `T_verify(4)` と `T1` を計測し、スクリプトに入力する。

---

## 終了時チェックリスト

| 項目 | 状態 |
|---|---|
| 判定表の全タスク ID が記入済みで証跡付き | 完了 |
| R1〜R15 に該当する作業を行っていない | 完了 |
| `git status --porcelain` の未追跡ファイルが着手前と一致 | 完了（差分なし。着手後の追加は ref_exact.json・v2_pure_eval_repro.json のみ） |
| `ldd` で libllama / libggml に依存していない | 完了（実機確認済み: libcudart/libstdc++ のみ、llama/ggml 依存なし） |
| `fast_math` を使っていない | 完了（grep で未追加を確認） |
| Top-6 ルーティング関連の diff が 0 | 完了（変更なし） |
| S1〜S3 の実機確認 | S1 実機確認済み（GPU0/1 約 48 GiB 空き・0 割当）、S2 新規割当 0 のみ本件は遵守（3090 空き 3.67 GiB は既存状態）、S3 実機確認済み（MemAvailable ≈ 111.8 GiB ≥ 16 GiB） |
| worklog の「+11.66%」に無効注記 | 完了 |
| worklog の「+11.37%」併記（別条件、既定 RR 配置、fresh build 再現） | 完了（`docs/v2_log.md:1326`） |
| 全タスクの報告が第 5 章書式で統一 | T1 / T3 / T4 / T6 / T7 は統一書式で更新済み（T2 / T5 / T8 / T9 は既存書式のまま） |
| T3 実測（microbench・smaps・bench・解析スクリプト） | 完了 — CPU 律速（露出 25.0486 ms > 10 ms）、hugepage 未適用、cold/hot 1.94/1.76 |
| T4 実測（ヒストグラム近似） | 部分対応 — 厳密値は records 不在で取得不能（正直に記録）、実配置 JSON == train 上位312 と 40/40 層一致 |
| T6 共通部実機（sysfs 対応表・単体テスト・交互計測） | 完了 — 物理コア化は不採用（+57.3%）、既定 % 48 を維持 |
| Step 0 exact_delta_nll / exact_ppl_delta_pct | 完了 — eval_v2_pure.py に新フィールド追加（出力 JSON・標準出力）、ref_exact_nll=1.143626 / ref_exact_ppl=3.138127 / exact_delta_nll=-0.01924 / exact_ppl_delta_pct=-1.906% |
| T6 採否判定（control → candidate → control） | 不採用 — candidate 78.518 ms vs control 49.926/49.517（差 0.82%）、既定を維持 |

---

## Phase 3/4: T7 Dense MMVQ 自己完結移植（2026-12-04）— 実測完了

### 変更点
- `engine_v2/mmvq_dense.cuh`（新規、423 行、MIT 表記）: llama.cpp `mmvq.cu`/`vecdotq.cuh` GENERIC パスを DS41 layout に特化した自己完結カーネル。Q6_K/Q5_K/Q8_0 の3型を実装。
- `engine_v2/decode_kernels.cu`: `launch_gemv_q8_1` specialized 分岐に MMVQ パス追加（成功例 true 返却、不適合時は従来 fallback）。Q6_K/Q5_K/Q8_0 は採用済みで**既定 ON**。
- `engine_v2/tests/test_decode.cu`: `test_mmvq_dense_parity()` 追加（Q6_K/Q5_K/Q8_0 × nt=1,2,4 × rows=1,9、max_abs ≤ 1e-3）。

### 検証結果
- 単体一致: `--unit` PASS（max_abs=0、misaligned address なし、210B 非パディング含む）
- 交互計測（control → candidate → control、各 8 サンプル中央値）:
  - Q6_K: hyb1 47.977/47.790/47.828（0.15%）/ gpu-only 27.103/27.068/27.173（0.26%）→ 両モード両隣勝ち
  - Q5_K: hyb1 48.398/47.904/47.665（1.55%）— gpu-only 27.092/26.683/27.136（0.16%）→ gpu-only 両隣勝ち・hyb1 悪化 +0.48%（≤1.5%）
  - Q8_0: hyb1 48.092/47.680/47.822（0.56%）/ gpu-only 26.826/26.651/26.946（0.45%）→ 両モード両隣勝ち
- 品質・決定性（Q8_0 候補、既定 ON 状態）: exact_delta_nll = −0.0009387（≤ +0.005）、Top-1 = 62/64（≥ 61）、avg_top10_kld = 0.0276（≤ 0.040）。2 プロセスハッシュ一致 PASS（hash `50bfcdc535f70b4a`，control と同一 = Q8_0 MMVQ はビット一致）。
- verify-nt4: gpu-only/hybrid elements=517120 mismatches=0 max_abs=0。verify-nt4-strict: logits/KV IDs mismatches=0。verify-graph: nt=1 steps 0-11 max_abs=0。
- Phase 4 fresh: ctest 3/3 PASS（loader-smoke / unit / verify-nt4、28.7 s）、unittest 31/31 PASS（pytest 不在で unittest 代替）、--unit PASS、ldd（llama/ggml 依存なし）、環境制約 S1（GPU0/1 free 48518/48524 MiB ≥ 2501 MiB）/ S2（GPU2 maya-ik2 新規割当 0、free 3908 MiB）/ S3（MemAvailable 113 GiB ≥ 16 GiB）/ 温度 < 85℃（GPU0 43℃、GPU1 40℃、GPU2 71℃）すべて満たし。

### 採否
- Q6_K / Q5_K / Q8_0: **すべて採用**（commit `33f1be7` / `39898e1` / `f55fee3`）。旧カーネルは採否確定後も採用時点では削除せず、ディスパッチは既定 ON（既存経路は MMVQ 失敗時 fallback として残存）。

### 最終ベンチ（Phase 4、8 サンプル中央値）
| 経路 | 値（ms/tok） | 目標 | 判定 |
|---|---|---|---|
| Hybrid nt=1（hyb1） | **47.748** | ≤ 35.0 | ❌ 未達 |
| Hybrid nt=4（hyb4） | 47.576 | ― | 参考値 |
| GPU-only nt=1 Graph ON（gpu1） | **26.704** | ≤ 20.0 | ❌ 未達 |
| GPU-only nt=1 Graph OFF（gpu1） | 28.840 | ― | 参考値 |
| MOE_CPU_EXPOSURE（hyb1 profile ×2） | **21.46 / 21.97** | ≤ 10.0 | ❌ 未達 |
| 実効 DRAM 帯域（hyb1） | 23.35–23.58 GB/s | ― | 参考値 |
| プール壁時計（hyb1） | 26.63–26.88 ms/tok | ― | 参考値 |

### 採否の正直なまとめ
- T6 全経路（物理コア / B-1 hugepage / B-2 mbind）は**不採用**。露出 CPU 遅延は 21.46–21.97 ms/tok で目標 ≤ 10.0 に届かず、T3 経路なし結論（合計律速は GPU 側並列処理）は T7/T6 の完了後も変わらず。
- T7 採用は Q6_K/Q5_K/Q8_0 の dense GEMV 経路に限定され、総 ms/tok の改善は限定的（~1% 程度）。Phase 2 hybrid nt=1 47.748 ms/tok は Step 0〜3（T1〜T6）の結果の継続として記録。
- 未着手タスク: T8（Graph 内 mailbox）・T9（M4 事前実験）。両者は本セッションでは実施していない（旧方針どおり）。
- 定量目標: Hybrid nt=1 ≤ 35.0 / GPU-only nt=1 Graph ON ≤ 20.0 / MOE_CPU_EXPOSURE ≤ 10.0 ともに**未達**。厳密品質ゲート（exact_delta_nll ≤ +0.005、Top-1 ≥ 61、avg_top10_kld ≤ 0.040、2 プロセスハッシュ一致、verify 全 PASS）は**達成**。
