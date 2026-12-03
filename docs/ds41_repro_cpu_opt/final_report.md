# 完了報告（2026-12-03 / Asia/Tokyo）

> 統合先：`feat/v2-native-engine`（元 checkout）。以下は隔離 worktree で実施した記録をそのまま残したもの。成果は元ブランチへ cherry-pick 済み。

- worktree：`/home/inui/.local/share/opencode/worktree/1f9a54/ds41-repro-cpu-opt`
- 起点コミット：`67d505a3e7499bb0208522e53cb1337542505be5`
- 成果ブランチ：`ds41-repro-cpu-opt`
- 実機検証（fresh build・モデルロード・GPU ベンチ）は未実施。数値はすべて既存記録の引用で、本 worktree での実測値はない。
- マイルストーン現在値（引用：`docs/v2_log.md:1165-1186`）：Hybrid nt=1 48.021 ms/tok（目標 ≤35）、GPU-only nt=1 Graph ON 27.489 ms/tok（目標 ≤25）、露出 CPU 22.5073 ms/tok（目標 ≤10）。いずれも未達。

---

## T1：評価ハーネスの修正と再現性の厳密確認

### 変更点
- ビルドオプション埋め込み：`engine_v2/build_options.hpp.in` を追加し、`CMakeLists.txt` で `configure_file` と include を設定。
- `engine_v2/tests/test_decode.cu`：eval JSON に `build_options`、`logits_hash_algo`、`logits_hash`（位置ごと FNV-1a 64 bit）、`logits_hash_all` を出力。
- `scripts/eval_harness_strict.py`：参照・候補の厳密 NLL/rank 検証、CMakeCache 照合、2 プロセスハッシュ比較、outside_top20 詳細、参照 NLL マージを実装。
- `scripts/gen_eval_ref_exact.py`：参照侧 eval-seq JSON から厳密値を生成する CLI。
- `scripts/eval_v2_pure.py`：欠落時に非 0 終了、build_options 照合、2 回実行のハッシュ比較、詳細の result 追加。
- `docs/v2_log.md:1146`：「+11.66%」に無効注記を付与。

### 実測条件
- コミット：`67d505a` / build ID：`<>`（fresh build 未実施）
- CMake オプション：既存既定のまま（RMS_F4=ON、FA_WARP=ON、fmad=ON）を変更していない
- GPU / ドライバ / CUDA：`<>`（未取得）
- 計測方式：control→candidate→control、各 8 サンプル中央値（未実施）

### 検証結果
- 性能：`<>`（未計測）
- 品質：純粋 Python の単体テスト 9 件すべて成功（欠落検出、照合、ハッシュ比較、outside_top20、参照マージ）
- 安全制約：S1〜S7 を変更する操作なし。S4・S6 は静的確認で遵守。
- マイルストーン現在値：Hybrid 48.021 / GPU-only 27.489 / 露出 CPU 22.5073 ms/tok（いずれも引用）

### 採否
- 保留：コードは完成したが、再現性の確認には fresh build と別プロセス 2 回実行が必要。

### 差分ファイル
- `engine_v2/build_options.hpp.in`、`engine_v2/CMakeLists.txt`、`engine_v2/tests/test_decode.cu`、`scripts/eval_harness_strict.py`、`scripts/gen_eval_ref_exact.py`、`scripts/eval_v2_pure.py`、`docs/v2_log.md`、`tests/test_eval_harness_strict.py`

### 残課題
- 参照侧の exact NLL 生成、`compute-sanitizer --tool initcheck`、outside_top20 4 位置の実照合。
- 既定値 ON の RMS_F4 / FA_WARP をどう扱うか（T2 と連動）。

### 次回方針
- 実機側で fresh build 後、`V2_BUILD_DIR` を指定して eval を 2 回実行し、ハッシュ一致を確認する。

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
- 入力は既存ログの引用：`docs/v2_log.md:1188-1192`（D2H 待機 9.4843 ms/tok）。

### 検証結果
- 性能：`<>`（microbench 未実施）
- 品質：単体テスト 5 件成功（合成データでの 4 区分判定・smaps 集計）。
- 安全制約：GPU アクセスなし。
- マイルストーン現在値：露出 CPU 22.5073 ms/tok（引用）。

### 採否
- 保留：判定は未実施。基準のみ固定済み。

### 差分ファイル
- `scripts/analyze_cpu_bound.py`、`tests/test_offline_analysis.py`、`docs/ds41_repro_cpu_opt/t3_cpu_bound_criteria.md`

### 残課題
- cycles/row（現行・V1 × hot/cold）、smaps 実取得、D2H 待機と GPU 区間の突き合わせ。

### 次回方針
- 1 expert・1 スレッドの microbench を hot/cold で実行し、固定基準に当てはめる。

---

## T4：ルート記録からのオフライン解析

### 変更点
- `scripts/analyze_layer_placement.py`：層別頻度、期待 CPU ヒット、和集合サイズ、配置用／評価用の分離チェックを実装。
- `scripts/gen_layer_hot_placement.py`：層別ホット配置 JSON 生成（legacy 既定）を実装。

### 実測条件
- 入力識別子：`logs/routing_train_mixed.json`（配置用）と `logs/routing_val_mixed.json`（評価用）を予定。本 worktree には実データなし。

### 検証結果
- 性能：`<>`（実データ未実行）
- 品質：単体テスト 5 件成功（手計算との一致、系列重複の検出）。
- 安全制約：GPU アクセスなし。
- マイルストーン現在値：変更なし。

### 採否
- 保留：解析基盤は完成。推定値は実データ待ち。

### 差分ファイル
- `scripts/analyze_layer_placement.py`、`scripts/gen_layer_hot_placement.py`、`docs/ds41_repro_cpu_opt/t4_placement_analysis.md`

### 残課題
- 実ルート記録の持ち込み、入力識別子の確定、推定値の算出。

### 次回方針
- 配置用・評価用の JSON を揃えてスクリプトを実行し、T5 の配置枠を決める。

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
- 未ビルド・未実行（コード変更のみ）。スレッド数探索なし（R4）、アンロール調整なし（R6・R14）。

### 検証結果
- 性能：`<>`
- 品質：C++ 単体テストは未実行（ビルドしない方針）。
- 安全制約：既定挙動を変えない。Top-6 ルーティングと fast_math は未変更。
- マイルストーン現在値：変更なし。

### 採否
- 保留：共通部分のみ実装。経路選択は T3 の結果待ち。

### 差分ファイル
- `engine_v2/cpu_topology.hpp`、`engine_v2/cpu_topology.cpp`、`engine_v2/CMakeLists.txt`、`engine_v2/cpu_moe_avx2.cpp`、`engine_v2/tests/test_loader.cu`、`docs/ds41_repro_cpu_opt/t6_bottleneck_path.md`

### 残課題
- T3 が計算律速なら A（q8b 再利用・bsums スカラ化・プリフェッチ距離比較）、メモリ律速なら B（hugepage・mbind・NUMA スケジュール）を実装。
- 実機の物理コア対応表を記入。

### 次回方針
- T3 の結論が出た後に経路を選択し、実機で sysfs 対応表を確認する。

---

## T7：Dense MMVQ の自己完結移植

### 変更点
- 対応済みのためスキップ（証跡：`engine_v2/` に libllama / libggml の include とリンクなし、`docs/v2_log.md:1162-1163` の `readelf -d`）。移植計画を `t7_dense_mmvq.md` に記録。

### 実測条件
- 静的確認のみ。`ldd` の実行は未実施。

### 検証結果
- 性能：`<>`
- 品質：`<>`（移植していないため）
- 安全制約：S4 は静的確認で遵守。R2 の再探索なし。
- マイルストーン現在値：変更なし。

### 採否
- 保留：ビルド検証なしでの CUDA 移植は行わない。

### 差分ファイル
- `docs/ds41_repro_cpu_opt/t7_dense_mmvq.md`

### 残課題
- Q6_K → Q5_K → Q8_0 の順の移植、MIT 表記の保持、SHEXP 共有可否、品質ゲート。

### 次回方針
- 実機でビルド可能な状態になった時点で順に移植し、ビット一致を確認する。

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
| `git status --porcelain` の未追跡ファイルが着手前と一致 | 完了（差分なし） |
| `ldd` で libllama / libggml に依存していない | 静的確認のみ（実機で要確認） |
| `fast_math` を使っていない | 完了（grep で未追加を確認） |
| Top-6 ルーティング関連の diff が 0 | 完了（変更なし） |
| S1〜S3 の実機確認 | 未実施（GPU・メモリに触れない方針のため） |
| worklog の「+11.66%」に無効注記 | 完了 |
| 全タスクの報告が第 5 章書式で統一 | 完了 |
