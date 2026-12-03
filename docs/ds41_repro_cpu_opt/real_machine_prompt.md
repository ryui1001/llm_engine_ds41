# 実機検証用プロンプト（実施時の記録）

> 実機検証は完了し、成果は `feat/v2-native-engine` へ統合済み。以下はそのときに送ったプロンプトの記録。
> 記載された worktree パス・ブランチ名は実施当時のもの。

以下を本文そのまま送信してください。

---

作業ディレクトリを `/home/inui/.local/share/opencode/worktree/1f9a54/ds41-repro-cpu-opt`、ブランチを `ds41-repro-cpu-opt-integrated`（HEAD `c9b8817`）に固定して、指示書「再現性確保・CPU律速判定・配置最適化・投機デコード事前評価」の実機検証を実施してください。

## 前提と準備

- 元の checkout `/home/inui/デスクトップ/interests/local_llm/local-engine_ds41` は実機検証が終わるまで触らない。終わった後も、読み取り以外の操作は禁止。
- 私の作業ツリーには、実機検証中だった未コミット差分（`cc3b5d5`）が 3-way マージ済み。`models` と `third_party` は元 checkout への読み取り専用シンボリックリンク、`logs/routing_*.json` は既に揃っている。
- まず `bash scripts/prepare_real_machine.sh` を実行し、差分ハッシュが `86ea4aa5...` と一致することを確認する。不一致なら元 checkout の差分を再度 3-way マージしてから進む。
- ビルドは既存の `build_v2` を触らず、worktree 内に `build_repro_c0` 〜 `build_repro_c3` を作る。CMakeCache と eval JSON の照合に使うため、各ビルドのパスを記録する。

## 安全制約（違反したら即座に停止）

- S1: GPU0 / GPU1 の予約 2,501 MiB を侵さない。
- S2: 3090 の空き 14 GiB 以上、新規割当 0（既存の maya-ik2 は停止しない）。
- S3: `MemAvailable ≥ 16 GiB` を実行前・ピーク時・実行後に確認する。
- S4: `ldd <binary> | grep -E 'llama|ggml'` が空であること。
- S5: Top-6 ルーティング関連の diff が 0 であること。
- S6: `-use_fast_math` / `--use_fast_math` を使わない。
- S7: `git status --porcelain` の未追跡ファイルが着手前と一致すること（シンボリックリンクは `.gitignore` 済み）。
- 開始前後に `nvidia-smi --query-gpu=memory.used,memory.total --format=csv` と `grep MemAvailable /proc/meminfo` を記録する。GPU クロック・ドライバ・CUDA バージョンも記録する。

## 実施順序

### 0. 現状確認

`docs/ds41_repro_cpu_opt/task_extraction.md`、`judgement_table.md`、`correspondence.md` を読み、判定表の `<>` を実測で埋める前提を確認する。推測値は絶対に書かない。

### 1. T1（最優先）

1. fresh build（例）:
   `cmake -S engine_v2 -B build_repro_c0 -DCMAKE_BUILD_TYPE=Release -DDS41_RMS_F4=OFF -DDS41_FA_WARP=OFF -DDS41_CUDA_FMAD=ON`
   `cmake --build build_repro_c0 -j 4`
2. 参照侧で、評価と同じ token ID 列を逐次 decode・TP=1 で進め、全語彙 softmax の exact `target_nll`、`target_rank`、`top_probs`（上位 20）を生成する。既存の参照ハーネス（`scripts/eval_step2_3.py` の capture-ref 経路）がトップ k しか持たない場合は、参照侧に全語彙 logits のダンプを追加してから生成する。V2 の logits を参照として流用しない。
3. `python3 scripts/gen_eval_ref_exact.py --ref benchmarks/results/ref_teacher_forced_64tok_pure.json --ref-eval-seq <参照の eval-seq JSON> --vocab <token ID→文字列の JSON> --out benchmarks/results/ref_exact.json` で参照 JSON を作る。欠落位置が出たら原因を直す。
4. 評価を実行する。`V2_BIN=$PWD/build_repro_c0/v2-test-decode V2_BUILD_DIR=$PWD/build_repro_c0 EVAL_TAG=_repro python3 scripts/eval_v2_pure.py`。このスクリプトは別プロセス 2 回実行の logits ハッシュ比較と CMakeCache 照合を自動で行う。
5. ハッシュが不一致なら `compute-sanitizer --tool initcheck` で未初期化読み出しを特定し、修正後に再実行する。
6. `outside_top20_details` の 4 位置（位置・参照 rank・候補 rank・参照確率・候補確率）を記録する。
7. `docs/v2_log.md` の「+11.66%」はすでに無効注記済み。新しい比較はこの値を基準にしない。

### 2. T2（2×2 A/B）

C0=OFF/OFF、C1=ON/OFF、C2=OFF/ON、C3=ON/ON を `build_repro_c0` 〜 `c3` にそれぞれ fresh build する。各セルで `build_options` と CMakeCache が一致することを確認し、control→candidate→control の各 8 サンプル中央値と品質ゲートで `t2_ab_matrix.md` の `<>` を埋める。単独版の再探索（R9・R10）はしない。

### 3. T3 → T4 → T5

- T3: 1 expert・1 スレッドの microbench を hot/cold で実行し、現行と V1 の cycles/row を測る。実行中プロセスの `/proc/<pid>/smaps` から `FilePmdMapped`、`AnonHugePages`、対象サイズを取得し、`scripts/analyze_cpu_bound.py` に渡して 4 区分判定を確定する。判定基準は `t3_cpu_bound_criteria.md` の固定値を変更しない。
- T4: `logs/routing_train_mixed.json` を配置用、`logs/routing_val_mixed.json` を評価用として `scripts/analyze_layer_placement.py` を実行する。層別期待ヒットと k=0/1/3 の和集合を求め、手計算と照合する。両データに系列重複がないことを確認する。
- T5: `load_hot_routing_json()` と `assign_placement_round_robin()`（統合済み）または `scripts/gen_layer_hot_placement.py` で配置を作る。S1・S2 を満たすことを確認し、品質ゲートと control→candidate→control で採否する。

### 4. T6

T3 の結論に従って経路を選ぶ。計算律速なら A（q8b 行間再利用、bsums スカラ化、`_MM_HINT_T0` プリフェッチ距離の 2〜3 候補比較）、メモリ律速なら B（匿名 hugepage、`mbind`、NUMA 行担当）。共通部分の `DS41_PHYSICAL_CORE_PIN=1` で物理コア割当を確認し、sysfs の対応表を `t6_bottleneck_path.md` に記入する。スレッド数（48/40/24）とアンロール段数は変更しない（R4・R6・R14）。

### 5. T7

Dense 経路を Q6_K → Q5_K → Q8_0 の順で移植し、MIT 表記をファイル先頭に保持する。GPU MoE 入力は Q8_1（既存 scratch）、CPU 側は Q8_K のまま。`ldd` と CMake リンク対象で S4 を確認し、SHEXP 共有可否を調べる。品質ハーネスで採否する。

### 6. T9

`V2_BENCH_TOKENS` に異なるルートを通る実トークン ID 列を指定して nt=4 を再計測し `T_verify(4)` と `T1` を得る。位置 1〜4 の受理率から τ を求め、`scripts/analyze_speculative_gate.py` で S と投資ゲートを評価する。DFly2 を優先し、3090 expert サーバ案は新規割当を伴うため机上見積り、または S2 を満たす範囲に限定する。

### 7. T8

着手しない。他タスク完了後に別途判断する。

## 記録と完了条件

- 各タスクを `docs/ds41_repro_cpu_opt/final_report.md` の第 5 章書式で更新し、`judgement_table.md` と `correspondence.md` の `<>` を実測値で埋める。
- 全計測は control→candidate→control、各 8 サンプル中央値。前後 control が ±2% を超えて乖離した場合は無効として再取得する。
- マイルストーン（Hybrid ≤35 ms、GPU-only ≤25 ms、露出 CPU ≤10 ms）の現在値を毎回併記する。
- 推測値の記入、却下済み候補の再探索、元 checkout の変更は禁止。
- 完了したら差分をブランチにコミットし、変更内容・確認結果・元に戻す方法を報告する。

## 補足

- `scripts/eval_v2_pure.py` のバイナリパスは `V2_BIN`、ビルドディレクトリは `V2_BUILD_DIR` で上書きできる。
- 既存の未コミット差分は `cc3b5d5` で統合済み。将来その差分が変わった場合は、元 checkout の差分を再取得して 3-way マージし、変更をコミットしてから検証を始める。
