# v2-native-engine 担当 AI への引き継ぎプロンプト

以下をそのまま送信してください。

---

リポジトリ `/home/inui/デスクトップ/interests/local_llm/local-engine_ds41`、ブランチ `feat/v2-native-engine`（HEAD `1afbbb4`）の作業を引き継いでください。origin より 7 コミット先行していますが、まだ push していません。作業ツリーの未追跡ファイルはそのまま保持してください。実機検証は別セッションで完了し、成果はすべてこのブランチに統合済みです。以前の作業用ブランチ（ds41-*）は削除済みなので、新規ブランチは作らずこのブランチ上で作業してください。

## 現在の状態

### 実機検証の結果（別セッションが実施、詳細は `docs/v2_log.md` 第 9 章）

- ホットエキスパート優先配置（頻度降順・GPU0/1 交互ラウンドロビン）を Hybrid 経路で採用。
  - Hybrid nt=1: control 57.954 → candidate 50.648 ms/tok、control2 56.511（WIN、約 −11%）
  - Hybrid nt=4: 56.276 → 49.677 ms/tok（WIN）
  - GPU-only nt=1: 30.089 → 31.072 ms/tok（LOSE、+3.2%）、nt=4 も +1.6% で不採用
  - 未見プロンプト Hybrid nt=1: 57.046 → 54.975 ms/tok（WIN）
- 最終品質（既定 RR 配置、`benchmarks/results/v2_pure_eval_m2f4_final.json`）: passed=True、KLD 0.039783、CE-PPL 2.928722、Top-1 63/64、exact_ppl 3.078326（+11.37%）。legacy 配置の `v2_pure_eval_m2f4_check.json` は passed=False（KLD 0.045845、CE-PPL 2.96979、Top-1 61/64）。
- 品質ドリフトは a4039dc（FA 正規化並列 + warp GEMV 16warp + Q5_K 8B）が真の原因と確定。その後の ID-fix 群は中立。
- 検証スイート: ctest 3/3 PASS、`--verify-nt4` / `--verify-nt4-strict` / `--verify-graph` すべて max_abs=0、`readelf -d` で libllama / libggml 非依存。
- 未達: 露出 CPU 22.51 ms/tok（目標 ≤10 ms）。Hybrid 全体 48.02 ms/tok、GPU-only 27.49 ms/tok も目標未達。
- 配置を変えると出力は変わる（配置間 max_abs=0 は成立しない）。同配置の決定性は確認済み。

### 今回の統合で追加したもの（まだ実機でビルド・実行していない）

- `engine_v2/build_options.hpp.in` + CMakeLists: 数値に影響するオプションをバイナリへ埋め込み、eval JSON の `build_options` に出力。
- `engine_v2/tests/test_decode.cu`: 各位置・全体の logits ハッシュ（FNV-1a 64 bit）を eval JSON に出力。
- `scripts/eval_harness_strict.py` / `scripts/gen_eval_ref_exact.py` / `scripts/eval_v2_pure.py`: 厳格ハーネス。参照と候補の `target_nll` / `target_rank` 欠落時に非 0 終了、`build_options` と CMakeCache を照合、別プロセス 2 回実行のハッシュ比較、outside_top20 の 4 位置を記録。
- `scripts/analyze_cpu_bound.py` / `analyze_layer_placement.py` / `analyze_speculative_gate.py` / `gen_layer_hot_placement.py`: オフライン解析。
- `engine_v2/cpu_topology.*` + `cpu_moe_avx2.cpp`: sysfs トポロジに基づく物理コア割当（`DS41_PHYSICAL_CORE_PIN=1` で有効化、既定は従来の `% 48`）。
- `docs/ds41_repro_cpu_opt/`: 作業抽出、判定表、対応表、各タスクノート、報告書、実機検証プロンプト。
- `tests/test_eval_harness_strict.py` / `tests/test_offline_analysis.py`: 純粋 Python 22 件すべて成功。`cpu_topology.cpp` / `placement.cpp` は構文チェックのみ。

## 最初にやること

1. `docs/ds41_repro_cpu_opt/final_report.md`、`judgement_table.md`、`correspondence.md` の `<>` を、第 9 章の実測値で埋める。推測値は書かない。特に T2 の 4 セル表は、今回の実機検証では OFF/OFF と ON/ON 相当しか測っていないため、欠けているセルは未計測のまま残すか新たに計測する。
2. 新しいハーネスを fresh build で検証する。`V2_BIN` と `V2_BUILD_DIR` でビルド先を指定できる。
   - `cmake -S engine_v2 -B build_v2 -DCMAKE_BUILD_TYPE=Release`
   - `cmake --build build_v2 -j 4` 後に `ctest --test-dir build_v2 --output-on-failure`
   - eval JSON の `build_options` と `CMakeCache.txt` が一致することを確認。
3. 参照 JSON を作り直す。既存 `ref_teacher_forced_64tok_pure.json` には厳密 `target_nll` / `target_rank` が無いため、このままでは `eval_v2_pure.py` はエラー終了する。参照侧で全語彙 softmax の logits を同じ token ID 列・TP=1 でダンプし、`scripts/gen_eval_ref_exact.py --ref ... --ref-eval-seq <参照 eval-seq JSON> --vocab <ID→文字列 JSON> --out benchmarks/results/ref_exact.json` で生成する。V2 の logits を参照に流用しない。
4. `V2_BIN=$PWD/build_v2/v2-test-decode V2_BUILD_DIR=$PWD/build_v2 EVAL_TAG=_repro python3 scripts/eval_v2_pure.py` を実行し、2 プロセスの logits ハッシュ一致を確認する。不一致なら `compute-sanitizer --tool initcheck` で未初期化読み出しを調べる。
5. 旧記録の「+11.66%」はハーネス不備で無効（`docs/v2_log.md` に注記済み）。新規比較の基準にしない。今回の final の +11.37% は別条件の値として正直に併記する。

## 残タスクと優先順位

- T2: RMS_F4 × FA_WARP の 4 セルを明示指定ビルドで再確認。CMake コメントは「既定 OFF」だが実コードは ON なので、この食い違いを解消する。単独版の再探索は禁止（R9・R10）。
- T3 → T6: 露出 CPU 22.51 ms/tok と router 以前の GPU 待機 9.5 ms/tok の突き合わせを `analyze_cpu_bound.py` で行い、計算律速かメモリ律速かを確定する。計算律速なら q8b 行間再利用・bsums スカラ化・プリフェッチ距離比較、メモリ律速なら hugepage・mbind・NUMA 行担当。スレッド数（48/40/24）とアンロール段数は変更しない（R4・R6・R14）。物理コア割当は `DS41_PHYSICAL_CORE_PIN=1` で確認。
- T4 / T5: `logs/routing_train_mixed.json` と `logs/routing_val_mixed.json` を使い、層別期待ヒットと k=0/1/3 の和集合を算出。ホット配置自体は採用済みなので再実装しない。
- T7: Dense MMVQ（Q6_K → Q5_K → Q8_0）の自己完結移植。MIT 表記を保持し、S4（libllama / libggml 非依存）を維持。
- T9: `V2_BENCH_TOKENS` に異なるルートの実トークンを指定して nt=4 を再計測し、τ・S・投資ゲートを `analyze_speculative_gate.py` で評価。DFly2 優先、3090 expert サーバ案は S2 の範囲に限定。
- T8: Graph 内 mailbox は最後まで着手しない。

## 制約

- S1: GPU0 / GPU1 の予約 2,501 MiB を侵さない。S2: 3090 の空き 14 GiB 以上・新規割当 0（maya-ik2 は停止しない）。S3: `MemAvailable ≥ 16 GiB`。S4: libllama / libggml 非依存。S5: Top-6 ルーティング改変禁止。S6: `-use_fast_math` 禁止。S7: 未追跡ファイルの原状維持。
- 全計測は control→candidate→control、各 8 サンプル中央値。前後 control が ±2% を超えたら無効として再取得。
- 却下済み候補（R1〜R15）の再探索、推測値の記入は禁止。

## 完了条件

- 新しいハーネスが fresh build と ctest を通り、eval のハッシュ一致と CMakeCache 照合が成功していること。
- 判定表・対応表・報告書の `<>` が実測値で埋まっていること。
- ブランチは `feat/v2-native-engine` のまま。push の可否は利用者に確認すること。
