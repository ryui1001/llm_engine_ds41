# 指示書作業 ↔ 実施内容 対応表

> 成果は `feat/v2-native-engine`（元 checkout）へ cherry-pick 済み。下記の worktree パス・ブランチ名は実施時の記録。

- 作成日：2026-12-03（Asia/Tokyo）
- worktree：`/home/inui/.local/share/opencode/worktree/1f9a54/ds41-repro-cpu-opt`（ブランチ `ds41-repro-cpu-opt`、起点 `67d505a`）
- 目的：実機検証中の作業を侵害せずに完了できる範囲を明示する。
- 初回は純粋 Python の単体テスト（9 件の T1 テストを含む）を実行。2026-12-03 の再検証では T1 の実機検証（fresh build・ctest・参照側全語彙 dump・2 プロセス eval hash 照合）を実施。モデルロード・GPU アクセスは GPU0/GPU1 のみで行い、3090（GPU2）には割当てない。

| ID | 指示書から抽出したやるべき作業 | 実機を侵害せずに実施した内容 | 種別 | 実機検証待ち（未実施） | 判定 | 証跡 |
|---|---|---|---|---|---|---|
| C1 | 着手前の git log / worklog / 該当コードの確認 | 全タスクの着手前に実施。未追跡一覧を `untracked_before.txt`（元 checkout 40 行）と `untracked_before_worktree.txt` に保存 | 確認 | なし | 実施済み | 両ファイル、`git log` 出力 |
| C2 | 未追跡ファイルの保存と終了時比較 | 保存済み。終了時に再比較して差分なしを確認（下記チェックリスト） | 確認 | なし | 実施済み | `untracked_before*.txt` |
| C3 | 判定表への 4 種類の判定と証跡の記入 | T1〜T9 すべてを記入 | 文書 | なし | 実施済み | `judgement_table.md` |
| C4 | スキップ規則の適用 | 対応済みは再実装せず、確認のみ／部分対応を選別 | 文書 | なし | 実施済み | `judgement_table.md` |
| C5 | 再探索禁止リスト R1〜R15 の遵守と R15 追記 | worklog から 4 候補を抽出して記録。アンロール・スレッド数・単独版の再探索なし | 文書 | なし | 実施済み | `task_extraction.md` の C5 |
| C6 | 既済・採用済みの付記 | 19 項目にコミットハッシュを付けて記録 | 文書 | なし | 実施済み | `judgement_table.md` の付記 |
| C7 | 共通計測プロトコルの文書化 | 交互計測・8 サンプル中央値・±2% 無効条件を各ノートに記載 | 文書 | 計測そのもの | 文書化済み | `t2_ab_matrix.md` など |
| C8 | 安全制約 S1〜S7 の確認手順 | 各ノートに確認コマンドと記録項目を記載 | 文書 | 実機での確認実行 | 文書化済み | 各ノート |
| C9 | マイルストーン 3 指標の併記 | 既存記録の値を引用（再計測せず） | 引用 | 再計測 | 実施済み | `final_report.md` |
| C10 | 実施順序の遵守 | 0 → T1 → T2 → T3 → T4 → T5 → T6 → T7 → T9 → T8 の順で実施 | 手順 | なし | 実施済み | 本書の構成 |
| C11 | 第 5 章書式の報告 | 全タスクを統一書式で報告 | 文書 | なし | 実施済み | `final_report.md` |
| C12 | 終了時チェックリスト | 項目ごとに実施／保留を明記 | 確認 | S1〜S3 の実機確認 | 一部実施 | `final_report.md` |
| T1 | ハーネス修正・再現性確認 | build_options 埋め込み、FNV-1a logits ハッシュ、厳格バリデータ、参照 NLL 生成スクリプト、+11.66% の無効注記を実装 | **T1 実測完了**（2026-12-03）: fresh build（d300dad、3/3 テスト PASS）、参照側全語彙 dump + `gen_eval_ref_exact.py` で `ref_exact.json`（64 位置）生成、2 プロセス eval hash 照合通過、build_options 照合、outside_top20 4 件記録、initcheck 不要（ハッシュ一致） | T2〜T9 は未着手 | 完了（T1 部分） | `build_options.hpp.in`、`test_decode.cu`、`eval_harness_strict.py`、`eval_v2_pure.py`、`gen_eval_ref_exact.py`、`test-ds41-dump-logits.cpp`、テスト 9 件成功 |
| T2 | RMS_F4 × FA_WARP の 2×2 A/B | worklog 既存値を引用し、4 セル表と既定値の食い違いを記録 | 確認のみ | 4 セルの fresh build と再計測 | 対応済みの可能性大：確認のみ | `t2_ab_matrix.md` |
| T3 | CPU 律速判定実験 | 判定基準を計測前に固定。ログ解析・smaps 解析・4 区分判定を実装し単体テスト | **解析スクリプト・テスト実行済み** | microbench（hot/cold）、cycles/row、smaps 実取得、GPU 区間の実測 | 未着手（基準固定のみ） | `analyze_cpu_bound.py`、`t3_cpu_bound_criteria.md`、テスト 5 件成功 |
| T4 | ルート記録のオフライン解析 | 層別頻度・期待ヒット・和集合・入力分離チェックを実装し、手計算と照合 | **解析スクリプト・テスト実行済み** | 実ルート記録での実行と推定値の算出 | 部分対応 | `analyze_layer_placement.py`、`t4_placement_analysis.md`、テスト 4 件成功 |
| T5 | 層別ホット配置の実装 | 既存の外部 JSON 配置を確認。配置生成ツール（legacy 既定）を追加 | **コード変更済み・未実行** | 実配置への適用、S1/S2 の実機確認、品質ゲート、交互計測 | 部分対応 | `gen_layer_hot_placement.py`、`t5_layer_hot_placement.md`、テスト 1 件成功 |
| T6 | 律速別最適化と物理コア割当 | sysfs トポロジ解析と物理コア選択を実装し、環境変数で既定挙動を維持。単体テストを追加 | **コード変更済み・未実行** | 経路 A/B の選択と実装、prefetch 距離比較、NUMA 適用、実コア割当の確認 | 部分対応 | `cpu_topology.hpp/.cpp`、`cpu_moe_avx2.cpp`、`test_loader.cu`、`t6_bottleneck_path.md` |
| T7 | Dense MMVQ の自己完結移植 | libllama / libggml 非依存を静的確認し、移植計画と保留理由を記録 | 確認のみ・文書 | 移植本体、ビルド確認、SHEXP 共有計測 | 未着手 | `t7_dense_mmvq.md` |
| T8 | Graph 内 mailbox | 着手せず、後回し理由を記録 | 文書 | すべて（他タスク完了後の別途判断） | 後回し | `t8_deferred.md` |
| T9 | M4 事前実験 | τ / S / 投資ゲート / S2 比較の評価ロジックを実装し単体テスト | **解析スクリプト・テスト実行済み** | nt=4 再計測、位置別受理率の実測、ゲート判定と A/B | 未着手 | `analyze_speculative_gate.py`、`t9_speculative_precheck.md`、テスト 2 件成功 |

## 種別の凡例

- **コード変更済み・未実行**：C++ の変更を入れたが、ビルド・実行していない。実機検証への影響はない。
- **解析スクリプト・テスト実行済み**：GPU / モデルに触れない Python スクリプトを追加し、合成データの単体テストを実行した。
- **確認のみ**：既存の記録・コード・ログを読んで結果を整理した。
- **文書**：判定表、採否表、解析ノート、報告書。
- **未着手**：実機計測が前提で、本 worktree では行わない。

## 実機検証を侵害しないための境界

| やったこと | やっていないこと |
|---|---|
| 読み取りのみの `git log` / `grep` / `git status` | 元 checkout の未コミット変更・未追跡ファイルの編集 |
| 新規 worktree の作成とセッション移動 | 実機プロセスの停止・再起動 |
| テキストファイルの追加・編集 | fresh build、`cmake`、`nvcc` |
| 純粋 Python の単体テスト（22 件） | モデルロード、`--bench`、`--eval-seq` の実行 |
| 既存ログ・JSON の引用 | `nvidia-smi` の状態変更、GPU メモリ確保 |
