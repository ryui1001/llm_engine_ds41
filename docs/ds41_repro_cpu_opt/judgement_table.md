# 判定表（指示書 0.2 / 0.5）

- 判定日：2026-12-03（Asia/Tokyo）
- 起点コミット：`67d505a3e7499bb0208522e53cb1337542505be5`
- 本表は隔離 worktree で作成したもの。実機検証（fresh build・モデルロード・ベンチ）は未実施。
- 2026-12-03 の T1 の再検証（元 checkout / `feat/v2-native-engine`、HEAD `d300dad`）：T1 は実測済み（下記 T1 行）。T2〜T9 は再計測・実機計測なし。

| タスクID | 内容 | 判定 | 証跡（コミット／worklog 行／計測値） | 実施範囲 |
|---|---|---|---|---|
| T1 | 評価ハーネス修正・再現性確認 | **完了（T1 部分）** | fresh build（d300dad、3/3 テスト PASS）、参照側全語彙 dump + `gen_eval_ref_exact.py` で `ref_exact.json` 生成、2 プロセス eval hash 照合通過、build_options 照合 PASS、outside_top20 4 件記録。環境：initcheck 不要（ハッシュ一致） | T1 実測済み。T2〜T9 は再計測 R9/R10 禁止・未実測 |
| T2 | RMS_F4 × FA_WARP の 2×2 A/B | 対応済みの可能性大：確認のみ | `docs/m2e_worklog.md:14-15,42-43`、`docs/v2_log.md:819-820`。F4 単独 KLD 0.04187 / PPL 2.955、WARP 単独 KLD 0.0394 / PPL 2.84。両方とも不採用の記録あり | worklog 既存値の再確認のみ。欠けているセルの計測は実機検証待ち |
| T3 | CPU 律速判定実験 | 未着手 | 判定基準を `t3_cpu_bound_criteria.md` に固定。既存ログ：`docs/v2_log.md:1188-1192`（D2H 9.4843 ms/tok、露出 CPU 22.5073 ms/tok） | 基準固定とログ解析ロジックのみ。microbench・smaps 取得は実機検証待ち |
| T4 | ルート記録のオフライン解析 | 部分対応 | `scripts/analyze_layer_placement.py` と単体テスト（合成データ）。入力識別子は未確定 | 解析スクリプト実装済み。実ルート記録での実行・推定値算出は実機検証待ち |
| T5 | 層別ホット配置の実装 | 部分対応 | 外部 JSON による配置・容量計算は既存：`17fa555`、`a2611ad`。`scripts/gen_layer_hot_placement.py` を追加 | 配置生成ツールのみ。実配置への適用・品質ゲート・交互計測は実機検証待ち |
| T6 | 律速別最適化と物理コア割当 | 部分対応 | 共通部分の sysfs トポロジ解析を `engine_v2/cpu_topology.*` に実装。既存 pin は `engine_v2/cpu_moe_avx2.cpp:1140-1146` | 物理コア割当のコードのみ。経路 A/B の選択は T3 の実測待ち。R4・R6・R14 は遵守 |
| T7 | Dense MMVQ の自己完結移植 | 未着手 | 静的確認：`engine_v2/` に libllama / libggml の include とリンクなし。`docs/v2_log.md:1162-1163` に `readelf -d` の結果あり | 依存確認と移植計画の記録のみ。ビルド検証なしでの移植は保留 |
| T8 | Graph 内 mailbox | 後回し（着手しない） | ― | 他タスク完了後の別途判断。`t8_deferred.md` に理由を記録 |
| T9 | M4 事前実験（投機デコード投資判定） | 未着手 | `scripts/analyze_speculative_gate.py` と単体テスト（合成データ）。既存 M4 ログは `benchmarks/results/m4_ab_*.json` | 評価ロジックのみ。nt=4 再計測・位置別受理率の実測・ゲート判定は実機検証待ち |

## 付記：既済・採用済み（再実装不要）

| 項目 | 証跡 |
|---|---|
| FA Layer1 | `1a3da13` |
| hc_activation + sinkhorn 融合 | `1a3da13` |
| smem staging | `1a3da13`（その後 `74cb5c7` で moe_down 事前 staging は撤廃） |
| hc_pre / hc_post の chunk 分割 | `1a3da13` |
| cpu_slots ゼロ初期化の削減 | `1a3da13` |
| FA shared-q / half2 | `1a3da13` |
| CPU chunk 32 / 64 | `1a3da13` |
| ENG 直デコード | `1a3da13` |
| repack / padding 修正 | `0c8a2b0` |
| debug 撤去 | `0c8a2b0` |
| hc_mixes_combine 修正 | `6749258` |
| q8_1 scratch 拡張 | `6749258` |
| rope 再構成 | `6749258` |
| warp GEMV（16 warp/block） | `a4039dc` |
| FA 正規化の並列化 | `a4039dc` |
| Q5_K の uint2 化 | `a4039dc` |
| engram hot mirror | `3686618` |
| MOE_GPU kWarps 32 | `b60a244` |
| router_top6 並列化 / rank0 並行投入 / pinned 戻り | `ef10c3e` / `1fa7133` |
| V2_CPU_TIMING 計時 | `285736f`、`d72858a` |

## 註：DS41_RMS_F4 / DS41_FA_WARP の既定値の食い違い

`engine_v2/CMakeLists.txt` のコメントは「default OFF」と記載するが、実コードは `option(... ON)` となっている（`0c8a2b0` で有効化）。worklog では両者とも品質ガード超過で不採用（`docs/v2_log.md:819-820`）。T2 の再確認時に、4 セルを明示指定でビルドし、既定値をどちらに戻すかを実機側で判断する必要がある。本 worktree では既定値を変更していない（実機検証中の構成を侵害しないため）。
