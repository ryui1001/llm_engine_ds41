# 判定表（指示書 0.2 / 0.5）

- 判定日：2026-12-03（Asia/Tokyo）
- 起点コミット：`67d505a3e7499bb0208522e53cb1337542505be5`
- 本表は隔離 worktree で作成したもの。実機検証（fresh build・モデルロード・ベンチ）は未実施。
- 2026-12-03 の T1 の再検証（元 checkout / `feat/v2-native-engine`、HEAD `d300dad`）：T1 は実測済み（下記 T1 行）。T2 は未再計測。T3〜T6 は実機計測済み（下記）。T7 は 2026-12-04 実機計測・採用済み（下記 T7 行）。T8〜T9 は未実測。

| タスクID | 内容 | 判定 | 証跡（コミット／worklog 行／計測値） | 実施範囲 |
|---|---|---|---|---|
| T1 | 評価ハーネス修正・再現性確認 | **完了（T1 部分）** | fresh build（d300dad、3/3 テスト PASS）、参照側全語彙 dump + `gen_eval_ref_exact.py` で `ref_exact.json` 生成、2 プロセス eval hash 照合通過、build_options 照合 PASS、outside_top20 4 件記録。環境：initcheck 不要（ハッシュ一致） | T1 実測済み。T2〜T9 は再計測 R9/R10 禁止・未実測 |
| T2 | RMS_F4 × FA_WARP の 2×2 A/B | 対応済みの可能性大：確認のみ | `docs/m2e_worklog.md:14-15,42-43`、`docs/v2_log.md:819-820`。F4 単独 KLD 0.04187 / PPL 2.955、WARP 単独 KLD 0.0394 / PPL 2.84。両方とも不採用の記録あり | worklog 既存値の再確認のみ。欠けているセルの計測は実機検証待ち |
| T3 | CPU 律速判定実験 | **完了 — CPU 律速（経路なし）** | microbench（IQ1_S hot 2003.37 / cold 3884.30 cycles/row、cold/hot 1.94）、IQ2_XXS hot 1530.13 / cold 2695.70、V1 とも比較（IQ1_S hot 2053.62）。smaps 捕捉（5 .gguf マッピング 244,535,508 kB、FilePmdMapped=0、AnonHugePages=0 の 4 KB ページ）。bench 実測（smaps 捕捉 run）: D2H 10.1099 ms、GPU 区間 HC+QKV+FA+WO+AR1+COMP+ENG=34.3442 ms、露出 CPU 25.0486 ms > 10 ms。判定（`scripts/analyze_cpu_bound.py` judge()）: CPU 律速（経路なし）。前景 run も同結論（露出 CPU 49.5042 ms、D2H 9.3563 ms）。 | microbench + bench + smaps + 解析スクリプトの全実行 |
| T4 | ルート記録のオフライン解析 | **部分対応（厳密値はレコード形欠落のため取得不能）** | 入力（train/val/unseen）はヒストグラム形式（`{layer: [384 カウント]}`）で records 形を要求する `analyze_layer_placement.py` はそのまま実行不能。実配置 JSON は train 上位312と40/40層で完全一致（検証済み）。実測（ヒストグラム由来）: val 期待 CPU ヒット 2,289 / tok 3.188、unseen ヒット 33,225 / tok 9.772、train 0.533 / tok。配置用・評価用の系列重複（assert_independent）は未検証（records 不在）。records 生成は本セッションで実装（env opt-in、unverified で embedded repo に残留）したが、GPU2 非割当（S2）・GPU 常駐部約 110 GiB（2 GPU では載らない）のため実行不成立。 | ヒストグラム由来近似値を正直に記録。records ログ生成は GPU2 空き環境での別途計測が前提 |
| T5 | 層別ホット配置の実装 | 部分対応 | 外部 JSON による配置・容量計算は既存：`17fa555`、`a2611ad`。`scripts/gen_layer_hot_placement.py` を追加 | 配置生成ツールのみ。実配置への適用・品質ゲート・交互計測は実機検証待ち |
| T6 | 律速別最適化と物理コア割当 | **完了（共通部、物理コア・経路 B-1・経路 B-2 すべて不採用）** | 実機トポロジ確定（1 pkg × 4 NUMA × 24 物理コア × 2 SMT）。sysfs 対応表実測済み。`v2-test-loader --unit` PASS。物理コア: control 49.926 → candidate 78.518 (+57.3%) → control 49.517（0.82%）— 不採用。経路 B-1（巨大ページ移設）: 実測 AnonHugePages ~0.9–3.9 GiB（閾値 30 GiB 不達）— 不採用。経路 B-2（NUMA mbind）: control 48.414 → candidate 48.147（numactl --interleave=all）→ control 47.829（1.3%）— candidate 未満で総 ms/tok 採用条件未達; 壁時計/帯域/露出遅延は改善（26.71→24.44 / 23.86→26.08 GB/s / 20.96→18.51 ms/tok）も総 ms/tok 不改善 — 不採用。 | 実機対応表 + 単体テスト PASS + 実機交互計測（12サンプル×3系列） |
| T7 | Dense MMVQ の自己完結移植 | **完了（Q6_K / Q5_K / Q8_0 すべて採用）** | `33f1be7`（Q6_K 採用）・`39898e1`（Q5_K 採用）・`f55fee3`（Q8_0 採用）。単体一致 PASS（max_abs=0）、交互計測両モード両隣勝ち（Q5_K は hyb1 他方間＋ gpu-only 両隣勝ち）、品質ゲート全 PASS（exact_delta_nll ≤ +0.005、Top-1 62/64、avg_top10_kld ≤ 0.040、2 プロセスハッシュ一致、verify-nt4/strict/graph 全 PASS）。Phase 4 実測: hyb1 47.748、hyb4 47.576、gpu1 Graph ON 26.704 / OFF 28.840 ms/tok（目標 ≤ 35.0 / ≤ 20.0 ともに未達）。MOE_CPU_EXPOSURE 21.46–21.97 ms/tok（目標 ≤ 10.0 未達）。T6 全経路不採用。 | fresh build + ctest 3/3 + unittest 31/31 + unit/verify 全 PASS + 2 プロセス hash 照合 |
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
