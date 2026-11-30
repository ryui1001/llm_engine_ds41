# DeepSeek-V4.1-Flash (UD-IQ1_M) 専用推論エンジン 開発タスクリスト

> 公式ロードマップ・合格基準（7項目）: [`docs/roadmap.md`](docs/roadmap.md)

> **V1 凍結（2026-11-30 / タグ `v1-llamacpp-hybrid` / 最終コミット `9f9c7f5`）**:
> 本タスクリストは V1（`llama.cpp` ハイブリッド）の記録として一旦クローズする。
> M4 / M5 の未達項目は V2（`llama.cpp` 非依存の完全自立型エンジン）へ引き継ぐ。
> 引き継ぎ内容は [`docs/v1_handoff_summary.md`](docs/v1_handoff_summary.md) を参照。

---

## 完了済みフェーズ（Phase 1〜2 ベースライン: `main` / `baseline-step2-3c` / `86a9266`）

- [x] **Phase 1: ベースライン構築 & 品質ハーネス作成**
  - [x] Task 1: 共通ベンチマークスイート（`scripts/bench_suite.py` + `benchmarks/prompts/`）実装・検証
  - [x] Task 2: Strata + `UD-IQ2_XXS` 実測ベースライン保存（`benchmarks/results/strata_iq2xxs.json`）
  - [x] Task 3: `UD-IQ1_M` + DSpark 配置・整合性検証
  - [x] Task 4: CUDA 13.5 / `sm_86` 特化ビルド環境（`scripts/setup_env.sh`, `scripts/build_llamacpp.sh`）
  - [x] Task 5: 品質ゲートスクリプト `scripts/eval_gate.py` 実装 & `llama.cpp` ベースライン確定
- [x] **Phase 2: ボトルネック解消と A6000×2 ハイブリッドベースライン確立**
  - [x] Step 2-0: 時間分解プロファイリング & `docs/phase2_bottleneck.md` 作成
  - [x] Step 2-1: 非 MoE 100% GPU 常駐化・EPYC NPS4 NUMA 解放（`23.5 tok/s`）
  - [x] Step 2-2a: モデルロード高速化（`MAP_POPULATE` 回避）＋ `MADV_DONTNEED` RAM ガード
  - [x] Step 2-2b / 2-2c: 世代番号同期 Pinned CUDA Mailbox ＋ ホットエキスパート優先配置（`N_gpu=256`）
  - [x] Step 2-3a / 2-3c: Zen 2 分岐レス AVX2 `IQ1_M` CPU カーネル（RAM 32.96 GiB）実装 — 単独 **38.82 tok/s**（C=2 合計 **56.4 tok/s**）、Prefill **~540 tok/s**（`baseline-step2-3c` / `86a9266` として保護）
  - [x] ボトルネック診断（`docs/phase4_diagnosis.md`）: `ggml-backend-meta`（121 分断）が GPU 律速 85% と KLD 乖離（`0.0449`）の主因と特定し、専用 C++/CUDA フォワードループ（案 B）へ移行決定

---

## 改訂ロードマップ（Milestone 1〜5）

### Milestone 1: Phase 4 カスタムフォワード完成（単独 Decode 80+ tok/s & 品質ゲート PASS）
- [x] **Step 4-0**: `baseline-step2-3c` タグ作成・`feat/phase4-custom-forward` ブランチ作成・設計書 `docs/phase4_custom_forward_design.md` 作成（`b35fa37`）
- [x] **Step 4-0.5**: RAM 安全ガイドライン強化（`GEMINI.md` / `AGENT.md` 更新 `a031f91`）
- [x] **Step 4-1**: NVLink P2P 決定的 FP32 AllReduce（`0.603 ms / 80 calls`, 0 ビット誤差）＆ 単層 TP=1 一致検証（L0/L1/L2/L20、`f802a9f`）
- [x] **Step 4-2**: 全 40 層専用フォワードループ＋単一 CUDA Graph 統合＋マルチターン KV キャッシュ整合検証＋`DS41_SKIP_CPU=1` 上限計測（`62.05 tok/s` / CUDA Graph 内 `14.47 ms` 達成、`patches/step4_2_custom_forward_40l_graph.patch`）
- [x] **Step 4-3a**: 既存 Zen 2 AVX2 CPU MoE / 世代番号 Mailbox 統合・`eval_step2_3.py` 品質原因切り分け（`KLD=0.0383` は `-sm tensor` TP=2 分割・Prefill 起因と特定）・13 区間プロファイル取得（`patches/step4_3a_cpu_mailbox_quality.patch`）
- [x] **Step 4-3b**: GPU カーネル高速化（`hca/hcf` float4化・`permute` スキップ・Pinned Host化・`output_split` 2GPU化）・CPU MoE 真因特定（`IQ1_S` AVX2 デュアルカーネル化・3.5倍高速化）・A6000×2 VRAM 上限 `N_gpu=256` 確定・Word Greedy 一致率 `80.25%` 劇的向上（`patches/step4_3b_speed_80tps.patch`）

### Milestone 2: 長コンテキスト & 2 並列基盤（200K Unified KV 常駐 & 各 50+ tok/s）
- [x] `ds41_custom_forward` の `n_tokens = 2`（および `<= 8`）小バッチ CUDA Graph 対応（`ncols_dst > 1` ミススキップ、Prefill 誤突入防止ガード、ヒット率 93〜96%）
- [x] 小バッチ実行時の CPU MoE ミス重複排除（AVX2 2tok 展開共有カーネル、層内重複排除、Batch-4 で 4.77 ms・2.3倍高速化）
- [x] 300K KV（150K × 2 スロット同時常駐）VRAM 収支検証（`DS41_GPU_EXPERTS=224` により空き 4.3〜5.0 GB 確保、`-c 307200 -np 2` FP16 / Q8_0 完走、RTX 3090 24.5 GB 完全フリー維持。当時の 300K 目標での記録）
- [x] 本運用 KV 枠を 200K Unified KV（`-c 204800 -np 2`、均等時 100K × 2、偏り時 140K＋60K）へ変更し、200K 時の最大 `N_gpu` を確定（`N_gpu=240` が安定上限。`248` はカスタムエンジン初期化時、`256` はコンテキスト確保時に GPU0 が OOM。240 時の空きは GPU0 1,667 MiB / GPU1 3,583 MiB / GPU2 16,171 MiB）
- [x] 150K コンテキスト蓄積時点での FlashAttention / Lightning Indexer 境界整合テスト（stream 分離、CSA/HCA オフセット完全動作）
- [x] 2 並列（C=2）マルチターン対話での KV 追い出しゼロ検証（Turn 2 TTFT 261〜313 ms、キャッシュヒット率 100%）＆ 純粋デコード集約 42.24 tok/s 達成（`patches/milestone2_batch_300k_kv.patch`）
- [x] 速度退行疑惑（~10 ms）の同一プロンプト A/B 切り分け完了（`coding_512`, `math_512`, `coding_4k`, `math_4k` で `CUSTOM_FORWARD=1` が `main` を一貫して 10〜20% 上回ることを実証、ケース C 確定、コード退行ゼロ証明、`N_gpu=240` 300K KV 最大境界で C=2 60.5〜62.3 tok/s 確定）

### Milestone 3: Prefill 高速化（~540 → 1,000+ tok/s）
- [ ] Prefill（`n_tokens > 8`）時の CPU 側 MoE ミス計算をエキスパート単位でグルーピング（Grouped GEMM 的バッチ化）
- [ ] キャッシュミス時 Prefill **1,000+ tok/s** & 品質ゲート PASS 達成

### Milestone 4: DSpark 統合（RTX 3090 専任・単独 130〜160+ tok/s）
- [x] 動的バイパス制御を実装・実機確認（C=1 は DSpark `Q8_0` を ON、C=2 は新規 draft を自動 bypass して既存 M2 バッチ forward へ切替。切替前に開始した in-flight draft 1 件は境界をまたぐ場合あり）
- [x] RTX 3090 に DSpark のみを配置し、空き VRAM **16,167 MiB** を維持（MoE/KV 配置なし、14 GiB 以上を確保）
- [x] DSpark が参照する層 37〜39 の入力をカスタム verifier から `layer_inp_dev` へ書き戻し（engine device → Pinned Host → `ggml_backend_tensor_set`）。受理率は **4.32% → 47.4%** に回復（`patches/step4_4b_dspark_hidden_export.patch`）
- [ ] 単独 Decode **130〜160+ tok/s** と品質ゲート PASS（修正後の 200K / `N_gpu=240`: C=1 **27.992 tok/s**、受理 **37/78（47.4%）**、KLD **0.061112**、CE-PPL -0.114%。`p_min=0.50` の A/B は coding **37.726** / math **44.454 tok/s**、受理 **63.2% / 62.3%**。層入力は CPU MoE 有効時のみ 3 ステップ目以降 cos 0.919〜0.997 に乖離するが、`DS41_SKIP_CPU=1` では nt=1 cos **0.999514** で一致するため、DSV4 の状態復元は正常で残因は **CPU MoE 統合側**（custom router/dispatch または `compute_batch_experts` の加算順）。Q1 の BF16 AllReduce A/B は KLD 改善なし（0.063）。CPU `IQ1_S` カーネルは純正と max_err=0 で一致。Step 4-4d の MoE ダンプでは expert 選択（`cpu_n` / slots）と世代番号（`dispatch_seq` / `cpu_done_seq` / `dev_seq` / `combine_done`）が全 12 レコードで一致し、Mailbox 同期・トークンオフセットのズレは否定された。残るのは router weights 1e-4・`hidden_in` 1e-3 の GPU 側数値ドリフトで、CPU 寄与により増幅される。`n_ff=2304` と router F32 の修正は数値に影響せず、AllReduce の FP32 化も逆効果（nt=4 cos 0.98899）、P2P の BF16 丸めも改善なし（nt=1 0.99443）だった。残因は **attention / GPU MoE / hc_pre の custom カーネル丸め差**（既知の制約として許容）。Q5 は実ピーク **241.8 MiB** を計測し `WORK_BYTES` を 320 MiB に削減したが、**N_gpu=248 は専門家重みで OOM、240 が上限**。最終 128-token A/B（240）は OFF **39.57 / 38.10**、p50 **36.52 / 41.99**、p65 **36.99 / 38.13** tok/s で、p50 math のみ OFF +10%。KLD は **0.061〜0.070** で FAIL。Q4（4tok）は未実装。Q2（gate+up+SWIGLU 融合）は実装し、`test-ds41-layer` は EXIT=0・Layer 0 `max_abs=1.49e-07`・`cos=1.0`。CPU ブースト 3.35 GHz / performance 後の最終 A/B は p50 coding **36.06** / math **40.08** tok/s（OFF 33.05 / 37.63、+9.1% / +6.5%）で **+20% 未満**。**DSpark は一旦保留し、次は Milestone 3（Prefill 高速化）へ進む**。KLD は 0.060〜0.064 で FAIL。DSpark 修正 2 点（draft KV rollback + 累積確度）も実装し、p0 coding **31.29** / math **36.98**、p50 coding **38.98** / math **38.29**（受理 73.8% / 70.4%、平均 1.84 / 1.86）、p65 34.55 / 35.71（平均 2.00 / 2.08）。累積確度は受理率を上げるが平均受理長を短縮し、Strata の 3.5〜4.4 には未達。Q4 の 4tok カーネルは `max_err=0`、マイクロベンチ **4.325 ms vs 5.339 ms（約19%短縮）**、Batch-4 **4.014 ms**。p_min=0.25/0.35/0.45 の A/B は coding **36.09 / 35.81 / 32.61**、math **43.72 / 41.18 / 41.50** tok/s、平均受理長 **1.79〜2.22** で 2.5 未満。DSpark は引き続き保留し、次は Milestone 3。詳細は [`benchmarks/log.md`](benchmarks/log.md) §15–22）

### Milestone 5: 常駐サーバー仕上げ（本番移行ゲート）
- [ ] CPU Mailbox ワーカーのハイブリッド待機化（生成中のみ短時間スピン、無通信数 ms で futex / condvar スリープへ移行しアイドル時 CPU 負荷ゼロ化）
- [ ] OpenCode / Antigravity 実運用耐久テスト（ストリーミング途中キャンセル連打、長時間連続稼働 VRAM/RAM リーク検査、RTX 3090 別 CUDA 解析ジョブ同時実行時の無干渉確認）
- [ ] 常駐起動スクリプト / systemd ユニット等の整備
- [ ] 公式合格基準 7 項目すべての最終確認・本番移行承認
