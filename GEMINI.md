# Project Rules: DeepSeek-V4.1-Flash (UD-IQ1_M) 専用ローカル推論エンジン開発

## 0. コミュニケーションと安全ルール
- 回答、実装計画（Implementation Plan）、タスクリスト、ベンチマーク記録はすべて **日本語** で記述すること。
- ストレージは SSD 1 TB しかないため、50 GB を超えるモデルのダウンロードや大規模な中間ファイル生成を行う前に、必ず空き容量を確認し、破壊的な削除コマンドを実行する前はユーザーに確認すること。
- **システム RAM 圧迫・OOM による PC クラッシュ／フリーズの絶対防止（最重要）**:
  - 本環境の物理 RAM は **128 GB** である一方、ターゲットモデルは本体 139.8 GB＋Engram 110.6 GB（計 250.4 GB）と物理 RAM を大幅に上回るため、作業中は **常に RAM 消費量に細心の注意を払い、PC を落とさないこと**。
  - **起動前の空きメモリ確認**: `llama-server` / `llama-cli` / モデルをロードするテストを実行する前は、必ず `free -h` や残留プロセス（`pgrep -a llama` 等）を確認し、不要なメモリ占有プロセスが残っていない状態で実行すること。**推論サーバーや重いテストを複数同時に多重起動してはならない。**
  - **並列ビルド（`cmake --build -j`）のメモリ上限管理**: `nvcc` による CUDA カーネルの並列コンパイルは 1 ジョブあたり数 GB の RAM を消費する。モデルが RAM に常駐している状態や空き RAM に余裕がない状態では並列数を抑え（目安: 通常 `-j 8`〜`-j 16`、RAM 逼迫時は `-j 4` 以下）、無制限な `-j` 指定を行わないこと。
  - **Engram / `mmap` / 再量子化の安全ガード厳守**: Engram（110.6 GB）は必ず `-lzm on`（`--lazy-mode on`）＋ `mmap` でオンデマンド参照し、`-lzm off` による全量ロードや OS スラッシングを起こさないこと。また、`DS41_RAM_GUARD`（`MemAvailable < 6 GiB` 停止や 95 GiB 上限）および GPU 転送後の `MADV_DONTNEED` 解放を絶対にバイパスしないこと。
  - **異常検知時の即時停止**: スワップ多発や `MemAvailable` の急減（10 GiB 未満への低下など）が見られた場合は、即座に対象プロセスを停止し、原因を解消してから再開すること。
- すべての最適化ステップは Git コミット単位で再現可能にし、計測結果を `benchmarks/log.md` に記録すること。

## 1. ミッション（汎用性皆無の極限特化）
- 目的: 下記の **特定ハードウェア × 特定モデル1種のみ** で、既存の汎用エンジン（`llama.cpp` / `Strata`）を上回る推論速度（Prefill / Decode tok/s）を達成する専用推論エンジン（または `llama.cpp` ベースの最小特化パッチ系列）を構築・最適化する。
- **汎用性は完全に捨ててよい**。他モデル・他GPU世代・他量子化形式の互換性を維持する必要はない。

## 2. ターゲット環境（ハードウェア仕様）
- **CPU**: AMD EPYC 7402P（24コア / 48スレッド、8ch DDR4、PCIe Gen4 128レーン）
- **RAM**: 128 GB DDR4
- **GPU 0 & GPU 1**: NVIDIA RTX A6000 48 GB × 2（Ampere `sm_86`、各 768 GB/s、**NVLink 接続済み**）
- **GPU 2**: NVIDIA RTX 3090 24 GB × 1（Ampere `sm_86`、936 GB/s、PCIe 4.0 x16）
- **合計 VRAM**: 120 GB
- **ストレージ**: SSD 1 TB
- **アーキテクチャ制約**: 全GPUが `sm_86`（Ampere）のため、FP8 / NVFP4 のネイティブ Tensor Core は非搭載。最適化は **W4A16 / INT8 (DP4A) / `IQ1_M` 専用展開＋融合GEMV/GEMM・FlashAttention-2・CUDA Graph** に集中させること。

## 3. ターゲットモデル仕様
- **モデル**: `unsloth/DeepSeek-V4.1-Flash-1017-GGUF` の **`UD-IQ1_M`**（Dynamic V3.1）
- 構造: 552B MoE バックボーン（40層 × 384エキスパート = 15,360個、Causal Encoder-Decoder）＋ 196B Engram n-gram テーブル
- サイズ内訳: 合計 250.4 GB ＝ **本体 139.8 GB** ＋ **Engram (`IQ4_NL`) 110.6 GB**
- **投機的デコード**: 公式 **DSpark** ドラフター（`Q8_0` 約 8 GB または `BF16` 約 8.5 GB）を活用する。
- **推奨サンプリング設定**: `temperature=1.0`, `top_p=1.0`, `top_k=0`, `min_p=0.0`（検証時の決定論チェックは `temp=0` を併用）。

## 4. 目標アーキテクチャ（3GPU 非対称構成・常駐運用仕様）
汎用エンジンの単純な層分割（PP）では A6000×2 の NVLink 帯域を遊ばせるため、OpenAI 互換 API サーバー常駐運用（OpenCode ＋ Antigravity 同時接続）を前提とした以下を最終目標構成とする（詳細は `docs/roadmap.md` を参照）：
1. **Tier-1（RTX A6000 × 2 / NVLink 96 GB）**:
   - Attention・**200K 分の Unified KV キャッシュ（`-c 204800 -np 2`、均等時 100K × 2、偏り時 140K＋60K）**・Dense層・Router・Shared Expert を **TP=2**（NVLink P2P FP32 決定的 AllReduce）で並列実行。
   - 高頻度（ホット）な MoE Routed Expert（256 個前後、KV 枠に応じて調整可）を **EP=2**（128 個ずつ、`n_ff_exp = 2304` の `QK_K=256` 境界を割らずに分散常駐）で並列実行する。
2. **Tier-2（RTX 3090 / PCIe 4.0 24 GB / 936 GB/s）**:
   - **A6000 の TP グループには混ぜないこと**（PCIe 同期律速を防ぐため）。
   - **DSpark（`Q8_0` 約 8 GB）のみ常駐**させ、単独（C=1）時に高速にドラフト生成を行う（2 エージェント同時実行 C=2 時は動的バイパスで OFF）。
   - **RTX 3090 への MoE エキスパート配置は全面禁止**とする。残り **14〜16 GB はユーザーの通常業務（数値解析等）の CUDA ジョブ用に必ず空けておくこと**。
3. **Tier-3（EPYC 7402P + 128 GB RAM）**:
   - VRAM から溢れたコールドな MoE Expert（`IQ1_M` 非リパック・約 33 GiB）を RAM 上に配置し、世代番号同期 Pinned CUDA Mailbox 経由で 24 コア CPU（Zen 2 分岐レス AVX2 カーネル）と GPU を非同期並列実行して合流する。
   - 常駐アイドル時はビジーウェイト（スピン待ち）ゼロ（ハイブリッド待機で futex / condvar スリープへ移行）とする。
   - 余剰 RAM は OS ページキャッシュとして SSD 上の Engram テーブルのホット行キャッシュに充てる。
4. **Tier-4（SSD 1 TB）**:
   - Engram テーブル（110.6 GB, `IQ4_NL`）を `-lzm on`＋`mmap` でオンデマンド読み込みする。

## 5. 品質ゲートと禁止事項（最重要・絶対厳守）
速度のためなら何でもしてよいわけではない。以下を破る最適化は即座に却下する：
- **ルーティング改変の全面禁止**: MoE の Top-K ルーティング結果を「VRAM に常駐しているエキスパート優先」にバイアスする等の近似ハック（Residency-level hack）は禁止。ベースラインと同一のエキスパートを選択すること。
- **自動品質テストの必須化**: 最適化候補を1つ作るたびに、ベースライン（`llama.cpp` 標準実行）と比較し、以下を自動検証すること。
  - Greedy（`temp=0`）でのトークン一致率および出力ロジットの誤差確認
  - 固定評価テキストでの **Perplexity 悪化が +0.5% 以内**、かつ **平均 KL Divergence がベースライン比 0.02 以内** であること
- 品質テストをスキップして `tok/s` だけを報告してはならない。

## 6. 開発フェーズ・ロードマップ（必ず順番に進めること）
詳細仕様と公式合格基準（7 項目）は [`docs/roadmap.md`](docs/roadmap.md) を参照。

- **Phase 0〜2（完了・安定ベースライン `main` / `baseline-step2-3c` / `86a9266`）**:
  - 実機計測（`docs/hardware_profile.md`）、`eval_gate.py` / `eval_step2_3.py` 品質ハーネス構築、A6000×2 TP=2 + `N_gpu=256` + Zen 2 AVX2 `IQ1_M` CPU カーネル＋CUDA Mailbox により単独 Decode **38.82 tok/s**（C=2 合計 **56.4 tok/s**）、Prefill **~540 tok/s** を達成。
  - `docs/phase4_diagnosis.md` にて `ggml-backend-meta`（121 分断）が GPU 律速 85% と KLD 悪化の主因と特定し、専用 C++/CUDA フォワードループ（案 B、`feat/phase4-custom-forward`）へ移行。
- **Milestone 1（進行中）: Phase 4 カスタムフォワード完成**:
  - Step 4-0/4-1 完了（NVLink P2P AllReduce 0.603ms / 単層一致）。Step 4-2（全 40 層専用ループ＋単一 CUDA Graph 統合）・Step 4-3（CPU Mailbox 統合）を完了し、単独 Decode **80+ tok/s** かつ品質ゲート PASS を達成する。
- **Milestone 2: 長コンテキスト & 2 並列基盤**:
  - `n_tokens <= 8` 小バッチ CUDA Graph・バッチ CPU ミス重複排除・**200K Unified KV（`-c 204800 -np 2`）** 常駐により 2 並列 **各 50+ tok/s（合計 100+ tok/s）**・100K〜140K 実測合格・KV 追い出しゼロを達成する。
- **Milestone 3: Prefill 高速化**:
  - CPU 側 MoE ミス計算をエキスパート単位でグルーピング（Grouped GEMM 的実行）し、キャッシュミス時 Prefill **1,000+ tok/s** を達成する。
- **Milestone 4: DSpark 統合（RTX 3090 専任）**:
  - C=1 時のみ RTX 3090 の DSpark（`Q8_0` 約 8 GB）を ON、C=2 時は自動バイパスする動的制御を実装し、単独 Decode **130〜160+ tok/s**（3090 空き 14 GB 以上維持）を達成する。
- **Milestone 5: 常駐サーバー仕上げ（本番移行ゲート）**:
  - CPU Mailbox ハイブリッド待機化（アイドル時 CPU 負荷ゼロ）、キャンセル耐性・長時間リーク・RTX 3090 解析ジョブ無干渉の耐久検証、常駐起動スクリプト／systemd 整備を完了する。
