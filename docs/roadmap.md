# DeepSeek-V4.1-Flash (UD-IQ1_M) 専用ローカル推論エンジン 改訂ロードマップ

最終更新: 2026-11-29  
対象ブランチ: `feat/phase4-custom-forward`（安定ベースライン: `main` / `baseline-step2-3c` / `86a9266`）

---

## 1. 背景と方針改訂の理由

### 現状の到達点
- **`main`（`baseline-step2-3c` / `86a9266`）**:
  - A6000×2 TP=2 ＋ `N_gpu=256` ＋ Zen 2 AVX2 `IQ1_M` CPU カーネル（RAM 32.96 GiB）により、単独 Decode **38.82 tok/s**（C=2 合計 **56.4 tok/s**）、Prefill **~540 tok/s** を達成。
- **`feat/phase4-custom-forward`（`f802a9f`〜）**:
  - `docs/phase4_diagnosis.md` のボトルネック解析により、GPU 律速（`DS41_SKIP_CPU=1` 時 `20.8 ms/tok`）の **85%** が `ggml-backend-meta` による 121 分断と細切れカーネル群であることが確定。
  - Decode（`n_tokens <= 8`）を `ggml_cgraph` から切り離し、A6000×2 NVLink（TP=2 / EP=2）専用の C++/CUDA フォワードループ（案 B）へ移行済み。
  - Step 4-1 にて NVLink P2P 決定的 FP32 AllReduce（`0.603 ms / 80 calls`、0 ビット誤差）および単層 TP=1 数値一致を検証済み。現在 **Step 4-2（全 40 層専用ループ＋単一 CUDA Graph 統合）** を進行中。

### 旧方針からの変更点
1. **RTX 3090 への Tier-2 MoE 配置方針の正式廃止**:
   - 旧 `GEMINI.md` セクション 4 に記載されていた「RTX 3090 の残り 14〜15 GB に準ホットな MoE エキスパートを配置する」方針を正式に廃止する。
   - ユーザーは通常業務の数値解析で RTX 3090 の GPU メモリを数 GB 使用するため、**RTX 3090 は DSpark（`Q8_0` 約 8 GB）専任とし、残り 14〜16 GB は解析用に常時開放する（3090 への MoE 配置は禁止）**。
2. **実運用要件ベースの Milestone 1〜5 への再編**:
   - 最終的な運用形態が **「PC 起動中に常駐する OpenAI 互換 API サーバー（OpenCode ＋ Antigravity のコーディングエージェントとして同時利用）」** かつ **「全部入りまで仕上げてから本番移行」** に確定したため、従来の Phase 0〜4 構成を Milestone 1〜5 に再編する。

---

## 2. 最終運用イメージとハードウェア分担

### クライアント・運用形態
- PC 起動中に常時バックグラウンド起動する **OpenAI 互換 API サーバー**（`llama-server` ベース専用エンジン）。
- **OpenCode**（直接コーディングエージェント）および **Antigravity**（Gemini 指示役＋DeepSeek コーディングエージェント）の 2 クライアントから同時接続して利用する。

### ハードウェア分担（確定）
| デバイス | 役割・常駐データ | 制約・注意事項 |
|---|---|---|
| **RTX A6000 × 2**<br>（NVLink 接続・計 96 GB） | ・DeepSeek-V4.1-Flash（`UD-IQ1_M`）非 MoE 全 40 層（TP=2）<br>・ホット MoE Routed Expert（EP=2, 256 個前後、KV 枠に応じて調整可）<br>・**200K 分の Unified KV キャッシュ（`-c 204800 -np 2`、均等時 100K × 2、偏り時 140K＋60K）** | ・NVLink P2P FP32 決定的 AllReduce<br>・`n_ff_exp = 2304` の `QK_K=256` 境界を割らない EP=2 配置 |
| **RTX 3090**<br>（PCIe 4.0・24 GB） | ・**DSpark ドラフター（`Q8_0` 約 8 GB）のみ常駐** | ・**MoE エキスパート配置禁止**<br>・A6000 の TP グループには混ぜない<br>・**残り 14〜16 GB は通常解析ジョブ用に常時開放** |
| **EPYC 7402P + 128 GB RAM** | ・コールド MoE エキスパート（`IQ1_M` 非リパック・約 33 GiB）<br>・Engram テーブルの OS ページキャッシュ（余剰 RAM） | ・世代番号同期 CUDA Mailbox 経由で非同期並列計算<br>・アイドル時の CPU ビジーウェイト（スピン待ち）ゼロ |
| **SSD 1 TB** | ・Engram テーブル（110.6 GB, `IQ4_NL`） | ・必ず `-lzm on`＋`mmap` でオンデマンド参照 |

---

## 3. 公式合格基準（本番移行ゲート）

本番移行には以下の **全 7 項目** をすべて満たすことを必須とする：

1. **単独 Decode（DSpark なし）**: **80+ tok/s**（12.5 ms/tok 以下）
2. **単独 Decode（DSpark あり / RTX 3090 専任）**: **130〜160+ tok/s**
3. **2 エージェント同時並列（C=2）**: **各 50+ tok/s（合計 100+ tok/s）**、かつ 200K Unified KV（均等時 100K × 2、偏り時 140K＋60K）で KV 追い出し（スラッシング）ゼロ
4. **Prefill（キャッシュミス時）**: **1,000+ tok/s**
5. **長コンテキスト実測**: 200K Unified KV 枠を確保した構成で、**100K〜140K コンテキスト蓄積時点の Decode 速度と VRAM 余裕** を計測・合格すること
6. **品質ゲート（`GEMINI.md` ルール 5・絶対厳守）**:
   - `scripts/eval_step2_3.py` にて純 TP=1 基準（`benchmarks/results/ref_teacher_forced_64tok_pure.json`, `CE-PPL = 2.7641`）に対し **Avg Top-10 KLD ≤ 0.02** かつ **CE-PPL 悪化 ≤ +0.5%**
   - MoE Top-6 ルーティング改変の全面禁止
7. **常駐安定性**:
   - アイドル時の CPU ビジーウェイト（スピン待ち）ゼロ
   - クライアント中断（ストリーミング途中キャンセル）耐性
   - 長時間連続稼働での VRAM / RAM リークゼロ
   - RTX 3090 側の通常解析ジョブとの無干渉

---

## 4. 改訂ロードマップ（Milestone 1〜5）

### Milestone 1: Phase 4 カスタムフォワード完成（単独 Decode 80+ tok/s & 品質ゲート PASS）
- **対象**:
  - Step 4-2: 全 40 層専用フォワードループ＋単一 CUDA Graph 統合＋マルチターン KV 整合検証
  - Step 4-3: 既存 Zen 2 AVX2 CPU MoE / 世代番号 Mailbox 統合・オーバーラップ最適化・品質ゲート通過
- **完了条件**:
  - `scripts/eval_step2_3.py` で TP=1 基準に対し `Avg Top-10 KLD <= 0.02` かつ `CE-PPL 悪化 <= +0.5%` PASS。
  - DSpark なし単独 Decode **80+ tok/s** 達成。

### Milestone 2: 長コンテキスト & 2 並列基盤（200K Unified KV 常駐 & 各 50+ tok/s）
- **背景**: 100K〜140K コンテキスト運用では、2 エージェント間で KV が追い出されると 1,000 tok/s の Prefill でも毎回数十秒の停止が発生するため、200K Unified KV（`-c 204800 -np 2`、均等時 100K × 2、偏り時 140K＋60K）の常駐が必須となる。
- **実装内容**:
  - `ds41_custom_forward` の `n_tokens = 2`（および `<= 8`）小バッチ CUDA Graph 実行対応と、バッチ内 CPU MoE ミスの重複排除。
  - 200K Unified KV 確保時の VRAM 収支検証（FP16 vs `q8_0` KV の品質・速度トレードオフ検証、`N_gpu=248` / `256` の上限確認を含む）。
  - 100K〜140K コンテキスト蓄積時点での FlashAttention / Lightning Indexer 速度計測とボトルネック対策。
- **完了条件**:
  - 200K Unified KV 確保状態で 2 エージェント同時 **各 50+ tok/s（合計 100+ tok/s）** 達成。
  - ターン切り替え時の KV 追い出しゼロ、100K〜140K 時点実測および品質ゲート PASS。

### Milestone 3: Prefill 高速化（~540 → 1,000+ tok/s）
- **背景**: 現行 `ds41-hybrid-moe.cpp` の Prefill 時 CPU ミス計算は 1 トークンずつの GEMV 実行となっており、DDR4 帯域（67.5 GB/s）を非効率に消費している。
- **実装内容**:
  - Prefill（`n_tokens > 8`）における CPU 側 MoE ミス計算をエキスパート単位でグルーピングし、同一エキスパートの重み読み込みを複数トークンで共有するバッチ化（Grouped GEMM 的実行）へ改修。
- **完了条件**:
  - キャッシュミス時の Prefill **1,000+ tok/s** 達成、かつ品質ゲート PASS。

### Milestone 4: DSpark 統合（RTX 3090 専任・単独 130〜160+ tok/s）
- **背景**: 以前 `llama.cpp` TP=2 で DSpark が 6.6 tok/s（受理率 22.3%）に沈んだ主因は、`ggml-backend-meta` による TP=2 の KLD 乖離（`0.0449`）と直列 CPU ミス処理にあった。Milestone 1 の KLD 解消と Milestone 2 の小バッチ検証（`n_tokens <= 8`）により、Strata 実運用実績（受理率 83.3%）水準の回復を狙う。
- **設計方針（動的バイパス制御）**:
  - **単独（C=1）時**: RTX 3090 上の DSpark を ON にして投機的デコードを実行（目標 **130〜160+ tok/s**）。
  - **2 エージェント同時実行（C=2）時**: 自動で DSpark をバイパス（OFF）し、素のバッチ 2 カスタムフォワード（各 50+ tok/s）へ瞬時に切り替える。
- **完了条件**:
  - RTX 3090 使用量 ~8 GB（空き VRAM 14 GB 以上を常時維持）。
  - 単独 Decode **130〜160+ tok/s** 達成、かつ品質ゲート PASS。

### Milestone 5: 常駐サーバー仕上げ（本番移行ゲート）
- **実装内容**:
  - CPU Mailbox ワーカーのハイブリッド待機化（生成中のみ短時間スピンし、無通信数 ms で futex / condvar スリープへ移行してアイドル時 CPU 負荷ゼロを実現）。
  - OpenCode / Antigravity 実運用を想定した耐久テスト（ストリーミング途中キャンセル連打、長時間連続稼働での VRAM/RAM リーク確認、RTX 3090 で数 GB の別 CUDA 解析ジョブを同時実行した際の無干渉チェック）。
  - 常駐起動スクリプト / systemd ユニット等の運用基盤整備。
- **完了条件**:
  - 「3. 公式合格基準」の全 7 項目を満たし、本番移行準備完了。
