# Phase 4 ボトルネック完全診断レポート（2026-11-28）

対象構成: **A6000 × 2（NVLink TP=2, `N_gpu=256`, `-ts 40,48`, `CPU=IQ1_M` Zen2 AVX2 `32.96 GiB`）＋ DSpark なし**（`DS41_SKIP_CPU=0`: `38.82 tok/s` = `25.8 ms/tok` / `DS41_SKIP_CPU=1`: `48.06 tok/s` = `20.8 ms/tok` @ `llama-server`）。

---

## 調査 1: `20.8 ms/tok`（GPU 単体上限）の完全分解

[`ggml-cuda.cu`](file:///home/inui/デスクトップ/interests/local_llm/local-engine_ds41/third_party/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu) に `DS41_OP_PROFILE=1`（CUDA Event による Op 別計測＋`ggml_backend_cuda_comm_allreduce_tensor` 前後同期計測）を組み込み、Decode 1 トークンあたり（`tok=5..15` 定常状態の平均）の GPU 処理を分解した。

### 1.1 CUDA Graph の実効状態（ON vs OFF）
`llama-cli`（`DS41_SKIP_CPU=1`, `n=64`）での実測比較：
- **CUDA Graph ON**: **`40.5 tok/s`（`24.7 ms/tok`）**
- **CUDA Graph OFF (`GGML_CUDA_DISABLE_GRAPHS=1`)**: **`26.6 tok/s`（`37.6 ms/tok`）**
- **実態**: CUDA Graph は有効だが、後述する **120 回の AllReduce によって 1 トークンあたり `121 本` の細切れサブグラフ（`subgraphs=121`）に分断** されている。それでも 12.9 ms/tok 短縮しているが、本来 1 本の CUDA Graph にまとまるべきところがホスト側で毎トークン 121 回の `cudaGraphLaunch`＋同期を強いられている。

### 1.2 Op 別・通信別の時間内訳（`tok=5..15` 平均）
CUDA Event 計測付き総時間 `sum_gpu = 29.0 ms`（2,489 ノード分の `cudaEventRecord` オーバーヘッド約 `8.2 ms` を含む）と、CUDA Graph 有効時の実効時間 `20.8 ms/tok`（`llama-server` `DS41_SKIP_CPU=1`）からの分解：

| カテゴリ | ノード / 回数 (/tok) | 実測値 (Event 計測) | 正味時間推定 (vs `20.8 ms`) | 全体比 | 詳細 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **NVLink AllReduce (`ggml-backend-meta`)** | **120 calls** | **4.70 ms** | **4.70 ms** | **22.6%** | 40 層 × 3 回/層（Attn / MoE / Shexp）。1 回あたり **`39.2 μs`**（20 KB 転送の物理下限 0.2 μs の約 200 倍）。 |
| **MoE Routed Expert (`MUL_MAT_ID`)** | **80 kernels** | **3.12 ms** | **3.12 ms** | **15.0%** | `gate+up+swiglu` (fused 40回) = `1.69 ms`、`down` (40回) = `1.43 ms`。GPU 1 枚あたり ~1.6–1.8 GB/tok に対し実効帯域 **~510–580 GB/s**（A6000 理論比 66–75%）。 |
| **Attention (`FLASH_ATTN` / `QKV`)** | 288 nodes | 4.18 ms | ~3.4 ms | ~16.3% | KV 参照・RoPE・FlashAttention-2 群。 |
| **Shared Expert (`shexp`)** | 40 kernels | 0.65 ms | ~0.6 ms | ~2.9% | Dense Shared Expert 40 層分。 |
| **Custom OP (`DS41_OP_*`)** | 120 kernels | 1.84 ms | ~1.5 ms | ~7.2% | `dispatch` `0.68 ms`、`mask_weights` `0.15 ms`、`combine` `1.00 ms`。 |
| **Dense / HC / Norm + サブグラフ起動ギャップ** | **2,041 nodes** | 19.3 ms *(Event OH 含)* | **~7.5 ms** | **~36.0%** | `hc_pre/hc_post/rms_norm/add/mul` 等の極小カーネル 2,041 個/tok ＋ 121 サブグラフ間の起動ギャップ。 |
| **合計（GPU 単体上限）** | **2,489 nodes / 121 subgraphs** | *(29.0 ms)* | **20.8 ms** | **100%** | CPU 待機（`DS41_SKIP_CPU=0` 時は +5.0 ms → 計 `25.8 ms` = `38.82 tok/s`）。 |

### 1.3 調査 1 の結論（なぜ 48 tok/s で頭打ちなのか）
- **MoE `MUL_MAT_ID`（`IQ1_M` GPU GEMV）自体は `3.12 ms` しかかかっておらず、すでに A6000 帯域の 66〜75% が出ている**。
- ボトルネックの **85%（`17.7 ms`）** は、**「120 回の AllReduce（`4.7 ms`）による CUDA Graph の 121 分断」** と、**「1 層あたり 50 個超の細切れ Dense/HC/Norm カーネル（計 2,041 ノード）＋120 個の Custom OP」** にある。これが PP（35.3 tok/s）から TP=2（38.8 tok/s）へ帯域 2 倍化しても +10% しか伸びなかった直接原因である。

---

## 調査 2: DSpark 受理率暴落（Strata 83.3% → 22.3%）の原因特定

同一モデル・同一 DSpark（`dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf`）・同一プロンプト（`--temp 0 --seed 42 -n 64`）で比較計測を行った。

### 2.1 TP=1 vs TP=2 の受理率比較
| 構成 | 受理率 | Mean Len | 生成速度 | 備考 |
| :--- | :---: | :---: | :---: | :--- |
| Strata 実運用（参考実績） | **83.3%** | — | 44.77 tok/s (単独) | — |
| **純正 `llama.cpp` TP=1 (`-sm layer`, 奇数層 CPU)** | **57.35% (39/68)** | **2.70** | 8.8 tok/s | 後半まで `2/3`, `3/3` が安定して受理。 |
| **DS41 TP=2 (`-sm tensor`, `N_gpu=248`)** | **22.32% (25/112)** | **1.66** | 6.6 tok/s | 冒頭 7 step は `1/3〜3/3`、8 step 以降は `0/3` が連続。 |

### 2.2 `n_tokens = 4` 検証ステップの所要時間分解（`logs/test_256_dspark.log`）
1 ステップあたりの実測タイムスタンプ内訳（37 ステップ平均）：
- **DSpark 生成 ＋ GPU 間転送・準備**: **平均 `7.56 ms`**（最小 `4.55 ms`）
- **本体モデル検証（`n_tokens = 4`）**: **平均 `243.87 ms`**（最小 `189.09 ms`、最大 `542.99 ms`）
  - `n_tokens = 1` 時（`25.8 ms`）の約 **9.5 倍** に膨張している。原因は、4 トークン分のルーティング和集合により CPU ミスエキスパート数が最大 4 倍に増え、`worker_entry` が 4 トークンを直列ループ処理するため。

### 2.3 調査 2 の結論
1. **TP=2 (`-sm tensor`) における分布乖離**: TP=2 では TP=1 基準に対して `KLD = 0.0417〜0.0449`（長文 Greedy 一致率 58%、純正 TP=2 では 3.45%）のズレが生じており、ドラフトが 1 トークン外れると以降の 3 トークン連鎖ドラフトが連続不発（`0/3`）になる。
2. **`llama.cpp` の `draft-dspark` 実装差**: TP=1 でも 57.4%（`n_max=3`, `has_markov_context=false`, `sample_from_anchor=true`）であり、Strata（83.3%）との間に特徴量・ブロック設定・温度設定の差が存在する。
3. **検証コストの非線形増大**: 現状の CPU 側直列 4-token 処理（`244 ms`）を並列バッチ化しない限り、DSpark を併用すると必ず減速する。

---

## Phase 4 アプローチ比較提案（100+ tok/s 到達に向けて）

| 比較項目 | 案 A: `llama.cpp` 継続（パッチ拡張） | 案 B: GGUF ローダー流用＋専用 CUDA 推論ループ化 |
| :--- | :--- | :--- |
| **概要** | `ggml-cuda` 内に独自 NVLink P2P AllReduce カーネルを追加して `meta` のグラフ分断を回避し、CUDA Graph 1 本化＋一部カーネル融合を行う。 | GGUF 読み込み・Tokenizer・HTTP 枠のみ残し、DeepSeek-V4.1-Flash 40 層の Decode ループを専用 C++/CUDA で直接記述する。 |
| **AllReduce 改善** | `ggml-backend-meta` が `GGML_OP` ごとにバックエンド分割する構造上、グラフ 1 本化には `meta` 層の大幅改造か Custom Multi-GPU Op 化が必要。 | 1 層 3 回の AllReduce を NVLink P2P 直接 Read+Reduce カーネル（各 `~3〜4 μs`、計 `~0.4 ms`）として **単一 CUDA Graph 内** に完全に閉じ込められる。 |
| **2,041 Dense カーネル** | `ggml_cuda_try_fuse` の個別ルール追加に留まり、HC/Norm/Add 群の根本削減は困難。 | `hc_pre + rms_norm`、`hc_post + residual`、`dispatch + mask_weights` を融合し、1 層 6〜8 カーネルへ削減（`~7.5 ms → ~1.5 ms`）。 |
| **TP=2 精度 (KLD)** | `llama.cpp` の `SPLIT_AXIS` 依存のため `KLD ~0.045` が残りやすい。 | FP32 決定的 P2P AllReduce により **TP=1 基準との完全整合（KLD < 0.005）** が狙え、DSpark 受理率回復にも直結。 |
| **期待 Decode 速度** | DSpark なし **60〜75 tok/s** 程度が上限。 | **DSpark なし 90〜120+ tok/s**（目標 `~8〜10 ms/tok`）、**DSpark 込み 130〜180+ tok/s** が物理的に射程圏内。 |
| **実装リスク・工数** | 中（`ggml-backend-meta` との競合リスクあり）。 | 中〜大（1 モデル専用のため 40 層構造が単純・固定であり、段階的検証が可能）。 |
