# Phase 4（案 B）DeepSeek-V4.1-Flash × A6000×2 NVLink 専用 CUDA フォワード設計書

作成日: 2026-11-28  
対象ブランチ: `feat/phase4-custom-forward`（ベースラインタグ: `baseline-step2-3c` / `86a9266`）  
対象ハードウェア: RTX A6000 48 GB × 2（`CUDA0`, `CUDA1` / `sm_86`, NVLink 4 双方向 101.74 GB/s）＋ EPYC 7402P（128 GB DDR4）＋ RTX 3090（DSpark 専任）

---

## 1. 設計のゴールと全体アーキテクチャ方針

### 1.1 背景とボトルネック（`docs/phase4_diagnosis.md` より）
現行の `llama.cpp` + `ggml-backend-meta`（Step 2-3c）では、単一ストリーム Decode が `38.82 tok/s`（`DS41_SKIP_CPU=1` 上限 `48.06 tok/s = 20.8 ms/tok`）に留まっている。
- MoE `MUL_MAT_ID`（`UD-IQ1_M`）自体は `3.12 ms/tok`（15%）と既に高速。
- 残りの **85%（`17.7 ms/tok`）** は、`ggml-backend-meta` による **120 回の AllReduce（`4.70 ms`）**、**CUDA Graph の 121 分断**、および **2,041 個の細切れ Dense/HC/Norm カーネル＋サブグラフ起動ギャップ（`~7.5 ms`）** に起因する。
- さらに `ggml-backend-meta` の TP=2 分割自体が TP=1 基準に対して `Avg Top-10 KLD = 0.0417〜0.0449`（`CE-PPL +3.0〜+6.0%`）の分布乖離を起こしている。

### 1.2 案 B の方針（ハイブリッド統合境界）
GGUF ローダー（Engram `IQ4_NL` 遅延ロード含む）、トークナイザ、KV キャッシュ管理（`llama_kv_cache_dsv4`）、OpenAI 互換 HTTP サーバー枠、および既存資産（Zen 2 AVX2 `IQ1_M` CPU カーネル、世代番号同期 Pinned Mailbox、ホット 256 配置、GPU 量子化 GEMV カーネル）をすべて流用し、**Decode / 検証バッチ（`n_tokens <= 8`）のみ `ggml_cgraph` + `ggml-backend-meta` をバイパスして専用 C++/CUDA フォワードループを実行する**。

- **Prefill（`n_tokens > 8`）**: 既存の `llama_context::graph_compute()`（`ggml_backend_sched`）をそのまま使用。
- **Decode / 検証バッチ（`n_tokens <= 8`, `ubatch.token != nullptr`）**: 専用クラス `ds41_custom_forward` が CUDA0 / CUDA1 を直接駆動し、**全 40 層を単一（または最小限）の CUDA Graph** としてリプレイする。
- **目標速度**: DSpark なし **70〜100+ tok/s**（`~10〜14 ms/tok`）、DSpark 統合後 **120+ tok/s**。
- **品質ゲート目標**: `scripts/eval_step2_3.py` にて TP=1 基準リファレンス（`CE-PPL = 2.7641`）に対し **Avg Top-10 KLD <= 0.02・CE-PPL 悪化 <= +0.5% PASS**。

---

## 2. ターゲットモデル実定数・層構造（GGUF 実測値）

`models/UD-IQ1_M/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00001-of-00005.gguf` から抽出した実定数：

| パラメータ | 実値 | 備考 |
| :--- | :---: | :--- |
| `n_layer` (`block_count`) | `40` | 全 40 層 |
| `n_embd` (`embedding_length`) | `5120` | 隠れ層次元（FP32/FP16 ベクトルは 10〜20 KB/tok） |
| `n_vocab` | `129280` | `token_embd` (`Q8_0`), `output` (`Q6_K`) |
| `hc_mult` (`hyper_connection.count`) | `4` | 4 ストリーム（`hc_dim = 4 * 5120 = 20480`, `hc_mix_dim = (2+4)*4 = 24`） |
| `hc_sinkhorn_iters` / `hc_eps` | `20` / `1e-6` | Sinkhorn 正規化反復数 |
| `norm_rms_eps` | `1e-20` | `attention.layer_norm_rms_epsilon` |
| `n_head` / `n_head_kv` | `64` / `1` | Query 64 ヘッド / KV 1 ヘッド（MLA 系圧縮構造） |
| `n_embd_head` (`key_length`/`value_length`) | `512` | `n_rot = 64`（RoPE 適用部）, `n_nope = 448`（非回転部） |
| `q_lora_rank` | `1280` | `wq_a` 出力次元 |
| `o_groups` / `o_lora_rank` | `8` / `1024` | `wo_a` 8 グループ × 8 ヘッド/グループ → `8 * 1024 = 8192` |
| `n_swa` (`sliding_window`) | `128` | Raw ウィンドウサイズ |
| `indexer_n_head` / `indexer_head_size` | `32` / `128` | Lightning Indexer 32 ヘッド × 128 次元 |
| `indexer_top_k` | `512` | 圧縮 KV 選択数 |
| `cand_src` / `cand_topk_blocks` / `cand_bs` | `20` / `2048` / `8` | 2 段階候補ブロック選択（Layer 20 でブロック選択、後続で使用） |
| `n_expert` / `n_expert_used` | `384` / `6` | 384 エキスパート中 Top-6 選択 |
| `n_ff_exp` / `n_expert_shared` | `2304` / `1` | Routed & Shared 共に中間次元 `2304` |
| `expert_gating_func` / `weights_scale` | `4` (Sigmoid) / `1.5` | `expert_weights_norm = True`（分母 `+ 1e-20`） |
| `swiglu_clamp_exp` / `swiglu_clamp_shexp` | `10.0` / `10.0` | SwiGLU クランプ上限 |
| `ple_layers` (Engram) | `[1, 14]` | **Layer 1 と Layer 14 の 2 層のみ** |
| `ple_ngram_size` / `ple_heads` / `ple_dim` | `4` / `8` / `256` | `n_cols = (4-1)*8 = 24`, `24 * 256 = 6144` 次元 |

### 2.1 40 層の構造パターン（Causal Encoder + Decoder）

| 層範囲 | `compress_ratio` | `kv_source` | `topk_source` | 2段 Candidate | Engram | Attention パス |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Layer 0** | `0` | — | — | — | なし | `build_raw_attention`（SWA 128 のみ） |
| **Layer 1** | `0` | — | — | — | **あり (`e=0`)** | `build_raw_attention`（SWA 128 のみ） |
| **Layer 2** | `2` (CSA) | `2`（生成元） | `2`（計算元） | なし | なし | `[SWA \| Top-512 CSA]` + `comp_state` 更新 |
| **Layer 3..7** | `2` (CSA) | `2` | `2`（再利用） | なし | なし | `[SWA \| Top-512 CSA]`（KV/Top-k 再利用） |
| **Layer 8** | `2` (CSA) | `8`（生成元） | `8`（計算元） | なし | なし | `[SWA \| Top-512 CSA]` + `comp_state` 更新 |
| **Layer 9..13** | `2` (CSA) | `8` | `8`（再利用） | なし | なし | `[SWA \| Top-512 CSA]` |
| **Layer 14** | `2` (CSA) | `14`（生成元） | `14`（計算元） | なし | **あり (`e=1`)** | `[SWA \| Top-512 CSA]` + `comp_state` 更新 |
| **Layer 15..19** | `2` (CSA) | `14` | `14`（再利用） | なし | なし | `[SWA \| Top-512 CSA]` |
| **Layer 20** | `1` (HCA) | `20`（生成元） | `20`（計算元） | **`pick_blk` 元** | なし | `[SWA \| Top-512 HCA]` + `comp_state` 更新 |
| **Layer 21..23** | `1` (HCA) | `20` | `20`（再利用） | — | なし | `[SWA \| Top-512 HCA]` |
| **Layer 24, 28, 32, 36** | `1` (HCA) | `20` | **各自計算** | **`use_blk`（候補制限）** | なし | `[SWA \| Top-512 HCA]`（候補ブロック内スコア） |
| **Layer 25..27, 29..31, 33..35, 37..39** | `1` (HCA) | `20` | 直前 source 再利用 | — | なし | `[SWA \| Top-512 HCA]` |

> [!IMPORTANT]
> - `kv_source` 層は `[2, 8, 14, 20]` の **4 層のみ**。それ以外の圧縮層（32 層）は `comp_state` 更新を行わない。
> - `topk_source` 層は `[2, 8, 14, 20, 24, 28, 32, 36]` の **8 層のみ**。それ以外の圧縮層（28 層）は Top-K 計算（`indexer_attn_q_b`, `indexer_proj`, `lightning_indexer`, `top_k`, `argsort`）を一切行わない。
> - RoPE 基底周波数は `ratio == 0` が `freq_base = 10000.0`、`ratio != 0` が `compress_rope_freq_base = 160000.0`（YaRN `factor=16.0`, `orig_ctx=65536`, `beta_fast=32.0`, `beta_slow=1.0`）。

---

## 3. 全テンソル型・形状・TP=2 分割軸仕様

GGUF 実測と `llama_meta_device_get_split_state`（`llama-model.cpp`）に基づく TP=2（`CUDA0`, `CUDA1`）配置：

| テンソル名 | GGUF 形状 | 実量子化型 (`UD-IQ1_M`) | TP=2 配置 | 備考 |
| :--- | :--- | :---: | :---: | :--- |
| `token_embd.weight` | `[5120, 129280]` | `Q8_0` | Mirrored / Host->GPU | 入力トークン埋め込み |
| `per_layer_token_embd.weight` | `[256, 768022850]` | `IQ4_NL` | Host (`mmap` lazy) | Engram 参照（Layer 1, 14） |
| `output_norm.weight` | `[5120]` | `F32` | Mirrored | 最終 RMSNorm |
| `output.weight` | `[5120, 129280]` | `Q6_K` | **Col-split 語彙 2 分割** (`[5120, 64640]` × 2) | 256 ブロック境界を割らずメモリ/帯域半減 |
| `blk.X.hc_{attn,ffn}_fn.weight` | `[20480, 24]` | `F32` | Mirrored | Hyper-Connection 射影 |
| `blk.X.hc_{attn,ffn}_{base,scale}` | `[24]` / `[3]` | `F32` | Mirrored | HC バイアス・スケール |
| `blk.X.engram_kv.weight` | `[6144, 25600]` | `Q6_K` | Mirrored | Layer 1, 14 のみ |
| `blk.X.engram_gate.weight` | `[5120, 4]` | `F32` | Mirrored | Layer 1, 14 のみ |
| `blk.X.{attn,ffn}_norm.weight` | `[5120]` | `F32` | Mirrored | RMSNorm 重み |
| `blk.X.attn_q_a.weight` / `norm` | `[5120, 1280]` / `[1280]` | `Q6_K` / `F32` | Mirrored | Q 低ランク圧縮 |
| `blk.X.attn_q_b.weight` | `[1280, 32768]` | `Q6_K` | **Axis 1 分割 (Col-split)** | GPU あたり 32 ヘッド分 `[1280, 16384]` |
| `blk.X.attn_kv.weight` / `norm` | `[5120, 512]` / `[512]` | `Q6_K` / `F32` | Mirrored | KV 1 ヘッドのため複製 |
| `blk.X.attn_sinks.weight` | `[64]` | `F32` | **Axis 0 分割** | GPU あたり `[32]` |
| `blk.X.attn_output_a.weight` | `[4096, 8192]` (`[4096, 1024, 8]`) | `Q6_K` | **Axis 2 分割** | GPU あたり 4 グループ `[4096, 1024, 4]` |
| `blk.X.attn_output_b.weight` | `[8192, 5120]` | `Q6_K` | **Axis 0 分割 (Row-split)** | GPU あたり `[4096, 5120]` → **後に AllReduce** |
| `blk.X.attn_compressor_{kv,gate}` | `[5120, 512]` | `BF16` | Mirrored | `kv_source` 4 層のみ |
| `blk.X.attn_compressor_norm` | `[512]` | `F32` | Mirrored | `kv_source` 4 層のみ |
| `blk.X.indexer.*` | `k:[512,128]`, `q_b:[1280,4096]`, `proj:[5120,32]` | `BF16` / `F32` | Mirrored | `kv_source` / `topk_source` 層のみ |
| `blk.X.ffn_gate_inp.weight` | `[5120, 384]` | `F32` | Mirrored | Router（F32 精度厳守） |
| `blk.X.exp_probs_b[_vl].bias` | `[384]` | `F32` | Mirrored | Router 選択バイアス |
| `blk.X.ffn_{gate,up}_exps.weight` | `[5120, 2304, 384]` | `IQ1_S`/`IQ2_XS`/`IQ2_XXS` | **EP=2 (GPU0: 128個, GPU1: 128個)** | `2304` 次元非分割（`QK_K=256` 境界保持）＋ CPU 128個 |
| `blk.X.ffn_down_exps.weight` | `[2304, 5120, 384]` | `IQ1_S`/`IQ2_XS`/`IQ2_XXS`/`IQ2_S` | **EP=2 (GPU0: 128個, GPU1: 128個)** | 出力後に **AllReduce** |
| `blk.X.ffn_{gate,up}_shexp.weight` | `[5120, 2304]` | `Q5_K` / `Q8_0` | **`1280 + 1024` 分割（または Mirrored）** | `QK_K=256` 倍数境界を厳守（`1152` 分割禁止） |
| `blk.X.ffn_down_shexp.weight` | `[2304, 5120]` | `Q5_K` / `Q8_0` | **`1280 + 1024` 分割（または Mirrored）** | 分割時は出力後に **AllReduce** |
| KV キャッシュ (`raw`, `csa`, `hca`, `state`) | — | `F16` / `F32` | Mirrored | 各 GPU に同一 KV（1 ヘッドのため複製） |

> [!NOTE]
> **TP=2 AllReduce ポイントの最適化余地（1 層 3 回 → 2 回へ削減可能か）**:
> 現行の `llama.cpp` では 1 層あたり 3 回（① Attention `wo_b` 後、② MoE `down_exps` 後、③ Shared Expert `down_shexp` 後）の AllReduce が走っている。
> 専用フォワードでは **② MoE の部分和と ③ Shared Expert の部分和をローカル GPU 上で先に加算（`cur = moe_partial + shexp_partial`）してから 1 回の AllReduce にまとめる** ことで、1 層あたりの AllReduce 回数を **3 回 → 2 回（全 40 層で 120 回 → 80 回）** へ直接 33% 削減できる。
> （※CPU MoE の `hidden_out` は `rank0` 側のみに加算するか、両 GPU で `0.5 * cpu_out` を足すか、AllReduce 後の `rank0` のみに加算して同期する設計とし、数学的等価性を保つ。）

---

## 4. 1 層あたりの正確な計算式（`deepseek41.cpp` / `deepseek4.cpp` 準拠）

入力表現は `inpL[n_embd, hc=4, nt]`（FP32、`nt = n_tokens <= 8`）。初期化はトークン埋め込み `inp` を 4 ストリームに複製。`pre_prev = nullptr` から開始。

### Step A: Engram（Layer 1, Layer 14 のみ）
1. ホスト側で `engram_hash(e, ubatch, prev_tokens, ids)` を計算し、`per_layer_tok_embd`（`IQ4_NL`）から `24` 行/token を取得・デクオンタイズして `[6144, nt]` を GPU へ転送（非同期先読み可）。
2. `kv = engram_kv * rows`（`[25600, nt]`）→ `key[5120, 4, nt]`、`value[5120, 1, nt]` に分割。
3. `dot = sum_rows(rms_norm(inpL) * rms_norm(key) * engram_gate) / sqrt(5120)`（`[1, 4, nt]`）。
4. `gate = sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot))`（`engram_keep` があれば乗算）。
5. `inpL = inpL + repeat(value, 4) * gate`。

### Step B: Attention ブロック & Hyper-Connections（1 サブレイヤ遅延）
1. `residual = inpL`
2. `attn_mix = hc_mixes(inpL, hc_attn_fn, hc_attn_scale, hc_attn_base)`:
   - `flat_norm = rms_norm(reshape(inpL, [20480, nt]), 1e-20)`
   - `mixes = hc_attn_fn * flat_norm`（`[24, nt]`）
   - `pre = sigmoid(mixes[0:4] * scale[0] + base[0:4]) + 1e-6`
   - `post = 2.0 * sigmoid(mixes[4:8] * scale[1] + base[4:8])`
   - `comb = sinkhorn_20iters(mixes[8:24] * scale[2] + base[8:24])`（`[4, 4, nt]`）
3. `cur = (il == 0) ? inpL[:, 0, :] : hc_pre(inpL, pre_prev)`（`[5120, nt]`）
4. `cur = rms_norm(cur, attn_norm, 1e-20)`
5. **Attention 4.1（各 GPU が 32 ヘッド担当）**:
   - `qr = rms_norm(wq_a * cur, attn_q_a_norm, 1e-20)`（`[1280, nt]`）
   - `q = rope(reshape(wq_b_local * qr, [512, 32, nt]), pos, offset=448)`
   - `kv = rope(reshape(wkv * cur, [512, 1, nt]), pos, offset=448)` + Raw KV キャッシュ更新
   - `ratio != 0` の場合：
     - `kv_src == il` なら `comp_state`（`attn_comp_wkv`, `wgate`, `norm`, `indexer_attn_k`, `k_norm`）を更新。
     - `topk_src == il` なら `iq = rope(indexer_attn_q_b * qr)`, `iw = indexer_proj * cur / sqrt(4096)` から `lightning_indexer`（または `cand_sel` マスク付きスコア）を計算し `top_k = topk_512(score)` を算出。
     - Decode 時（`nt <= 8`）は `gather` パス：`top_k` を昇順ソートし、`[raw_window | comp_k_sel]` に対して FlashAttention-2（`attn_sinks` 付き、`kq_scale = 1/sqrt(512)`）を実行。
   - `out = derope(out, pos, offset=448)`（逆 RoPE 適用、`ggml_rope_ext_back` 相当）
   - `oa = wo_a_local * reshape(out, [512*8, 4, nt])` → `attn_partial = wo_b_local * reshape(oa, [4096, nt])`
6. **NVLink P2P AllReduce #1**: `cur = allreduce_fp32_det(attn_partial)`（`[5120, nt]`）
7. `inpL = hc_post(cur, residual, post, comb)`

### Step C: FFN（MoE + Shared Expert）ブロック
1. `residual = inpL`
2. `ffn_mix = hc_mixes(inpL, hc_ffn_fn, hc_ffn_scale, hc_ffn_base)`、`pre_prev = ffn_mix.pre`
3. `cur = hc_pre(inpL, attn_mix.pre)`
4. `cur = rms_norm(cur, ffn_norm, 1e-20)`
5. **Router（F32 厳守）**:
   - `logits = ffn_gate_inp * cur`（`[384, nt]`）
   - `probs = sigmoid(logits)`
   - `sel = topk_6(probs + exp_probs_b)`
   - `weights = gather(probs, sel)` → `weights = (weights / (sum(weights) + 1e-20)) * 1.5`
6. **Hybrid MoE（GPU + CPU Mailbox）＋ Shared Expert**:
   - `ds41_dispatch`: GPU スロット `gpu_ids` / `gpu_weights` 生成＋CPU ミスがあれば Pinned Mailbox へ `hidden_in` 転送・`cpu_req_seq` インクリメント。
   - GPU MoE: `gate_exps` + `up_exps` → `swiglu_clamp(10.0)` → `down_exps`（TP=2 分割）→ `gpu_weights` 乗算・加算 → `moe_partial`。
   - Shared Expert: `gate_shexp` + `up_shexp` → `swiglu_clamp(10.0)` → `down_shexp` → `shexp_partial`。
   - ローカル合算：`ffn_partial = moe_partial + shexp_partial`
7. **NVLink P2P AllReduce #2** + **CPU Mailbox Combine**:
   - `cur = allreduce_fp32_det(ffn_partial)`
   - CPU ミス分の `hidden_out`（`ds41_combine`）を完了待機して加算。
8. `inpL = hc_post(cur, residual, ffn_mix.post, ffn_mix.comb)`

### Step D: 最終出力ヘッド（40 層後）
1. `cur = hc_pre(inpL, pre_prev)`
2. `cur = rms_norm(cur, output_norm, 1e-20)`
3. `logits = output * cur`（`[129280, nt]`）

---

## 5. NVLink P2P 決定的 AllReduce と TP=1 整合回復

### 5.1 なぜ現行 TP=2 で `KLD = 0.0449` が生じたか
`ggml-backend-meta`（NCCL / `comm_allreduce`）では、FP16 還元や非決定的加算順序、さらに `ggml_backend_meta` の一部テンソル分割（`output.weight` や KV/Norm 周辺のキャスト境界）により微小誤差が 40 層で蓄積していた。

### 5.2 専用 NVLink P2P Read+Reduce カーネル設計
A6000 × 2（`CUDA0`, `CUDA1`）は `cudaDeviceEnablePeerAccess` により双方向 101.74 GB/s の直接メモリアクセスが可能。
Decode 時の通信量は `n_embd = 5120` × `FP32` = **20 KB/token**（1 ブロック 256〜512 スレッドで 1 発処理できるサイズ）。

1. **ピア間バリア + 直接 P2P Read+Add（VRAM 配置確定）**:
   - 各 GPU の **VRAM 上** に固定の P2P ステージングバッファ `d_p2p_buf[2][MAX_BATCH * 5120]` と、単調増加世代カウンタ配列 `d_sync_seq[2]` を配置する（Pinned Host メモリは使用しない）。
   - 開発中はスピン待機ループにクロックベースのデバッグ用タイムアウト検出を組み込み、同期不整合時のハードハングを防止する。
   - GPU `r` は自らの計算結果 `partial[r]` を `d_p2p_buf[r]` に書き出し、`__threadfence_system()` 後に自 GPU の `d_sync_seq[r]` をインクリメントする。
   - GPU `r` は相手側 `d_sync_seq[1-r] >= cur_seq` を NVLink 経由でスピン待機し、完了後 **同一の加算順序 `out[i] = d_p2p_buf[0][i] + d_p2p_buf[1][i]`** で FP32 加算する。
   - **重要**: GPU 0 と GPU 1 が **完全にビット単位で同じ順序（`rank0 + rank1`）** で加算するため、両 GPU の `cur` が 1bit の狂いもなく一致し、かつ CUDA Graph 内に完全に閉じ込められる。
2. **期待レイテンシ**:
   - NVLink 片道レイテンシ約 1〜2 μs ＋ 20 KB 転送（52.8 GB/s で 0.38 μs）＝ **1 回あたり `~3〜4 μs`**。
   - 全 40 層 × 2 回（80 回）合計でも **`~0.25〜0.35 ms/tok`**（現行 `4.70 ms` から **13 倍以上高速化**）。

---

## 6. カーネル融合と単一 CUDA Graph 設計

### 6.1 融合カーネル群（目標：1 層 50+ カーネル → ~12 カーネルへ）
`phase4_diagnosis.md` で特定された 2,041 個の細切れカーネルを以下の専用融合カーネルに統合する：

| 融合カーネル | 統合対象 | 削減効果 |
| :--- | :--- | :--- |
| **`fused_hc_mixes_pre`** | `rms_norm(20480)` + `hc_fn` GEMV + `affine/sigmoid/scale` + `sinkhorn(20 iters)` + `hc_pre` | 1 層あたり約 20+ カーネル → **2 カーネル**（`hc_mixes` + `hc_pre`） |
| **`fused_hc_pre_rms_norm`** | `hc_pre` + `rms_norm(5120)`（Attention 前 / FFN 前） | 2 カーネル → **1 カーネル** |
| **`fused_hc_post`** | 4 ストリーム `post * cur + sum(comb * residual)` | 約 16 カーネル → **1 カーネル** |
| **`fused_rope_kv_copy`** | `q` / `kv` の RoPE 適用 + Raw KV キャッシュへの書き込み | 4 カーネル → **1 カーネル** |
| **`fused_router_topk_dispatch`** | `sigmoid` + `exp_probs_b` 加算 + `top_k(384, 6)` + `norm` + `1.5` 倍 + `ds41_dispatch`（Mailbox 書込） | 約 12 カーネル → **1 カーネル** |
| **`fused_moe_combine_shexp_ar`** | `gpu_weights` 乗算・6 エキスパート合算 + `shexp` 出力加算 + **NVLink P2P AllReduce** + `ds41_combine` | 約 12 カーネル → **2 カーネル** |

### 6.2 単一 CUDA Graph 化と動的パラメータ更新
- `n_tokens = 1`（Decode）および `n_tokens = 2..8`（DSpark 検証バッチ）ごとに、全 40 層分のカーネル列を **GPU 0 / GPU 1 各 1 本の CUDA Graph** としてキャプチャする。
- トークンごとに変化する情報（`pos`, KV キャッシュ書き込みインデックス `k_idxs`, `raw_mask` / `comp_mask` ポインタまたはデバイス上メタデータ、`engram_rows`）は、ホストから固定アドレスのデバイス定数構造体 `ds41_step_params` へ `cudaMemcpyAsync` で 1 回だけ転送してグラフを起動する（これによりグラフの再キャプチャを一切不要にする）。
- `ds41_dispatch` / `ds41_combine` の世代番号同期は既に Pinned Memory 上の単調増加カウンタで行われており、CUDA Graph キャプチャ完全互換である。

---

## 7. 段階的検証計画（Step 4-1 〜 Step 4-4）

### Step 4-1: NVLink P2P AllReduce ＋ 単層数値一致検証
1. **リファレンスダンプ機構の整備**: `llama.cpp` TP=1（`DS41_GPU_EXPERTS=0` または既存 TP=1）でプロンプト 1 トークン実行時の第 0 層入力・出力、第 20 層出力、最終ロジットをバイナリダンプ。
2. **NVLink P2P AllReduce カーネル単体ベンチ**: 20 KB × 80 回の P2P Read+Reduce レイテンシ計測（目標 `<= 0.4 ms`）。
3. **単層一致テスト（`test-ds41-layer`）**: 第 0 層（SWA + MoE）、第 1 層（Engram + SWA + MoE）、第 2 層（CSA + Indexer + MoE）、第 20 層（HCA + Candidate）の単層フォワード出力（既存 `ggml-cuda` の量子化 GEMV / FlashAttention-2 / Lightning Indexer を直接流用）を TP=1 ダンプと照合し、`max_abs_err` が FP16/Q6_K 演算誤差範囲内（`1e-3 〜 1e-2` 未満）であることを確認。
4. **KV キャッシュ境界とマルチターン整合検証**: Prefill（既存 `llama.cpp`）と Decode（`ds41_custom_forward`）の間で `llama_kv_cache_dsv4` の状態を共有し、「Prefill → Decode → 2 ターン目 Prefill → Decode」の継続整合テストを実施する。

### Step 4-2: 全 40 層専用ループ ＋ 単一 CUDA Graph 統合
1. 全 40 層ループと融合カーネルを実装し、単一 CUDA Graph キャプチャ・リプレイを確立。
2. まず `DS41_SKIP_CPU=1` 相当で GPU 単体上限速度を計測（目標 `90〜110+ tok/s`）。

### Step 4-3: Zen 2 CPU MoE 結合 ＋ 品質ゲート・ベンチマーク
1. 既存の `ds41_hybrid_moe_context`（Zen 2 `IQ1_M` + 世代番号 Mailbox）を専用ループへ結合。
2. `scripts/eval_step2_3.py` を実行し、TP=1 基準（`CE-PPL = 2.7641`）に対して **Avg Top-10 KLD <= 0.02・CE-PPL 悪化 <= +0.5% PASS** を確認。
3. `scripts/bench_suite.py` で全プロンプト計測し、`benchmarks/log.md` に記録・コミット。

### Step 4-4: RTX 3090 DSpark 再統合と検証バッチ最適化
1. 回復した TP=2 精度（KLD <= 0.02）のもとで RTX 3090（`CUDA2`）の DSpark を再接続し、受理率回復を確認。
2. 検証バッチ（`n_tokens = 4`）での CPU ミスエキスパート重複排除とスレッド並列バッチ化を実装し、**120+ tok/s** を目指す。
