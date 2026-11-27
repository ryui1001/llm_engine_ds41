# Phase 2 Step 2-0: ボトルネック時間分解プロファイリング & コード調査記録

- **計測日時**: 2026-11-27
- **計測スクリプト**: [`scripts/profile_step2_0.sh`](../scripts/profile_step2_0.sh)
- **計測パッチ**: [`patches/step2_0_profiler.patch`](../patches/step2_0_profiler.patch)（`DS41_PROFILE=1` 時のみ `ggml_backend_sched_compute_splits` 内でバックエンド・オペレータ単位を計測）
- **計測対象条件**: `DeepSeek-V4.1-Flash-1017-UD-IQ1_M` / `numactl --interleave=all` / `-ngl 30 -ts 42,46,22 -c 4096 -fa on --temp 0`

---

## 1. 1トークン生成（約 335 ms）の厳密な時間分解

最後の 15 デコードステップの平均値（`splits=10`）：

| 分解項目 | 対象処理 | 平均時間 (ms/tok) | 全体比 (%) | 備考 |
| :--- | :--- | :---: | :---: | :--- |
| **① GPU (30層)** | CUDA0 / CUDA1 / CUDA2 での 30層計算 | **18.53 ms** | **5.5%** | 3GPU 合計でも全体の 1/18 未満 |
| **② CPU 非 MoE (10層)** | CPU 10層の Attention / KV / Router / Shared Expert / Dense / Norm | **47.42 ms** | **14.1%** | これを GPU へ逃がすだけで大幅短縮可能 |
| **③ CPU MoE Routed Expert (10層)** | `ffn_.*_exps` の `IQ1_M` 展開＋`MUL_MAT_ID` GEMV | **267.50 ms** | **79.7%** | **最大の支配的ボトルネック** |
| **④ Engram 参照** | `per_layer_token_embd.weight` (`GET_ROWS`, `IQ4_NL`) | **0.21 ms** | **0.1%** | ハッシュ参照自体は極短（ただしキャッシュ圧迫あり） |
| **⑤ Sync / Copy** | バックエンド間イベント同期・ホスト/デバイス間テンソルコピー | **1.49 ms** | **0.4%** | — |
| **合計** | **1 デコードステップ** | **335.61 ms** | **100.0%** | **約 2.98 〜 3.05 tok/s** |

### アムダールの法則からの示唆
- **CPU 側合計（②＋③）＝ `314.92 ms`（全体の 93.8%）** が完全な律速要因。
- 特に **② CPU 非 MoE (`47.42 ms`)** は全 40 層合計でも重みサイズがわずか **`6.34 GB`** しかないため、Step 2-1 で全 40 層の非 MoE 部を 100% GPU 常駐化すれば即座にゼロ付近へ圧縮可能。
- 残る **③ CPU MoE Routed Expert (`267.50 ms`, 79.7%)** を、Step 2-1（逃がす層の最小化・NUMA/スレッド・DSpark バッチ検証）および Step 2-2（エキスパート単位 CPU/GPU 非同期並列）で潰すことが最優先課題。

---

## 2. ページフォールト・RAM 飽和・SSD I/O 実測

`vmstat 1`、`/proc/<pid>/stat`、`/proc/diskstats` による同時計測結果：

- **累積ページフォールト**: `minflt = 1,998,128`, `majflt = 176,160`
- **総 NVMe 読込量**: `131,346.80 MB`（約 128.3 GB）
- **デコード中の `vmstat` 観測値（モデルロード完了後）**:
  - `free` RAM: 約 `505 〜 614 MB` まで枯渇
  - Page `cache`: 約 `120.8 GB` で飽和張り付き
  - `bi`（SSD ブロック読込）: デコード中も **毎秒 `111 〜 167 MB/s`** の再読込が継続発生
  - `si` / `so`（スワップ）: `swpd` が `5.76 GB → 5.92 GB` へ増加（スラッシングの兆候）
  - CPU 使用率: `us ≈ 47〜49%`, `id ≈ 48〜50%`, `wa ≈ 1〜6%`（24 スレッド程度しか有効活用されていない）

**原因**: 128 GB RAM 上で Engram (`110.6 GB`) のページキャッシュと CPU 側 10 層分の重み（約 `38 GB`）が競合し、互いのページを追い出し合って SSD からの再読込が発生している。

---

## 3. `UD-IQ1_M` テンソル構造調査（GGUF 実測）

GGUF ヘッダ（シャード 2〜5）から抽出した層別サイズ内訳：

- **Non-block テンソル** (`token_embd.weight`, `output.weight` 等): **`1.25 GB`**
- **Non-MoE テンソル（全 40 層合計）**: **`6.34 GB`**（1 層あたり `0.140 〜 0.282 GB`）
- **MoE Routed Expert (`ffn_{gate,up,down}_exps.weight`, 全 40 層合計)**: **`132.21 GB`**
  - **前半 20 層（Causal Encoder: `blk.0〜19`）**: 1 層あたり **`2.654 〜 2.937 GB`**
  - **後半 20 層（Decoder: `blk.20〜39`）**: 1 層あたり **`3.787 〜 3.928 GB`**（前半より約 45% 大容量）
- **Engram テーブル (`per_layer_token_embd.weight`, `IQ4_NL`)**: **`110.60 GB`**

**重要な発見**:
非 MoE 全体（`6.34 + 1.25 = 7.59 GB`）を 100% GPU に載せても、約 110 GB の重み用 VRAM のうち残り **~102 GB** を MoE Exps に充てられる。前半 20 層（Encoder）は 1 層あたり約 2.65 GB と軽量なため、CPU へ逃がす層を「前半側」にするか「後半側」にするかで VRAM に収まる層数と CPU 転送量が大きく変わる。

---

## 4. `llama.cpp` 現行ビルドの対応状況調査

1. **`--split-mode tensor` (`-sm tensor`)**:
   - `src/llama-arch.cpp` (`llm_arch_supports_sm_tensor`) および `src/llama-model.cpp` (`llama_meta_device_get_split_state`) で `LLM_ARCH_DEEPSEEK41` は**対応済み**。`UD-IQ1_M` に `prism.hadamard` は含まれていないため制限にも引っかからない。
   - ただしデフォルトで GPU 0/1/2 の全 3 枚を対象にすると均等分割により RTX 3090 (24GB) へ `32,653 MiB` を割り当てようとして OOM になる（`ggml-backend-meta.cpp:1871`）。Step 2-3 で `--device CUDA0,CUDA1`（A6000 × 2 のみ）に限定する根拠を確認した。
2. **`-md`（DSpark 投機的デコード）**:
   - `dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf`（アーキテクチャ `dflash`、7.98 GB）は `src/models/dspark.cpp` により**現行ビルドでネイティブ対応済み**。
   - `-ngl 28 -ts 42,46,22 -md ... -ngld 99` で起動・推論（`3.3 t/s`）まで動作を確認（ただしデフォルト分割では GPU1 で `503 MiB` 不足が出たため、Step 2-1 では GPU2 専任配置やオフロード調整で最適化する）。
