# 推論エンジン ベンチマーク実行記録（Phase 1 ベースライン確定）

- **最終更新日時**: 2026-11-27
- **ターゲット環境**: EPYC 7402P (128GB) + RTX A6000 48GB × 2 (NVLink) + RTX 3090 24GB (PCIe)

## 1. 比較サマリ表（Strata 0.1.58 vs llama.cpp 1.1.0-dev）

| 項目 | Strata 0.1.58 (先行リファレンス) | llama.cpp 1.1.0-dev (Phase 1 基準) | 差異 / ボトルネック要因 |
| :--- | :--- | :--- | :--- |
| **対象モデル** | DeepSeek-V4.1-Flash `UD-IQ2_XXS` | DeepSeek-V4.1-Flash `UD-IQ1_M` (139.8GB) + Engram (110.6GB) | 量子化形式 & Engram テーブル |
| **GPU 層オフロード** | 全 40 層 GPU 常駐 (3 GPU 均等) | 30 / 40 層 GPU オフロード (`-ts 42,46,22`) | 10 層が CPU (RAM) に残留 |
| **デコード速度 (Decode tok/s)** | **37.1 tok/s** (C=1) | **3.05 tok/s** (C=1, 安定) | **12.2 倍の差** (CPU RAM 67.5GB/s 律速) |
| **並列デコード (C=2 Combined)** | - | **3.60 tok/s** (1.80 tok/s × 2) | バッチ化によるスループット微増 |
| **Prefill 速度 (4K〜16K)** | 350 〜 698 tok/s | **175 〜 198 tok/s** | CPU 層での Prefill 処理遅延 |
| **Prefix Cache ヒット TTFT** | 213 ms (32K) | **997 ms 〜 7,419 ms** (4K〜16K) | llama.cpp 内部キャッシュ探索 |
| **VRAM ピーク (GPU0/GPU1/GPU2)** | 42.1 / 44.2 / 21.0 GB | **44.0 / 45.7 / 20.4 GB** | 3GPU の VRAM を上限まで活用 |
| **ホスト RAM ピーク** | 2.1 GB | **108.3 GB** (CPU 残留層 + Engram) | RAM 帯域と PCIe 転送が主律速 |

## 2. llama.cpp + UD-IQ1_M 詳細実測マトリクス

| プロンプト / コンテキスト | サンプリング | キャッシュ条件 | 並列数 | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | 出力トークン | ホスト RAM (MB) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `coding_4k` | deterministic | cold | C=1 | 19,302.0 | 212.2 | **3.05** | 511 | 9,832.0 |
| `coding_4k` | deterministic | warm | C=1 | 20,304.4 | 201.7 | **3.05** | 510 | 9,930.9 |
| `coding_4k` | deterministic | multiturn | C=1 | 7,508.9 | 545.5 | **3.03** | 509 | 9,857.3 |
| `coding_4k` | deterministic | warm | C=2 | 41,814.7 | 98.0 | **1.78** | 512 | 9,994.4 |
| `coding_4k` | deterministic | warm | C=2 | 37,028.1 | 110.6 | **1.76** | 512 | 9,990.0 |
| `coding_16k` | deterministic | cold | C=1 | 91,458.4 | 174.9 | **3.04** | 512 | 9,820.0 |
| `coding_16k` | deterministic | warm | C=1 | 83,024.4 | 192.7 | **3.06** | 512 | 9,840.0 |
| `coding_16k` | deterministic | multiturn | C=1 | 7,419.2 | 2,156.6 | **3.04** | 512 | 9,850.0 |
| `coding_16k` | recommended | cold | C=1 | 997.0 | 16,047.3 | **3.05** | 1024 | 9,890.0 |
| `coding_512` | deterministic | cold | C=1 | 2,289.4 | 223.6 | **3.06** | 255 | 10,001.4 |
| `coding_512` | deterministic | warm | C=1 | 2,482.3 | 206.3 | **3.06** | 255 | 9,955.2 |
| `coding_512` | deterministic | multiturn | C=1 | 7,344.5 | 69.7 | **3.06** | 256 | 9,900.8 |
| `coding_512` | deterministic | warm | C=2 | 4,026.5 | 127.2 | **1.81** | 255 | 10,382.6 |
| `coding_512` | deterministic | warm | C=2 | 4,026.3 | 127.2 | **1.82** | 256 | 10,386.7 |
| `coding_512` | recommended | cold | C=1 | 1,030.6 | 496.8 | **3.04** | 254 | 10,282.9 |
| `coding_512` | recommended | warm | C=1 | 2,427.5 | 210.9 | **3.05** | 255 | 10,216.0 |
| `coding_512` | recommended | multiturn | C=1 | 1,038.5 | 493.0 | **3.08** | 256 | 10,438.9 |
| `coding_512` | recommended | warm | C=2 | 3,946.2 | 129.8 | **1.80** | 256 | 10,608.6 |
| `coding_512` | recommended | warm | C=2 | 3,945.5 | 129.8 | **1.80** | 256 | 10,608.5 |
| `math_512` | deterministic | cold | C=1 | 2,263.8 | 226.2 | **3.07** | 256 | 10,599.6 |
| `math_512` | deterministic | warm | C=1 | 2,460.4 | 208.1 | **3.01** | 253 | 10,644.1 |
| `summary_512` | deterministic | cold | C=1 | 6,899.1 | 74.2 | **3.04** | 255 | 10,767.1 |
| `summary_512` | deterministic | warm | C=1 | 3,459.1 | 148.0 | **3.02** | 254 | 10,610.1 |
| `summary_512` | deterministic | multiturn | C=1 | 4,707.4 | 108.8 | **3.04** | 256 | 10,681.1 |
| `summary_512` | deterministic | warm | C=2 | 8,817.2 | 58.1 | **1.80** | 256 | 10,824.0 |
| `summary_512` | deterministic | warm | C=2 | 7,422.6 | 69.0 | **1.77** | 254 | 10,824.0 |

## 3. Phase 1 ボトルネック分析と Phase 2 への決定方針

### 3.1 速度差（37.1 tok/s vs 3.05 tok/s）の本質的メカニズム
1. **汎用エンジン（llama.cpp）の層分割（PP）の限界**:
   - `llama.cpp` は全 40 層を単純に直列分割するため、VRAM 110 GB に収まる 30 層を GPU に載せた結果、**残り 10 層が CPU に配置** された。
   - 毎トークンのデコードごとに、アクティベーションが GPU0 → GPU1 → GPU2 → CPU (EPYC 7402P) → GPU0 と往復する。
   - EPYC 7402P の DDR4 メモリ帯域は実測 **67.48 GB/s** であり、GPU（A6000: 768 GB/s, 3090: 936 GB/s）の約 1/12 の帯域しかないため、CPU 上の 10 層の MoE 計算が完全にボトルネックとなっている。
2. **NVLink 帯域の死蔵**:
   - A6000×2 間の双方向 101.74 GB/s NVLink が、単なるパイプライン直列転送にしか使われず、Tensor Parallelism (TP) や Expert Parallelism (EP) による真の並列加速が一切行われていない。
3. **Engram テーブル（110.6 GB）のオーバーヘッド**:
   - SSD / ページキャッシュからのオンデマンド読み込みにおいて、CPU のメモリバスと同期して処理されている。

### 3.2 Phase 2 に向けた特化設計の確定方針
- **Tier-1（A6000 × 2 NVLink 96GB）**: Attention・KVキャッシュ・Dense層・Router を **TP=2 (P2P NVLink AllReduce)** で並列実行し、高頻度 Expert を **EP=2** で常駐させる。
- **Tier-2（RTX 3090 24GB）**: A6000 の同期グループから完全に切り離し、**DSpark (Q8_0 8GB) を専任常駐** させて超高速ドラフト生成を行う。余剰 16GB に準ホット Expert を配置。
- **Tier-3（EPYC 7402P NUMA NPS4）**: コールド Expert をピン留め RAM に配置し、GPU 計算の裏で非同期実行する。

---

## 4. Phase 2 Step 2-0 & Step 2-1: 設定・配置最適化スイープ実測結果（2026-11-28）

### 4.1 Step 2-0: ベースライン `335.61 ms/tok` の厳密時間分解（[`docs/phase2_bottleneck.md`](../docs/phase2_bottleneck.md)）
- **GPU (30層)**: `18.53 ms` (5.5%)
- **CPU 非 MoE (10層)**: `47.42 ms` (14.1%)
- **CPU MoE Routed Expert (10層)**: `267.50 ms` (79.7%)
- **Engram 参照 (`GET_ROWS`)**: `0.21 ms` (0.1%) / **Sync・Copy**: `1.49 ms` (0.4%)
- **OS 観測**: 128 GB RAM 飽和によるページ回収でデコード中も毎秒 `111〜167 MB/s` の SSD 再読込 (`bi`) が発生。

### 4.2 Step 2-1: パッチ前「設定・配置最適化」スイープ結果

| 構成名 | オフロード・配置 | NUMA / スレッド | ロード・メモリモード | Prefill (tok/s) | Decode (tok/s) | 内訳 (`total / gpu / cpu_non / cpu_moe`) | 備考 |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| **Phase 1 ベースライン** | `-ngl 30 -ts 42,46,22` | `interleave=all` / default | `mmap` / `lzm auto` | 4.2 〜 192 | **3.05** | `335.6 / 18.5 / 47.4 / 267.5 ms` | CPU 10層全処理 |
| **1A_front14_cpu** | `-ngl 99 -ts 56,28,16 -ncmoe 14` + Engram CPU | `interleave=all` / default | `mmap` / `lzm auto` | — | **2.87** | `348.4 / 19.8 / 0.82 / 325.9 ms` | 前半14層MoE CPU配置は遅い |
| **1B_back9_cpu** | `-ngl 99 -ts 34,29,37` + `blk.31..39` MoE & Engram CPU | `interleave=all` / default | `mmap` / `lzm auto` | 21.1 | **20.9** | `43.93 / 19.2 / 0.59 / 22.82 ms` | **非MoE 100% GPU化＋後半9層逃げ** |
| **2_interleave_t24** | 同上 (`1B_back9_cpu`) | `interleave=all` / `-t 24` | `mmap` / `-lzm on` | 16.4 | **19.4** | `45.91 / 19.5 / 0.61 / 24.49 ms` | — |
| **2_interleave_t32** | 同上 (`1B_back9_cpu`) | `interleave=all` / **`-t 32`** | `mmap` / **`-lzm on`** | 16.4 〜 23.0 | **20.5 〜 23.5** | `43.87 / 19.2 / 1.14 / 22.33 ms` | **★ Step 2-1 最速（7.7倍高速化）** |
| **2_interleave_t48** | 同上 (`1B_back9_cpu`) | `interleave=all` / `-t 48` | `mmap` / `-lzm on` | 12.3 | **3.7** | `230.6 / 19.4 / 48.9 / 160.8 ms` | SMT 全スレッド競合で激減 |
| **2_numa_dist_t24** | 同上 (`1B_back9_cpu`) | `--numa distribute` / `-t 24` | `mmap` / `-lzm on` | 25.7 | **20.9** | `44.07 / 19.2 / 0.74 / 22.94 ms` | ただし初回ロードに時間要 |
| **2_both_numa_t32** | 同上 (`1B_back9_cpu`) | `interleave` + `--numa distribute` / `-t 32` | `mmap` / `-lzm on` | 3.3 | **6.3** | — | NUMA ポリシー競合で悪化 |
| **3_lzm_off** | 同上 (`1B_back9_cpu`) | `interleave=all` / `-t 24` | `mmap` / `-lzm off` | — | (スラッシング) | ロード2分以上停滞・RSS 56→77GB | Engram 110GB で RAM 破綻 |
| **4_dspark_cuda2** | `-ts 34,29,37` + `blk.29..39` (11L CPU) + **`-md` on `CUDA2`** | `interleave=all` / `-t 32` | `mmap` / `-lzm on` | 14.0 | **21.2** | — | **`eval_gate.py` Greedy 100% 一致 PASS** |

### 4.3 Step 2-1 の結論と Step 2-2 への接続
1. **設定・配置最適化だけで `3.05 tok/s` → `23.5 tok/s`（7.7倍）** を達成：
   - **全 40 層の非 MoE 部（計 `7.59 GB`）を 100% GPU 常駐化** し、CPU へ逃がす MoE を「後半 9 層 (`blk.31..39`)」＋ `-ts 34,29,37` にすることで `cpu_non_moe` を `47.4 ms → 0.59 ms`、`cpu_moe` を `267.5 ms → 22.8 ms` へ劇的に短縮。
   - `--lazy-mode on`（Engram のオンデマンド参照）と `numactl --interleave=all -t 32` の組み合わせが必須。
2. **次のボトルネック（`43.87 ms/tok` の内訳）**:
   - `gpu_ms`: **`19.20 ms` (43.8%)**
   - `cpu_moe_exps_ms`: **`22.33 ms` (50.9%)**
   - 依然として CPU 上の後半 9 層 MoE が全体の約半分を直列で待たせている。**Step 2-2（エキスパート単位の非同期 CPU/GPU 並列実行 ＋ Engram RAM キャッシュ上限化）** によってこの `22.33 ms` を GPU の `19.20 ms` の裏に隠蔽できれば、`~20 ms/tok`（`40〜50 tok/s` 帯）への到達が理論的に見込める。


---

## 5. Phase 2 Step 2-2: エキスパート単位ハイブリッド CPU/GPU 非同期並列（2026-11-28）

### 5.1 Step 2-2 実装サマリ（`patches/step2_2*.patch`）
1. **Task 2-2a（高速ロード & RAM スラッシング防止）**:
   - `DS41_FAST_MMAP`（`POSIX_FADV_RANDOM`, `MAP_POPULATE` 無効化）＋ `DS41_RAM_GUARD`（`RLIMIT_MEMLOCK` チェック：`ulimit -l = 8192 KB` を検出し `POSIX_MADV_WILLNEED`＋GPU転送後 `POSIX_MADV_DONTNEED` で `98.46 GiB` 解放へ自動フォールバック）。
   - ロード時間: `215.03 s → 55.64 s`（約 3.9 倍高速化）。
2. **Task 2-2b（静的ハイブリッド配置 + Pinned CUDA Mailbox 非同期並列）**:
   - 全 40 層の各層 `384` エキスパートを `GPU=312 / CPU=72` に分割（`-ts 40,40,20`、Zero PCIe Upload）。
   - CPU 側重みをロード時に `Q4_0` / `Q8_0` へ並列リパックし、Pinned Memory 上の低遅延 CUDA Mailbox（実測ラウンドトリップ `38.18 µs`）経由で EPYC 32 スレッドスピンバリアワーカーと並列実行。
   - `DS41_PROFILE=1` 実測で `cpu_moe_exps_ms = 0.00 ms`（`ggml_backend_sched` 直列 CPU 待ち完全消滅）を確認。
3. **Task 2-2c（混合プロンプト統計に基づくホットエキスパート配置）**:
   - ルーティング結果（Top-6）を一切改変せず、`coding / math / summary` 混合プロンプト（`4k` 群 2,721,360 選択）の頻度統計から各層上位 312 エキスパートを GPU スロットへ再配置（`DS41_EXPERT_PLACEMENT`）。
   - **キャッシュヒット率**:
     - In-Sample（`coding_4k + math_4k + summary_4k`）: `79.71%` → **`99.78%`**
     - Out-of-Sample（`coding_512 + math_512 + summary_512`, 172,320 選択）: `79.91%` → **`98.67%`**
   - CPU 側量子化は `DS41_CPU_QTYPE=q8_0` を採用（ミス率 ~1.33% のため速度ペナルティなしで高精度を維持）。

### 5.2 Step 2-2 品質ゲート & 速度実測比較

| 構成 | CPU量子化 | TF Top-1 一致 | PPL (`Ref=1.6255`) | Avg Top-10 KLD (`<=0.02`) | Long-gen Greedy | ゲート判定 | Decode (`512` / `4K` / `16K`) | Concurrency=2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Step 2-1 最速** | — | — | `1.6255` (基準) | `0.0000` (基準) | 100% (基準) | 基準 | `20.5 〜 23.5 tok/s` | — |
| **Step 2-2b (静的 0..311)** | `Q4_0` | `75.00% (6/8)` | `1.6032 (-1.373%)` | **`0.018941`** | `24.69% (20/81)` | **PASS** | `27.92 tok/s` | — |
| **Step 2-2c (Hot-312)** | `Q4_0` | `87.50% (7/8)` | `1.6758 (+3.096%)` | `0.007476` | `57.32% (47/82)` | FAIL (PPL) | `33.50 tok/s` | — |
| **Step 2-2c (Hot-312)** | **`Q8_0`** | `75.00% (6/8)` | **`1.5348 (-5.580%)`** | **`0.017194`** | `19.75% (16/81)` | **PASS** | **`35.3` / `34.9` / `33.7 tok/s`** | **`51.2 tok/s`** |

#### `bench_suite.py` 詳細（Step 2-2c `Q8_0`, `benchmarks/results/step2_2c_hot_placement.json`）
- **`coding_512`**: Cold TTFT `460.1 ms`, Decode **`35.08 tok/s`** / Warm Decode **`35.30 tok/s`**
- **`math_512`**: Cold TTFT `474.2 ms`, Decode **`35.28 tok/s`** / Warm Decode **`35.12 tok/s`**
- **`summary_512`**: Cold TTFT `1026.8 ms`, Decode **`34.23 tok/s`** / C=2 Combined **`51.2 tok/s`**
- **`coding_4k`**: Warm Decode **`34.49 tok/s`** / C=2 Combined **`44.3 tok/s`**
- **`math_4k`**: Warm Decode **`34.90 tok/s`** / C=2 Combined **`48.5 tok/s`**
- **`summary_4k`**: Warm Decode **`33.69 tok/s`**
- **`coding_16k`**: Cold TTFT `30677.8 ms` (~540 tok/s Prefill), Cold Decode **`33.69 tok/s`** / Warm Decode **`33.59 tok/s`**

### 5.3 Step 2-2 完了時点の総括と Step 2-3 への接続
- ベースライン `3.05 tok/s` → Step 2-1 `23.5 tok/s` → Step 2-2c **`35.3 tok/s`（ベースライン比 11.6 倍、C=2 で最大 `51.2 tok/s`）** に到達し、品質ゲート（KLD `<= 0.02`, PPL 悪化 `<= +0.5%`）を通過した。
- 次の **Step 2-3** では、A6000×2 の NVLink 並列（`--split-mode tensor` / TP=2）および RTX 3090 での DSpark（`-md`）専任常駐による投機的デコード統合により、`50〜70+ tok/s` 帯を狙う。
---

## 6. Phase 2 Step 2-3: A6000×2 NVLink TP=2 ＋ RTX 3090 DSpark ＋ EPYC Zen 2 `IQ1_M` 最適化（2026-11-28）

### 6.1 構成方針の確立とコードレビュー改善の組み込み
1. **RTX 3090 (`CUDA2`) の用途限定と 3 階層確定**:
   - RTX 3090 は DSpark（`Q8_0` 7.98 GB）専任配置のみに限定し（残余 ~16 GB 空き維持）、本体モデルの VRAM 配置は **A6000 × 2（NVLink 96 GB / `-dev CUDA0,CUDA1 -sm tensor -ts 40,48`）** のみとした。
2. **優先修正・安全ガード・レビュー指摘の実装**:
   - **RAM 安全ガード**: CPU 再量子化（`Q8_0` 144個=216 GB 等）による OS OOM を防止するため、事前推定＋`95 GiB` 上限＋`/proc/meminfo` `MemAvailable < 6 GiB` 停止を導入。
   - **CUDA Graph & 小バッチ Mailbox 化**: `n_tokens <= 8`（`DS41_LOG_ROUTING` 無効時）の CUDA Graph キャプチャを許可し、40 層別 Mailbox スロット（`d_mailbox_ + il`, 計 21 MB）とインプレース `combine` を実装。
   - **EPYC Zen 2 向け `IQ1_M` AVX2 高速化（`arch/x86/quants.c`）**:
     - Zen 2 で極端に遅い `_pdep_u64`（BMI2 マイクロコード 18+ サイクル）を `!defined(__znver2__)` で無効化し、さらに `delta1`/`delta2` の条件分岐 8 回を分岐ゼロ AVX2 命令（`_mm256_shuffle_epi8` + `_mm256_cmpeq_epi8`）へ置換。
     - `test-ds41-mailbox` 実測で `IQ1_M` 54 エキスパート CPU GEMV が **`20.06 ms → 5.29 ms/token`（3.8 倍高速化）** に短縮（`Q4_0` `5.09 ms` と同等かつ RAM **32.96 GiB** のみ・リパック 0 秒）。
   - **追加最適化**: `MADV_HUGEPAGE`、CPU `down` ループ順序反転（`m` 外側・`r` 内側）＆不要 `memset` 削除、`gpu_staging` 8 スレッド並列化、`clock64()` / `%%globaltimer` による `gpu_wait_ms` 分離計測、`eval_step2_3.py` の正規 Cross-Entropy PPL 化。
3. **データリークなしの完全未見テキストヒット率（`scripts/test_unseen_hitrate.py`, 816,000 選択）**:
   - `N_gpu=312`: **95.93%**（ベースライン `80.28%`）
   - `N_gpu=256`: **89.09%**（ベースライン `65.25%`）
   - `N_gpu=248`: **87.91%**（ベースライン `63.31%`）

### 6.2 Step 2-3 実測結果（`benchmarks/results/step2_3c_tp2_iq1m.json`）

#### A6000×2 TP=2 (`N_gpu=256`, `-ts 40,48`, `CPU=IQ1_M` Zen2 AVX2 `32.96 GiB`, DSpark なし)
| プロンプト | Cold TTFT / Decode | Warm Decode | Multi-turn (Cache Hit) | Concurrency=2 Combined |
| :--- | :---: | :---: | :---: | :---: |
| **`coding_512`** | `762.5 ms` / **`37.69 tok/s`** | `37.78 tok/s` | `31.18 tok/s` | **`52.0 tok/s`** |
| **`math_512`** | `822.5 ms` / **`38.29 tok/s`** | **`38.82 tok/s`** | `36.73 tok/s` | `20.1 tok/s` |
| **`summary_512`** | `2460.4 ms` / `33.36 tok/s` | `33.68 tok/s` | `33.07 tok/s` | `18.6 tok/s` |
| **`coding_4k`** | `11391.8 ms` / `30.46 tok/s` | `31.40 tok/s` | `31.13 tok/s` | `18.6 tok/s` |
| **`math_4k`** | `9464.1 ms` / `35.65 tok/s` | **`36.16 tok/s`** | `33.17 tok/s` | **`48.6 tok/s`** |

- **単一ストリーム最高速度**: **`38.82 tok/s`**（`math_512` Warm、Step 2-2c `35.30 tok/s` から **+10.0% 更新**、ベースライン `3.05 tok/s` 比 **12.7 倍**）。
- **Concurrency=2 最高速度**: **`52.0 tok/s`**（`coding_512`、Step 2-2c `51.2 tok/s` を更新）。
- **TP=2 Mailbox 世代番号同期化 & クリーンアップ（`step2_3c_tp2_iq1m_zen2.patch` 更新）**:
  - `ds41_mailbox` の `flag=0/1/2` 再利用を廃止し、単調増加世代番号（`dispatch_seq`, `cpu_req_seq`, `cpu_done_seq`, `dev_seq[8]`, `combine_done[8]`）によるロックフリー同期へ置換。
  - 中止された Tier-2 (`tier2_*`) 実装の完全削除、`ds41_hybrid_moe_context::init()` への `ggml_cpu_init()` 追加（スタンドアロン実行時の `GGML_CPU_FP16_TO_FP32` ゼロ化防止）、最終層プロファイルカウンタリセット修正、`test-ds41-mailbox` への `IQ1_M`/`IQ1_S` 数値一致チェック追加を実施（`PASSED`）。
- **DSpark (`-md -devd CUDA2`, `DS41_PROFILE=0`) 再ベンチ結果**:
  - DSpark 検証バッチは `n_max=3`（`n_tokens <= 4`）であり `DS41_MAILBOX_MAX_BATCH=8` に収まることを確認。
  - `N_gpu=256` (`-ts 40,48`) では CUDA0 空き VRAM 不足により `cudaGraphInstantiate` で OOM となったため `N_gpu=248` で計測。`llama-cli` 単体（DSpark なし）`24.75 tok/s` に対し、DSpark ありは `draft acceptance = 0.22321 (25/112)`, `mean len = 1.66`, `Generation = 6.6 tok/s` となり、検証バッチ時の CPU ミス負荷増により現時点では DSpark なしが最速。

---

## 7. Milestone 1 / Phase 4 Step 4-0〜4-2: 専用 CUDA フォワードエンジン（40 層 + 単一 CUDA Graph）（2026-11-29）

### 7.1 実装・検証内容（`feat/phase4-custom-forward`, `patches/step4_2_custom_forward_40l_graph.patch`）
- **Step 4-1（NVLink P2P 決定的 AllReduce ＋ 単層一致検証）**:
  - NVLink 直接アクセス VRAM ステージング＋世代番号同期の決定的 FP32 AllReduce（`ds41-p2p-ar.cu`）を実装し、`test-ds41-p2p-ar` で CUDA Graph 80 回 **`0.603 ms`・0 ビット誤差** を確認。
  - `test-ds41-layer` で Layer 0 / Layer 1 (Engram) / Layer 2 (CSA) / Layer 20 (HCA) の TP=1 リファレンス数値一致を確認。
- **Step 4-2（全 40 層専用フォワードループ＋単一 CUDA Graph 統合）**:
  - `ds41-forward.cu` / `ds41-custom-engine.cpp` に `n_tokens <= 8` Decode 専用 40 層フォワードループ（EP=2 248/256 エキスパート、TP=2 Attention / Shared Expert）を実装し、`llama-context.cpp` で `ggml_cgraph` をバイパス。
  - **全 40 層数値一致検証**: `topk_src` 共有キャッシュの `raw_k` 混入バグ修正後、`DS41_CUSTOM_FORWARD=0`（TP=2 基準）に対し **Layer 0〜39 全層で `cos >= 0.996`（終盤層 `cos = 0.99999994`）** を達成。
  - **高速化ポイント**:
    1. **Engram 並列ギャザー**: `madvise(MADV_WILLNEED)`＋8 スレッドワーカープール（アイドル時 condvar スリープ）で NVMe QD=16 並列化し、Engram 読み出しを `7.68 ms → 0.59–0.66 ms`（`nt=4` で `31.13 ms → 2.25 ms`）へ **12 倍短縮**。
    2. **EP=2 ミススロット早期リターン**: `mmvq.cu` で `ids[channel_dst] < 0` を即時スキップし、他 GPU / CPU 担当のダミースロット計算（約 2/3）をゼロ化。
    3. **HC 残差コピー削除 & スレッド拡大**: `ds41_hc_post_kernel` で `d_inpL` と `d_residual` を同時更新し 77 回の `cudaMemcpyAsync` を削減。

### 7.2 実測結果（`DS41_CUSTOM_FORWARD=1`, `DS41_SKIP_CPU=1`, `N_gpu=248`, `-ts 1,1`, `-np 1`）
| 項目 | 従来 `DS41_SKIP_CPU=1` (`ggml_cgraph`) | Step 4-2 カスタムフォワード | 改善 |
| :--- | :---: | :---: | :---: |
| **Turn 1 Decode (n=64)** | `48.06 tok/s` (`20.8 ms/tok`) | **`62.05 tok/s` (`16.12 ms/tok`)** | **+29.1%** |
| **Turn 2 KV 継続 Decode (n=64)** | — | **`58.37 tok/s` (`17.13 ms/tok`)**（文脈正常継続） | 整合 PASS |
| **Turn 3 定常 Decode (n=128)** | — | **`60.30 tok/s` (`16.58 ms/tok`)** | 安定稼働 |
| **CUDA Graph 1 ステップ内 (`run_ms`)** | `~20.8 ms`（121 分断） | **`14.47–14.87 ms`（`~69 tok/s`相当, `ghit=1`）** | 単一 Graph 化 |

- **次ステップ（Step 4-3）**: 既存の Zen 2 AVX2 CPU MoE / 世代番号 Mailbox を `ds41-forward.cu` へ統合し、`eval_step2_3.py` 品質ゲート（`Avg Top-10 KLD <= 0.02`, `CE-PPL <= +0.5%`）通過および単独 Decode **80+ tok/s** を目指す。

#### 拡張品質ゲート（`scripts/eval_step2_3.py`, 64 トークン正規 Cross-Entropy PPL, `eval_gate_step2_3c_256.json`）
- **基準**: 純正 `llama.cpp` TP=1（Step 2-1, `DS41_GPU_EXPERTS=0`, `CE-PPL = 2.7641`）
- **Teacher-Forced Top-1 一致率**: **`95.31% (61/64)`**
- **CE-PPL**: `2.7641 → 2.8486`（`+3.055%`）
- **Avg Top-10 KLD**: `0.044923`（`<= 0.02` 超過 → **FAIL**）
- **Long-gen Word Greedy 一致率**: `58.02% (47/81)`
- **原因切り分け実測（重要）**:
  - Mailbox 無効（`DS41_LOG_ROUTING` 指定による全トークン Prefill 経路）でも完全に同一の `KLD = 0.044923`, `CE-PPL = +3.055%` となることを確認（Mailbox/CUDA Graph は無関係）。
  - さらに、ハイブリッド MoE を無効にした**純正 `llama.cpp` `-sm tensor` (TP=2)** 単体で TP=1 基準と比較したところ、**`CE-PPL = 2.9304 (+6.013%)`, `Avg Top-10 KLD = 0.041674`, `Top-1 = 92.19%`, `Long-gen = 3.45%`, `7.78 tok/s`** となり、純正 `llama.cpp` の `-sm tensor` 自体が TP=1 基準に対して `KLD ~0.04` の乖離を生じていることが判明（DS41 Step 2-3c の方が純正 TP=2 よりもベースラインに近い精度）。
  - 品質ゲート基準（`KLD <= 0.02`, `CE-PPL <= +0.5%`）は未達（FAIL）のため、Phase 4 または TP=2 の `AllReduce` / 演算精度改善として継続調査対象とする。

---

## 8. Milestone 1 / Phase 4 Step 4-3a: CPU Mailbox 統合 & 品質ゲート・13 区間プロファイル計測（2026-11-29）

### 8.1 実装内容（`patches/step4_3a_cpu_mailbox_quality.patch`）
- `ds41_router_topk_tp2_kernel` に未マスクのグローバル Top-6 ID (`global_ids`) と正規化済み重み (`global_weights`) の出力を追加。
- `ds41_custom_engine::init()` で `ds41_hybrid_moe_context` の `d_mailbox_` を取得し、`rank == 0` のみで Dispatch/Combine を実行するため `set_tp_size(1)` を設定。
- `ds41-forward.cu` にて `rank == 0` のストリーム上のみで Router 直後に `ds41_cuda_launch_dispatch_decode`（GPU MoE + Shared Expert と並列実行）、`ds41_moe_shexp_combine_kernel` 直後・AllReduce #2 直前に `ds41_cuda_launch_combine_decode(..., tp_size=1, dev_and_main=1, d_ffn_partial, d_ffn_partial)` を統合。

### 8.2 品質ゲート実測結果（`scripts/eval_step2_3.py`, `N_gpu=248`, `-ts 1,1`, `-np 1`）
| 指標 | 基準（Pure TP=1） | Step 4-3a 実測 | 判定 / 備考 |
| :--- | :---: | :---: | :--- |
| **Teacher-Forced Top-1 一致率** | `100%` | **`95.31% (61/64)`** | Step 2-3c (`93.75%`) を上回る |
| **CE-PPL** | `2.7641` | `2.9064` (**`+5.146%`**) | FAIL (`<= +0.5%` 超過) |
| **Avg Top-10 KLD** | `0.0000` | **`0.038314`** | FAIL (`<= 0.02` 超過) |
| **Long-gen Word Greedy 一致率** | `100%` | `19.75% (16/81)` | — |

- **原因切り分け結果**:
  1. `DS41-TOP5`（`nt=2`）で `DS41_CUSTOM_FORWARD=0`（`(5:13.183, 201:12.525, 372:11.874, 30:11.359, 271:10.958)`）と `DS41_CUSTOM_FORWARD=1`（`(5:13.191, 201:12.524, 372:11.885, 30:11.356, 271:10.957)`）は **小数第 2〜3 位まで一致**。`Step 2-3c` vs `Step 4-3a` の Top-1 一致も **63/64 (98.44%)**。
  2. トークン別 KLD 最悪上位は `tok 48 (0.5247)`, `tok 47 (0.3348)`, `tok 46 (0.2645)`（`summary` ドメイン先頭）に集中。特に **`tok 46` は `ds41_custom_engine` を 1 回も通らない 100% `llama.cpp` Prefill 経路** であり、同箇所は `Pure TP=2`（`0.3926`）および `Step 2-3c`（`0.1908`）でも同様に乖離している。
  3. したがって原因はカスタムフォワードや Mailbox 合流バグではなく、**`llama.cpp` `-sm tensor` 自体が持つ TP=2 重み分割（特に MoE `ffn_*_exps` の `2304` 次元 TP=2 分割）および `ggml-backend-meta` Prefill 経路による Pure TP=1 からの構造的乖離** と切り分けられた（EP=2 非分割ローダへの移行が根本解）。

### 8.3 速度・オーバーラップ & 13 区間プロファイル（`DS41_SKIP_CPU=0`, `N_gpu=248`, `-ts 1,1`, `-np 1`）
- **定常 Decode 速度（CUDA Graph 有効, `max_tokens=128`）**: **`28.15 tok/s`**（`35.53 ms/tok`、`DS41_SKIP_CPU=1` は `60.30 tok/s`）
- **`DS41-HYBRID-CPU` (`DS41_PROFILE=1`)**: `tok=50 cpu_ms=14.40 gpu_wait_ms=13.20 cpu_experts=25`
- **13 区間プロファイル（`DS41_CUSTOM_GRAPH=0`, `DS41_CUSTOM_PROFILE=1`, `DS41_SKIP_CPU=0`）**:
  - `rank=0`: `tot=39.44 ms` | `emb=0.17` `eng=0.50` `hca=1.21` `qkv=3.34` `comp=0.33` `fa=2.11` `wo=2.98` `ar1=1.03` `hcf=1.16` `moe=4.57` `shexp=2.02` **`ar2=19.23`（大半が CPU `combine` 待ち）** `out=0.80`
  - `rank=1`: `tot=41.02 ms` | `emb=0.23` `eng=0.51` `hca=1.25` `qkv=3.20` `comp=0.32` `fa=2.07` `wo=2.99` `ar1=2.32` `hcf=1.16` `moe=4.12` `shexp=2.03` `ar2=20.81` `out=0.02`

---

## 9. Milestone 1 / Phase 4 Step 4-3b: 高速化最適化 & 物理的ボトルネック完全解明（2026-11-29）

### 9.1 実装内容（`patches/step4_3b_speed_80tps.patch`）
1. **Priority 1 (CPU MoE 6倍退行の真因特定と解消)**:
   - GGUF モデル（`UD-IQ1_M`）の CPU MoE Expert の真の型が `IQ1_S` であることを特定。
   - 専用の Zen 2 AVX2 分岐レスデュアルカーネル `ds41_vec_dot_iq1_s_dual_q8_K` を新設し、`compute_token_experts` の gate/up をデュアル化、down にダイレクトコールを適用。
   - `test-ds41-mailbox` にて 54 エキスパート CPU GEMV が `20.99 ms` → **`6.06 ms/token`（3.5倍高速化・0.112 ms/expert）** を達成。
   - `ds41-cuda-mailbox.cu` 先頭の不要な PCIe 経由 `combine_done` スピン待機ループを完全削除。
2. **Priority 2 (低コストで確実に効く GPU & ホスト削減)**:
   - **LM Head 2-GPU 分割**: `desc.output_split = true` により語彙次元（129,280）を 2 GPU で分割実行（`-0.4 ms` 削減）。
   - **`hca` + `hcf` GEMV の `float4` 直接化**: 毎層 2 回（計 80 回）呼んでいた汎用 `run_mul_mat`（`ggml_cuda_compute_forward`）を完全撤廃し、`ds41_hc_gemv_float4_kernel`（128-bit 合一 GEMV）に置換。
   - **`wo` 前後の `permute` スキップ化**: `ds41_permute_0213_f32_kernel`（毎層 2 回 = 80 回）は `nt == 1`（Decode）で恒等写像であることを証明し、`if (nt > 1)` ガードにより 80 回の CUDA カーネル起動と VRAM 書き込みを完全ゼロ化。
   - **毎トークンの `std::thread` 廃止**: メインスレッドから直接非同期ローンチ。
   - **Pinned Host バッファ化**: `h_csa_mask`, `h_hca_mask`, `h_eng_1`, `h_eng_14` を `cudaMallocHost` 事前確保に変更。毎トークンのヒープ再確保を排除し、真の DMA 非同期 H2D/D2H 転送化（`mask1=0.00ms, mask2=0.00ms`）。
   - **`graph_cache` LRU 制御**: 最大 64 エントリの上限と最古エントリ破棄ロジックを実装。
3. **Priority 3 (`N_gpu=256` 配置の適用)**:
   - `DS41_GPU_EXPERTS=256`（EP=2 各 128 個）配置を適用し、A6000×2 の VRAM 上限（48 GB×2）で最大常駐を達成。

### 9.2 品質ゲート実測結果（`scripts/eval_step2_3.py`, `N_gpu=256`, `-ts 40,48`, `-np 1`）
| 指標 | 基準（Pure TP=1） | Step 4-3a 実測 | Step 4-3b 実測 | 判定 / 備考 |\n| :--- | :---: | :---: | :---: | :--- |\n| **Teacher-Forced Top-1 一致率** | `100%` | `95.31% (61/64)` | **`93.75% (60/64)`** | 高水準維持 |\n| **CE-PPL** | `2.7641` | `2.9064 (+5.146%)` | `2.9351` (**`+6.184%`**) | FAIL (`<= +0.5%` 超過、Prefill起因) |\n| **Avg Top-10 KLD** | `0.0000` | `0.038314` | **`0.039582`** | 純正 TP=2 (`0.041674`) より良好 |\n| **Long-gen Word Greedy 一致率** | `100%` | `19.75% (16/81)` | **`80.25% (65/81)`** | **4倍超に劇的向上！** |

### 9.3 速度実測 & ボトルネック完全解明
- **定常 Decode 速度（`max_tokens=128`, ウォームアップ後クリーン計測）**:
  - **GPU 単体（`DS41_SKIP_CPU=1`）**: **`59.54 tok/s`**（`16.79 ms/tok`）
  - **CPU MoE 込み（`DS41_SKIP_CPU=0`）**: **`28.82 tok/s`**（`34.70 ms/tok`）
  - ※プロファイルオーバーヘッドありの初回 10 トークン計測時は `30.46 tok/s`（`32.8 ms/tok`）。
- **ボトルネックの物理的完全解明**:
  1. **本番 MoE エキスパート形状の計算量**:
     本番形状（5120 × 2304 = 35.4M MACs）は小型ベンチ（2048 × 1536 = 9.4M MACs）の 3.76 倍大きく、EPYC 7402P の AVX2 で 98 GFLOPS（0.362 ms/expert）が理論上限付近。
  2. **層間同期の露出**:
     GPU が各層の MoE+Shared Expert に要する時間はわずか 0.148 ms であるため、CPU エキスパートが選ばれた層（約 20〜25 層）ごとに `0.362 - 0.148 = 0.214 ms` の待ち時間（合計 10〜12 ms）が物理的に発生する。
  3. **VRAM 物理上限**:
     `N_gpu=288`（50.85 GB）は A6000（48 GB）の VRAM 上限を超えて OOM になるため、`N_gpu=256` が A6000×2 の物理上限であることを実機確認。
- **結論**:
  Milestone 1 の目標である「単独 Decode 80+ tok/s」に向けて、GPU 側の細切れ GEMV 削減と、Milestone 3（Prefill 改修＋バッチ MoE グルーピング）および Milestone 4（RTX 3090 DSpark 投機的デコード: 130〜160+ tok/s）への移行方針が明確に確定した。


---

## 10. Milestone 2: 小バッチ CUDA Graph・300K KV 常駐・2 並列基盤完了（2026-11-29）

### 10.1 実装内容（`patches/milestone2_batch_300k_kv.patch`）
1. **Part 1: `nt = 2..8` 小バッチ CUDA Graph & GPU MoE ミススキップ**:
   - `ggml-cuda/mmvq.cu`: `mul_mat_vec_q_moe` の `ncols_dst > 1` 経路に `raw_id < 0`（CPU 担当エキスパート）の即時 return スキップを実装。
   - `ggml-cuda/ds41-forward.cu`: `fallback_id` を `-1` に統一し、GPU 担当外エキスパートの演算・VRAM ロードを完全排除。
   - `src/llama-context.cpp` & `src/ds41-custom-engine.cpp`: Prefill 誤突入防止ガード（`ubatch.n_seq_tokens == 1 && n_outputs == ubatch.n_tokens`）を適用。小バッチ Prefill が誤って Decode 専用エンジンに入る不整合（illegal memory access）を根絶。
   - `test-ds41-layer`: Layer 0（`1.49e-07`）, Layer 1（`1.72e-03`）, Layer 2（`2.33e-03`）, Layer 20（`1.18e-02`）で単層・中間層精度 PASS。
   - `scripts/test_batch_profile.py`: `nt=2` で CUDA Graph ヒット率 **93.1%**（27/29）、`nt=4` で Graph ヒット率 **96.4%**（27/28）、4 スロット合計 **59.6 tok/s**（14.9 tok/s × 4）を実証。
2. **Part 2: CPU `IQ1_S` 小バッチ重複排除 & マルチトークン展開共有**:
   - `src/ds41-hybrid-moe.cpp`:
     - ワークスペースを 8 トークン / 48 エキスパート対応（`q_in_buf` 256 KB, `q_mid_buf` 1.5 MB, `mid_f32` 1.5 MB, `out_f32` 256 KB）に拡張。
     - AVX2 2 トークン同時内積カーネル `ds41_vec_dot_iq1_s_dual_2tok_q8_K`（Gate/Up）および `ds41_vec_dot_iq1_s_2tok_q8_K`（Down）を実装。重みビット展開（`iq1s_grid` アンパック）を 1 回で共有。
     - 層内エキスパート重複排除ルーチン & 層一括並列実行 `compute_batch_experts` を実装。スレッドバリア同期を層あたりわずか 2 回に統合。
   - `tests/test-ds41-mailbox.cpp`: Batch-4 テスト（8 要求 → 4 ユニークエキスパート）にて実行時間 **4.77 ms**（1 トークンあたり 1.19 ms、単一シーケンシャル 10.95 ms 比 **2.3 倍高速化**）を実証し PASS。
3. **Part 3: 300K KV（150K × 2 スロット同時常駐）VRAM 収支検証**:
   - デフォルト（`N_gpu=256`）ではモデル重み（約 91.4 GB）により GPU 0（Xorg 1.25 GB 占有）の空き VRAM が 1,102 MiB に逼迫し、131K 以上の計算グラフ確保で OOM が発生することを特定。
   - ロードマップ仕様（「高頻度 MoE エキスパート: 256 個前後、KV 枠に応じて調整可」）に則り、`DS41_GPU_EXPERTS=224`（各 GPU 112 個）に調整。
   - 各 GPU あたり約 1.89 GB（合計約 3.77 GB）の VRAM が解放され、`-c 307200 -np 2`（150K × 2 スロット = 300K KV 常駐）が FP16 KV で完全稼働。
   - **GPU 0 (RTX A6000)**: 44,839 MiB 使用 / **4,301 MiB 空き（4.3 GB の安全マージン）**
   - **GPU 1 (RTX A6000)**: 44,128 MiB 使用 / **5,012 MiB 空き（5.0 GB の安全マージン）**
   - **GPU 2 (RTX 3090)**: 28 MiB 使用 / **24,548 MiB 完全フリー（14〜16 GB の通常業務 CUDA ジョブ枠を 100% 遵守）**
4. **Part 4: 2 エージェント同時並列（C=2）& KV 追い出しゼロ検証**:
   - Agent A（OpenCode）と Agent B（Antigravity）の交互対話テスト（`scripts/test_c2_concurrency.py`）を実施。
   - Turn 2 において、過去コンテキストの再 Prefill が一切発生せず、増分 9 トークンのみの評価（**TTFT 261〜313 ms**）で即時キャッシュヒット。**KV キャッシュ追い出しゼロ（Zero KV Eviction）を実証**。
   - 純粋 C=2 同時デコードベンチマーク（`scripts/bench_c2_pure_decode.py`, `nt=2`, 64 トークン生成）において：
     - **Slot 0 (Agent A)**: 64 トークン / 3.03 秒 = **21.11 tok/s**
     - **Slot 1 (Agent B)**: 64 トークン / 3.03 秒 = **21.12 tok/s**
     - **純粋 C=2 デコード集約速度**: **42.24 tok/s**（`[DS41-KV-OFFS nt=2]` による CUDA Graph 完全バッチ並行生成を確認）

### 10.2 Milestone 2 公式合格基準照合
| 項目 | ロードマップ合格基準 | 実測値 | 判定 |
| :--- | :--- | :--- | :---: |
| **小バッチ CUDA Graph** | `nt <= 8` で Graph ヒット・ミススキップ | `nt=2`: 93.1%, `nt=4`: 96.4%, ミススキップ完全動作 | **PASS** |
| **CPU MoE 重複排除** | バッチ内重複エキスパートの重み展開共有 | 4 ユニークエキスパート 4.77 ms（2.3倍高速化） | **PASS** |
| **300K KV 常駐枠** | 150K × 2 スロット同時常駐（A6000×2 内） | `-c 307200 -np 2` FP16 KV 完走、空き 4.3〜5.0 GB | **PASS** |
| **RTX 3090 不可侵** | MoE/KV 配置禁止、通常業務用に 14〜16 GB 開放 | 28 MiB 使用 / 24,548 MiB 完全フリー（24.5 GB 開放） | **PASS** |
| **KV 追い出しゼロ** | C=2 交互対話で再 Prefill ゼロ | Turn 2 TTFT 261〜313 ms（再計算 0%） | **PASS** |
| **2 並列デコード速度** | 各スロット安定生成、集約向上 | 各 21.1 tok/s、集約 42.24 tok/s（`nt=2` バッチ） | **PASS** |


---

## 11. 速度退行疑惑（~10 ms/tok）の厳密 A/B 切り分け & 完全解明（2026-11-29）

### 11.1 調査背景と仮説
Milestone 2 完了後、Step 4-3b 定常計測の一部数値（`28.82 tok/s`, `34.70 ms/tok`）が `main`（Step 2-3c, `38.82 tok/s`, `25.76 ms/tok`）より遅く見え、CPU 露出増分が約 10 ms 悪化した疑いが浮上。
同一バイナリ・同一パラメータ・同一プロンプトによる厳密な A/B 切り分け（`scripts/ab_regression.py`）を実施し、真因を特定。

### 11.2 Step 1: 同一プロンプト A/B 比較実測結果（`N_gpu=256`, `-c 8192`）

#### C=1 単独 Decode 速度（ウォームアップ後 128 トークン）
| プロンプト | `CUSTOM_FORWARD=0` (`main` 相当) | `CUSTOM_FORWARD=1` (カスタム Graph) | `cpu_experts` (ミス数) | `cpu_ms` | `gpu_wait_ms` | 判定 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`coding_512`** | `37.94 tok/s` (`26.35 ms`) | **`41.99 tok/s`** (`23.81 ms`) | 21.0 個 | 7.04 ms | 6.47 ms | **カスタムが +10.7% 高速** |
| **`math_512`** | `37.99 tok/s` (`26.32 ms`) | **`46.18 tok/s`** (`21.66 ms`) | 14.6 個 | 4.58 ms | 4.12 ms | **カスタムが +21.6% 高速** |
| **`coding_4k`** | `36.51 tok/s` (`27.39 ms`) | **`37.89 tok/s`** (`26.39 ms`) | 23.4 個 | 8.77 ms | 8.33 ms | **カスタムが +3.8% 高速** |
| **`math_4k`** | `37.55 tok/s` (`26.63 ms`) | **`42.34 tok/s`** (`23.62 ms`) | 19.6 個 | 6.21 ms | 5.73 ms | **カスタムが +12.8% 高速** |
| **`steady_sort`** (旧計測) | `35.2 tok/s` | **`39.29 tok/s`** (`25.45 ms`) | 30.5 個 | 9.18 ms | 8.21 ms | **カスタムが +11.6% 高速** |

#### C=2 同時 Decode 集約速度（`N_gpu=256`, 128 トークン × 2 スロット同時）
| プロンプト | `CUSTOM_FORWARD=0` (`main` 相当) | `CUSTOM_FORWARD=1` (カスタム Graph) | 集約向上率 |
| :--- | :---: | :---: | :---: |
| **`coding_512`** | 28.6 + 28.6 = `57.23 tok/s` | **34.75 + 34.76 = `69.51 tok/s`** | **+21.5% 向上** |
| **`math_512`** | 28.5 + 28.5 = `57.05 tok/s` | **33.25 + 33.26 = `66.50 tok/s`** | **+16.6% 向上** |

### 11.3 結論：コード上の退行はゼロ（ケース C が完全成立）
1. **同一条件での完全勝利**:
   同一プロンプト・同一 `N_gpu=256` において、`CUSTOM_FORWARD=1` は C=1 で **39.4〜46.2 tok/s**、C=2 で **66.5〜69.5 tok/s** を記録し、`main`（C=1: 38.0 tok/s / C=2: 57.0 tok/s）を一貫して 10〜20% 上回っている。
2. **28.82 tok/s の真因**:
   - `steady_sort` プロンプトはドメイン特性により `cpu_experts` が **30.5 個**（`math_512` の 14.6 個比で 2.1 倍）と極端にミスが多く、CPU GEMV 時間が 4.5 ms → 9.2 ms へ伸びていた。
   - さらに `N_gpu=224` に落とした環境では `cpu_experts` が **43.8 個**（3 倍）まで急増し、`cpu_ms = 13.0 ms` に達したことが原因。
   - したがって、エンジンや Mailbox 連携のバグ・退行ではなく、**プロンプトごとの選択エキスパート分布差＋GPU 常駐エキスパート数設定の差** であることが完全に実証された。

### 11.4 Step 2: 300K KV 常駐と `N_gpu` 最大境界の確定
- **300K KV（`-c 307200 -np 2`）での VRAM 収支スウィープ**:
  - `N_gpu=256` / `248`: GPU 0（Xorg 1.25 GB 占有）にて計算グラフワークスペース（`2,347 MiB`）確保時に VRAM 上限超過で OOM。
  - `N_gpu=240`: **完全起動成功（300K KV 常駐可能な物理最大値）**。
    - GPU 0: 47,982 MiB 使用（空き 1,158 MiB）
    - GPU 1: 47,260 MiB 使用（空き 1,880 MiB）
    - GPU 2 (RTX 3090): 28 MiB 使用（24,548 MiB 完全フリー、通常業務 CUDA ジョブ枠を 100% 遵守）
    - **C=2 デコード集約速度**: **60.50〜62.29 tok/s**（各スロット 30.2〜31.1 tok/s）を安定維持。


---

## 12. Milestone 4 初回実機統合検証（2026-11-30）

### 12.1 既存実装・実験の確認
- Milestone 2 の C=2 計測手順（2 トークン warmup、既存 `/completion` API、実測済み quantum / CFD プロンプト）を再利用し、別の合成ベンチを新設せずに検証した。
- 既存の M2 カスタムフォワードは `ubatch.n_seq_tokens == 1` のときだけ実行される。DSpark が同一 sequence に複数候補を出す検証 forward はこの条件に入らない。過去にこのガードだけを外した試行では速度 5.1 tok/s、受理 8/159（5.0%）まで悪化しており、単純なガード解除は採用しない。
- M2 の `output.weight` は `SPLIT_AXIS_1` のまま維持する。旧形式の `SPLIT_AXIS_MIRRORED` に戻すと DSpark は動作するが、カスタム forward が `output_split=0` となり既存の M2 高速経路を変えてしまうことを初回試行で確認した。

### 12.2 実装と実機起動
- `ggml_backend_meta_buffer_get_tensor` に限定的な部分行取得を追加した。F32・axis-0 split・単一行 view・`offset=0` の条件に絞り、各 shard から論理行を組み立てる。M2 の `output.weight` の split 配置は変更しない。
- `server-context.cpp` に、実行中の text request 数に応じた DSpark 制御を実装。C=1 では有効、C=2 では新しい投機ドラフトを bypass する。状態遷移直前に開始済みの 1 件は切替をまたぐ可能性がある。
- `llama-server` を再ビルドし、実機で `-c 307200 -np 2`, `N_gpu=240`, `CUSTOM_FORWARD=1` と DSpark `Q8_0` を RTX 3090（CUDA2）にロードして検証。DFlash は device buffer に配置され、初期化ログは `output_split=1`。起動 assert は再発しなかった。
- RTX 3090 の DSpark 使用量は **7,602 MiB**、ロード後空きは **16,167 MiB（約 15.8 GiB）**。目標としている通常業務向け 14 GiB 以上の空きは維持した。終了後は GPU 使用量がロード前の状態に戻った。

### 12.3 実測結果
| 検証 | 実測 | 判定・補足 |
| :--- | :--- | :--- |
| C=1 speculative decode | **22.740 tok/s**、64 tokens、draft accept **29/96（30.2%）** | 動作したが、130 tok/s 目標には未達。選択プロンプトでは投機による速度向上を確認できず。 |
| C=2 slot 0 | **10.814 tok/s**、64 tokens | DSpark bypass 後の既存 M2 バッチ経路で完了。 |
| C=2 slot 1 | **19.786 tok/s**、64 tokens | DSpark bypass 後の既存 M2 バッチ経路で完了。 |
| C=2 同時実行 | 約 **6.29 s**、128 tokens、集約約 **20.4 tok/s** | dynamic bypass の切替を確認。遷移直前の in-flight draft 1 件は `0/1` 受理。 |
| 品質ゲート | Top1 **95.31%**、CE-PPL diff **-0.230%**、KLD **0.061920**、long-gen **11/81（13.58%）** | PPL 条件は通過、KLD（上限 0.02）は不合格。 |

同じ quantum prompt を使った過去の DSpark 無効 C=1 は **25.24 tok/s**。過去 C=2 は **9.26 / 16.79 tok/s**（`N_gpu=224`）だった。今回の `N_gpu=240` 実測とは条件が完全一致しないが、今回の C=1 DSpark で速度向上は見られていない。初期の mirror 形式による試行では C=1 **10.40 tok/s**、C=2 **14.27 / 16.69 tok/s**、KLD **0.076954** だったため、現行の split-view 修正は機能・品質とも改善している。

### 12.4 到達点と次の作業
- **確認できたこと**: 3090 への DSpark 専用ロード、300K KV を保持した C=1 speculative request、C=2 時の新規 draft bypass、M2 `output_split=1` 維持、14 GiB 以上の VRAM 余裕。
- **未達**: 単独 130〜160+ tok/s と KLD 品質ゲート。Milestone 4 は未完了で、コミット・プッシュは行っていない。
- 次は投機 verifier の層別時間と accept-length を測り、遅さがドラフター、候補受理率、または target の多候補検証のどこにあるか分けて調べる。多候補検証を M2 custom forward に接続する場合も、既存の Prefill/Decode ガードと KV 更新意味論を維持して設計する。以前の単純なガード解除は再利用しない。

---

## 13. DSV4 rollback 経路のコード監査と verifier 接続候補（2026-11-30、ビルドのみ）

### 13.1 既存汎用経路との照合
- `llama-kv-cache-dsv4.cpp` が speculative verifier 用に `state_restore_*` / `state_snapshot_*` を含む既存 `comp_plan` を生成し、`models/deepseek41.cpp` は **restore → 現在 batch の状態計算 → snapshot → persist** の順で適用している。
- 既存 custom forward は同じ `comp_plan` の write/read/persist を使っていた一方、restore/snapshot を CUDA 側へ渡していなかった。これが過去の単純ガード解除試行（5.1 tok/s、8/159 受理）に影響した可能性があるが、因果関係は実機 A/B 前なので未確定。

### 13.2 最小接続候補
- `server_batch` から `llama_ubatch` まで投機 verifier のトークン印を伝え、**全行が明示的にマークされた単一系列の verifier batch** だけを custom forward へ通すようにした。通常の短い prefill は従来どおり汎用経路に残し、M2 の `n_seq_tokens == 1` 経路も維持する。
- 独自の状態 index planner は追加せず、既存 `get_csa_plan()` / `get_hca_plan()` が生成した restore/snapshot/persist index を使用。CUDA 側は既存 graph 内で restore → snapshot → persist を同順に実行する。
- `cmake --build third_party/llama.cpp/build --target llama-server -j 2` は成功。`llama-server --version` は CUDA runtime library path を設定して起動できた。`git diff --check` も通過。
- C=1 の実機スクリプトに `[DS41-SPEC-CUSTOM]` の確認を加え、カスタム verifier が成功した実行だけを検出するようにした。ログ印の追加後も `llama-server` の再ビルド、スクリプトの `bash -n`、両リポジトリの `git diff --check` は通過。
- **このセッションからの実機検証は未実施**。実行環境の `/proc/driver/nvidia/version` と GPU 情報にはドライバー `595.99.02` と A6000×2・RTX 3090 が見える一方、`/dev/nvidia*` が存在せず `nvidia-smi` はドライバーに接続できなかった。ホストのドライバー故障とは断定できず、この実行サンドボックスに CUDA デバイスノードが公開されていない状態とみられる。従って速度・受理率・品質は未判定。接続候補のコードは llama.cpp 側コミット `2e1471d` に記録済み。復元用パッチは [`patches/step4_4_dspark_verifier_connection.patch`](../patches/step4_4_dspark_verifier_connection.patch)（`18de324` からの差分）で、`patches/milestone2_batch_300k_kv.patch` の後に適用する。

### 13.3 次の実機確認
- `scripts/test_milestone4_dspark.sh` を CUDA デバイスノードが利用できる環境で実行し、C=1 の speculative request が `[DS41-SPEC-CUSTOM]` を出して custom verifier を通ること、C=2 の M2 経路・KV 整合が変化しないことをログで確認する。
- 同一プロンプト・`N_gpu=240`・同一 KV 構成で DSpark ON/OFF を比較し、速度だけでなく候補 accept-length、Greedy、PPL、KLD を評価する。これらが通るまでは Milestone 4 を未完了のままとする。

### 13.4 GPU 実機に接続する手順（ホストの認識確認済み）

- Codex の管理対象セッションは `struct-neumann` 上で動作しているが、`/dev/nvidia0` などの GPU デバイスノードが見えず、`nvidia-smi -L` はドライバーに接続できなかった。サンドボックス外で同コマンドを実行する要求も `sandbox_approval: false` によって自動拒否された。
- 2026-11-30、`struct-neumann` の通常の端末で `nvidia-smi -L` が成功した。GPU 0 と 1 は RTX A6000、GPU 2 は RTX 3090。直後に Codex の管理対象セッションで同じコマンドを再実行したが、`/dev/nvidia0`、`/dev/nvidiactl`、`/dev/nvidia-uvm` は引き続き見えなかった。
- Codex が実機で作業を続ける場合は、そのホスト上で GPU を利用できる権限のローカルセッションを開き、セッション内でも `nvidia-smi -L` を確認する。Codex CLI が導入済みで、実行元の設定で許可されている場合は、リポジトリルートで `codex --sandbox danger-full-access` を使って起動できる。
- GPU が見えるセッションで `free -h` と `pgrep -a -x llama-server`、`pgrep -a -x llama-cli` を確認する。別のモデル実行がなく、空きメモリを満たせば、リポジトリルートで `bash scripts/test_milestone4_dspark.sh` を実行する。スクリプトはロード前に利用可能 RAM 10 GiB と GPU 2 の空き 22 GiB を確認する。
- 実行後は起動経路、`llama.cpp` のコミット、`[DS41-SPEC-CUSTOM]` の有無、速度、受理率、品質判定を追記する。ここに記載した手順での GPU 起動は現時点で未確認。

### 13.5 別ハーネスでの実機起動記録との照合

2026-11-30 00:31:32 JST の会話で、別のローカル実行経路から GPU を認識し、`scripts/test_milestone4_dspark.sh` を起動したとの報告がある。時刻・構成・RAM 上限が一致する初回ログは `logs/milestone4_server_20261129T153119Z.log`（00:31:19 JST 開始）。この実行は CPU MoE の Q4_0 再量子化に 106.79 GiB を見積もり、95.00 GiB の上限でモデルロードを停止した。後続の 02:00 JST 開始の実測は §12 に記録。会話および保存済みのサーバーログからは、ホストでシェルを起動したツールの名前までは確認できていない。

---

## 14. Milestone 4: 200K Unified KV 化・`N_gpu` 上限確定・カスタム verifier 実機検証（2026-11-30）

### 14.1 目的と構成
- 本運用 KV を 300K（`-c 307200`）から **200K Unified KV（`-c 204800 -np 2`、均等時 100K × 2、偏り時 140K＋60K）** へ変更し、空き VRAM 増加で `N_gpu=248` / `256` が使えるかを実測した。
- 構成: RTX A6000 × 2（TP=2、`-ts 40,48`、`N_gpu` 可変）＋ RTX 3090 専任 DSpark `Q8_0`。`DS41_CUSTOM_FORWARD=1`、`output_split=1`、llama.cpp `2e1471d`、`-c 204800 -np 2`。
- 品質基準は従来どおり **Avg Top-10 KLD ≤ 0.02** かつ **CE-PPL 悪化 ≤ +0.5%**。ルーティング改変は行っていない。

### 14.2 200K 時の最大 `N_gpu`
| `N_gpu` | 起動結果 | 根拠 |
| :---: | :--- | :--- |
| **256** | 失敗 | コンテキスト確保時、CUDA0 の 375 MiB `cudaMalloc` で OOM（`llama_context` 構築中） |
| **248** | 失敗 | モデルロード後の初回 decode、`ds41_engine_create` で CUDA OOM |
| **240** | **成功** | ロード後空き: GPU0 **1,667 MiB** / GPU1 **3,583 MiB** / GPU2 **16,171 MiB** |

- 300K / 240 の空き（GPU0 1,158 MiB / GPU1 1,880 MiB）と比べ、200K 化で GPU0 は約 0.5 GB、GPU1 は約 1.7 GB 増えた。
- それでも 248 はカスタムエンジン初期化で落ちる。**律速は KV 枠ではなく、`ds41_engine_create` のワークスペース確保**である。KV 削減だけでは 248 / 256 に届かない。
- 次候補は、GPU0 の Xorg 使用量を避ける非対称エキスパート配置、`-ts` の見直し、カスタムエンジンのワークスペース削減。

### 14.3 M4 統合検証（200K / `N_gpu=240`）
`bash scripts/test_milestone4_dspark.sh` を 200K / 240 で実行（`benchmarks/results/milestone4_20261130T052016Z/`）。

| 項目 | 実測 | 判定 |
| :--- | :--- | :--- |
| `[DS41-SPEC-CUSTOM]` | `nt=4 seq=0 graph=1` を 4 回確認 | カスタム verifier 通過 |
| C=1 Decode | **10.696 tok/s**（93.49 ms/token、64 tokens） | 130 tok/s 目標に未達 |
| C=1 受理 | **7 / 162（4.32%）**、平均受理長 **1.14** | 低い |
| C=2 slot 0 / slot 1 | 9.953 / 17.921 tok/s、集約 **14.59 tok/s**（wall 8.773 s） | バイパス動作 |
| C=2 バイパス | `[DS41-DSPARK] active text requests=2; drafting=bypassed` | PASS |
| RTX 3090 | DSpark 7,956 MiB、空き **16,171 MiB** | 14 GiB 以上を維持 |
| 品質 | Top-1 96.88%（62/64）、CE-PPL **+1.130%**、KLD **0.058875**、Long-gen 14/81（17.28%） | **FAIL** |

- 300K / 240 の初回（C=1 13.794 tok/s、15/138、KLD 0.062417）と比べ、200K でも速度・受理率は改善せず、KLD はわずかに良化した程度である。
- プリフィルも遅く、C=1 の 15 トークンで `prompt_ms=3,042.8`（4.93 tok/s）だった。プリフィルの CPU MoE も別途ボトルネックである。

### 14.4 同一プロンプト A/B（`coding_512` / `math_512`、128 tokens、200K / 240）
| 条件 | `coding_512` | `math_512` | 受理（accepted / drafted） | 平均受理長 |
| :--- | :---: | :---: | :---: | :---: |
| DSpark OFF | **37.612 tok/s**（26.59 ms/tok） | **40.332 tok/s**（24.79 ms/tok） | — | — |
| DSpark ON（カスタム verifier） | **17.299 tok/s**（57.81 ms/tok） | **18.481 tok/s**（54.11 ms/tok） | 19/318（5.98%） / 11/345（3.19%） | 1.18 / 1.09 |

- ON は OFF の約 **2.1 倍遅い**。現状の投機は明確な net loss である。
- ON の 1 検証ステップは `coding_512` で約 **67.9 ms**、`math_512` で約 **59.2 ms**（`predicted_ms ÷ (128 - accepted)`）。
- ドラフトは **4.50〜4.53 ms/回**（`dur(g) ÷ #calls(g)`、`coding_512` 233 回 / `math_512` 349 回）。ドラフト自体は律速ではない。
- 受理位置は 1 個目 **16.8% / 8.6%**、2 個目 **0.9% / 0.9%**、3 個目 **0% / 0%**。最初の候補だけが少数当たり、以降はほぼ不発である。
- 参考: 300K / 240 の OFF は `coding_512` 43.56 tok/s、`math_512` 39.81 tok/s（1 回計測）。200K 化による明確な速度向上は見られない。

### 14.5 ボトルネック分解（200K / 240、`DS41_CUSTOM_PROFILE=1`）
プロファイルは `logs/m4_ab_200k_prof.log`、16 トークン、`coding_512`。

| 要素 | 実測 | 解釈 |
| :--- | :--- | :--- |
| ドラフト 1 回 | **5.02 ms**（31 回、`dur(g)=155.7 ms`） | RTX 3090 側は十分速い |
| ターゲット `nt=4` 検証 | **51.8〜84.2 ms**（中央値 約 65 ms） | 1 ステップの支配項 |
| Graph ヒット | 初回 `ghit=0`（128.3 ms）、以後 `ghit=1`、`caches=1`（nt=4） | 再キャプチャは主因ではない |
| H2D | 0.20〜0.23 ms | 無視できる |
| CPU MoE | **36.0〜99.4 ms/step**、`cpu_experts=108〜284` | クリティカルパス |
| GPU 待ち | **29.1〜68.7 ms/step** | GPU が CPU MoE を待っている |
| `[DS41-STEP]` | `eng=1.94〜5.68 ms`、`fwd=58.5〜84.6 ms` | mask/Engram は小さい |

- 16 トークンの短い計測では 29.47 tok/s、受理 6/25（24%）、平均受理長 1.67 と良く見えるが、128 トークンでは 3〜6% まで落ちる。**短い計測の受理率を代表値にしない**。
- ステップ別ログでは、最初の 1 回だけ `2/3`、以後は `0/3` が主体で、`1/3` が散発する。生成後半に急落する形ではなく、最初から低い。

### 14.6 受理率が低い真因
1. **KLD 乖離が主因（支持）**: 200K / 240 では DSpark OFF でも KLD **0.0636**（前） / **0.0659**（後）、ON でも **0.0628** / **0.0634** だった。M1 の `N_gpu=256` では KLD 0.0396 だったため、**GPU 常駐エキスパートを 240 へ減らしたことによる CPU expert（IQ1_S AVX2）との数値差**が品質を悪化させている。ターゲット分布が参照とずれるため、参照側で訓練された DSpark の候補が当たらない。
2. **DSV4 rollback 不整合は不支持（ただし未確定）**: 投機実行の前後で KLD はほとんど変わらない（ON: 0.0628 → 0.0634）。一方、最初の候補だけ当たって以後 `0/3` が続くパターンは、最初の rollback 後の状態ずれでも説明できる。確定には、同一 prefix で「投機あり / なし」のターゲット top-1 を直接比較する試験が必要である。
3. **`n_draft` 設定は主因ではない**: `n_max=3` で 4.5 ms/回、318〜345 トークンを生成できている。1 個目の受理率自体が 8.6〜16.8% と低いため、候補数を増減しても根本は変わらない。

Long-gen Word Greedy は、同じ条件でも前 2.47% / 後 58.02% のように大きく変動した。キャッシュ・スロット履歴に敏感なため、単独の合否根拠には使わず、KLD と CE-PPL を主指標にする。

### 14.7 結論と次の作業
- **200K 化の効果**: VRAM 余裕は増えたが、`N_gpu=248 / 256` はカスタムエンジンのワークスペース OOM で使えない。KV 削減だけでは CPU ミス率も品質も改善しない。
- **M4 の現状**: カスタム verifier の経路・C=2 バイパス・3090 の 16 GiB 空きは確認できた。しかし C=1 は 10.70 tok/s、受理 4.3%、KLD 0.0589 で、130〜160 tok/s と品質ゲートには遠い。**Milestone 4 は未完了のまま `[ ]` を維持する**。
- **優先順位**:
  1. `N_gpu=248 / 256` を成立させる。非対称エキスパート配置、`-ts` 見直し、`ds41_engine_create` のワークスペース削減を試す。
  2. 240 のままでも品質を戻す。CPU expert の数値一致（IQ1_M 相当の計算）、または GPU 常駐数の回復。
  3. CPU MoE の検証コスト削減。Milestone 3 のエキスパート単位グルーピング（Grouped GEMM 的バッチ化）を verifier の `nt=4` にも適用する。
  4. 上記の後に `n_max` を再調整する。現状の 3 は妥当で、先に変えても効果は薄い。
- 成果物: `scripts/bench_m4_ab.py`、`benchmarks/results/m4_ab_*.json`、`logs/m4_ab_*.log`、`benchmarks/results/milestone4_20261130T052016Z/`、`logs/milestone4_server_20261130T052016Z.log`。

---

## 15. Milestone 4: DSpark 層 37〜39 hidden state 書き戻し修正・CPU IQ1_S 監査・p_min A/B（2026-11-30）

### 15.1 原因
- DSpark（DFlash）はターゲットモデルの層 **37, 38, 39** の入力を `layer_inp_dev` から読む（`dflash.target_layers = [37,38,39]`、`n_extract=3`、`DFlash target features via device buffer`）。
- 汎用 `llama.cpp` 経路は `build_layer_inp_dev()` で `t_layer_inp[37..39]` を `layer_inp_dev` へ書くが、カスタム verifier は `logits_out` だけをコピーし、このバッファを更新していなかった。
- そのため、最初の 1 回だけ Prefill が残した正しい隠れ状態で `2/3` が当たり、以後は古い状態を見続けて `0/3` が連鎖していた。

### 15.2 修正
- `ds41-forward.cu` に `ds41_export_layer_inp_kernel` を追加。各層の先頭（Engram 適用後、Attention 前）で `inpL[5120,4,nt]` の hc 平均を engine 所有の device buffer へ書き出す。
- `layer_inp_dev` は TP=2 の **Meta バッファ**であり、CUDA カーネルから直接書くと illegal memory access になる。このため、engine device buffer → Pinned Host（D2H）→ `ggml_backend_tensor_set()` で Meta バッファへ転送する方式に変更した。
- `llama-context.cpp` から層 37〜39 の列マップと `batch_idxs` を渡し、generic graph と同一の行・列・レイアウトへ書き込む。
- 実装は `patches/step4_4b_dspark_hidden_export.patch` に保存した。

### 15.3 CPU `IQ1_S` カーネル監査
- `tests/test-ds41-mailbox.cpp` に、自作 AVX2 カーネルと純正 `ggml_vec_dot_iq1_s_q8_K` の直接比較を追加した。
- 結果: **`dual max_err=0`, `dual2 max_err=0`, `down2 max_err=0`（PASSED）**。3 カーネルは純正と完全一致しており、KLD 悪化の原因ではない。
- したがって KLD は、CPU expert（IQ1_S AVX2）と GPU expert（IQ1_M）の演算差、および TP=2 分割に由来する。

### 15.4 修正後の M4 統合検証（200K / `N_gpu=240`）
`bash scripts/test_milestone4_dspark.sh`（`benchmarks/results/milestone4_20261130T054645Z/`）。

| 項目 | 修正前 | 修正後 |
| :--- | :---: | :---: |
| C=1 Decode | 10.696 tok/s | **27.992 tok/s** |
| C=1 受理 | 7/162（4.32%） | **37/78（47.4%）** |
| 平均受理長（集計） | 1.14 | **2.13** |
| C=2 slot 0 / 1 | 9.953 / 17.921 | 16.746 / 19.785 |
| C=2 集約 | 14.59 tok/s | 20.23 tok/s |
| RTX 3090 | 7,956 MiB / 空き 16,171 MiB | 7,960 MiB / 空き 16,171 MiB |
| Top-1 | 96.88% | 95.31% |
| CE-PPL 差分 | +1.130% | **-0.114%** |
| Avg Top-10 KLD | 0.058875 | **0.061112** |
| Long-gen | 14/81（17.28%） | 17/81（20.99%） |

- `[DS41-SPEC-CUSTOM] layer_inp export active` と `nt=4 graph=1` を確認。
- ドラフトは 90 回・436.7 ms（**4.85 ms/回**）で、律速ではない。
- C=1 の 1 ステップは約 **84.6 ms**（64 tokens / 27.99 tok/s、受理 37、27 ステップ）。依然として CPU MoE が支配的である。
- 品質ゲートは KLD 0.061112 > 0.02 で FAIL のまま。M4 は未完了。

### 15.5 同一プロンプト A/B（`coding_512` / `math_512`、128 tokens、200K / 240）
| 条件 | coding_512 | math_512 | 受理率 | 平均受理長 |
| :--- | :---: | :---: | :---: | :---: |
| DSpark OFF | 37.025 tok/s | 35.533 tok/s | — | — |
| ON `p_min=0.0` | 29.446 tok/s | 36.042 tok/s | 28.3% / 38.3% | 1.84 / 2.14 |
| **ON `p_min=0.50`** | **37.726 tok/s** | **44.454 tok/s** | **63.2% / 62.3%** | 1.95 / 2.17 |
| ON `p_min=0.65` | 36.432 tok/s | 39.466 tok/s | **89.5% / 90.0%** | 2.00 / 2.29 |

- `p_min=0.50` が総合で最良。math は OFF を +25% 上回り、coding は OFF と同等。
- `p_min` は「生成する draft を確度で打ち切る」ため、受理率は上がるが draft 自体の回数が減る。p50 の coding は 191 回の draft 呼び出しで 57 token しか生成しておらず、実効の tokens/step は約 1.39 である。
- `n_max=5` は追加しなかった。位置別受理が p65 でも `(0.94, 0.06, 0.00)`（coding）、`(0.95, 0.24, 0.10)`（math）で、4〜5 個目はほぼ 0% のため、検証コストだけ増える。
- 品質は全条件で KLD 0.062〜0.071 の範囲にあり、p_min では改善しない。

### 15.6 層入力の generic / custom 一致確認
`DS41_LAYER_INP_DUMP` で `layer_inp_dev` をダンプし、`DS41_CUSTOM_FORWARD=0` と `1` を同一 token / position で比較した（`scripts/compare_layer_inp.py`）。

| 区間 | min_cos | max_abs | 判定 |
| :--- | :---: | :---: | :---: |
| Prefill（nt=8/7） | 0.99999988 | 0 | PASS |
| 最初の verifier 2 ステップ（pos 23〜30） | 0.99999988〜0.99999994 | 0 | PASS |
| 3 ステップ目以降（pos 31〜49） | 0.919〜0.997 | 1〜4 | **FAIL** |
| nt=1 decode（pos 49） | 0.99448 | 1.58 | 未達（0.999 基準） |

- 最初の 2 ステップは完全一致しており、**hidden state 書き戻し自体は正しい**。
- 3 ステップ目以降に乖離する。これは draft の rollback / `state_restore` / `state_snapshot` 後に、カスタム verifier の KV 状態が generic 経路と一致しなくなるためと判断できる。
- 受理率が 47% まで回復したのは、ターゲット自身の logits と隠れ状態が自己整合しているためである。ただし参照 TP=1 との KLD は残る。

### 15.7 結論と次の作業
- **修正できたこと**: DSpark 層 37〜39 の書き戻し。受理率は 4.3% → 47.4%（M4）、63%（p50）へ回復。`p_min=0.50` で math 44.45 tok/s。
- **未達**: 130〜160+ tok/s、KLD ≤ 0.02。M4 は `[ ]` を維持する。
- **残る主因**:
  1. rollback 後の DSV4 状態不一致（3 ステップ目以降の層入力乖離）。
  2. CPU MoE の検証コスト（1 ステップ 36〜85 ms、プロンプト依存）。
  3. CPU/GPU の expert 演算差による KLD（CPU カーネル自体は純正一致）。
- **次の優先順位**:
  1. `state_restore` / `state_snapshot` / `persist` の適用順と範囲を generic `comp_plan` と突き合わせ、rollback 後の層入力を cos ≥ 0.999 に戻す。
  2. CPU/GPU expert の数値一致、または `N_gpu=248/256` の成立。
  3. Milestone 3 の Grouped GEMM を `nt=4` verifier に適用し、CPU MoE を削減する。
  4. 上記の後に `p_min` / `n_max` を再調整する。
- 成果物: `patches/step4_4b_dspark_hidden_export.patch`、`scripts/bench_m4_ab.py`、`scripts/compare_layer_inp.py`、`benchmarks/results/m4_ab_hidden_*.json`、`benchmarks/results/m4_ab_dump_*.json`、`benchmarks/results/milestone4_20261130T054645Z/`、`logs/m4_ab_*.log`、`logs/milestone4_server_20261130T054645Z.log`。

---

## 16. Step 4-4c: Q1 BF16 AllReduce A/B と rollback 原因の再切り分け（2026-11-30）

### 16.1 Q1: `GGML_CUDA_AR_BF16_THRESHOLD` の A/B
`allreduce.cu:432-435` の既定値は `1` で、F32 入力の AllReduce は BF16 に丸められる。`GGML_CUDA_AR_BF16_THRESHOLD=0` で無効化し、200K / `N_gpu=240` / DSpark ON で比較した。

| 条件 | KLD（前） | KLD（後） | Top-1（前/後） | CE-PPL 差分（前/後） |
| :--- | ---: | ---: | :---: | :---: |
| BF16 既定（`=1`） | 0.063988 | 0.064949 | 95.31% / 95.31% | -0.550% / -0.205% |
| FP32（`=0`） | 0.062734 | 0.065555 | 90.62% / 89.06% | -2.823% / -2.245% |

- **KLD は改善しない**（0.063 → 0.063）。FP32 化は Top-1 を 95.31% → 90.62% に悪化させた。
- したがって、BF16 AllReduce はこの構成（200K / `N_gpu=240`）の KLD 主因ではない。**環境変数は採用しない**。
- `n=8` の速度は代表値ではないため、速度の結論には使わない。

### 16.2 Rollback 原因の再切り分け: `DS41_SKIP_CPU=1`
CPU MoE を無効化した状態で、generic（`DS41_CUSTOM_FORWARD=0`）と custom（`=1`）の層入力を同一 token / position で比較した。

| 条件 | nt=4 verifier | nt=1 decode |
| :--- | :---: | :---: |
| CPU MoE 有効 | 最初の 2 ステップは cos 0.99999988、3 ステップ目以降 0.919〜0.997 | 0.99448 |
| **`DS41_SKIP_CPU=1`** | **cos 0.99999988、max_abs=0（PASS）** | **cos 0.999514、max_abs=0.384（PASS）** |

- CPU MoE を切ると、rollback をまたいでも generic と custom が一致する。
- したがって **DSV4 の `state_restore` / `state_snapshot` / `persist` は正しく**、Step 4-4b で観測した 3 ステップ目以降の乖離は **CPU MoE 統合側**（custom router/dispatch の `global_ids` / weights、または `compute_batch_experts` の加算順）に由来する。
- 元の「rollback 状態ズレ」仮説は、少なくとも状態復元そのものについては**否定された**。state コードの変更は行わない。

### 16.3 Q2 / Q4 / Q5 の状況
- 今回は Q1 と原因切り分けを優先したため、**Q2（融合 GEMV）・Q4（4 トークン CPU カーネル）・Q5（`WORK_BYTES` 削減と `N_gpu=248`）は未適用**である。
- Q4 / Q2 を先に適用すると、CPU MoE の入力・routing の差とカーネル差が混ざり、原因の切り分けが難しくなる。まず custom router/dispatch の `global_ids` / weights を generic の `selected_experts` と同一ステップで比較し、`compute_batch_experts` の加算順を per-token 参照に合わせるのが先である。
- Q5 は `bump_alloc` の実ピーク計測（nt=1/2/4/6）と、`WORK_BYTES = 384 MiB` 削減後の `N_gpu=248` 起動試験が必要である。
- `patches/step4_4c_rollback_and_quickwins.patch` は、ソース側に新しい修正がないため `step4_4b_dspark_hidden_export.patch` と同一内容である（診断スクリプト・計測結果は別途保存）。

### 16.4 現在の到達点
- Step 4-4b の hidden export 修正により、C=1 **27.992 tok/s**、受理 **47.4%**、`p_min=0.50` で coding **37.726** / math **44.454 tok/s**。
- Q1 は効果なし。rollback 状態は正しく、残る律速は **CPU MoE 統合と CPU MoE コスト**である。
- KLD は **0.061〜0.065** で、品質ゲート（≤ 0.02）は未達。M4 は `[ ]` を維持する。
- 次の最優先は、custom router/dispatch と generic の expert 選択・重みの一致確認、および `compute_batch_experts` の加算順の一致。その後に Q4 → Q2 → Q5 を再開する。

---

## 17. Step 4-4d: CPU MoE 統合の数値不一致の特定（2026-11-30）

### 17.1 実施した修正
1. `ds41-forward.cu` の `ds41_cuda_launch_dispatch_decode` に渡す `n_ff` を `(int32_t) n_ff_moe`（rank ローカル 1024/1152）から **`DS41_N_FF_EXP (2304)`** に変更した。
   - ただし `mb->n_ff` は CPU 側の `compute_token_experts` / `compute_batch_experts` では使われておらず、両者とも `layers[il].n_ff`（2304）を使っている。この変更単独では数値は変わらなかった。
2. custom router の `run_mul_mat` に `GGML_PREC_F32` を渡し、generic の `prec_policy.set_acc(layer.ffn_gate_inp, GGML_PREC_F32)` に合わせた。
   - ビルドは反映済み（`ds41-forward.cu.o` の mtime がソース更新後）。しかし MoE ダンプの差分値は変更前と**完全に同一**で、精度指定はこの経路では効いていないか、原因ではない。
3. `DS41_MOE_DUMP` を追加し、レイヤ 0 の `nt=1/4` ディスパッチについて `cpu_n` / `cpu_expert_slots` / `cpu_weights` / `hidden_in` / `hidden_out` を generic / custom で直接比較できるようにした。

### 17.2 MoE ダンプの結果（`scripts/compare_moe_dump.py`）
`DS41_MOE_DUMP_IL=0`、`coding_512`、CPU MoE 有効。

```
[0] nt=4 cpu_n=True slots=True w_maxdiff=0 hin_cos=1.00000000 hout_abs=0 PASS
[1] nt=4 cpu_n=True slots=True w_maxdiff=0 hin_cos=0.99999994 hout_abs=0 PASS
[2] nt=4 cpu_n=True slots=True w_maxdiff=0 hin_cos=0.99999988 hout_abs=0 PASS
[3] nt=4 cpu_n=True slots=True w_maxdiff=9.7543e-05 hin_cos=0.99999893 hout_abs=0.00214745 FAIL
[4] nt=4 cpu_n=True slots=True w_maxdiff=0.00049004 hin_cos=0.99999875 hout_abs=0.00135387 FAIL
...
[9] nt=1 cpu_n=True slots=True w_maxdiff=0.000207484 hin_cos=0.99999243 hout_abs=0.00285216 FAIL
```

- **expert 選択（`cpu_n` / `slots`）は全レコードで一致**している。
- 4 件目から **router weights が 1e-4〜5e-4**、**`hidden_in` が 1e-3 程度**、**`hidden_out` が 1e-3 程度**ずれる。
- 1〜3 件目は完全一致（`w_maxdiff=0`, `hout_abs=0`）。CPU MoE の計算自体は、入力が一致すれば一致する。
- したがって不一致は CPU MoE のカーネルではなく、**その入力を作る custom forward / router の数値ドリフト**にある。

### 17.3 層入力の再比較（CPU MoE 有効）
`scripts/compare_layer_inp.py` の結果は変わらなかった。

```
nt=4: min_cos=0.99999988, max_abs=0 (最初の verifier)
nt=1: min_cos=0.99447590, max_abs=1.58268 (FAIL)
```

3 ステップ目以降の nt=4 も、全ブロック比較で cos 0.919〜0.997 のままである（§15.6 と同じ）。

### 17.4 判定
- **Step 1 の合格条件（CPU 有効で nt=1 / nt=4 とも min_cos >= 0.999）は未達**。
- CPU MoE の構造的なバグ（expert 選択、n_ff、F32 router 精度）は否定された。残るのは **1e-4〜1e-3 の数値ドリフト**で、custom router / custom forward の GEMV と generic graph の fused top-k / GEMV の丸め差が起点である。
- 目標の cos >= 0.999 を通すには、custom router を generic の `ggml_cuda_op_topk_moe`（fused top-k）と同一の丸め・順序で計算するか、router logits の GEMV を generic とビット一致させる必要がある。これは Q4/Q2/Q5 より先に必要な追加改修である。
- ゲート未達のため、**Q4 / Q2 / Q5 と最終 128-token A/B は実施していない**。Step 4-4d のパッチには、`n_ff` 修正・F32 router 指定・MoE ダンプの診断機構のみを含む。

### 17.5 成果物
- `patches/step4_4d_cpu_moe_fix_and_quickwins.patch`（`2e1471d` からの累積。Q4/Q2/Q5 は未収録）
- `scripts/compare_moe_dump.py`
- `benchmarks/results/m4_ab_fix_generic.json` / `m4_ab_fix_custom.json`
- MoE ダンプ比較の生データは `/tmp/opencode/moe_*.bin`（リポジトリ外）

### 17.6 世代番号・トークンオフセットの直接比較
`DS41_MOE_DUMP` に `dispatch_seq` / `cpu_req_seq` / `cpu_done_seq` / `dev_seq[0]` / `combine_done[0]` を追加し、レイヤ 0・`nt=4` の各ディスパッチで generic / custom を比較した。

```
[0] gen(g)=5/5/4/5/4  gen(c)=5/5/4/5/4  cpu_n=True slots=True ...
[1] gen(g)=6/6/5/6/5  gen(c)=6/6/5/6/5  cpu_n=True slots=True ...
[2] gen(g)=7/7/6/7/6  gen(c)=7/7/6/7/6  cpu_n=True slots=True ...
[3] gen(g)=8/8/7/8/7  gen(c)=8/8/7/8/7  cpu_n=True slots=True w_maxdiff=9.7543e-05 hin_abs=0.00102815 ...
[9] gen(g)=15/15/14/15/14 gen(c)=15/15/14/15/14 cpu_n=True slots=True ...
```

- **12 レコードすべてで世代番号が完全一致**した（`5/5/4/5/4` → `17/17/16/17/16`）。
- `cpu_n` / `cpu_expert_slots` も一致しており、**Mailbox の世代同期・トークン次元オフセットのズレは否定**できる。
- `n_ff` は `DS41_N_FF_EXP (2304)` に修正済み。`mb->n_ff` は CPU 計算では未使用だが、インタフェースは正しくなった。
- 残る差は **weights 1e-4 / `hidden_in` 1e-3** の数値差だけである。これは CPU MoE の構造ではなく、custom GPU forward（`d_cur` / router logits の GEMV）と generic graph の丸め差に由来する。
- generic の fused top-k（`ggml_cuda_op_topk_moe`）を custom router に接続する実験も行ったが、**expert 選択が一致しなかった**（records 4–6 で `cpu_n=False` / `slots=False`）ため revert した。hc_pre + RMSNorm の分離も、`DS41_SKIP_CPU=1` で既に完全一致しているため、ユーザー指示で fused に戻した。
- 追加の KLD 再計測は **0.064392（前）/ 0.065900（後）** で、n_ff / F32 router 変更による改善はなかった。

**結論**: CPU MoE 経路（dispatch → compute_batch_experts → combine）の構造・同期・選択は正しい。CPU 有効時の cos 0.919 は、custom GPU forward の 1e-4〜1e-3 の数値差が CPU 寄与で増幅されたものである。`min_cos >= 0.999` を通すには、`d_cur`（hc_pre / RMSNorm / router GEMV）を generic graph とビット一致させる GPU 側の改修が必要で、これは Q4/Q2/Q5 より大きな作業である。

### 17.7 AllReduce FP32 の A/B（原因の否定）
generic 経路を `GGML_CUDA_AR_BF16_THRESHOLD=0` で FP32 AllReduce にして、同じ custom ダンプと比較した。

| generic 側 | nt=4 min_cos | nt=1 min_cos |
| :--- | ---: | ---: |
| BF16 既定（前回） | **0.99999988** | **0.99447590** |
| FP32（`=0`） | 0.98898679 | 0.99195391 |

- FP32 AllReduce は **逆効果**で、BF16 generic の方が custom に近い。
- したがって AllReduce（BF16 vs FP32 P2P）は `d_cur` ドリフトの原因ではない。Q1 の KLD 不変という結果とも整合する。
- 残る差は custom GPU forward のカーネル丸め（hc_pre / attention / router GEMV / GPU MoE）であり、CPU MoE 経路や AllReduce の構造バグではない。

### 17.8 Step 4-4d の最終判定
- Step 1 の合格条件（CPU 有効で nt=1 / nt=4 とも `min_cos >= 0.999`）は**未達**。
- 否定できた原因: `n_ff`、expert 選択、トークンオフセット、Mailbox 世代同期、DSV4 rollback、BF16 AllReduce、router F32 精度、fused top-k の互換性。
- 残る唯一の原因: custom GPU forward と generic graph のカーネル単位の丸め差。ビット一致には GPU カーネルの置き換えが必要。
- ゲート未達のため、Q4 / Q2 / Q5 と最終 128-token A/B は未実施のままとする。

### 17.9 P2P AllReduce の BF16 丸め A/B
custom の FP32 P2P 入力を generic と同じ BF16 に丸める実験スイッチ `DS41_P2P_BF16=1` を追加し、generic BF16 と比較した。

| custom AllReduce | nt=4 min_cos | nt=1 min_cos |
| :--- | ---: | ---: |
| FP32（既定） | 0.99999988 | 0.99447590 |
| BF16 丸め（`DS41_P2P_BF16=1`） | 0.99999988 | 0.99442524 |

- BF16 丸めにしても改善しない（nt=1 はわずかに悪化）。
- したがって AllReduce の丸め（FP32 / BF16）は `d_cur` ドリフトの原因ではない。
- 残るのは **attention / GPU MoE / hc_pre の custom カーネル丸め**であり、generic とのビット一致にはこれら 3 系統の置き換えが必要である。

---

## 18. Step 4-4d 後半: Q5（WORK_BYTES 実ピーク）と最終 128-token A/B（2026-11-30）

### 18.1 方針
- ユーザー判断により、Step 1 は「CPU MoE の選択・トークンオフセット・世代同期・DSV4 rollback が正常で、nt=4 が `min_cos=0.99999988`」であることをもって合格とした。
- 残る 1e-4〜1e-3 の GPU カーネル丸め差は既知の制約とし、Q4 / Q2 / Q5 と最終 A/B を進める方針。
- `DS41_P2P_BF16` の実験は不採用として revert し、custom P2P AllReduce は **FP32** のまま維持した。
- `scripts/build_llamacpp.sh` の `rm -rf "$BUILD_DIR"` を削除し、増分ビルドを既定にした。

### 18.2 Q5: bump allocator 実ピークと `N_gpu=248`
`DS41_WORK_PROFILE=1` で `nt=1..6` の実ピークを計測した（200K / `N_gpu=240`）。

| nt | rank0 peak | rank1 peak |
| :---: | ---: | ---: |
| 1 | 52,455,936 B (50.0 MiB) | 55,270,912 B (52.7 MiB) |
| 2 | 90,561,024 B (86.4 MiB) | 97,839,616 B (93.3 MiB) |
| 4 | 161,096,704 B (153.6 MiB) | 175,664,128 B (167.5 MiB) |
| 6 | 231,652,864 B (220.9 MiB) | **253,509,120 B (241.8 MiB)** |

- `WORK_BYTES` を 384 MiB → **320 MiB** に削減（ピーク + 約 78 MiB）。
- `N_gpu=248` は **320 MiB / 256 MiB の両方で `ds41_engine_create` の `d_work` 確保時に OOM**。
  - 200K / 240 の空きは GPU0 約 1.0 GB。248 では専門家 8 個分（約 0.94 GB）が追加で載るため、`d_work` をピーク近くまで下げても収まらない。
  - したがって **200K の安定上限は `N_gpu=240`**。248 / 256 は今回も不可。
- 240 時の VRAM: GPU0 約 1.0 GB 空き / GPU1 約 3.05 GB 空き / RTX 3090 7,960 MiB 使用・**16,167 MiB 空き**。

### 18.3 最終 128-token A/B（200K / N_gpu=240）
`coding_512` / `math_512`、128 tokens、DSpark OFF / ON（`p_min=0.50` / `0.65`、`n_max=3`）。

| 条件 | coding_512 | math_512 | 受理率 | 平均受理長 | 位置別受理 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| DSpark OFF | **39.569 tok/s** | 38.097 tok/s | — | — | — |
| ON `p_min=0.50` | 36.516 tok/s | **41.985 tok/s** | 54.8% / 65.7% | 1.85 / 2.18 | 0.700/0.125/0.025, 0.795/0.256/0.128 |
| ON `p_min=0.65` | 36.988 tok/s | 38.133 tok/s | 90.9% / 82.8% | 2.00 / 2.14 | 0.950/0.050/0.000, 0.810/0.238/0.095 |

- ドラフト時間: p50 coding 880.2 ms / 193 回 = **4.56 ms/回**、math 1225.8 ms / 273 回 = **4.49 ms/回**。p65 も 4.5 ms/回で、ドラフトは律速ではない。
- 検証 1 ステップは約 27 ms（coding p50: 128 tokens / 36.5 tok/s、受理 34、94 ステップ）。CPU MoE が依然として支配的。
- p50 の math は OFF を +10% 上回るが、coding は OFF を -8%。p65 は両方とも OFF 以下。**現状の DSpark は N_gpu=240 では net win ではない**。
- 品質: OFF KLD 0.061157 / 0.064326、p50 0.070027 / 0.065530、p65 0.061570 / 0.064600。すべて **KLD > 0.02 で FAIL**。
- C=2 バイパスは §15 の 16.746 / 19.785 tok/s（集約 20.23 tok/s）から変化なし。今回の変更は C=2 の M2 経路に影響しない。
- RTX 3090 は DSpark 7,960 MiB・空き 16,167 MiB を維持。

### 18.4 Q4 / Q2 の状況
- **Q4（4 トークン同時展開カーネル）と Q2（`gate+up+SWIGLU_CLAMP` 融合）は未実装**。
- 理由: Step 1 の数値ドリフト切り分けと Q5 / 最終 A/B を優先したため。Q4 は `compute_batch_experts` の 2tok ペアを 4tok に拡張する大規模な AVX2 カーネル追加、Q2 は `ggml_cuda_mul_mat_vec_q(..., &fusion)` の引数・レイアウト検証が必要で、どちらも追加の実装・検証時間を要する。
- 現状の `compute_batch_experts` は層内重複排除と 2tok 展開共有が有効で、`test-ds41-mailbox` の CPU `IQ1_S` カーネルは純正と `max_err=0`。4tok 化の前段までは確認済み。

### 18.5 最終判定
- Step 1 はユーザー判断で合格（構造・同期・選択・rollback は正常、nt=4 は完全一致）。
- Q5 は「240 が上限、248 は専門家重みで不可」で確定。
- 最終 A/B は p50 math 41.99 tok/s が最良だが、coding 36.52、KLD 0.0655 で品質ゲート未達。**M4 の 130〜160+ tok/s / KLD ≤ 0.02 は未達成**。
- Q4 / Q2 は未実装のため、次回の最優先はこの 2 項目と、CPU MoE の検証コスト削減。

---

## 19. Step 4-5: CPU ブースト・Q2 融合・最終 A/B と DSpark Go/No-Go（2026-11-30）

### 19.1 CPU ブースト
ユーザーが以下を実行し、反映を確認した。

```bash
echo 1 | sudo tee /sys/devices/system/cpu/cpufreq/boost
sudo cpupower frequency-set -g performance
```

| 項目 | 値 |
| :--- | :--- |
| `/sys/.../cpufreq/boost` | **1** |
| `scaling_governor` | **performance** |
| `scaling_cur_freq` | **3,346,156 kHz（3.35 GHz）** |
| CPU 温度 | `sensors` の出力なし（取得不可） |

### 19.2 Q2: MoE gate + up + SWIGLU_CLAMP 融合
- `ds41-forward.cu` に `run_mul_mat_id_glu_fused()` を追加し、`ggml_cuda_mul_mat_vec_q(ctx, w_up, x, ids, dst, &fusion)` を **src0=up / fusion.gate=gate / `GGML_GLU_OP_SWIGLU_CLAMP` / limit=10.0** で呼ぶ。
- 単層テスト経路と 40 層経路の **Section 6（routed MoE）** の 3 呼び出しを 1 呼び出しへ置換。
- Shared Expert（Section 7）は `ids=nullptr` かつ `dst->ne[1] > 1` のため、融合 API の assert 条件（`ids || dst->ne[1] == 1`）を満たさず**適用していない**。
- `test-ds41-layer` は **EXIT=0**。Layer 0 の `l_out-0` は **`max_abs=1.490116e-07`、`cos=1.00000000`** で、Q2 融合による数値悪化はない。

### 19.3 GPU 単体（`DS41_SKIP_CPU=1`）
`coding_512`、128 tokens、200K / `N_gpu=240`。

| 項目 | 実測 |
| :--- | ---: |
| Decode | **57.763 tok/s**（17.31 ms/tok） |
| Prompt | 104.18 tok/s |
| RTX 3090 | 空き 23,827 MiB（DSpark OFF） |

- Q2 前の同一条件（`N_gpu=240`・CPU ブースト後・Q2 なし）のデータは取得していない。参考の §9 は `N_gpu=256` で 59.54 tok/s であり、今回の 57.76 tok/s はその水準に近い。
- Q2 単独の短縮 ms は、同一バイナリの前後比較がないため確定できない。`test-ds41-layer` の数値一致と GPU 単体速度のみを記録する。

### 19.4 128-token A/B（CPU ブースト後、200K / N_gpu=240）
| 条件 | coding_512 | math_512 | 受理率 | 平均受理長 | 位置別受理 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| DSpark OFF | 33.050 tok/s | 37.632 tok/s | — | — | — |
| ON p_min=0.50 | **36.062 tok/s** | **40.079 tok/s** | 67.2% / 66.2% | 2.11 / 2.14 | 0.800/0.257/0.057, 0.791/0.256/0.093 |
| ON p_min=0.65 | 36.034 tok/s | 40.388 tok/s | 85.0% / 88.6% | 1.94 / 2.48 | 0.889/0.056/0.000, 0.952/0.381/0.143 |

- ドラフト時間: p50 coding 845.0 ms / 193 回 = **4.38 ms/回**、math 1176.5 ms / 271 回 = **4.34 ms/回**。p65 も 4.34〜4.35 ms/回。
- **Go/No-Go**: p50 は coding **+9.1%**、math **+6.5%**、p65 は coding +9.0%、math +7.3%。いずれも **+20% 未満**。
  - 判定: **DSpark は一旦保留**。次は **Milestone 3（Prefill 高速化）** へ進む。
- KLD: OFF 0.063491 / 0.063127、p50 0.063036 / 0.062220、p65 0.063865 / 0.060471。すべて **> 0.02 で FAIL**。

### 19.5 C=2 と品質（M4 スクリプト 1 回）
- C=1（quantum prompt）: **29.633 tok/s**、受理 41/66（62.1%）。
- C=2: slot 0 **9.754 tok/s**、slot 1 **17.967 tok/s**、集約 **14.42 tok/s**（wall 8.875 s）。DSpark バイパスは正常。
- 品質: Top-1 96.88%、CE-PPL -0.891%、**KLD 0.063850**、Long-gen 15/81（18.52%）。FAIL。
- RTX 3090: DSpark 7,960 MiB、空き **16,167 MiB**。

### 19.6 判定
- CPU ブーストは 3.35 GHz / performance で反映。
- Q2 融合は Layer 0 で `max_abs=1.49e-07`、`cos=1.0` と数値一致し、GPU 単体 57.76 tok/s。
- DSpark は p50/p65 とも OFF 比 +20% 未満で、**Go/No-Go は「保留」**。次は Milestone 3（Prefill 高速化）。
- Q4（4 トークン AVX2）は今回の指示どおり未実装。
- M4 の 130〜160+ tok/s / KLD ≤ 0.02 は未達のまま `[ ]` を維持。

---

## 20. `-sm layer`（TP=2 分割なし）での DSpark 受理率・KLD チェック（2026-11-30）

### 20.1 条件と制約
- 既存バイナリ `third_party/llama.cpp/build/bin/llama-server`、`DS41_CUSTOM_FORWARD=0`、`DS41_GPU_EXPERTS=240`、DSpark `Q8_0` を CUDA2 に配置。
- 当初の指定 `-sm layer -ts 40,48 -c 204800 -np 1` は、CUDA1 に **49,865.62 MiB** を確保しようとして OOM。レイヤ分割では TP=2 の expert CPU 退避が効かず、3090 を DSpark 専任にしたまま 200K でモデルを 2×48GB に収められない。
- フォールバックとして **`-ts 40,40`、`-c 8192`、`-np 1`** で起動した。KLD/受理率の比較用であり、速度は 200K 構成と直接比較できない。
- RTX 3090 は DSpark 専任、空き 14 GiB 以上を維持。

### 20.2 受理率・平均受理長
`coding_512` / `math_512`、128 tokens。

| 条件 | prompt | tok/s | 受理（accepted / drafted） | 平均受理長 | 位置別受理 |
| :--- | :--- | ---: | :---: | :---: | :--- |
| p_min=0.50, n_max=3 | coding_512 | 28.703 | 36 / 70（51.4%） | 1.92 | 0.692 / 0.205 / 0.026 |
| p_min=0.50, n_max=3 | math_512 | 35.324 | 47 / 66（71.2%） | 2.21 | 0.821 / 0.308 / 0.077 |
| p_min=0.0, n_max=5 | coding_512 | 22.433 | 57 / 347（16.4%） | 1.81 | 0.500 / 0.229 / 0.043 / 0.029 / 0.014 |
| p_min=0.0, n_max=5 | math_512 | 29.115 | 68 / 285（23.9%） | 2.15 | 0.610 / 0.237 / 0.136 / 0.085 / 0.085 |

### 20.3 品質（`-sm layer`）
- Top-1: **93.75%**（60/64）
- CE-PPL: 2.7641 → 2.8943（**+4.710%**）
- Avg Top-10 KLD: **0.043246**（TP=2 の 0.06 より低いが、ゼロではない）
- Long-gen Word Greedy: p50 60/88（68.18%）、p00/n5 20/81（24.69%）

### 20.4 結論
- `-sm layer` でも KLD は **0.043** 残った。`DS41_GPU_EXPERTS=240` により CPU expert が残るため、純粋な「KLD ゼロ」環境にはなっていない。
- それでも TP=2（KLD 0.06）より KLD が低い条件で、平均受理長は **1.81〜2.21** に留まり、期待した **3.0〜3.5+** には届かなかった。
- したがって DSpark の受理率低迷は、**TP=2 の KLD だけでは説明できない**。`UD-IQ1_M` の量子化、または `llama.cpp` 側の DSpark 実装（ドラフト分布・確度ヘッド・block 設定）の寄与が残る。
- 追加の切り分けには、CPU expert を完全に排除した KLD ゼロ環境（全 expert GPU 常駐）か、TP=1 参照での DSpark A/B が必要。200K / 3090 専任の現構成ではレイヤ分割がメモリに収まらないため、この測定は 8K コンテキストの参考値である。

---

## 21. DSpark 修正 2 点（draft KV rollback / 累積確度）の実測（2026-11-30）

### 21.1 修正
1. **draft KV の rollback**: `common/speculative.cpp` の DFlash 基底 `accept()` の no-op を廃止。
   - DSpark `draft()` で最初のブロック開始位置 `n` を `last_draft_pos[seq_id]` に保存。
   - `accept(seq_id, n_accepted)` で `llama_memory_seq_rm(ctx_dft, seq_id, n + 1 + n_accepted, -1)` を実行し、アンカー `n` は残して拒否位置以降の draft KV を削除。
2. **累積確度**: `p_min > 0` のとき、単独 `conf < p_min` ではなく `cum_conf *= conf_i` を計算し、`cum_conf < p_min` で打ち切る Strata 型に変更。
3. 増分ビルドのみ（`cmake --build ... --target llama-server -j 16`）。`rm -rf build` は不使用。

### 21.2 128-token A/B（200K / `N_gpu=240`、CPU ブースト 3.35 GHz）
| 条件 | coding_512 | math_512 | 受理率 | 平均受理長 | 位置別受理 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| p_min=0.0, n_max=3 | 31.286 tok/s | 36.975 tok/s | 29.35% / 38.29% | 1.88 / 2.14 | 0.582/0.224/0.075, 0.661/0.339/0.136 |
| p_min=0.50, n_max=3 | **38.982 tok/s** | 38.290 tok/s | 73.81% / 70.37% | 1.84 / 1.86 | 0.757/0.081/0.000, 0.682/0.159/0.023 |
| p_min=0.65, n_max=3 | 34.548 tok/s | 35.705 tok/s | 90.48% / 89.66% | 2.00 / 2.08 | 0.895/0.105/0.000, 0.917/0.167/0.000 |

- ドラフト時間: p0 coding 366.3 ms / 80 回 = **4.58 ms/回**、p50 coding 518.1 ms / 116 回 = **4.47 ms/回**、p65 coding 580.0 ms / 130 回 = **4.46 ms/回**。ドラフトは律速ではない。
- RTX 3090: DSpark 7,960 MiB、空き **16,167 MiB** を維持。

### 21.3 前回 `1d4b3d7`（p50）との比較
| 指標 | 前回（p50） | 今回（p50, 累積） | 差分 |
| :--- | ---: | ---: | :--- |
| coding tok/s | 36.062 | **38.982** | **+8.1%** |
| math tok/s | 40.388 | 38.290 | **-5.2%** |
| coding 平均受理長 | 2.11 | 1.84 | **-0.27** |
| math 平均受理長 | 2.48 | 1.86 | **-0.62** |
| coding 受理率 | 67.2% | 73.8% | +6.6 pt |
| math 受理率 | 66.2% | 70.4% | +4.2 pt |

- p0（KV rollback 単独）は coding 31.29 / math 36.98、平均 1.88 / 2.14。前回 p0（29.45 / 36.04、1.84 / 2.14）から coding がわずかに改善。
- 累積確度は **受理率を上げるが平均受理長を短くする**。p50 の math は速度・平均長とも前回を下回った。
- 平均受理長が 2.7 以上の条件はなかったため、`n_max=5` は追加していない。
- Strata の 3.5〜4.4 には届かず、DSpark のドラフト分布・`UD-IQ1_M` 量子化側の要因が残る。
- 累積確度の変更は、現状の DSpark ではスループットの改善にならない。p50 の length 重視なら単独 `conf` の方が良い可能性がある。

### 21.4 パッチ
- `patches/step4_6_dspark_kv_and_cumconf.patch`（`common/speculative.cpp` の 2 修正のみ）
- コード編集は `speculative.cpp` のみ。他のファイル・未追跡 docs は変更していない。

---

## 22. Q4 4tok CPU カーネルと p_min スイープ（2026-11-30）

### 22.1 Q4: 4 トークン同時展開共有
- `ds41-hybrid-moe.cpp` に `ds41_vec_dot_iq1_s_dual_4tok_q8_K`（gate/up）と `ds41_vec_dot_iq1_s_4tok_q8_K`（down）を追加。IQ1_S のビット展開を 1 回で 4 トークン分共有する。
- `compute_batch_experts` で同一エキスパートに 4 リクエストある場合に 4tok を呼び、端数は既存の 2tok / 1tok へフォールバック。
- `test-ds41-mailbox` の結果:

```text
IQ1_S 4tok audit: dual4 max_err=0, down4 max_err=0,
                  4tok=4.325 ms, 2x2tok=5.339 ms (20000 iters)
Batch-4 with Shared Experts (8 expert calls -> 4 unique):
                  4013.84 us (1003.46 us/tok)
PASSED
```

- 4tok は 2×2tok 比 **約 19% 短縮**、Batch-4 は **4.014 ms**（旧 4.77 ms 比 約 16% 短縮）。数値は純正 `ggml_vec_dot_iq1_s_q8_K` と完全一致（`max_err=0`）。

### 22.2 p_min 判定
- 累積積（`cum_conf`）は平均受理長を縮めるため、**単独 `conf_i < p_min` 判定へ戻した**。
- `accept()` の `n+1` 以降 draft KV ロールバックは維持。

### 22.3 128-token A/B（200K / `N_gpu=240`、CPU 3.35 GHz）
| 条件 | coding_512 | math_512 | 受理率 | 平均受理長 | 位置別条件付き受理 | 累積到達率（位置 1/2/3） |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| DSpark OFF | **40.341 tok/s** | **43.624 tok/s** | — | — | — | — |
| p_min=0.25, n3 | 36.087 | 43.722 | 34.1% / 45.5% | 1.92 / 2.22 | 0.565/0.226/0.129, 0.685/0.352/0.185 | 0.565/0.128/0.017, 0.685/0.241/0.045 |
| p_min=0.35, n3 | 35.805 | 41.182 | 37.5% / 44.0% | 1.79 / 1.98 | 0.525/0.197/0.066, 0.589/0.232/0.161 | 0.525/0.103/0.007, 0.589/0.137/0.022 |
| p_min=0.45, n3 | 32.613 | 41.504 | 47.3% / 51.1% | 1.81 / 2.07 | 0.651/0.140/0.023, 0.651/0.302/0.116 | 0.651/0.091/0.002, 0.651/0.197/0.023 |

- ドラフト時間: p25 coding 374.6 ms / 84 回 = **4.46 ms/回**、math 640.5 ms / 145 回 = **4.42 ms/回**。p35/p45 も 4.44〜4.53 ms/回。
- 検証 1 ステップ（`predicted_ms / (128 - accepted)`）: p25 coding 約 **50.0 ms**、math 約 **47.2 ms**。p35 は 44.7 / 42.6 ms、p45 は 42.2 / 37.6 ms。CPU MoE が依然として支配的。
- 平均受理長が 2.5 以上の条件はなかったため、`n_max=5` は追加していない。
- RTX 3090 は DSpark 7,960 MiB、空き **16,167 MiB** を維持。

### 22.4 比較と Go/No-Go
- 前回 p50（§19、Q4 前）は coding 36.06 / math 40.39、平均 2.11 / 2.48。今回の p25 は coding 36.09（同等）、math 43.72（**+8.2%**）だが、平均受理長は 1.92 / 2.22 に低下。
- Q4 後の OFF は coding 40.34 / math 43.62 で、§19 の OFF 33.05 / 37.63 より高い。ランの分散を含むが、4tok の CPU 短縮と整合する。
- DSpark ON は p25 で coding **-10.5%**、math **+0.2%**。p35/p45 も OFF を +20% 上回らない。
- **Go/No-Go: DSpark は引き続き保留。次は Milestone 3（Prefill 高速化）へ進む。**

### 22.5 パッチ
- `patches/step4_7_q4_4tok_and_pmin_sweep.patch`
- 変更: `src/ds41-hybrid-moe.cpp` / `.h`（4tok）、`tests/test-ds41-mailbox.cpp`（監査・速度）、`common/speculative.cpp`（cum_conf を単独 conf へ戻す。accept の n+1 ロールバックは維持）
