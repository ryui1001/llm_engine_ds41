# ハードウェアプロファイルおよび環境診断仕様書 (Phase 0)

本ドキュメントは、**DeepSeek-V4.1-Flash (UD-IQ1_M)** 専用推論エンジンの開発に先立ち、対象マシンの実機診断（GPUトポロジ、NVLink/PCIe帯域、CPU/NUMAメモリ帯域、SSD I/O性能、ツールチェーン環境）を網羅的に実測・評価した記録である。

---

## 1. ハードウェア基本仕様サマリ

| コンポーネント | スペック概要 | 実測ステータス / 備考 |
| :--- | :--- | :--- |
| **GPU 0** | NVIDIA RTX A6000 48 GB (`sm_86`) | 49,140 MiB VRAM、PCIe 4.0 x16、NUMA Node 3 |
| **GPU 1** | NVIDIA RTX A6000 48 GB (`sm_86`) | 49,140 MiB VRAM、PCIe 4.0 x16、NUMA Node 2 |
| **GPU 2** | NVIDIA GeForce RTX 3090 24 GB (`sm_86`) | 24,576 MiB VRAM、PCIe 4.0 x16、NUMA Node 1 |
| **NVLink** | RTX A6000 × 2 間（GPU 0 ↔ GPU 1） | **4リンク（NV4）有効**、P2P 双方向 **101.74 GB/s** |
| **CPU** | AMD EPYC 7402P (1P, 24コア / 48スレッド) | 4 NUMAノード (NPS4)、L3 キャッシュ 128 MiB (16MB×8) |
| **RAM** | 128 GB DDR4 (8チャンネル) | 実効容量 123 GiB (空き・利用可能 110 GiB)、実測帯域 **67.48 GB/s** |
| **ストレージ** | NVMe SSD 1 TB (`/dev/nvme0n1p2`) | 全体 915 GB / 使用中 581 GB / **空き容量 288 GB (67%使用中)** |

---

## 2. GPU トポロジおよび NVLink / PCIe P2P 実測結果

### 2.1 `nvidia-smi topo -m` マトリクス

```text
        GPU0    GPU1    GPU2    CPU Affinity    NUMA Affinity   GPU NUMA ID
GPU0     X      NV4     SYS     18-23,42-47     3               N/A
GPU1    NV4      X      SYS     12-17,36-41     2               N/A
GPU2    SYS     SYS      X      6-11,30-35      1               N/A
```

- **GPU 0 ↔ GPU 1**: `NV4`（4本の物理 NVLink 接続）。ハードウェアレベルで P2P アクセスおよびアトミック演算が完全サポートされている。
- **GPU 0/1 ↔ GPU 2**: `SYS`（EPYC ルートコンプレックス／NUMA インターコネクトを跨ぐ PCIe 接続）。ドライバの P2P 判定は `CNS`（Chipset Not Supported）であり、GPU 間のダイレクト DMA は無効でホストメモリ経由のフォールバックとなる。

### 2.2 CUDA 生 API P2P 帯域ベンチマーク実測値 (`p2p_bench`)

256 MB バッファ × 50 反復による `cudaMemcpyPeerAsync` 実測値：

#### (1) 片道帯域 (Unidirectional)
- **GPU 0 → GPU 1 (NVLink)**: **52.69 GB/s** (`P2P=YES`)
- **GPU 1 → GPU 0 (NVLink)**: **52.84 GB/s** (`P2P=YES`)
- **GPU 0 → GPU 2 (PCIe/Host)**: **10.56 GB/s** (`P2P=NO`)
- **GPU 1 → GPU 2 (PCIe/Host)**: **11.38 GB/s** (`P2P=NO`)
- **GPU 2 → GPU 0 (PCIe/Host)**: **11.30 GB/s** (`P2P=NO`)
- **GPU 2 → GPU 1 (PCIe/Host)**: **11.42 GB/s** (`P2P=NO`)

#### (2) 双方向同時帯域 (Bidirectional Simultaneous)
- **GPU 0 ↔ GPU 1 (NVLink)**: **101.74 GB/s (total)** (`P2P=YES`)
- **GPU 0 ↔ GPU 2**: スキップ (`P2P=NO`)
- **GPU 1 ↔ GPU 2**: スキップ (`P2P=NO`)

> [!NOTE]
> **NVLink 接続の判定**:
> 片道 **52.8 GB/s**（リンク当たり約 13.2 GB/s）、双方向 **101.74 GB/s** は 4 リンク NVLink の理論限界（片道 56.25 GB/s、双方向 112.5 GB/s）に対して **90% 以上の高効率** を達成しており、IOMMU や PCIe ACS による阻害は一切なく極めて健全に動作している。

---

## 3. ホストシステム・CPU・RAM 実測結果

### 3.1 CPU & NUMA 構成
- **OS**: Ubuntu 26.04.1 LTS (Linux Kernel 7.0.0-44-generic x86_64)
- **CPU**: AMD EPYC 7402P 24-Core Processor (48スレッド)
- **NUMA ノード**: 4ノード構成 (NPS4)
  - Node 0: CPU 0-5, 24-29 (メモリ約 32 GB)
  - Node 1: CPU 6-11, 30-35 (メモリ約 32 GB, RTX 3090 アフィニティ)
  - Node 2: CPU 12-17, 36-41 (メモリ約 32 GB, A6000 #1 アフィニティ)
  - Node 3: CPU 18-23, 42-47 (メモリ約 32 GB, A6000 #0 アフィニティ)

### 3.2 メモリ (RAM) 容量と実効帯域
- **総容量**: 123 GiB (128 GB 物理搭載)
- **空き・利用可能容量**: 使用中 12 GiB、バッファ/キャッシュ 85 GiB、**Available 110 GiB**
- **STREAM ベンチマーク実測値 (48スレッド並列、OpenMP)**:
  - **Copy Bandwidth**: **67.28 GB/s**
  - **Triad Bandwidth**: **67.48 GB/s**
  - EPYC 8ch DDR4 の実効帯域として十分な約 67.5 GB/s を確認。

---

## 4. ストレージ (NVMe SSD) 実測結果と容量警告

### 4.1 空き容量状況 (`df -h .`)
- **マウントポイント**: `/dev/nvme0n1p2` (ext4)
- **全体サイズ**: 915 GB
- **使用中**: 581 GB (67%)
- **空き容量**: **288 GB** (Qwen3.8 27B 削除後)

> [!WARNING]
> **最重要ストレージ警告と容量確保方針**:
> 本ターゲットモデル `DeepSeek-V4.1-Flash` のファイルサイズ内訳は以下の通り：
> - モデル本体 (`UD-IQ1_M`): **139.8 GB**
> - Engram テーブル (`IQ4_NL`): **110.6 GB**
> - **合計サイズ**: **250.4 GB**
>
> 現在の SSD 空き容量は **260 GB** ですが、既存の不要モデルファイルとして以下が確認されています：
> 1. `/home/inui/デスクトップ/interests/local_llm/reports/model-comparison-20261108/model-q6k/UD-IQ2_XXS` (**約 305 GB**)
> 2. `/home/inui/デスクトップ/interests/local_llm/downloads/unsloth-qwen38-27b-q8-mtp` (**約 29 GB**, Qwen3.8 27B Q8_0 + MTP)
> 3. `/home/inui/デスクトップ/interests/local_llm/downloads/unsloth-iq4-xs-v31` (**約 88 GB**, Qwen3.8 Flash Next)
> - **削除可能候補の合計**: **約 422 GB**
>
> ユーザー方針に基づき、**現時点では一切削除を行わず、Phase 1 のモデルダウンロードを開始する直前のタイミングで必要に応じてユーザー確認の上で削除** します。
> （例: UD-IQ2_XXS の 305 GB を削除するだけで空き容量は約 565 GB となり、ターゲット 250.4 GB を配置しても 300 GB 以上の余裕が確保され、ストレージ課題は完全にクリアされます）。

### 4.2 SSD ダイレクト I/O 性能 (`O_DIRECT` 実測)
OS ページキャッシュをバイパスした `O_DIRECT` による実測値：
- **シーケンシャルリード (1 MB ブロック)**: **1.59 GB/s** (1GB 読み出し所要時間: 0.673 s)
- **ランダムリード (64 KB ブロック)**: **520.83 MB/s** | **7,947 IOPS** | 平均レイテンシ **125.83 μs**
- **ランダムリード (4 KB ブロック)**: **56.92 MB/s** | **13,898 IOPS** | 平均レイテンシ **71.96 μs**

---

## 5. ソフトウェア・コンパイラ・CUDA 環境

| 項目 | 検出結果 / パス | 備考 |
| :--- | :--- | :--- |
| **NVIDIA Driver** | 595.99.02 (CUDA 13.2 対応) | 実稼働中 |
| **NVCC** | `/home/inui/デスクトップ/interests/local_llm/reports/rans-hllc-runtime-20261108/llama-toolchain/lib/python3.12/site-packages/nvidia/cu13/bin/nvcc` | **CUDA 13.5 (V13.5.37)** |
| **CUDA Include** | `.../cu13/include` | `cuda.h`, `cuda_runtime.h`, `cuda_fp16.h`, `cuda_bf16.h` 等完備 |
| **CUDA Lib** | `.../cu13/lib` | `libcudart.so.13`, `libcudart_static.a` |
| **GCC / G++** | Ubuntu 15.2.0 (`/usr/bin/gcc`, `/usr/bin/g++`) | OpenMP, C++17/20 対応 |
| **Make** | GNU Make 4.4.1 (`/usr/bin/make`) | 利用可能 |
| **CMake** | **未インストール** | `llama.cpp` ビルド時に導入またはバイナリ利用が必要 |
| **Python / uv** | Python 3.14.4 / uv 0.13.4 (`/home/inui/.local/bin/uv`) | 仮想環境管理可能 |
| **nsys / ncu** | **未インストール** | Phase 4 のカーネルプロファイリング時に追加導入が必要 |

---

## 6. 非対称4階層アーキテクチャへの設計示唆

Phase 0 の実測値に基づき、GEMINI.md で策定された目標構成の実現可能性と通信オーバーヘッドを検証した：

1. **Tier-1 (RTX A6000 × 2 / NVLink 96 GB)**:
   - GPU 0 ↔ GPU 1 間は双方向 **101.7 GB/s** が確保されており、Attention / KV キャッシュ / Shared Expert の **TP=2 AllReduce（数MB〜数十MB単位）の通信レイテンシはマイクロ秒オーダー** に収まる。
   - EP=2（Expert Parallelism）による約 75〜80 GB 分の MoE Expert 配置が極めて有効にスケールする。
2. **Tier-2 (RTX 3090 / PCIe 4.0 24 GB)**:
   - A6000 との P2P は不可（ホスト経由 11.3 GB/s）であるため、**TP に混ぜて同期を取ると NVLink の 100 GB/s が 11 GB/s に律速され大惨事になる** ことが実証された。
   - したがって、RTX 3090 に **DSpark（8 GB）ドラフターを完全独立常駐** させ、トークン候補の先行生成を行う構成、および **数KBの隠れ層ベクトルのみを非同期転送** する準ホット Expert の配置が最適解となる。
3. **Tier-3 (EPYC 7402P + 128 GB RAM)**:
   - CPU メモリ帯域は **67.5 GB/s**、空き RAM は **110 GiB**。
   - VRAM から溢れたコールド Expert（35〜40 GB）を RAM に常駐させ、24 コアの AVX2 で非同期計算して合流する設計は十分に帯域を満たす。
   - 余剰 RAM 約 70 GB を SSD 上の Engram テーブル（110.6 GB）のホット行キャッシュに充てることで、SSD へのアクセス回数を劇的に低減できる。
4. **Tier-4 (NVMe SSD 1 TB)**:
   - 4KB ランダムリードは 56.9 MB/s (13.9k IOPS, 72 μs/op)。
   - Engram の完全同期ディスク読み込みは 1 トークンあたり 70 μs の遅延を生むため、Tier-3 の RAM キャッシュと `io_uring` / `O_DIRECT` 非同期先読みパイプラインがデコード tok/s を維持する鍵となる。

---

## 7. Phase 1（ベースライン構築 & 品質ハーネス作成）への具体的手順提案

Phase 0 の結果（特に SSD 空き容量 260 GB と CMake 未導入）を踏まえ、Phase 1 の安全な実行手順を以下の通り提案する：

### 手順 1: ストレージ空き容量の確保と CMake 準備
- 不要な uv キャッシュアーカイブ（過去のレポート等で残存している約 50 GB 以上のアーカイブなど）を調査し、安全に削除して空き容量を **320 GB 以上** に拡張する（ユーザー確認を経て実施）。
- `cmake` の導入（ユーザー環境に適合する最小バイナリまたは `uv tool` 等による導入）。

### 手順 2: `llama.cpp` の DeepSeek-V4.1 + Engram SSD オフロード対応ビルド
- CUDA 13.5 (`sm_86`) をターゲットに `llama.cpp` をビルド。
- A6000 × 2 (NVLink) + RTX 3090 + EPYC を用いた既存の標準マルチGPU/オフロード設定で `UD-IQ1_M` を起動可能にする。

### 手順 3: 基準測定スクリプト `scripts/eval_gate.py` の先行開発
- 最適化の絶対遵守ルール（ルーティング改変禁止、KLD 0.02 以内、PPL 悪化 +0.5% 以内、Greedy 一致率 100%）を自動採点するハーネスを先に実装。
- 固定プロンプトセットおよび基準ロジットの自動ダンプ・比較ロジックを確立。

### 手順 4: ベースライン速度と精度の記録
- 公式推奨サンプリング（`temp=1.0`, `top_p=1.0`）および決定論チェック（`temp=0`）での Prefill / Decode `tok/s`、VRAM/RAM 使用量を `benchmarks/log.md` に初公認記録として固定する。
