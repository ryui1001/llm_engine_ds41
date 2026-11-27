# 推論エンジン ベンチマーク・最適化ログ

本ファイルは、各フェーズおよび最適化ステップごとの計測結果、Git コミットハッシュ、検証結果を時系列で記録するマスターログです。

## フェーズ別ステータスサマリ

| フェーズ | 概要 | 状態 | 最終更新コミット | 備考 |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 0** | 実機計測・環境診断 | **完了** | `fc855cf` / 最新 | ハードウェアトポロジ・NVLink帯域・環境診断完了 |
| **Phase 1** | ベースライン構築 & 品質ハーネス作成 | 未着手 | - | llama.cpp 基準測定 & eval_gate.py |
| **Phase 2** | 方針決定 & 最小プロトタイプ (TP=2/EP=2) | 未着手 | - | A6000×2 NVLink 最適化 |
| **Phase 3** | 3GPU 非対称オフロード & DSpark 統合 | 未着手 | - | RTX 3090 / EPYC / SSD オフロード |
| **Phase 4** | プロファイラ駆動のカーネル最適化 | 未着手 | - | sm_86 特化カーネル & CUDA Graph |

---

## Phase 0 実機実測値サマリ

### 1. GPU & NVLink P2P 帯域 (`scripts/p2p_bench`)
- **GPU 0 (RTX A6000 48GB) ↔ GPU 1 (RTX A6000 48GB)**:
  - NVLink 接続: **`NV4` (4リンク有効)**
  - 片道帯域: **52.84 GB/s** (`P2P=YES`)
  - 双方向同時帯域: **101.74 GB/s (total)** (`P2P=YES`)
- **GPU 0/1 (RTX A6000) ↔ GPU 2 (RTX 3090 24GB)**:
  - PCIe 接続: `SYS` / ホスト経由
  - 片道帯域: **10.56 〜 11.42 GB/s** (`P2P=NO`)

### 2. ホスト CPU / RAM 帯域 (`scripts/mem_bench`)
- **CPU**: AMD EPYC 7402P (24コア / 48スレッド, 4 NUMA ノード)
- **RAM**: 128 GB DDR4 (利用可能 110 GiB)
- **STREAM 実効帯域 (48スレッド並列)**:
  - Copy: **67.28 GB/s**
  - Triad: **67.48 GB/s**

### 3. ストレージ (NVMe SSD) 実効性能 (`scripts/io_bench`)
- **現在の空き容量**: **358.8 GB** (全体 915 GB 中 513 GB 使用中、使用率 56%、UD-IQ1_M 250.4GB + DSpark 8GB 配置完了後)
  - ※モデル本体(139.8GB) + Engram(110.6GB) = 250.4GB に対して極めてタイト
- **Direct I/O 性能 (`O_DIRECT`)**:
  - シーケンシャルリード (1MB ブロック): **1.59 GB/s**
  - ランダムリード (64KB ブロック): **520.83 MB/s** | **7,947 IOPS** (レイテンシ 125.8 μs)
  - ランダムリード (4KB ブロック): **56.92 MB/s** | **13,898 IOPS** (レイテンシ 72.0 μs)

---

## 記録一覧

| 日時 | コミット | フェーズ | 構成 / 最適化内容 | Prefill (tok/s) | Decode (tok/s) | PPL劣化率 | KLD | 判定 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-11-27 | Initial | Phase 0 | リポジトリ・環境初期化 | - | - | - | - | - |
| 2026-11-27 | Task 4/5 | Phase 0 | NVLink/RAM/SSD 実測値確定 | - | - | - | - | 完了 (NVLink 101.7GB/s) |
| 2026-11-08 (固定) | Reference | Phase 1 (Prior) | **Strata 0.1.58** + DeepSeek-V4.1 UD-IQ2_XXS (305GB) + Q6_K Engram + DSpark Q8_0 | **416.6** (8K) / 687.6 (32K) | **37.1** (中央値) | 基準 | 基準 | 先行リファレンス保存完了 |

---

## Strata + DeepSeek-V4.1 UD-IQ2_XXS 先行実測詳細ベースライン

- **保存ファイル**: `benchmarks/results/strata_iq2xxs.json`
- **対象モデル配置**: `/home/inui/デスクトップ/interests/local_llm/reports/model-comparison-20261108/model-q6k/UD-IQ2_XXS` (**305.0 GB**)
- **実行構成**: RTX A6000 48GB × 2 (NVLink NV4), メモリ上限 112 GiB, VRAM 予約各 4096 MiB, コンテキスト長 200,000, DSpark Q8_0 (ブロック3) 有効, `--mmap-experts on`
- **推論速度実測値**:
  - 短文（1K tok 規模）: Prefill 122.7 tok/s / Decode 37.1 tok/s
  - 中文（8K tok 規模）: **Prefill 416.6 tok/s** / **Decode 37.1 tok/s**
  - 長文（32K tok 規模）: **Prefill 687.6 tok/s** / **Decode 38.9 tok/s**
  - 継続 Prefill レイテンシ中央値: **224.0 ms** (再利用率 99.9%)
- **品質・タスク正答率**:
  - 客観推論問題（10問×2回）: **20/20 (100% 正解)**
  - 自律実装課題（3課題）: **3/3 (100% 合格)** / 総所要時間 2,403.9 秒
- **備考**: 最新 Strata (0.1.67+) では DeepSeek (arch deepseek41) の実行が公式廃止されているため、本先行記録を Phase 1 における厳密な比較リファレンスとして固定。
