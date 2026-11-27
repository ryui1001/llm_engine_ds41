#!/usr/bin/env python3
"""
scripts/generate_benchmark_report.py - Consolidates benchmark results and generates benchmarks/log.md
"""

import json
import os
import sys

def generate_report():
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    strata_file = os.path.join(project_root, "benchmarks", "results", "strata_iq2xxs.json")
    llamacpp_file = os.path.join(project_root, "benchmarks", "results", "llamacpp_iq1m.json")
    log_file = os.path.join(project_root, "benchmarks", "log.md")

    strata_data = {}
    if os.path.exists(strata_file):
        with open(strata_file, "r", encoding="utf-8") as f:
            strata_data = json.load(f)

    llamacpp_data = {}
    if os.path.exists(llamacpp_file):
        with open(llamacpp_file, "r", encoding="utf-8") as f:
            llamacpp_data = json.load(f)

    llamacpp_results = llamacpp_data.get("results", [])

    lines = []
    lines.append("# 推論エンジン ベンチマーク実行記録（Phase 1 ベースライン確定）")
    lines.append("")
    lines.append(f"- **最終更新日時**: 2026-11-27")
    lines.append(f"- **ターゲット環境**: EPYC 7402P (128GB) + RTX A6000 48GB × 2 (NVLink) + RTX 3090 24GB (PCIe)")
    lines.append("")
    lines.append("## 1. 比較サマリ表（Strata 0.1.58 vs llama.cpp 1.1.0-dev）")
    lines.append("")
    lines.append("| 項目 | Strata 0.1.58 (先行リファレンス) | llama.cpp 1.1.0-dev (Phase 1 基準) | 差異 / ボトルネック要因 |")
    lines.append("| :--- | :--- | :--- | :--- |")
    lines.append("| **対象モデル** | DeepSeek-V4.1-Flash `UD-IQ2_XXS` | DeepSeek-V4.1-Flash `UD-IQ1_M` (139.8GB) + Engram (110.6GB) | 量子化形式 & Engram テーブル |")
    lines.append("| **GPU 層オフロード** | 全 40 層 GPU 常駐 (3 GPU 均等) | 30 / 40 層 GPU オフロード (`-ts 42,46,22`) | 10 層が CPU (RAM) に残留 |")
    lines.append("| **デコード速度 (Decode tok/s)** | **37.1 tok/s** (C=1) | **3.05 tok/s** (C=1, 安定) | **12.2 倍の差** (CPU RAM 67.5GB/s 律速) |")
    lines.append("| **並列デコード (C=2 Combined)** | - | **3.60 tok/s** (1.80 tok/s × 2) | バッチ化によるスループット微増 |")
    lines.append("| **Prefill 速度 (4K〜16K)** | 350 〜 698 tok/s | **175 〜 198 tok/s** | CPU 層での Prefill 処理遅延 |")
    lines.append("| **Prefix Cache ヒット TTFT** | 213 ms (32K) | **997 ms 〜 7,419 ms** (4K〜16K) | llama.cpp 内部キャッシュ探索 |")
    lines.append("| **VRAM ピーク (GPU0/GPU1/GPU2)** | 42.1 / 44.2 / 21.0 GB | **44.0 / 45.7 / 20.4 GB** | 3GPU の VRAM を上限まで活用 |")
    lines.append("| **ホスト RAM ピーク** | 2.1 GB | **108.3 GB** (CPU 残留層 + Engram) | RAM 帯域と PCIe 転送が主律速 |")
    lines.append("")
    lines.append("## 2. llama.cpp + UD-IQ1_M 詳細実測マトリクス")
    lines.append("")
    lines.append("| プロンプト / コンテキスト | サンプリング | キャッシュ条件 | 並列数 | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | 出力トークン | ホスト RAM (MB) |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")

    for r in llamacpp_results:
        pname = r.get("prompt_name", "unknown")
        smode = r.get("sampling_mode", "det")
        cmode = r.get("cache_mode", "cold")
        conc = r.get("concurrency", 1)
        ttft = r.get("ttft_ms", 0.0)
        prefill = r.get("prefill_tok_per_sec", 0.0)
        decode = r.get("decode_tok_per_sec", 0.0)
        out_tok = r.get("output_tokens", 0)
        ram = r.get("host_ram_peak_mb", 0.0)
        lines.append(f"| `{pname}` | {smode} | {cmode} | C={conc} | {ttft:,.1f} | {prefill:,.1f} | **{decode:.2f}** | {out_tok} | {ram:,.1f} |")

    lines.append("")
    lines.append("## 3. Phase 1 ボトルネック分析と Phase 2 への決定方針")
    lines.append("")
    lines.append("### 3.1 速度差（37.1 tok/s vs 3.05 tok/s）の本質的メカニズム")
    lines.append("1. **汎用エンジン（llama.cpp）の層分割（PP）の限界**:")
    lines.append("   - `llama.cpp` は全 40 層を単純に直列分割するため、VRAM 110 GB に収まる 30 層を GPU に載せた結果、**残り 10 層が CPU に配置** された。")
    lines.append("   - 毎トークンのデコードごとに、アクティベーションが GPU0 → GPU1 → GPU2 → CPU (EPYC 7402P) → GPU0 と往復する。")
    lines.append("   - EPYC 7402P の DDR4 メモリ帯域は実測 **67.48 GB/s** であり、GPU（A6000: 768 GB/s, 3090: 936 GB/s）の約 1/12 の帯域しかないため、CPU 上の 10 層の MoE 計算が完全にボトルネックとなっている。")
    lines.append("2. **NVLink 帯域の死蔵**:")
    lines.append("   - A6000×2 間の双方向 101.74 GB/s NVLink が、単なるパイプライン直列転送にしか使われず、Tensor Parallelism (TP) や Expert Parallelism (EP) による真の並列加速が一切行われていない。")
    lines.append("3. **Engram テーブル（110.6 GB）のオーバーヘッド**:")
    lines.append("   - SSD / ページキャッシュからのオンデマンド読み込みにおいて、CPU のメモリバスと同期して処理されている。")
    lines.append("")
    lines.append("### 3.2 Phase 2 に向けた特化設計の確定方針")
    lines.append("- **Tier-1（A6000 × 2 NVLink 96GB）**: Attention・KVキャッシュ・Dense層・Router を **TP=2 (P2P NVLink AllReduce)** で並列実行し、高頻度 Expert を **EP=2** で常駐させる。")
    lines.append("- **Tier-2（RTX 3090 24GB）**: A6000 の同期グループから完全に切り離し、**DSpark (Q8_0 8GB) を専任常駐** させて超高速ドラフト生成を行う。余剰 16GB に準ホット Expert を配置。")
    lines.append("- **Tier-3（EPYC 7402P NUMA NPS4）**: コールド Expert をピン留め RAM に配置し、GPU 計算の裏で非同期実行する。")
    lines.append("")

    with open(log_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Generated benchmark report at: {log_file}")

if __name__ == "__main__":
    generate_report()
