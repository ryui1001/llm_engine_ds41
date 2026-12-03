# T3：CPU 律速判定の基準（計測前に固定）

- 固定日：2026-12-03（Asia/Tokyo）
- 本ファイルの基準は計測後に変更しない。実測値は `<>` のまま残す。

## 判定基準（指示書の表をそのまま固定）

| 観測 | 結論 |
|---|---|
| D2H 待機 ≈ router 以前の GPU 区間合計 | 待機の主因は GPU 側。CPU は非律速 |
| CPU 区間が GPU と重ならず露出し、露出 CPU > 10 ms | CPU 律速 |
| cold の cycles/row ≫ hot の cycles/row（目安 1.5 倍超）、かつ hugepage が未適用 | メモリ律速 → T6 のメモリ経路 |
| hot と cold の差が小さく、hot でも V1 比で劣る | 計算律速 → T6 の計算経路 |

## 既存記録（引用。本 worktree では再計測していない）

- `docs/v2_log.md:1188-1192`（d1ce8bd 以後、V2_CPU_TIMING=1、Hybrid nt=1）
  - (i) router_ready→D2H 完了 9.4843 ms/tok
  - (ii) CPU 入力準備 0.2457 / (iii) 投入→最初のワーカー開始 0.9767 ms/tok
  - (iv) gate+up 合算 482.4924 / (v) mid quantize_q8_k 0.1963 / (vi-a) down 合算 234.0259 / (vi-b) 固定順合算→H2D 0.5229 ms/tok
  - プール壁時計 26.3850 ms/tok、実効帯域 24.17 GB/s
- `docs/v2_log.md:1181-1186`：MOE_CPU_EXPOSURE 22.5073 ms/tok（マイルストーンの 10 ms を超過）
- `docs/v2_log.md:16`：予約領域 2501 MiB（S1 の既知値）

## 未取得の項目

| 項目 | 値 |
|---|---|
| cycles/row（現行 × hot） | `<>` |
| cycles/row（現行 × cold） | `<>` |
| cycles/row（V1 × hot） | `<>` |
| cycles/row（V1 × cold） | `<>` |
| smaps `FilePmdMapped`（重みマッピング） | `<>` |
| smaps `AnonHugePages`（重みマッピング） | `<>` |
| 対象マッピングのサイズ | `<>` |
| router 以前の GPU 区間合計（同一 token 区間） | `<>` |
| D2H 待機との差分 | `<>` |
| 最終結論 | `<>`（実機検証待ち） |

## 解析スクリプト

`scripts/analyze_cpu_bound.py` が、既存ログの区間値と D2H 待機・GPU 区間合計を突き合わせ、上記 4 区分の判定を算出する。入力はテキストログと JSON のみで、GPU に触れない。判定は `judge()` 純粋関数として単体テスト済み（合成データ）。
