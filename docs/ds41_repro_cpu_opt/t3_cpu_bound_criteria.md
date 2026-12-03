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

## 実測値（2026-12-03 実機計測）

| 項目 | 値 |
|---|---|
| cycles/row（IQ1_S 現行 × hot） | 2003.37 cycles/row（ns=716.9, GB/s=9.54） |
| cycles/row（IQ1_S 現行 × cold） | 3884.30 cycles/row（ns=1327.8, GB/s=5.15） |
| cycles/row（IQ1_S V1 × hot） | 2053.62 cycles/row（ns=734.9, GB/s=9.31） |
| cycles/row（IQ1_S V1 × cold） | 3826.20 cycles/row（ns=1319.0, GB/s=5.19） |
| cycles/row（IQ2_XXS 現行 × hot） | 1530.13 cycles/row（ns=547.5, GB/s=13.08） |
| cycles/row（IQ2_XXS 現行 × cold） | 2695.70 cycles/row（ns=904.9, GB/s=7.91） |
| cycles/row（IQ2_XXS V1 × hot） | 1524.35 cycles/row（ns=545.5, GB/s=13.13） |
| cycles/row（IQ2_XXS V1 × cold） | 3059.00 cycles/row（ns=1019.3, GB/s=7.02） |
| cold/hot（IQ1_S） | 1.94（> 1.5） |
| cold/hot（IQ2_XXS） | 1.76（> 1.5） |
| smaps `FilePmdMapped`（重みマッピング） | 0 kB |
| smaps `AnonHugePages`（重みマッピング） | 0 kB |
| 対象マッピングのサイズ | 244,535,508 kB（5 .gguf マッピング合計・約 233 GiB） |
| router 以前の GPU 区間合計（HC+QKV+FA+WO+AR1+COMP+ENG） | 34.3442 ms/tok |
| D2H 待機との差分 | 10.1099 ms（D2H） vs 34.3442 ms（GPU） → 差 24.2343 ms / 差 70.6%（許容 5% 超） |
| 最終結論 | **CPU 律速（経路なし：露出 CPU 25.0486 ms/tok > 10.0 ms）** |

- 計測条件: `build_v2/v2-test-decode --bench --profile`（V2_BENCH_MODE=hyb1、nt=1、V2_CPU_TIMING=1、発行ログ `logs/t3_bench_*`）、`/proc/<pid>/smaps` は bench 実行中にキャプチャ（`/proc/340256/smaps`）。Microbench（`/tmp/opencode/t3_microbench`）: engine_v2 実カーネルと V1 相当を `-O3 -march=znver2 -std=c++17` で同一フラグでコンパイルし、1 expert / 1 スレッド / 20 blocks（5120 要素）で計測。正しさは IQ1_S 差 3.05e-05 / IQ2_XXS 差 0 で確認済み。
- D2H 待機（実測 `(i) router_ready→D2H 完了`）: 10.1099 ms/tok（ベンチ同一 run の smaps 捕獲ログ）。最初の前景ベンチでは 9.3563 ms/tok。
- 最終結論は `scripts/analyze_cpu_bound.py` の `judge()` 順（固定）に従い **CPU 律速**。理由: 露出 CPU 25.0486 ms/tok（profile `MOE_CPU_EXPOSURE`）> 10.0 ms。
- GPU 区間突き合わせは失敗ではないが判定順序上は先行している（露出 CPU > 10 ms を最初に確認）。GPU 区間 ≈ D2H は 5% 以内（許容）に入らず（70.6% 差）。
- hugepage 未適用が確認された（smaps FilePmdMapped=0 / AnonHugePages=0）ので、cold/hot > 1.5 も併せて記録するが、最終判定は上記（露出 CPU > 10 ms）によって CPU 律速。経路 A/B への詳細は T6 共通部の判定に従う。
- 実測 run 間のばらつき: 別の実測 run（前景）では露出 CPU 49.5042 ms/tok / D2H 9.3563 ms。両 run ともに 10.0 ms を超え、結論は同じ。

## 残課題

- 「GPU 区間 ≈ D2H」の許容誤差に依らない判定（直接 D2H ≈ GPU 区間との検証を分母で集計する別案）はありうる。本ベンチの区間は router 以前の全層合計である点に留意（engine は層単位で router 部分を構成）。

## 解析スクリプト

`scripts/analyze_cpu_bound.py` が、既存ログの区間値と D2H 待機・GPU 区間合計を突き合わせ、上記 4 区分の判定を算出する。入力はテキストログと JSON のみで、GPU に触れない。判定は `judge()` 純粋関数として単体テスト済み（合成データ）。
