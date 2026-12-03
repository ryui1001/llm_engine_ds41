# T9：M4 事前実験（投機デコード投資判定）ノート

- 実施日：2026-12-03（Asia/Tokyo）
- 判定：未着手（評価ロジックのみ実装。実測は実機検証待ち）

## 実トークン経路の分離

評価には合成入力や同一ルートの反復を使わない。既存の M4 ベンチ
（`scripts/bench_m4_ab.py`、`benchmarks/results/m4_ab_*.json`）の
プロンプトセットとルート記録を確認してから、異なるルートを通る実トークンで再計測する。
確認結果は `<>`（実機側で記入）。

## 評価式

```
τ = 1 + Σ_{j=1..K} Π_{i=1..j} p_i
S = τ / (T_verify / T1 + T_draft / T1)
```

`scripts/analyze_speculative_gate.py` が上記を計算する。
単体テストでは受理率 `[0.8, 0.5, 0.25, 0.1]` から τ = 1.31 を手計算と照合済み。

## 投資ゲート

- Hybrid nt=1 が約 30 ms
- `T_verify(4)/T1 ≤ 1.5`

スクリプトでは「約 30 ms」の仮置きとして ±3 ms を用いる（実機側で確定する）。

## 表（未計測）

| 項目 | 値 |
|---|---|
| T1（Hybrid nt=1） | `<>` |
| T_verify(4)/T1 | `<>` |
| T_draft/T1 | `<>` |
| 位置別受理率（1〜4） | `<>` |
| τ | `<>` |
| S | `<>` |
| ゲート判定 | `<>` |
| DFly2 と 3090 expert サーバ案の比較結論 | `<>` |

## 候補の優先順位と S2

- DFly2 を優先して評価する。
- 3090 expert サーバ案は 3090 への新規割当を伴うため、事前実験は机上見積り、
  または S2（3090 空き 14 GiB 以上・新規割当 0）を満たす範囲に限定する。
  `compare_candidates()` は新規割当が 1 MiB でも S2 違反として不採用にする。

## 既存資料（引用）

- `docs/dspark_position_drop_research.md`：位置別受理率の意味論と `p_min` の選択バイアスの注意。
- `docs/dspark_exhaustive_audit.md`：ドラフト 1 回の内訳、draft KV の扱い。
- `docs/bottleneck_countermeasures_research.md`：nt=4 の検証時間と CPU MoE の見積り。
