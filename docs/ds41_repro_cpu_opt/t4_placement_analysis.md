# T4：ルート記録からのオフライン解析ノート

- 実施日：2026-12-03（Asia/Tokyo）
- 実機・モデルを使用しない。配置用データと評価用データは分離する。

## 配置仮説

各層について、配置用データで選択頻度の高い順に expert を GPU へ置く。GPU 枠は
`--gpu-per-layer` の JSON で層ごとに指定する。同点は expert ID の昇順で決める
（`scripts/analyze_layer_placement.py::hot_sets`）。

## 入力データの分離

| 用途 | 識別子 | 状態 |
|---|---|---|
| 配置用 | `logs/routing_train_mixed.json`（`scripts/ds41_profile_experts.py` の `--train-routing-json` 既定値） | 既存ファイルは本 worktree に未包含のため、実機側で識別子を確定する |
| 評価用 | `logs/routing_val_mixed.json`（同 `--val-routing-json` 既定値） | 同上 |

`assert_independent()` が `(doc, token)` の共通集合を検出したら解析を中止する。
配置用データに評価データを含めないこと（指示書 T4-1、検証方法のサンプル独立性）。

## 実行手順（実機側で入力を揃えてから実行）

```bash
python3 scripts/analyze_layer_placement.py \
  --train logs/routing_train_mixed.json \
  --eval  logs/routing_val_mixed.json \
  --gpu-per-layer <gpu_quota.json> --ks 0,1,3 --out <analysis.json>
python3 scripts/gen_layer_hot_placement.py \
  --freq <analysis.json> --gpu-per-layer <gpu_quota.json> --out <placement.json>
```

`analyze_layer_placement.py` は `frequencies` を出力に含めないため、配置生成では
`--freq` に層別頻度 JSON を直接渡す（別途 `layer_frequencies()` の結果を保存する）。

## 計算式の照合

`tests/test_offline_analysis.py` の `test_expected_cpu_hits_and_union_sizes` が、
3 トークン・2 層の手計算（CPU ヒット layer0=4、layer1=1、合計 5/3 トークン、
和集合 k=0: layer0={6}、k=1: {6,7}、k=3: {6,7}）とスクリプト出力の一致を確認する。

## 結果（未計測）

| 項目 | 値 |
|---|---|
| 層別期待 CPU ヒット数 | `<>` |
| 合計期待 CPU ヒット数/token | `<>` |
| 和集合サイズ k=0 | `<>` |
| 和集合サイズ k=1 | `<>` |
| 和集合サイズ k=3 | `<>` |
| 配置用と評価用の文書・系列の重複 | `<>`（実行後に確認） |

## 残課題

- 実ルート記録の持ち込みと入力識別子の確定。
- T5 の配置枠（層ごとの GPU 枠）を T4 の推定と S1・S2 の範囲で確定する。
