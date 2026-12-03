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

## 入力形式と制約

`logs/routing_train_mixed.json` / `logs/routing_val_mixed.json` / `logs/routing_unseen_real.json`
は **層別ヒストグラム形式**（`{layer: [384 カウント]}`、384 = エキスパート総数）です。
`scripts/analyze_layer_placement.py` はレコード形（`[{doc, token, layers: {layer: [expert, ...]}}, ...]`）を
要求するため、ヒストグラム入力はそのまま実行不可能（`load_routing` が 384 要素リストを
レコードとして正規化できず、`assert_independent` も検証不能）。
このため厳密なレコード由来値（層別期待 CPU ヒット数・和集合サイズ k=0/1/3）は **取得不能** とし、
代わりにヒストグラムから厳密に計算できる値のみを記録する。

実配置 JSON（`models/UD-IQ1_M/ds41_expert_placement.json`）は **train ヒストグラムの上位 312 と40/40層で完全一致**
（同点は ID 昇順、頻度順序で検証済み）。

## 実測値（2026-12-03 実機計測）

| 項目 | 値 |
|---|---|
| 配置用（train_mixed）合計抽選件数 | 2,721,360 |
| 配置用 トークン数（約、6 expert/層×40層） | 11,339 |
| 評価用（val_mixed）合計抽選件数 | 172,320 |
| 評価用 トークン数（約、6 expert/層×40層） | 718 |
| 評価用 期待 CPU ヒット合計（実配置 312/層 基準） | 2,289 |
| 評価用 期待 CPU ヒット数/token（実配置基準） | 3.188 |
| 評価用 GPU-slot ヒット率（実配置基準） | 98.67% |
| 評価用（unseen_real）合計抽選件数 | 816,000 |
| 評価用（unseen_real）トークン数（約） | 3,400 |
| 評価用（unseen_real）期待 CPU ヒット合計（実配置基準） | 33,225 |
| 評価用（unseen_real）期待 CPU ヒット数/token | 9.772 |
| 評価用（unseen_real）GPU-slot ヒット率 | 95.93% |
| 配置用 期待 CPU ヒット数/token | 0.533 |
| 実配置ホットヒット率（train 上位312 仮説と共通） | 99.78% |
| 評価用 和集合（CPU 側 experts が少なくとも 1 回抽選） | 362 種（全層 union）、層ごと 2〜51 種 |
| 評価用（unseen_real）和集合（CPU 側） | 383 種（全層 union）、層ごと 22〜68 種 |

### 和集合 k=0 / k=1 / k=3 の正直な記述

レコード形（トークン単位の `doc`/`token`）不在のため、**k+1 連続トークンの CPU 側 Expert 和集合の厳密値は取得不能**。
上記の「和集合」はトークン順序を持たないプロキシ（eval サンプル中に一度でも出現した CPU 側 Expert）であり、
k=0/1/3 の解釈としては記録しない。

### 系列独立性（assert_independent）

レコード形不在のため `assert_independent()` は実行不能。train/val/unseen は異なるファイルで
名前が `mixed`/`unseen_real` で分離されているが、`(doc, token)` の共通集合は検証不能。
系列重複の否定は未確認（**推測で示さない**）。

## 残課題

- レコード形ルートログ（`{doc, token, layers: {layer: [expert, ...]}}`）が repo に存在しないため、
  期待 CPU ヒット数・和集合サイズ k=0/1/3 は厳密評価ができない。これは記録ファイル単位の制約である。
- `logs/routing_unseen_real.json` も同様にヒストグラム形式。
- T5 の配置枠（層ごとの GPU 枠）を T4 の推定と S1・S2 の範囲で確定する。
