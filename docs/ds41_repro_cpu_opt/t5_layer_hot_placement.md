# T5：層別ホット配置の実装ノート

- 実施日：2026-12-03（Asia/Tokyo）
- 判定：部分対応（外部 JSON による配置の仕組みは既存、生成ツールを追加）

## 現状の実装（既存・再実装不要）

- `engine_v2/placement.hpp/.cpp`：`load_placement_json()`、`assign_placement()`、
  `compute_capacities()`。コミット `17fa555`、`a2611ad`。
- 配置 JSON は `{ "0": [expert, ...], ... }` 形式。各層で `hot_order` の先頭から
  GPU0 / GPU1 枠が割り当てられ、残りは昇順で CPU に残る。
- 予約領域・固定重み・ホットミラーの分を差し引いてから expert 数を求めるため、
  S1（予約 2,501 MiB）と S2（3090 新規割当 0）の計算に使える。
- `LoadOptions::placement_json` が空のときはエラー（`engine_v2/model_weights.cu:337-339`）。
  既定挙動を変える場合は、呼び出し側で既存ファイルを指定したままにする。

## 本 worktree で追加したもの

- `scripts/gen_layer_hot_placement.py`：T4 の層別頻度から配置 JSON を生成する。
  `--legacy` を指定すると全層の `hot_order` を空にし、従来の昇順配置と同じ挙動になる。
  生成したファイルは明示的に指定されたときだけ使われ、既存の既定ファイルは変更しない。

## 配置ルール（実機側で確定する）

| 項目 | 値 |
|---|---|
| 頻度閾値 | `<>`（T4 の推定を見て確定） |
| 層ごとの GPU 枠 | `<>` |
| 対象層 | `<>` |

## 確認手順（実機側）

1. 生成した配置 JSON を `LoadOptions::placement_json` に指定する。
2. `compute_capacities()` の結果と `nvidia-smi --query-gpu=memory.used,memory.total --format=csv`
   で S1・S2 を満たすことを確認する。
3. T1 のハーネスで品質ゲートを通す。
4. control → candidate → control、各 8 サンプル中央値で性能を比較する。

## 実測（未計測）

| 項目 | 値 |
|---|---|
| 実測改善量 ms/token | `<>` |
| CPU ヒット数の実測値 | `<>` |
| T4 推定値との比較 | `<>` |
