# T7：Dense MMVQ の自己完結移植ノート

- 実施日：2026-12-03（Asia/Tokyo）
- 判定：未着手（依存関係の静的確認のみ。移植本体は保留）

## 依存関係の静的確認（S4）

| 確認 | 結果 |
|---|---|
| `grep -rn -E '#include .*(llama\|ggml)\|libggml\|libllama' engine_v2/` | 出力なし |
| `engine_v2/CMakeLists.txt` のリンク対象 | `ds41_v2_core`、`ds41_v2_weights`、`ds41_v2_decode`、`CUDA::cudart`、`Threads::Threads` のみ |
| `docs/v2_log.md:1162-1163` の `readelf -d` | `libcudart.so.13` / `libstdc++.so.6` / `libm.so.6` / `libgcc_s.so.1` / `libc.so.6` のみ（libllama / libggml 非依存） |

実機側で `ldd <binary> | grep -E 'llama|ggml'` の出力が空であることを最終確認する。

## 移植計画（実行しない）

1. Dense 経路を Q6_K → Q5_K → Q8_0 の順で優先して `engine_v2/` 内へ配置する。
2. 移植元の MIT ライセンス表記（著作権表示と許諾文）を各ファイルの先頭に維持する。
3. GPU の MoE 入力は既存の q8_1 scratch を利用して Q8_1 に量子化する。
   CPU 側は Q8_K のまま変更しない（R2 の再探索は行わない）。
4. SHEXP との入力量子化の共有可否を確認し、共有できる場合のみ量子化 1 回化の差分を計測する。
5. 品質ハーネスで採否する。

## 保留の理由

本 worktree では fresh build と単体テストを実行しない方針のため、CUDA カーネルの
移植を検証せずに入れることはできない。既存のエンジンはすでに外部ライブラリに
依存していないため、S4 の目的は満たされている。実機検証が可能になった時点で、
上記の順に移植してビット一致を確認する。

## 実機確認（2026-12-03 実測）

- `ldd build_v2/v2-test-decode`: NEEDED = libcudart.so.13 / libstdc++.so.6 / libm.so.6 / libgcc_s.so.1 / libc.so.6 / libdl / libpthread / librt — libllama / libggml 非依存を再確認（grep -E 'llama|ggml' の出力なし: S4 遵守）。

## 記載項目

| 項目 | 値 |
|---|---|
| Q6_K の結果 | 未移植（本 worktree ではビルド検証込みの実機移植は実施しない） |
| Q5_K の結果 | 未移植（同上） |
| Q8_0 の結果 | 未移植（同上） |
| SHEXP との共有可否 | 未確認（Q6_K→Q5_K→Q8_0 移植前に実機で確認予定） |
| MIT 表記を保持したファイル一覧 | 移植前に MIT 表記を確認し維持する（未着手） |
| S4 依存確認 | 実機 ldd で再確認済み（llama/ggml 非依存、空出力） |

## 具体的な着手案（不実装と明記）

1. Dense 経路は Q6_K → Q5_K → Q8_0 の順で `engine_v2/` 内へ逐段移植する。各段ごとに fresh build + ctest + unittest + 参照ハーネス（exact_ppl / KLD / Top-1）で採否する。
2. 移植元の MIT ライセンス表記（著作権表示と許諾文）を各ファイルの先頭に維持する。
3. GPU の MoE 入力は既存の q8_1 scratch で Q8_1 へ量子化する。CPU 側は Q8_K のまま変更しない（R2 再探索禁止）。
4. SHEXP との入力量子化の共有可否は、各段の移植時に実機ビルドで確認し、共有できる場合のみ1回化差分を計測する。
5. 各段ごとの採否は control → candidate → control（hyb1、nt=1、8 サンプル中央値、品質不変）で確定する。

**実装は保留**。本 worktree で fresh build と移植検証は実施しないため、具体的な Q6_K→Q5_K→Q8_0 の数値結果は未測。
