# V2-M1 実機検証ログ

- 日付: 2026-11-30
- ブランチ: `feat/v2-native-engine`
- 実装コミット: `f324f39`
- 対象: `models/UD-IQ1_M` の GGUF 5 シャード

## 1. 実行環境

| 項目 | 内容 |
| :--- | :--- |
| CPU | AMD EPYC 7402P、24 コア / 48 スレッド |
| RAM | 128 GiB |
| GPU 0 / GPU 1 | RTX A6000 48 GiB × 2、NVLink 接続 |
| GPU 2 | RTX 3090 24 GiB |
| 配置確保 | KV 645 MiB + ワークスペース 320 MiB + 安全余裕 1536 MiB = 2501 MiB（約 2.441 GiB） |

## 2. 実機ロード

実行コマンド:

```bash
V2_VERBOSE=1 numactl --interleave=all build_v2/v2-test-loader --load models/UD-IQ1_M
```

最終測定:

| 項目 | 実測 |
| :--- | ---: |
| パース + GPU 重み配置 | **36.953 s** |
| GPU 重み配置のみ | 36.941 s |
| 固定重み | 10.675 s |
| エキスパート重み | 26.233 s |
| 常駐エキスパート GPU 0 | **121 個** |
| 常駐エキスパート GPU 1 | **127 個** |
| 常駐エキスパート合計 | **248 個** |
| 40 層 × 384 エキスパートのポインタ欠損 | **0** |
| 最終空き VRAM GPU 0 | **2774 MiB（2.71 GiB）** |
| 最終空き VRAM GPU 1 | **2558 MiB（2.50 GiB）** |
| エキスパート 1 個分 | **328.36 MiB** |
| ロード中の最小 `MemAvailable` | **107632 MiB（105.11 GiB）** |
| 最終 `MemAvailable` | **114844 MiB（112.15 GiB）** |
| ロードテスト | **PASS** |

GPU 0 / GPU 1 の最終空きは、それぞれ必要予約 2501 MiB を上回る。常駐合計 248 個は、要件で認められた物理最大値 248〜255 個の範囲に入る。

最終空きから予約を差し引いた端数は GPU 0 = 273 MiB、GPU 1 = 57 MiB である。GPU 1 をもう 1 個増やすには約 271.36 MiB 以上の固定重み移動が必要で、GPU 0 に余るのは 273 MiB とわずか 1.64 MiB の窓しかない。attention と共有エキスパートの分割比を変えず、語彙分割を極端に偏らせない実用構成として、今回の常駐最大値は 248 個とする。

## 3. メモリ配置

- GGUF は `MAP_SHARED` + `mmap` で読み、`MAP_POPULATE` は使用していない。
- 固定重みは 7.07 GiB を一度だけホストステージングし、GPU 0 / GPU 1 へ配信する。
- V1 で mirrored 扱いの固定重みは GPU 1 に 1 回だけ配置し、GPU 0 は NVLink peer access で参照する。
- `attn_output_b.weight` は 4096 / 4096 行の均等行分割とし、attention ヘッド分割と整合させる。
- `output.weight` は 80640 / 48640 語彙の非対称列分割とし、GPU 1 の端数を常駐エキスパートへ回した。
- GPU 転送後の元範囲には `POSIX_MADV_DONTNEED` を適用する。
- `per_layer_token_embd.weight` は `mmap` ポインタを保持し、`MADV_HUGEPAGE` を適用する。
- CPU 担当エキスパートも `mmap` ポインタを保持する。

## 4. 依存関係と安全確認

- `ldd` の `libllama` / `libggml` 検索: 一致なし。
- `readelf -d` の `NEEDED`: `libcudart.so.13`、`libstdc++.so.6`、`libgcc_s.so.1`、`libc.so.6` のみ。
- `engine_v2/` 内の `third_party/llama.cpp`、`libllama`、`libggml`、`llama.h`、`ggml.h` 参照: なし。
- `MAP_POPULATE`: なし。
- `MemAvailable`: ロード中最小 105.11 GiB、最終 112.15 GiB で、16 GiB ガードを維持。
- RTX 3090 の V2-M1 ジョブ割当: **0 MiB**。`nvidia-smi --query-compute-apps` に V2-M1 プロセスは表示されない。
- RTX 3090 のシステム全体表示は既存の 36 MiB。`/dev/nvidia2` を開くデスクトップ用途のプロセスが残るため、GPU リセットやプロセス停止は行っていない。

## 5. テスト結果

| コマンド | 結果 |
| :--- | :--- |
| `cmake --build build_v2 -j4 --target v2-test-loader` | PASS |
| `build_v2/v2-test-loader --smoke` | PASS |
| `build_v2/v2-test-loader --unit` | PASS |
| `build_v2/v2-test-loader --metadata` | PASS |
| `ctest --test-dir build_v2 --output-on-failure` | 1 / 1 PASS |
| `uv run --with pytest pytest -q tests` | 9 passed |
| `numactl --interleave=all build_v2/v2-test-loader --load models/UD-IQ1_M` | PASS |

## 6. 結論

V2-M1 の実機合格条件を満たした。ロード時間、常駐数、ポインタ欠損、VRAM 予約、RAM ガード、`llama.cpp` 非依存を確認した。RTX 3090 は V2-M1 ジョブから使用していない。
