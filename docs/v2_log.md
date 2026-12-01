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
| パース + GPU 重み配置 | **42.588 s** |
| GPU 重み配置のみ | 42.575 s |
| 固定重み | 13.171 s |
| エキスパート重み | 29.371 s |
| 常駐エキスパート GPU 0 | **121 個** |
| 常駐エキスパート GPU 1 | **127 個** |
| 常駐エキスパート合計 | **248 個** |
| 40 層 × 384 エキスパートのポインタ欠損 | **0** |
| 最終空き VRAM GPU 0 | **2761 MiB（2.70 GiB）** |
| 最終空き VRAM GPU 1 | **2558 MiB（2.50 GiB）** |
| エキスパート 1 個分 | **328.36 MiB** |
| ロード中の最小 `MemAvailable` | **107216 MiB（104.70 GiB）** |
| 最終 `MemAvailable` | **114409 MiB（111.73 GiB）** |
| ロードテスト | **PASS** |

GPU 0 / GPU 1 の最終空きは、それぞれ必要予約 2501 MiB を上回る。常駐合計 248 個は、要件で認められた物理最大値 248〜255 個の範囲に入る。

最終空きから予約を差し引いた端数は GPU 0 = 260 MiB、GPU 1 = 57 MiB、合計 317 MiB である。エキスパート 1 個分は 328.36 MiB なので、固定重みの総量を変えずにはもう 1 個を収められない。この実測での常駐最大値は 248 個とする。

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
- `MemAvailable`: ロード中最小 104.70 GiB、最終 111.73 GiB で、16 GiB ガードを維持。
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

---

# V2-M2a 実測記録（2026-12-01）

## 1. 標準設定

- MoE の `IQ1_S` / `IQ1_M` / `IQ2_XXS` / `IQ2_XS` / `IQ2_S` は Q8_K（256 要素ブロック）入力。
- Dense の `Q6_K` / `Q5_K` は Q8_1（32 要素ブロック）入力のまま。
- CPU MoE はリクエストごとに独立バッファへ書き出し、`wait_idle()` 後に `k = 0..5` の固定順序で合算して決定化。
- `V2_Q8K_EXPERTS=1` を標準とし、`V2_Q8K_ALL=1`（Dense も Q8_K）は実験用で採用しない。

## 2. 品質ゲート（Pure TP=1 参照）

`scripts/eval_v2_pure.py`、`benchmarks/results/v2_pure_eval_qa.json`:

| 指標 | 値 | 上限 |
| :--- | :--- | :--- |
| Avg Top-10 KLD | 0.0280 | 0.02 |
| CE-PPL | 2.7915（+0.99%） | +0.5% |
| Top-1 一致 | 61 / 64 | — |

参考: `V2_FORCE_GEMV_FP32=1` では KLD 0.0476 / CE-PPL 2.8488（+3.06%）/ Top-1 59/64 で、FP32 活性化は採用しない。

## 3. CUDA Graph

- `options.use_graph` で切替。出力ヘッド（hc_pre → RMSNorm → `output.weight` GEMV）を rank ごとに capture / replay。
- `build_v2/v2-test-decode --verify-graph`: `nt=1` の 2 ステップ連続で OFF/ON `max_abs = 0`（<= 1e-5）。
- `nt=4` は既存の実行間非決定性により比較不能。40 層全体の単一 Graph 化は M2b 以降の課題。

## 4. 速度（`numactl --interleave=all --bench`）

| モード | nt | ms/tok | tok/s |
| :--- | :--- | :--- | :--- |
| GPU 単体（CPU MoE スキップ） | 1 | 450.1 | 2.22 |
| GPU 単体 | 4 | 500.0 | 2.00 |
| CPU+GPU ハイブリッド | 1 | 860.7 | 1.16 |
| CPU+GPU ハイブリッド | 4 | 953.4 | 1.05 |

層別プロファイルの計測器は未実装。mirrored 固定重みの NVLink P2P 読出しが支配的かどうかは未検証。

## 5. 依存関係とリソース

- `readelf -d` / `ldd` に `libllama` / `libggml` なし。NEEDED は `libcudart.so.13`、`libstdc++.so.6`、`libm.so.6`、`libgcc_s.so.1`、`libc.so.6` のみ。
- 実行中空き VRAM: GPU 0 = 2.74 GiB、GPU 1 = 2.56 GiB（各 1.5 GiB 以上）。
- RTX 3090（GPU 2）: V2 の新規割当 0 MiB。システム表示 39 MiB は既存デスクトップ用途。
- `MemAvailable` = 113 GiB（16 GiB 以上）。待機時アイドル CPU 98.5%。

## 6. テスト

- `v2-test-loader --smoke` / `--unit` / `--metadata`: PASS
- `v2-test-decode --unit`: PASS
- `ctest --test-dir build_v2 --output-on-failure`: 2 / 2 PASS
- `v2-test-decode --verify-graph` (`nt=1`): PASS
