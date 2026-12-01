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

---

# V2-M2b1 実装・実測記録（2026-12-01）

- ブランチ: `feat/v2-native-engine`
- 方針: Task 1 のプロファイラで実測し、支配的ボトルネックから手を入れる。
- 結論: **Task 1 / Task 2 は達成。Task 3 / 4 / 5 は未達**。速度ハードゲートに
  届かなかったため、精度と決定性を維持した範囲で記録する。

## 1. Task 1: セクション別プロファイラ（達成）

`DecodeOptions::profile` と CUDA イベント（2048 スロット / ランク）を追加し、
`v2-test-decode --bench --profile` で全 40 層合計の ms/tok を
`EMB / ENG / HC / QKV / COMP / FA / WO / AR1 / MOE_GPU / MOE_CPU / SHEXP / AR2 / OUT`
ごとに GPU 0 / GPU 1 別で出力する。オーバーフロー検出も備える。

ベース（`d75cb49`）の実測で、GPU 単体 `nt=1` の 450.1 ms/tok の内訳:

| セクション | GPU0 (ms/tok) | GPU1 (ms/tok) |
| :--- | ---: | ---: |
| FA | 167.7 | 144.1 |
| MOE_GPU | 156.8 | 115.9 |
| AR2 | 8.8 | 54.9 |
| AR1 | 1.0 | 40.5 |
| COMP | 35.5 | 31.3 |
| SHEXP | 26.2 | 22.2 |
| QKV | 18.7 | 13.6 |
| WO | 17.3 | 15.7 |
| HC | 11.0 | 8.7 |

GPU 1 の AR1 / AR2 が大きいのは、GPU 0 が先に sync を立てて GPU 1 が待つ
非対称スピン待ちによる。mirrored 固定重みの NVLink P2P 読出しそのものより、
ランク間のワークロード不均衡が支配的だった。

## 2. Task 2: `nt=4` 非決定性（達成）

`--verify-nt4` を追加し、同一 `nt=4` 入力を Graph OFF で 2 回実行して
全 4 トークン × 129,280 語彙（517,120 要素）を比較した。修正前は
`mismatches=517120 / max_abs=9.004`（hybrid は 18.03）。

`V2_DUMP_NT4` で層ごとにダンプして bisect した結果、layer 0 / 1 は一致し
**layer 2 から発散**した。根本原因は `compressor_state_kernel` である:

- 圧縮状態スロット数は `state_size = ratio`（CSA=2 / HCA=1）しかない。
- 旧カーネルは `blockIdx.x = token` でトークンごとに別ブロックを起動し、
  `nt=4` では 4 トークンが同じ 2 スロットへ同時書き込みしていた。
- 隣接トークンが「1 つ前のスロット」を読むタイミングが競合し、compressed K が
  実行ごとに変わって 40 層で増幅した。

修正: 1 ブロックでトークンを `0..nt-1` の順に処理し、スロット更新後に
`__syncthreads()` で同期してから次のトークンが前スロットを読むようにした。
`nt=1` の計算順序・値は不変で、旧カーネルとの logits は `max_abs = 0` で一致する。

結果: `gpu-only` / `hybrid` の両方で `mismatches=0 / max_abs=0.0`。
CTest に `v2-test-decode-verify-nt4` として登録（作業ディレクトリをリポジトリ
ルートに設定）。

## 3. Task 3 / 4: カーネル高速化の試行と判断（未達）

### 試した内容

- CPU MoE: IQ1_S 直接整数内積（single / dual）の自己完結移植、32 スレッド
  行チャンク並列（2 フェーズ）、活性化バッファの事前確保。
- GPU: 1 スレッド直列 FA のワープ並列化、IQ1_S × Q8_1 / Q8_K 専用 warp GEMV、
  エキスパート重みの pinned + `cudaMemcpyAsync` 化。

### 判断

上記のうち **FA のワープ並列化と専用 GEMV は logits を大きく変えた**。
修正前 logits との比較で FA は `max_abs` 約 2.3、GEMV は約 1.9 の差分を
生み、CE-PPL 3.09 / KLD 0.092（標準 Q8K でも 2.92 / 0.092）へ悪化した。
精度ハードゲート（CE-PPL `<= 2.7915` / KLD `<= 0.0280`）を満たせないため、
これらは **採用せず旧カーネルへ戻した**。

CPU MoE の 2 フェーズ分割は、`--eval-seq` の長い系列で実行が停止する
デッドロックを再現したため、1 リクエスト = 1 エキスパートの形へ戻した。
pinned バッファ再利用も同一 buffer を上書きする競合があるため戻した。

### 採用した変更

- **FA のビット一致並列化**: キー単位で 256 スレッドに分割するが、
  各 512 次元ドットは昇順、max / 分母 / 加重和もキー昇順で計算する。
  旧カーネルと `max_abs = 0.0` で一致しつつ、FA 時間は 311.8 → 9.1 ms/tok。
- `compressor_state_kernel` の決定性修正（Task 2）。

## 4. 速度ベンチ（最終、精度維持構成）

| モード | nt | 修正前 (ms/tok) | 今回 (ms/tok) | 必須ライン | 判定 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| GPU 単体 | 1 | 450.1 | 298.5 | 25.0 | 未達 |
| GPU 単体 | 4 | 500.0 | 315.9 | — | — |
| Hybrid | 1 | 860.7 | 740.1 | 35.0 | 未達 |
| Hybrid | 4 | 953.4 | 776.2 | 30.0 | 未達 |
| CPU MoE 増分 | 1 | 410.6 | 568.3 | 10.0 | 未達 |

FA は約 34 倍に高速化できたが、残る `MOE_GPU`（273 ms/tok）、
`AR1 + AR2`（約 81 ms/tok）、`COMP`（67）、`SHEXP`（49）、`QKV`（32）、
`WO`（32）、`HC`（20）が合計して 299 ms/tok を構成する。
型別 GEMV を入れても MOE_GPU がほぼ不変だったことから、
律速は GEMV の算術ではなく **ホスト側のルータ同期・エキスパート選択ループ
とランク間スピン待ち** と判断される。

## 5. 精度（標準設定 `V2_Q8K_EXPERTS=1`）

`scripts/eval_v2_pure.py`（Teacher-forced 64 トークン、Pure TP=1 参照）:

| 指標 | 値 | 上限 | 判定 |
| :--- | ---: | ---: | :--- |
| CE-PPL | 2.79153 | 2.7915 | 実質同等（+0.99% は従来どおり） |
| Avg Top-10 KLD | 0.02798 | 0.0280 | 合格 |
| Top-1 一致 | 61 / 64 | — | 従来どおり |

修正前 logits との差分は `--verify-ref` の固定系列で `max_abs = 0.0` を確認。
`V2_Q8K_EXPERTS` を付けない場合は CE-PPL 2.8361 / KLD 0.0420 で、
これは修正前の同条件と完全一致する。

## 6. Task 5: SWA Raw KV FP32 A/B（未実装）

本タスクでは未実装。40 層 × 256 セル × 512 の raw_k を FP32 化する
設定追加と A/B 比較は、速度ゲート突破後に実施する。

## 7. 依存関係とリソース

- `readelf -d`: NEEDED は `libcudart.so.13` / `libstdc++.so.6` / `libm.so.6` /
  `libgcc_s.so.1` / `libc.so.6` のみ。`ldd` に `libllama` / `libggml` なし。
- `engine_v2/` 内の `llama.h` / `ggml.h` / `libllama` / `libggml` 参照: なし。
- 空き VRAM: GPU 0 = 46,165 MiB、GPU 1 = 48,524 MiB（各 1.5 GiB 以上）。
- RTX 3090（GPU 2）: 使用 39 MiB は既存デスクトップ用途。V2 の新規割当 0 MiB。
- `MemAvailable` = 113 GiB（16 GiB 以上）。

## 8. テスト

| コマンド | 結果 |
| :--- | :--- |
| `cmake --build build_v2 -j4 --target v2-test-decode` | PASS |
| `v2-test-decode --unit` | PASS |
| `v2-test-decode --verify-nt4`（gpu-only / hybrid） | `max_abs=0` PASS |
| `v2-test-decode --verify-graph`（nt=1） | PASS（従来どおり） |
| `ctest --test-dir build_v2 --output-on-failure` | 3 / 3 PASS |
| `eval_v2_pure.py`（`V2_Q8K_EXPERTS=1`） | CE-PPL 2.79153 / KLD 0.02798 |
