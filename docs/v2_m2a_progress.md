# V2-M2a 進捗（2026-12-01）

## 実装状態

`feat/v2-native-engine` 上で、llama.cpp 非依存の V2-M2a（40 層ネイティブ decode）を実装中。
Task 1〜8 は完了済み（`ef3e34b` まで）。今回の_progress で Task 9 の数値デバッグを進めた。

## 確定したバグ修正（11 件）

| # | 箇所 | 内容 |
|---|---|---|
| 1 | `P2pAllReduceRing` | `set_step` の基底が forward ごとに 1 しか進まず 80 call/step と sequence が重複。`step_sequence += 80` に修正 |
| 2 | 層バッファ | 最終 `l_out` を `input_buffer` に書いて ping-pong が崩れていた。`output_buffer` へ書くよう修正 |
| 3 | Engram | `engram_gate.weight` の参照を `i*4+stream` → `i + stream*n_embd` に修正 |
| 4 | Engram | dot スケールを `1/sqrt(512)` → `1/sqrt(n_embd)` に修正 |
| 5 | Engram | `head_offsets` / `head_vocab_sizes` は 2 層 × 24。Layer 14 で先頭 24 要素を流用していたため `e*24 + column` に修正（L14 の 270% → 41%） |
| 6 | RoPE | `compress_ratios[layer] != 0` の層は compressed RoPE（base 160000）を使うよう層別切替 |
| 7 | RoPE | YaRN ramp は相対次元 `iw = i0 - offset`。絶対 `i0` を使っていたのを修正 |
| 8 | Indexer | top-k スロットを `visible` 個しか初期化せず gather/combine が 512 個読んでいた。全スロット初期化 |
| 9 | ビルド | `-use_fast_math` を除去（rsqrt/exp/RoPE の丸めが 1e-4 を超えていた） |
| 10 | HC Sinkhorn | 初期 softmax の軸が逆（V1 は ne0=dst、V2 は src で正規化）。`comb` の 3% → 5e-8 |
| 11 | Engram 共有バッファ | 2 rank 共有のホスト行バッファへの H2D を同期コピーに変更、`ones_hc` も同期化 |

## 数値確認

- V2 の `shexp` は同一入力なら純粋 FP32 と **4.6e-7** で一致（量子化・`1280/1024` 分割・SwiGLU はクリーン）。
- Layer 7 に正解 `l_out-6` を注入した単層確認: `q`/`kv` 1e-7、`attn_out` 2.2e-3、`ffn_norm` 3.7e-3。差は attention コア（ggml CUDA FA の online softmax / derope）に由来。position 0 の圧縮 K は V1 でも無効（有効化すると悪化）で V2 のスキップは正しい。
- V1 増分 decode 参照に対して: KLD 約 0.086、CE-PPL 4.26（参照 4.48）。当初の PPL 87.5 から大幅改善。

## Pure TP=1 品質ゲート（`scripts/eval_v2_pure.py`）

`benchmarks/results/ref_teacher_forced_64tok_pure.json`（PPL 2.7641）に対して:

| 指標 | 結果 | 上限 |
|---|---|---|
| Avg Top-10 KLD | 0.0876 | 0.02 |
| CE-PPL | 2.9043（+5.07%） | +0.5% |
| Top-1 一致 | 59/64 | — |

`V2_FORCE_GEMV_FP32=1` では KLD 0.0887 / PPL 2.946（+6.58%）で、**GEMV 量子化は原因ではない**。

## 再利用ハーネス

- `v2-test-decode --eval-seq <tokens.txt> <out.json>`: 系列ごとに位置をリセットして 1 token ずつ decode、`target_logprob` と top-10 を JSON 出力。
- `scripts/eval_v2_pure.py`: `eval_step2_3.py` と同一の KLD / CE-PPL 計算で Pure 参照と比較。
- `V2_INJECT_LAYER` / `V2_FORCE_GEMV_FP32` / `V2_DUMP_POS` 等のデバッグ env は M2b〜M5 でも利用可。

## 残件

- 品質ゲート未達の要因は高精度化前の演算順・量子化差。`dp4a` の採用は V2-M2b3 で承認済みで、`engine_v2/` 内のクリーンな CUDA カーネルとして積極活用する。
- Step 3（CUDA Graph ON/OFF 一致、ベンチ、`readelf -d`、VRAM/RAM/RTX 3090 0 MiB 確認）はゲート判定待ち。
- 一時的な `build_v2_asan/` は未追跡のまま残存（削除は未実施）。
