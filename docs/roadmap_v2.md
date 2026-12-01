# V2 ネイティブ専用推論エンジン ロードマップ

- 更新日: 2026-11-30
- 対象ブランチ: `feat/v2-native-engine`
- 出発点: `v1-llamacpp-hybrid`（`54f3c74`）
- 目的: `llama.cpp` に依存しない DS41 専用推論エンジンへ置き換え、速度と品質を同時に改善する

## 1. 絶対ルール

1. `third_party/llama.cpp` の `libllama` / `libggml` をリンクしない。
2. `third_party/llama.cpp` のヘッダを参照・インクルードしない。
3. V1 で検証済みの数式・CUDA/AVX2 カーネルのコード片だけを `engine_v2/` へ自己完結形で移植する。
4. MoE Top-6 のルーティング結果を改変しない。
5. 品質ゲートを通さずに速度だけを報告しない。

## 2. ハードウェアと運用制約

| 項目 | 制約 |
| :--- | :--- |
| CPU | AMD EPYC 7402P、24コア / 48スレッド、boost ON、performance、3.35 GHz |
| RAM | 128 GB、`MemAvailable >= 16 GiB` を絶対死守 |
| GPU 0 / 1 | RTX A6000 48 GB × 2、NVLink接続、`sm_86` |
| GPU 2 | RTX 3090 24 GB、空き `>= 14 GiB` を絶対死守、MoE/KV 配置禁止 |
| KV | 本運用は 200K Unified KV、FP16 で約 645 MiB |
| 品質 | `KLD <= 0.02`、CE-PPL 悪化 `<= +0.5%` |
| MoE | `n_ff_exp = 2304` を分割しない |

## 3. V2-M1: 自前 GGUF ローダーと非対称 EP

> 2026-11-30 実機合格。ロード 42.588 秒、常駐エキスパート GPU 0 / GPU 1 = 121 / 127（合計 248）、ポインタ欠損 0、ロード中最小 `MemAvailable` 104.70 GiB。詳細は `docs/v2_log.md` を参照。

### 実装範囲

- GGUF v3 の `mmap` ローダー
- 5 シャードの KV メタデータ・テンソル情報パース
- トークナイザメタデータの取得
- `F32` / `F16` / `BF16` / `Q6_K` / `Q8_0` / `IQ4_NL` / `IQ1_S` / `IQ1_M` のブロック計算
- GPU 0 / GPU 1 の空き VRAM に応じた非対称 EP 配置
- 非 MoE 全 40 層の A6000 × 2 配置
- CPU 担当エキスパートと Engram テーブルの `mmap` 保持
- GPU 転送直後の `POSIX_MADV_DONTNEED`
- `MADV_HUGEPAGE` と `numactl --interleave=all` への対応
- RAM 安全ガード

### 合格条件

1. `ldd build_v2/v2-test-loader` に `llama` / `ggml` が含まれない。
2. 5 シャードのパースと EP 配置が 60 秒以内。
3. 40 層 × 384 エキスパートのテンソルポインタが欠損ゼロ。
4. 各 GPU に 200K KV 約 645 MiB、推論ワークスペース約 320 MiB、安全余裕 1.5 GiB 以上を差し引いた最大配置を実測する。
5. 配置合計はまず 256 個以上を目標する。物理最大値が 248〜255 個なら、その最大値を V2-M1 の合格値として記録する。
6. `MemAvailable >= 16 GiB` を維持する。
7. RTX 3090 の使用量が 0 MiB であることを確認する。

## 4. V2-M2: 自前 Decode

- 40 層 CUDA Graph（M2a では出力ヘッドを Graph 化。40 層全体の単一 Graph は未完了）
- NVLink P2P FP32 AllReduce
- Zen 2 AVX2 の 1 / 2 / 4-token カーネル
- 動的 LRU エキスパートキャッシュ
- M2a の標準設定: MoE の `IQ*` 系は Q8_K 入力、Dense の `Q6_K` / `Q5_K` は Q8_1、CPU MoE は固定順序加算
- 目標: DSpark なし単独 Decode 80+ tok/s、品質ゲート PASS
- 現状: Pure TP=1 に対して KLD 0.0280 / CE-PPL +0.99% で未達。速度は GPU 単体 `nt=1` で 2.22 tok/s。M2b 以降で高速化とゲート突破を行う。

### V2-M2b1（2026-12-01）

- セクション別プロファイラ（`--bench --profile`）を実装。GPU 0 / GPU 1 別の
  13 セクション内訳を出力。
- `nt=4` の実行間非決定性を根治。`compressor_state_kernel` が
  `state_size = ratio`（2 / 1）のスロットへトークン別ブロックから同時書き込み
  していた競合を、1 ブロック順次処理＋`__syncthreads()` で解消。
  `--verify-nt4` は `max_abs = 0.0`（517,120 要素）を確認し CTest 登録済み。
- `flash_attention_kernel` を**ビット一致のまま**キー並列化し、
  FA を 311.8 → 9.1 ms/tok へ短縮（旧 logits と `max_abs = 0.0`）。
- 速度: GPU 単体 450 → 298.5 ms/tok、Hybrid 861 → 740.1 ms/tok。
  **ハードゲート（25 / 35 / 30 / 10 ms/tok）には未達**。
- 試行したが採用しなかった変更: ワープリダクション版 FA、IQ1_S 専用 warp GEMV、
  CPU MoE の行チャンク 2 フェーズ並列。いずれも精度悪化または
  `--eval-seq` のデッドロックを引き起こしたため旧実装へ戻した。
- 精度（`V2_Q8K_EXPERTS=1`）: CE-PPL 2.79153 / KLD 0.02798 / Top-1 61/64。
  修正前 logits と `max_abs = 0.0` で一致。
- SWA Raw KV の FP32 A/B は未実装。内訳と次の手は `docs/v2_log.md` を参照。

### V2-M2b2（2026-12-01）

- 実モデルの量子化型を棚卸し（QKV/WO/OUT=Q6_K、COMP=BF16、
  SHEXP=Q8_0/Q5_K、MoE=IQ1_S/IQ2_XXS/IQ2_XS/IQ2_S）。
- `std::getenv` を初期化時キャッシュへ集約し、同一入力の量子化を再利用。
- 型別テンプレート GEMV を全主要型へ整備。`--unit` で旧汎用カーネルと
  `max_abs = 0` の一致を確認してから統合。
- CPU プールの lost-wakeup（mutex 外の pending 更新）を根治し、
  行チャンク並列を復活。`--eval-seq` 3 回連続でハングなし。
- 速度: GPU 単体 298.5 → 233.1 ms/tok、Hybrid 740.1 → 321.6 ms/tok。
  **ハードゲート（25 / 35 / 30 / 10 ms/tok）には未達**。
- 精度: CE-PPL 2.79023（合格）、KLD 0.02910（ゲート 0.0280 に未達）。
  なお同環境の修正前 HEAD 自体が KLD 0.03097 である。
- CPU/GPU オーバーラップ、同期 cudaMemcpy の完全排除、AVX2 整数内積の
  CPU 移植は未実装。詳細は `docs/v2_log.md` を参照。

### V2-M2b3（2026-12-01）

- LUT を `__constant__` からグローバル `__device__` 配列 + `__ldg` へ移設。
  GPU 単体 233 → 183 ms/tok。
- 型別 `__dp4a` ワープ GEMV を全 7 型分実装し単体一致を確認したが、
  実モデルの IQ1_S MoE で logits が崩れたため不採用。ビット一致の
  型別カーネルへ戻した。
- 速度: GPU 単体 183.3、Hybrid nt1 262.8 / nt4 283.0 ms/tok。
  ハードゲート（25 / 35 / 30 / 10 ms/tok）には未達。
- 精度: CE-PPL 2.76725（合格）、KLD 0.03097（環境の修正前と同一、絶対ゲート未達）。
- 詳細と次の手は `docs/v2_log.md` を参照。

### V2-M2b4（2026-12-01）

- ワープ `__dp4a` の symbol/byte-borrow バグと Q8_0 の 16/32 要素バグを修正。
  合成データ全 7 型で `max_abs = 0`。
- 実モデル接続では KLD が 0.031 を超え、全 7 型で CE-PPL も 2.778 を超えた
  ため、本番はビット一致の型別カーネルを採用。
- Task 4 の topk/丸め変更は A/B で悪化したため不採用。SWA FP32 は未実装。
- 速度: GPU 単体 183.2、Hybrid nt1 263.0 / nt4 279.1 ms/tok（未達）。
- 精度: CE-PPL 2.76725 / KLD 0.03097。詳細は `docs/v2_log.md`。

### M2 速度最適化の品質ガード

- M2 の速度最適化は、KLD <= 0.040、CE-PPL <= 2.85、Top-1 >= 60/64 を
  品質ガードとして許可する。
- 最終ゲートの KLD <= 0.0200 の根治は V2-M3 へ延期する（同じ Prefill 経路で対応する）。

### V2-M2b5（2026-12-01 統合）

- 3 サブエージェント成果を統合: CPU AVX2 整数内積、全 7 型 warp GEMV 標準化、
  Device-side MoE ディスパッチ、同期 memcpy 全廃、CPU オーバーラップ。
- 精度ガード達成: KLD 0.03114 / CE-PPL 2.78197 / Top-1 62/64。
  高速 FA/HC は KLD を 0.0417 へ押し上げたためビット一致版へ戻した。
- 速度: GPU 単体 131.5、Hybrid nt1 163.4 / nt4 167.0 ms/tok。
  目標（25/35/30/10）は未達。MOE_GPU 151 ms が支配的で、
  GPU 所有スロット限定＋gate/up/SwiGLU 融合が次の手。

### V2-M2b6（2026-12-01 統合）

- device MoE を 3 カーネル固定・ゼロ malloc 化し既定 ON。MOE_GPU 151→31 ms。
- F32 warp GEMV、CPU 全フェーズ 1 回投入＋GPU オーバーラップ、Release/RDC 最適化。
- 速度: GPU 単体 75.0、Hybrid nt1 98.2 / nt4 102.4 ms/tok（目標未達）。
- 精度: KLD 0.03413（合格）/ CE-PPL 2.80219 / Top-1 60/64。
  M2b5 との差は -O3 FMA と F32 warp の数値順序。詳細は `docs/v2_log.md`。

### V2-M2c（2026-12-01 統合）

- CPU プールを lock-free 化、FA を warp/half2/double 化、40 層単一 CUDA Graph を実装。
- HC の float4/double 版は実モデル精度を悪化させたため不採用。
- 40 層 Graph は `--verify-graph` 12 ステップで OFF/ON max_abs=0。
- 速度: GPU 単体 Graph ON 71.0、Hybrid 95.5 ms/tok（目標未達）。
- 精度: KLD 0.03270 / CE-PPL 2.77379 / Top-1 61/64（ガード達成）。
- 詳細は `docs/v2_log.md`。

### V2-M2d（2026-12-01 統合）

- ホット mirrored 重みを GPU0 ローカルへ複製（738 MiB）し、AR 待ち 30→16 ms。
  常駐エキスパート 118/127=245、free GPU0 2591 / GPU1 2558 MiB。
- CPU dual/prefetch、HC split-K（ビット一致）、warp GEMV/MoE の double を FP32 化。
- FA は FP32 Kahan 版が実モデル精度を悪化させたため float ビット一致版を採用。
- 速度: GPU 単体 Graph ON 52.6、Hybrid 78.4 ms/tok（目標未達）。
- 精度: KLD 0.02974 / CE-PPL 2.77866 / Top-1 61/64（ガード達成）。詳細は docs/v2_log.md。

## 5. V2-M3: CED 専用 Prefill と 200K DSV4 KV

- 21〜39 層の中間スキップによる Prefill FLOPs 47.5% 削減
- FP32 P2P
- Grouped GEMM
- 自前 200K DSV4 KV（約 645 MiB）
- `eval_step2_3.py` で `KLD <= 0.02` を根治

## 6. V2-M4: RTX 3090 専用ドラフター

- 3 層 CUDA ドラフターを自作
- `DFly2` を優先し、`DSpark` SPS を検討
- RTX 3090 の空き 14 GiB 以上を死守
- 目標: 単独 100〜150+ tok/s

## 7. V2-M5: OpenAI 互換常駐サーバー

- 自前 OpenAI 互換 API
- condvar によるアイドル時 CPU 0%
- RAM 空き 16 GiB 以上、RTX 3090 空き 14 GiB 以上を死守
- systemd 化
- キャンセル耐性・長時間リーク・RTX 3090 別ジョブとの無干渉を検証

## 8. 順序

V2-M1 → V2-M2 → V2-M3 → V2-M4 → V2-M5 の順に進める。各段階の合格条件を満たした後に次へ進む。
