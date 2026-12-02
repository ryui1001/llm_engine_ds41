# 5 大ボトルネックの原因特定と対策調査

- **調査日**: 2026-11-30
- **目的**: DeepSeek-V4.1-Flash（`UD-IQ1_M` × A6000×2 NVLink ＋ EPYC 7402P ＋ RTX 3090 DSpark 専任・KV 200K 運用）の 5 大ボトルネックについて、ローカルソース・ローカル記録・公開 OSS 実装を調査し、工数対効果の高い対策を抽出する。
- **制約**: 調査のみ。GPU 起動、ビルド、既存ファイルの変更、コミットは行っていない。

---

## 0. はじめに: 前提の事実修正

ご提示の前提のうち、ログと一致しない点を先に修正する。

| 項目 | ご提示の前提 | ログ上の事実 |
| :--- | :--- | :--- |
| 2,347 MiB のワークスペース OOM | 200K KV のケース | **300K KV ＋ 既定 `-ub 512`** のケース（`logs/ab_s2_q8_n248.log:15` など、`scripts/ab_regression.py:72-77` 由来） |
| 現行 200K の計算バッファ | 約 2,347 MiB | **410.71 MiB**（`logs/m4_ab_probe_240.log:5480-5482`、`-ub 8`） |
| 200K `N_gpu=248` の OOM 箇所 | 計算グラフワークスペース | **DS41 カスタムエンジンの `d_work`（384 MiB）**。`ds41_engine_create` 内の `cudaMalloc`（`logs/m4_ab_probe_248.log:8446-8448`） |
| 200K `N_gpu=256` の OOM 箇所 | 計算グラフワークスペース | **KV バッファ 375 MiB**。`ggml-backend-meta.cpp:1895`、CUDA0 への確保失敗（`logs/m4_ab_probe_256.log:3356-3358`） |

したがって「`-b` / `-ub` 調整で 1〜1.5 GB 削れる」という余裕は、現行の 200K／`-ub 8` 構成には残っていない。1.7 GiB 規模の削減は 300K／`-ub 512` という別構成との比較値である。

---

## 1. ボトルネック別の原因特定と既存エンジン比較

### ① VRAM 偏りによる `N_gpu=240` の壁

**計算バッファの算出経路（事実）**

- `llama-context.cpp:800-942` の `sched_reserve()`。`:814` で `n_tokens = min(cparams.n_ctx, cparams.n_ubatch)` とし、**PP 予約グラフのサイズは `-ub` で決まる**。`:862-866` で PP グラフ、`:898` で TG グラフ、`:909-924` で再予約、`:931-941` でサイズをログ出力。
- `ggml-alloc.c:823-946` の `ggml_gallocr_reserve_n_impl()` が生存テンソルの合計ピークを算出。
- `ggml-backend-meta.cpp:1820-1843`、特に `:1836` が**同じサイズを全 simple buft（CUDA0 / CUDA1）へ複製確保**する。Xorg 1.25 GB を抱える GPU0 が先に OOM する直接の仕組み。

**実測値の対応（事実）**

| 構成 | Meta compute buffer | 出典 |
| :--- | ---: | :--- |
| 200K / `-ub 8` / `-np 2` | **410.71 MiB** | `logs/m4_ab_probe_240.log:5480-5482` |
| 300K / `-ub 8` / `-np 2` | 615.42 MiB | `logs/milestone4_server_20261129T162600Z.log:3208, 5475` |
| 300K / `-ub 512`（既定） | 2,346.82 MiB | `logs/ab_s2_q8_n248.log:15` |
| 8K / `-ub 512` / `-np 1` | 294.77 MiB | `logs/test_256_dspark.log:3204, 3460, 5471` |

200K → 300K で 1.499 倍（= 153600 / 102400）であり、`n_kv` にほぼ線形。主要因は `build_kq_mask()`（`llama-graph.cpp:36-52`）と `dsv4_build_comp_inputs()`（同 `:1155-1182`）の `[n_kv, n_tokens/n_stream, 1, n_stream]` マスク／スコア系テンソルと推測されるが、個別内訳はログがなく**未確認**。

**`-b` / `-ub` の効き方（事実）**

- `-ub`: 直接効く。300K で 512 → 8 は 1,731.40 MiB 削減。現行 200K は既に `-ub 8`。`-ub 4` は 100〜200 MiB の粗い推測で実測なし。DS41 カスタム経路の下限は `ds41-forward.cu:1730` の `MAX_BATCH = 8`、`:2609` の `nt > MAX_BATCH` 拒否、DSpark 検証が 4 トークン（sampled 1 ＋ draft 3）である点に注意。
- `-b`: ほぼ効かない。`llama-context.cpp:355` で `n_outputs_max` になるだけ。DS41 の `n_batch` 依存バッファ（`:1533` の `layer_inp_dev`、`:1602` の `h_nextn_dev`）は現行 `-b 16` で 1 MiB 以下。
- llama.cpp 本家 issue #27953 も「compute buffer は `--ubatch-size` が支配、`--batch-size` は大きくてよい」と説明している（https://github.com/ggml-org/llama.cpp/issues/27953）。

**削れない固定枠（事実）**: `ds41-forward.cu:1730-1732` の `WORK_BYTES = 384 MiB` を rank 0/1 の両方に確保（`:2502-2548`）、`d_logits` も約 3.94 MiB × 2。`N_gpu=248` の OOM はこの `d_work` であり、`-b/-ub` では解消しない。

**非対称 EP の制約（事実）**

1. `DS41_GPU_EXPERTS` は単一グローバル値で、`llama-model-loader.cpp:1484-1493` が全バッファの `ne[2]` を同じ値に書き換える。
2. TP ではエキスパート次元がミラー、FFN 次元が分割（`llama-model.cpp:677-688` の axis1 / axis0、`:1044-1070` の `-ts` 累積比率）。`-ts 40,48` で 1024 / 1280。
3. ルーティング表も rank 共通（`ds41-hybrid-moe.h:58-87`、`ds41-forward.cu:2544-2547`、`ds41-custom-engine.cpp:252-255`）。
4. **GPU 間の expert dispatch が存在しない**（`ds41-forward.cu:1564-1571` はローカルスロット前提、CPU mailbox は rank 0 のみ、`:2436-2437` の P2P は dense 部分和のみ）。

明示的な「2 等分強制」コードはないが、「全デバイス同一 `ne[2]` ＋ axis1 ミラー」という構造が制約になっている。真の EP（116 / 136）ができれば expert 重みは約 47% 減る試算だが、実装には `AXIS_2` 分岐、rank 別 `register_layer()`、Expert AllToAll / combine が必要で工数は大。

**他エンジン比較**: Strata は `tensor parallel 2 -> 1` にフォールバックして実質レイヤ分割し、GPU ごとに非対称な expert cache（3654 / 2904）を持つ（`reports/deepseek-q6k-tuning-20261108/arms/baseline/engine.log:2, 10-11`）。公式 `docs/MULTI_GPU.md` の `layer_split auto` は空き VRAM に比例して境界を探索する（https://github.com/Niko1221/Strata/blob/main/docs/MULTI_GPU.md）。PR #5246 は FFN ブロックの不均等配分（1280/1024 等）を説明する（https://github.com/Niko1221/Strata/pull/5246）。vLLM は不均等 GPU 分割に PP を推奨し、EP は既定均等（https://docs.vllm.ai/en/stable/serving/parallelism_scaling/、https://docs.vllm.ai/en/stable/serving/expert_parallel_deployment/）。llama.cpp は `-ts` の比率指定と tensor split での `--fit` 非対応を明記（https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md）。Strata 流のレイヤ分割は DSpark が layer 37〜39 の補助 hidden state を読む制約と衝突する点に注意。

### ② `-sm tensor` TP=2 の KLD 乖離（0.04〜0.06）

**最大原因: AllReduce の BF16 往復（事実）**

- `ggml-cuda/allreduce.cu:432-435` に `p->bf16_threshold = ggml_cuda_ar_env_u64("GGML_CUDA_AR_BF16_THRESHOLD", 1);` とあり、**既定 1 バイトで全 F32 AllReduce が BF16 化**される。`:765-777` の判定、`:190-192, 218-220` の加算前丸めが該当。
- 1 トークンあたり 120 回（40 層 × 3 回、`docs/phase4_diagnosis.md:22`）。実ログは `NCCL not compiled in; falling back to internal AllReduce` を繰り返し記録（例 `logs/m4_ab_probe_240.log:3224-3225`）。
- 逆にカスタム Decode の FP32 決定的 P2P AllReduce は 0 bit 誤差（`benchmarks/log.md:187-189`）で TP=1 に整合しており、切り分けが取れている。

**分割テンソルと軸（事実、`llama-model.cpp`）**

| テンソル | 軸 | 行 |
| :--- | :---: | :--- |
| `attn_q_b.weight`（wq_b） | axis 1（ヘッド） | `:570-571` |
| `attn_output_a.weight`（wo_a） | axis 2（グループ） | `:573-574` |
| `attn_output_b.weight`（wo_b） | axis 0（LoRA rank） | `:576-577` |
| `attn_output.weight` | axis 0 | `:643-645` |
| `ffn_up/gate(_exps).weight` | axis 1（n_ff） | `:677-679` |
| `ffn_down(_exps).weight` | axis 0（n_ff） | `:686-688` |
| `output.weight`（lm_head） | axis 1（語彙） | `:697-699` |
| KV / DSV4 state | MIRRORED | `:562-566` |

`IQ1_S` / `IQ1_M` のブロックサイズは `QK_K = 256`（`ggml.c:865-880`）。分割粒度は `lcm(256,128) = 256`（`llama-model.cpp:1014-1024`）、分割点は `:1062-1066` で 256 境界に切り捨てられる。2304 は **1024 + 1280** に分かれ、ブロック跨ぎは起きない。したがって「量子化ブロック境界が壊れる」仮説は支持されない（中〜弱）。

**トークン位置の実測証拠**: `scripts/eval_step2_3.py:66-69` の 3 ドメイン構成で、キャッシュミスによる再 Prefill 位置の KLD が突出する。

| 位置 | KLD | 経路 |
| :---: | ---: | :--- |
| tok 21, 22 | 0.0005, 0.0005 | Decode（キャッシュ命中） |
| tok 23（math 先頭） | 0.1241 | 再 Prefill |
| tok 44, 45 | 0.0001, 0.0002 | Decode |
| tok 46（summary 先頭） | 0.3926 | 100% llama.cpp Prefill 経路 |
| tok 47, 48 | 0.1321, 0.4564 | Prefill 直後 |

`benchmarks/log.md:238` にも「tok 46 は `ds41_custom_engine` を 1 回も通らない」と記録。KLD は境界で跳ねて Decode で減衰する形で、**Prefill の BF16 AllReduce が隠れ状態と KV を汚す**モデルと整合する（根拠 強）。

**`N_gpu` との結びつき（重要）**: `benchmarks/log.md:500` では `N_gpu=256` の KLD 0.0396 に対し、`N_gpu=240` は 0.0636。GPU 常駐エキスパートを減らしたことによる CPU expert（IQ1_S AVX2）の数値差が 0.024 程度を説明する（中〜強）。つまり **①の VRAM 壁を解消し `N_gpu` を戻すことが、②の KLD 改善にも直結する**。

**EP=2 非分割化で解消する範囲**: Decode 側は既に EP 非分割＋FP32 P2P でほぼ解消済み（Layer 0 `1.49e-07`、Layer 20 `1.18e-02`、`benchmarks/log.md:296`、Long-gen 一致率 19.75% → 80.25%、同 `:269`）。Prefill 側は meta backend を通る限り `ffn_*_exps` は分割されたままで、`wo_b` と `ffn_down_shexp` の BF16 AllReduce（各 40 回/tok）が残るため、EP 化だけでは 0.04 は消えない（根拠 強）。

未確認: `GGML_CUDA_AR_BF16_THRESHOLD=0` の A/B、Prefill のみ exps を非分割にした実験、AllReduce 対象テンソルの実機ダンプ、NCCL 有効ビルドの挙動。

### ③ CPU MoE（Zen 2 AVX2 / `IQ1_S`）の小バッチ・Prefill

**我々の実装は方向性として本家と一致（事実）**: `ds41-hybrid-moe.cpp:163-259` で gate/up 同時内積、`:261-384` で 2 トークン × gate/up の 4 内積を 1 回の `iq1s_grid` 展開で実行、`:626-821` が 1 トークン GEMV、`:823-1051` が `nt<=8` の `compute_batch_experts`。**:1227-1295 の `for (int t = 0; t < prefill_n_tokens; ++t)` が 1 トークンずつ呼ぶ箇所**が Grouped GEMM 化の対象。上限は `MAX_BATCH_EXP = 48` / `tok_idx[8]`（`:577-587`）。

**帯域試算（推算）**: 1 expert は 35.4M MAC、0.362 ms（`benchmarks/log.md:277-278`）。IQ1_S の重み 5.4〜9.1 MB/expert とすると実効 15〜25 GB/s で、67.5 GB/s（`docs/hardware_profile.md:74`）の 22〜37% しか使わずデクオンタイズ律速。nt=4 で重みを使い回すと 60〜100 GB/s に達し帯域律速へ移行するため、**利得は 2.3〜3 倍で頭打ち**。我々の Batch-4 実測 4.77 ms（シーケンシャル 10.95 ms 比 2.3 倍、`benchmarks/log.md:303`）は妥当な上限近傍。

**他エンジン比較**

| エンジン | 手法 | 実測 | 出典 |
| :--- | :--- | :--- | :--- |
| llama.cpp 本家 | `forward_mul_mat_id` が expert 単位に行をグルーピング、入力を PARAM_TYPE へ 1 回量子化（`ggml-cpu/repack.cpp:4783-4915`） | IQ1_S は repack 対象外 | ローカルソース |
| ik_llama.cpp | IQ1_S 対応 `iqk_mul_mat` | AVX2 32 スレッド pp512 209.49 → 484.99 tok/s（2.315 倍） | https://github.com/ikawrakow/ik_llama.cpp/pull/212 |
| ik_llama.cpp | dequant ＋ F32 GEMM | PP 2.28〜3.15 倍、MoE で PP +約35% | PR #482 / #488 |
| ik_llama.cpp | fused up/gate、combine を CPU 完結 | PP +3〜4%、CPU→GPU コピー 9.4 GB → 1 GB、pp2048 +約20% | PR #229 / #2901 |
| ktransformers | AVX2 Llamafile backend、物理コア数指定、動的 expert 再配置 | Zen2 は AMX 系カーネル非該当 | https://github.com/kvcache-ai/ktransformers/blob/main/kt-kernel/README.md |
| Strata | CPU MoE カーネル詳細は公開情報で未確認 | 4 トークン検証 243.87 ms（1 トークン比 9.5 倍） | 前回レポート `docs/kv_and_strata_research.md:125` |

**定量見積もり**: M4 verifier の `nt=4` は CPU MoE 36.0〜99.4 ms、検証ステップ 51.8〜84.2 ms（中央 65 ms、`benchmarks/log.md:489-494`）。既存 `compute_batch_experts` を接続すれば CPU MoE 16〜43 ms／検証 32〜50 ms、さらに 4 トークン共有＋dequant GEMM で 7〜19 ms／25〜35 ms と見込む。ドラフト 1 回 4.50〜5.02 ms なので、検証 30 ms なら accept length 1.2 でも約 25 ms/tok（40 tok/s）。130 tok/s には accept length 3 以上と KLD 改善が必須。

**Prefill 1,000+ tok/s の到達性**: Hot-312 構成の 540 tok/s では CPU MoE は約 0.26 ms/tok と推算され、Grouped GEMM 2.3 倍でも 600〜650 tok/s どまり。現在の 200K／`N_gpu=240` は CPU expert 約 21/tok（7.6 ms/tok）で 130 tok/s 相当、Grouped GEMM 後も約 300 tok/s。1,000 tok/s には CPU expert ≤ 0.8/tok（`N_gpu ≥ 320` 相当）と GPU 側の 1 ms 化が必要で、**Grouped GEMM 単独では届かない**。Prefill 512 トークン分のワークスペースは約 27 MB で RAM は十分（`ds41-hybrid-moe.cpp:559-562, 577-587` の動的化が必要）。`-t 32` が最速で `-t 48` は 3.7 tok/s に激減（`benchmarks/log.md:86-87`）。

### ④ GPU 単体 Decode（14.5〜16.8 ms）の残り削りしろ

**最優先: MoE / Shared Expert の `gate+up+SWIGLU_CLAMP` 融合（事実）**

- 現状は `ds41-forward.cu:2386-2390` で `run_mul_mat_id(gate)` → `run_mul_mat_id(up)` → `ds41_swiglu_clamp_kernel` の 3 呼び出し、Shared Expert も `:2414-2417` で同様。
- 既存 API `ggml_cuda_mul_mat_vec_q(..., &fusion)` が `mmvq.cu:1545-1627` にあり、`fusion.gate` 指定で同一 K ループに gate を積み SWIGLU_CLAMP を適用（`:704-830, 1136-1166, 1168-1198`）。引数型は `common.cuh:1504-1529`、数式は `unary.cuh:118-123` が `ds41-forward.cu:510-522` と完全一致。**nt=1 はビット一致期待**。
- `ggml_cuda_try_fuse` は cgraph ループ内（`ggml-cuda.cu:3384`）だけで、我々の `ggml_cuda_compute_forward` 直呼び経路では発火しない。したがって本家 API を直接呼ぶ必要がある。
- sm_86 の IQ1_S は融合テンプレート対象（`mmvq.cu:1393-1543`）。上流 PR も PPL bit-identical と報告（https://github.com/ggml-org/llama.cpp/pull/27621、#31188、#16847）。Strata PR #1097 はカーネル時間 30.4 → 14.8 μs だが E2E はノイズ内で、sm_86 のグループ変更が長コンテキスト decode を 3〜4% 遅くしたとの注意もある。
- 工数: `ds41-forward.cu` 1 ファイル約 30 行。効果見積もり **0.6〜1.4 ms/tok（4〜8%）**。

**Q8_1 入力量子化の共有（後回し）**: `mmvq.cu:1640-1647` が呼び出しごとに量子化。上流 PR #25441 は「Q8_1 is perf-neutral」と明記し、unsloth PR #416 で約 +1.6%。工数中、効果 0.1〜0.3 ms/tok（0.6〜2%）。手法 1 で gate/up の重複は解消されるため残るのは `wq_a` + `wkv` のみ。

**既に実装済みで追加作業不要**: `run_rms_norm_mul` 対応カーネル（`ds41-forward.cu:120-151`、メインループ `:1934, 1961, 2326, 2447` で直接呼び出し）、`hca/hcf` float4 化、`permute` スキップ、`output_split` 2GPU 化、Pinned Host 化、graph_cache LRU（`benchmarks/log.md:259-264`）。Step 4-3b と重複。

**副次的観測**: `DS41_SKIP_CPU=1` プロファイルで AllReduce が `ar1=1.10 / ar2=0.99 ms`（計約 2.1 ms、全体の 10%）で、設計予測 0.25〜0.35 ms を大幅超過。スピン待機／`__threadfence_system` 由来の可能性があるが**未確認**。また 13 区間プロファイラは区間ごとに `cudaEventSynchronize` を実行し（`ds41-forward.cu:1791-1798`）、約 3〜4 ms のオーバヘッドが乗るため絶対値は補正が必要。

### ⑤ 常駐運用（Milestone 5）の省電力・無干渉設計

**アイドル待機の既存パターン（事実）**

- llama.cpp サーバ: `server-queue.cpp:283-371` が `std::condition_variable` ＋ `wait_for(1 s)`（`:294, 359-361`）、`:331-356` が深い睡眠で `wait(lock, 述語)` により無期限ブロック、`:115-129` が起床。ワーカも `:168-212` で cv 待ち、スピンなし。`server-common.cpp:2346-2357` の `poll()` タイムアウト、`server-stream.cpp:193, 360` の `cv.wait_for` も同系。
- **本来のハイブリッド待機は `ggml-rpc.cpp:800-814`**: `RPC_BUSY_SPIN_IDLE_TIME = 100 ms` の間だけ `try_pop()` ＋ `rpc_cpu_relax()`、以降はブロッキング `queue.pop()`。`transport.cpp:462-470` も 100 ms スピン後にイベント待ちへ移行。
- `n_idled` という識別子は存在しない（近いのは `server-task.h:638` の `n_idle_slots`、`server-context.cpp:3542` の `all_idle`）。`GGML_SCHED_*` は待機機構ではなくグラフ再確保デバッグ／スレッド優先度の設定。

**我々の退行（事実）**: `ds41-hybrid-moe.cpp:1298-1303` と `:1310-1318` が `idle_spins > 5000000000ULL` まで `__builtin_ia32_pause()` を回し、到達後も 100 μs スリープして即カウンタを 5e9 に戻す。実質常時スピンで、32 スレッド（`logs/test_256_nodspark.log:3194`）が物理 24 コアを占有する。過去パッチではしきい値 1,000,000 だったが `step4_3b_speed_80tps.patch:5461, 5475` 等で 5e9 に変更された。一方 Engram ワーカー（`ds41-custom-engine.cpp:67-113`）と Prefill 待ち（`ds41-hybrid-moe.cpp:1934`）は既に condvar 化済みで、**Mailbox だけが取り残されている**。

**Strata（事実と公開情報）**: ローカルでは 22 workers を CPU 1-22 に 1 スレッドずつ、host を CPU 0 に配置し、worker はスピン待ち（`reports/strata/default-engine.log:34-39`、`engine-help.txt:215-218`）。公開 `docs/DETAILS.md` の `STRATA_STAGER_SLEEP=1` は全体 CPU 77〜90% → 21〜25% を報告するが、これは **staging 中**の数値で定常アイドル値ではない。`--idle-unload 600` は 600 秒でモデルをアンロードし VRAM を返す（https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md）。

**`--cache-ram` の注意点（事実）**

| # | 内容 | 根拠 |
| :---: | :--- | :--- |
| 1 | 既定 8192 MiB、`-1` 無制限、`0` 無効 | `common/common.h:664`、`tools/server/README.md:171` |
| 2 | 1 エントリが上限超えなら丸ごとスキップ | `server-slot-sched.cpp:84-108` |
| 3 | サイズ超過時は挿入順で最古から追い出し（スロット LRU とは別） | `server-slot-sched.cpp:123-131, 277-284` |
| 4 | トークン上限は起動時に `n_ctx`、保存時に動的緩和 | `server-context.cpp:1636`、`server-slot-sched.cpp:286-299` |
| 5 | `bad_alloc` 時は上限を現在サイズの 40% に**恒久的**に引き下げ | `server-slot-sched.cpp:136-149` |
| 6 | 保存は完全 state（target ＋ draft）。DSV4 の raw KV・CSA/HCA 圧縮 K・F32 コンプレッサ状態を含む | `server-context.cpp:353-383`、`llama-kv-cache-dsv4.cpp:1715-1747` |
| 7 | `PARTIAL_ONLY` はロールバック専用で圧縮 K を保存しない。FULL と混ぜて read すると例外。**`--cache-ram` の復元に PARTIAL は使えない** | `include/llama.h:932`、`llama-kv-cache-dsv4.cpp:1728-1746, 1769-1772` |
| 8 | `--cache-reuse` は DSV4 で無効だが、`--cache-ram` は state save/restore 方式なので shift 不要で動く。両者を混同しない | `server-context.cpp:1444-1454`、`llama-kv-cache-dsv4.cpp:1572-1576` |
| 9 | `--cache-idle-slots` は non-unified では KV を VRAM に残したまま（RAM にコピーを publish するだけ）。我々は `-kvu` を付けないので **VRAM は減らない** | `server-context.cpp:1688-1701, 1831-1852, 1890-1895` |
| 10 | 実測 state サイズは約 0.048 MiB/tok（main）＋ 0.006 MiB/tok（draft）。100K × 3 セッションは約 16 GiB で 8 GiB 上限を超過し追い出しが発生する | `logs/milestone4_server_20261129T164315Z.log:13803, 15474` |
| 11 | RAM ガード（MemAvailable < 6 GiB 停止、CPU 再量子化 95 GiB 上限）を無効化しない | `AGENT.md:5-19` |

**RTX 3090 無干渉**: DSpark 使用時 7,602〜7,956 MiB、空き **16,171 MiB** を維持（`benchmarks/log.md:386, 465`）。起動スクリプトはロード前 22 GiB 以上、ロード後 14 GiB 以上の空きをガード（`scripts/test_milestone4_dspark.sh:43-57, 128-132, 201-203`）。Mailbox の 32 スレッドに CPU アフィニティがなく、3090 の NUMA node 1（CPU 6-11 / 30-35、`docs/hardware_profile.md:65`）も食う点が未解決。

**効果見積もり（未測定）**: condvar 化でアイドル CPU が約 3,200%（32 スレッド）から 0〜1% へ。GPU→CPU 通知を `cudaLaunchHostFunc` で入れれば起床遅延は数 μs、入れなければ最大 500 μs（1 トークン 14 ms 比 0.7%）。VRAM 削減は 0。

---

## 2. 工数対効果マトリクス（Impact vs Effort）

Quick Win（左）から本命改修（右）へ並べる。改善量は調査からの見積もりで、実測値ではない。

| # | 対策 | 対象 | 工数 | 期待改善量 | 根拠の強さ | 判定 |
| :---: | :--- | :---: | :---: | :--- | :---: | :--- |
| **Q1** | `GGML_CUDA_AR_BF16_THRESHOLD=0` を起動環境に設定 | ② | **極小**（環境変数 1 行） | KLD 0.04〜0.06 → 未測定（FP32 P2P 経路は 0 bit 誤差）。受理率の前提が変わる | 中（コード確定・効果未検証） | **最優先 A/B** |
| **Q2** | MoE / Shared Expert の `gate+up+SWIGLU_CLAMP` を `ggml_cuda_mul_mat_vec_q` の fusion API で 1 呼び出し化 | ④ | **小**（1 ファイル約 30 行） | **0.6〜1.4 ms/tok（4〜8%）**、nt=1 はビット一致期待 | 中（API と数式は確定、実測なし） | **最優先実装** |
| **Q3** | CPU Mailbox のハイブリッド待機（5e9 → 数百 μs スピン → condvar ブロック、`cudaLaunchHostFunc` 通知） | ⑤ | **小〜中** | アイドル CPU 約 3,200% → 0〜1%、24 物理コア解放。レイテンシ +数 μs〜500 μs | 強（現状コード確定） | **常駐必須** |
| **Q4** | 既存 `compute_batch_experts` を verifier の `nt=4` へ接続 | ③ | **小〜中** | 検証 51.8〜84.2 ms → **32〜50 ms**（さらに 4tok 共有で 25〜35 ms） | 強（実測 2.3 倍を外挿） | **DSpark 効果に直結** |
| **Q5** | `-ub 8 → 4` の A/B と `WORK_BYTES`（384 MiB × 2）の見直し | ① | 中 | `-ub 4` で 100〜200 MiB（未実測）、`d_work` 削減で `N_gpu=248` が入る可能性 | 中（OOM 箇所は確定、削減量は未確認） | ①の entrance |
| **Q6** | Q8_1 入力量子化の事前 1 回化（`wq_a` + `wkv` 共有） | ④ | 中 | **0.1〜0.3 ms/tok（0.6〜2%）**。上流では perf-neutral との報告も | 弱 | Q2 の後で判断 |
| **B1** | Prefill も FP32 P2P AllReduce 経路へ載せる（または NCCL 有効化＋小テンソル FP32） | ② | **大** | tok 46 の KLD 0.3926、tok 48 の 0.4564 を 0.01 台へ。DSpark 受理率の前提が改善 | 強（位置別実測） | **本命 1** |
| **B2** | `N_gpu=248/256` を成立させる非対称配置／`d_work` 削減 | ①＋② | **大** | VRAM 余剰 3,583 MiB の活用、KLD 0.0636 → 0.0396 相当（約 −0.024） | 強（ログ実測） | **本命 2** |
| **B3** | Prefill の Grouped GEMM 化（`ds41-hybrid-moe.cpp:1227-1295` のループ置換） | ③ | **大** | 200K/240 で 130 → 約 300 tok/s、Hot-312 で 540 → 650〜800 tok/s。1,000+ は N_gpu 回復が前提 | 中（帯域試算と外挿） | **本命 3** |
| **B4** | 真の非対称 EP（116/136）＋ Expert AllToAll / combine | ① | **大**（5〜6 箇所の新規経路） | expert 重み約 47% 減で `N_gpu > 256` が可能。ただし DSpark の layer 制約と衝突 | 弱（試算のみ） | 最後に検討 |

**マトリクス上の立ち位置**: Q1〜Q4 は「Impact 中〜大 × Effort 小」で今すぐ効く。Q5 は「Impact 中 × Effort 中」の入口。B1〜B4 は「Impact 大 × Effort 大」で、Q1 の A/B 結果と Step 4-4b の完了結果を見てから着手する。**Q6 は Impact が小さいため後回し**。

---

## 3. 推奨実行順（Step 4-4b 完了後）

### 前提ゲート（手を打つ前に必須）

1. `benchmarks/log.md:496` の警告どおり、**16 トークンの短い計測を代表値にしない**。128 トークンで受理率が 3〜6% まで落ちることがある。
2. 現状の基準を固定する: C=1 **10.70 tok/s**、受理 **4.3%**、KLD **0.0589**、DSpark ON/OFF の KLD 0.0628 / 0.0634（`benchmarks/log.md:500, 508`）。Step 4-4b（隠れ状態書き戻し）完了後に同じ条件で再計測し、書き戻し自体の寄与を切り分ける。
3. 品質指標は KLD と CE-PPL を主とし、Long-gen Word Greedy（前 2.47% / 後 58.02% のように変動）は単独の合否根拠に使わない（`benchmarks/log.md:504`）。

### 第 1 段: _env と既存 API の使い切り（半日〜1 日）

| 順 | 作業 | 合格基準 |
| :---: | :--- | :--- |
| 1 | **Q1**: `GGML_CUDA_AR_BF16_THRESHOLD=0` で KLD を A/B | KLD が 0.0589 から明確に低下するか。下がらなければ B1 の必要性が上がる |
| 2 | **Q2**: `ds41-forward.cu:2386-2390, 2414-2417` を fusion API に置換 | `DS41_SKIP_CPU=1` の `moe` / `shexp` 区間と tok/s を比較、0.5 ms/tok 以上を確認。KLD ≤ 0.02 維持 |
| 3 | **Q4**: verifier の `nt=4` を `compute_batch_experts` に接続 | 検証中央値 65 ms → 50 ms 以下。C=2 バイパス挙動を再確認 |
| 4 | **Q3**: Mailbox の待機しきい値を数百 μs 相当へ戻し condvar 化 | アイドル CPU 使用率と、dispatch→起床遅延を同時測定 |

この段階では **KLD の改善が最も受理率に効く**。ローカルログでは 1 個目の受理率が 8.6〜16.8%、2 個目 0.9%、3 個目 0% で、`n_draft` の増減は主因ではない（`benchmarks/log.md:480, 502`）。したがって `n_max` をいじるより前に Q1 を実施する。

### 第 2 段: VRAM と KLD の同時解消（数日）

| 順 | 作業 | 狙い |
| :---: | :--- | :--- |
| 5 | **Q5**: `-ub 4` の A/B、`WORK_BYTES` 使用量を `ds41-forward.cu:1820` の bump allocator から解析 | `N_gpu=248` の `d_work` OOM を消す |
| 6 | `N_gpu=248` / `256` の起動再トライ | KLD 0.0636 → 0.0396 相当の回復と、CPU expert 数の低減を同時に得る |

ここが **①と②の結合点**である。前回レポートの 200K 設定（`-c 204800 -np 2`、`N_gpu=240`、`-kvu` 禁止）は維持したまま、エキスパート数だけを上げる。KV 自体は f16 で 645 MiB、q8_0 で 342.656 MiB なので、q8_0 化で約 302 MiB の追加余裕もある（品質ゲート付きで判断、`docs/kv_and_strata_research.md` 参照）。

### 第 3 段: 本命改修（1〜2 週間）

| 順 | 作業 | 狙い |
| :---: | :--- | :--- |
| 7 | **B1**: Prefill の FP32 P2P AllReduce 経路を実装（Q1 で効果が出なかった場合の決定版） | tok 46 / 48 のスパイクを潰し、DSpark の 1 個目受理率を上げる |
| 8 | **B3**: `ds41-hybrid-moe.cpp:1227-1295` の 1 トークン GEMV ループを Grouped GEMM 化 | Prefill 650〜800 tok/s、verifier の CPU MoE をさらに半減 |
| 9 | **B2 / B4**: 非対称配置、必要なら Expert AllToAll | `N_gpu > 256` と Prefill 1,000+ tok/s の最終条件を作る |

B4 は DSpark が layer 37〜39 の補助 hidden state を参照する制約（前回レポート §3）と衝突しうるため、最後に回す。Strata 流のレイヤ分割を採用するなら、この制約を先に解消する設計が必要である。

### 第 4 段: 常駐仕上げ

Q3 の condvar 化を Milestone 5 のゲートに統合し、`--cache-ram` の上限と state 往復を実機確認する。3 セッション運用では 100K token × 3 が約 16 GiB となり 8 GiB 上限を超えるため、想定する会話長に応じて上限見直し（`server-slot-sched.cpp` の `limit_size` / `limit_tokens`）とスロット退避戦略を決める。RTX 3090 の 14 GiB ガードは維持したまま、Mailbox スレッドへ CPU アフィニティを付与して NUMA node 1 を解析ジョブへ明け渡す。

---

## 4. 未確認事項

- 2,346.82 MiB の個別テンソル内訳（allocator デバッグログが無く、ソースと実測値からの推測にとどまる）。
- `-ub 4` の実測、および DSpark 検証 4 トークンとの共存。`WORK_BYTES = 384 MiB` 削減時の bump allocator の安全性。
- `GGML_CUDA_AR_BF16_THRESHOLD=0` の実機 A/B、Prefill のみ `ffn_*_exps` を非分割にした実験、AllReduce 対象テンソルの実機ダンプ。
- 融合 MoE GEMV の nt=2〜8 小バッチ CUDA Graph での安定性・精度、sm_86 でのレジスタ増による occupancy 低下。
- dequant ＋ F32 GEMM を IQ1_S 本番形状へ適用した実測（公開例は Trellis quant 系からの外挿）。Prefill 540 tok/s 時の CPU MoE 直接計測も不在。
- 真の非対称 EP における `run_mul_mat_id` / MMQ カーネルの互換性。
- condvar 化後の実機アイドル電力、Strata の定常アイドル CPU 使用率、100K token state の save/restore 所要時間。
- 今回の調査環境では GPU デバイスノードが不可視の局面があり、GPU 関連主張の一部は実機再現していない。

---

## 5. 主な出典

**ローカル**: `third_party/llama.cpp/src/llama-context.cpp`、`llama-model.cpp`、`llama-graph.cpp`、`ds41-hybrid-moe.cpp`、`ds41-custom-engine.cpp`、`ggml/src/ggml-cuda/allreduce.cu`、`mmvq.cu`、`ds41-forward.cu`、`ggml-backend-meta.cpp`、`ggml-alloc.c`、`tools/server/server-queue.cpp`、`server-slot-sched.cpp`、`benchmarks/log.md`、`logs/m4_ab_probe_*.log`、`docs/phase4_diagnosis.md`、`docs/phase4_custom_forward_design.md`、`docs/kv_and_strata_research.md`。

**公開情報**:

- llama.cpp 複数 GPU と compute buffer: https://github.com/ggml-org/llama.cpp/issues/27953 、 https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md
- llama.cpp 融合 MoE: https://github.com/ggml-org/llama.cpp/pull/27621 、 https://github.com/ggml-org/llama.cpp/pull/31188 、 https://github.com/ggml-org/llama.cpp/pull/16847 、 https://github.com/ggml-org/llama.cpp/pull/25441
- ik_llama.cpp: https://github.com/ikawrakow/ik_llama.cpp/pull/212 、 #229 、 #482 、 #488 、 #2901
- ktransformers: https://github.com/kvcache-ai/ktransformers/blob/main/kt-kernel/README.md
- Strata: https://github.com/Niko1221/Strata/blob/main/docs/MULTI_GPU.md 、 https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md 、 https://github.com/Niko1221/Strata/pull/5246 、 https://github.com/Niko1221/Strata/pull/1097
- vLLM: https://docs.vllm.ai/en/stable/serving/parallelism_scaling/ 、 https://docs.vllm.ai/en/stable/serving/expert_parallel_deployment/
