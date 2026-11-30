# KV キャッシュと Strata / DSpark の調査報告

- **調査日**: 2026-11-30
- **目的**: 本運用 KV 枠を 200K（`-c 204800 -np 2`）へ見直すにあたり、既存エンジン（Strata および `llama.cpp`）の KV キャッシュ設計・投機的デコード（DSpark）の実装を把握し、我々のエンジンへ取り込む改善点を抽出する。
- **調査方法**: ローカルの `third_party/llama.cpp` ソース監査、ローカル実行記録・ログの照合、公開情報（モデルカード・技術報告・エンジン公式ドキュメント）の確認。
- **制約**: 調査のみ実施。GPU モデル起動、ビルド、既存ファイル（`third_party/llama.cpp`、`benchmarks/log.md`、`task.md`、`GEMINI.md` 等）の変更は行っていない。

---

## 1. 比較サマリ表: 現行 `llama.cpp` ベース構成 vs Strata

| 項目 | 現行 `llama.cpp` ベース（我々の DS41 構成） | Strata 0.1.58（実測時） |
| :--- | :--- | :--- |
| KV 実装 | `llama_kv_cache_dsv4`。K のみ確保（V なし）。raw KV（SWA 固定 256 cells / 40 層）＋ CSA 圧縮 K（ratio 2）＋ HCA 圧縮 K（ratio 1）＋ F32 コンプレッサ状態 | エンジン内蔵の FP4 latent KV。SWA bounded replay で永続 KV を 1/8 に削減。`--kv` 型指定フラグなし |
| KV 長の指定 | `-c 204800 -np 2` → 1 スロット `n_ctx_seq = 102400`。`--kv-unified-per-slot` で追加 cap 可能 | `--max-context 200000`（`-c` 相当なし）。ベンチ用 config に `--parallel` なし |
| `-kvu` / Unified | DSV4 は `unified_raw = false`、`unified_compressed = false` を強制。`-kvu` を付けても内部バッファは per-seq のまま（注意点は 2.4 節） | 会話スロットを `ds4-slots` に保存（約 17 MB / 6.5K tokens）し、再開・再利用。公開ドキュメントでは `--parallel` を警告付きで無視するバージョンもある |
| スロット選択・追い出し | LCP 類似度優先 → 空きスロット → LRU（`t_last_used`）。`--cache-ram` はホスト RAM 上の state キャッシュ（既定 8192 MiB）、`--slot-save-path` は完全 state をファイル保存 | 会話単位のスロット退避・再開。継続入力再利用率 99.9%（ローカル長時間運用ログ） |
| `--cache-reuse` | DSV4 は `get_can_shift() == false` のため実質無効（サーバ側で `n_cache_reuse = 0` にされる） | 該当フラグなし（スロット保存方式で対応） |
| 圧縮状態の保存 | `--cache-ram` / `--slot-save-path` ともに `state_write()` / `state_read()` を通り、CSA/HCA のコンプレッサ状態を含む完全 state が対象。部分チェックポイントは `PARTIAL_ONLY` | エンジン内部で一貫してロールバック処理（詳細な公開実装は未確認） |
| 複数 GPU | `-sm tensor` の TP=2。KLD `0.0417〜0.0449` の分布乖離を実測 | 起動ログ上は `tensor parallel 2 -> 1` にフォールバックし、実質レイヤ分割（CUDA0 = layers [0,42]、CUDA1 = layers [22,39] + head） |
| DSpark 有効化 | `--spec-type draft-dspark` ＋ draft model（sidecar 自動解決） | `--dspark on`、`--dspark-block 3`、`--dspark-conf 0.65` |
| draft 長 | `n_max` 既定 3（draft GGUF の `block_size = 5` が上限）。`p_min` 既定 0.0 | `--dspark-block 3`、確度 0.65 以上の間だけ検証する confidence スケジューリング |
| draft 生成 | anchor-first の `[id_last, mask × (n_draft-1)]` を 1 バッチ生成。backend sampler の argmax（greedy）。`p_min > 0` のとき confidence head で前方打ち切り | 学習済み MTP block を drafter として使用。確度スケジュール検証 |
| 検証ロールバック | `n_draft <= n_rs_seq`（既定 3）なら部分 `seq_rm` ＋スナップショット平面を復元。超過時は `PARTIAL_ONLY` チェックポイント復元 | エンジン内部で処理（コード未確認） |
| 並列時の制約 | アクティブなテキスト要求が 2 件以上で **draft 生成を丸ごとバイパス**（`server-context.cpp:3824-3850`）。カスタム検証ショートカットは `n_tokens <= 8` のみ | 2 会話・3 会話の長時間運用実績あり（後述） |
| 受理率（実測） | TP=2: **22.32%（25/112）**、TP=1: **57.35%（39/68）**、現行 C=1: **30.2%（29/96）** | 参考実績 **83.3%**（`docs/phase4_diagnosis.md:43`）。長時間運用は **80.05%（3,180,255 / 3,972,923）** |
| 速度（実測） | 現行 C=1 DSpark: 22.740 tok/s（`benchmarks/log.md:391`）。DS41 カスタム C=2: 60.5〜62.3 tok/s | ベンチ中央値 37.1 tok/s、チューニング表で単独 71.6 / 42.5 / 69.8 tok/s、`52.7 tok/s` の記録あり（2 並列対応は未確認） |

**用語の整理**: `task.md:39` の「200K Unified KV」は、2 スロットで合計 200K の KV 枠を運用するという論理的な意味であり、起動フラグの `-kvu`（`--kv-unified`）ではない。後述のとおり DSV4 は `-kvu` と相性が悪く、本運用では付けていない（`scripts/` 内に `-kvu` の使用例なし）。

---

## 2. DeepSeek-V4.1-Flash KV 容量の実算

### 2.1 モデルの化学式（GGUF メタデータおよびソースから確認）

| 項目 | 値 | 根拠 |
| :--- | :--- | :--- |
| `n_layer` | 40 | `deepseek41.block_count = 40` |
| `n_head` / `n_head_kv` | 64 / 1（MQA） | `attention.head_count` / `head_count_kv` |
| `n_embd_head_k`（生 K） | 512 | `attention.key_length = 512` |
| indexer head size | 128 | `attention.indexer.key_length = 128` |
| `n_embd_comp`（圧縮 K） | 640 = 512 + 128 | `llama-kv-cache-dsv4.cpp:1284` |
| `sliding_window` / `n_ubatch` | 128 / 8 | `attention.sliding_window`、起動時の ubatch |
| CSA / HCA ratio | 2 / 1（V4.1） | `llama-kv-cache-dsv4.cpp:1279-1281` |
| CSA 実体レイヤ | 3 層（2, 8, 14） | `attention.kv_source_layers = [2,8,14,20]`、`llama-kv-cache-dsv4.cpp:1331-1356` |
| HCA 実体レイヤ | 1 層（20） | 同上 |
| LID KV キャッシュ | 0 層 | `filter_lid` は `!is_v41` のときのみ生成（`llama-kv-cache-dsv4.cpp:1367-1369`） |

40 層の内訳は「layer 0-1: SWA のみ / layer 2-19: CSA ratio 2（実体は 2, 8, 14 の 3 層を共有） / layer 20-39: HCA ratio 1（実体は layer 20 の 1 層を共有）」である。実ログ `logs/milestone4_server_20261129T163129Z.log:3315,3321,3327,3453,3457` とも一致する。

### 2.2 計算式

`ggml_row_size()`（`ggml/src/ggml.c:1360-1365`）と Q8_0 のブロックサイズ 32 / type_size 34（`ggml.c:746-752`）から:

```
row_f16(d) = 2 * d
row_q8_0(d) = 34 * (d / 32)          # d は 32 の倍数
```

`llama_kv_cache` の K テンソル確保（`src/llama-kv-cache.cpp:230-244`）は `[n_embd_k_gqa, kv_size, n_stream]` の 3D テンソル。DSV4 は `dsv4_make_k_only()` が MLA 実装次元を設定するため V テンソルは確保されない（`:905-909, 1270, 1294-1295`）。

```
raw cells   = GGML_PAD(min(n_ctx_seq, n_swa*1 + n_ubatch), 256) = 256   # 128+8=136 -> 256
raw bytes   = 40 layers * 256 cells * row(type, 512) * n_stream
csa cells   = GGML_PAD(ceil(N / 2), 256)
csa bytes   = 3 layers * csa_cells * row(type, 640) * n_stream
hca cells   = GGML_PAD(N, 256)
hca bytes   = 1 layer  * hca_cells * row(type, 640) * n_stream
```

ここで `N` は 1 スロットの `n_ctx_seq`、`n_stream` は `n_seq_max`（= `-np`）である。raw は SWA リングのためコンテキスト長に依存せず一定。

行サイズの実数: `row_f16(512) = 1024 B` / `row_q8_0(512) = 544 B` / `row_f16(640) = 1280 B` / `row_q8_0(640) = 680 B`。

コンプレッサ状態（`llama-kv-cache-dsv4.cpp:988-1005, 1397-1410`）は **常に F32 の 2 テンソル（kv, score）** で、`-ctk` / `-ctv` は効かない。DSpark 有効時（`n_rs_seq = 3` → `n_planes = 4`）の 1 ストリームあたりは CSA `0.09375 MiB`、HCA `0.015625 MiB` で、全体の容量に比べ無視できる。圧縮 K は `[K(512) | index K(128)]` の 640 次元テンソル 1 本に格納されるため、indexer K も q8_0 化の対象になる。

### 2.3 容量実算表（`-np 2`、2 ストリーム同時常駐）

`-c` は 256 で丸められ、非 unified では `n_ctx_seq = GGML_PAD(-c / -np, 256)`（`src/llama-context.cpp:426-441`）。したがって `-c 204800 -np 2` の 1 スロットは `N = 102400` である。単位は MiB。

| `-c`（合計） | 1 スロット `N` | KV 型 | raw（40 層, 固定） | CSA（3 層） | HCA（1 層） | **合計** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 102400（100K） | 51200 | f16 | 20.000 | 187.500 | 125.000 | **332.500** |
| 102400（100K） | 51200 | q8_0 | 10.625 | 99.609 | 66.406 | **176.641** |
| **204800（200K）** | **102400** | **f16** | **20.000** | **375.000** | **250.000** | **645.000** |
| **204800（200K）** | **102400** | **q8_0** | **10.625** | **199.219** | **132.813** | **342.656** |
| 307200（300K） | 153600 | f16 | 20.000 | 562.500 | 375.000 | **957.500** |
| 307200（300K） | 153600 | q8_0 | 10.625 | 298.828 | 199.219 | **508.672** |

**検証**: 実ログ `logs/milestone4_server_20261129T163129Z.log:3309,3354,3399` は `-c 307200 -np 2` で raw 20.00 / CSA 562.50 / HCA 375.00 MiB（f16）を報告しており、上表の式と完全一致する。

**参考（10 進 K で計算した場合）**: `N = 100000 / 200000 / 300000` では CSA が 183.750 / 366.563 / 549.375 MiB、HCA が 122.188 / 244.375 / 366.250 MiB となる。差は 256 cells のパディングによるもので、本表は実際の起動値（102400 / 204800 / 307200）を採用した。

**1 トークンあたり**（1 ストリーム、圧縮状態を除く）: raw `40960 B → 40,960 B = 0.039063 MiB`（f16）/ `21760 B = 0.020752 MiB`（q8_0）は 256 cells のリング確保のため実質固定。CSA は 1 行あたり 3 層分で `1920 B`（f16）/ `1020 B`（q8_0）、HCA は `1280 B` / `680 B`。ただし CSA / HCA は ratio に応じて 1 行が 2 token / 1 token 分を表すため、実効のトークンあたりは CSA `960 B` / `510 B`、HCA `1280 B` / `680 B` と読み替えると分かりやすい。

### 2.4 `N_gpu`（240 / 248 / 256）との VRAM 収支

`N_gpu` は GPU 常駐 MoE エキスパート数（`DS41_GPU_EXPERTS`）。実機確定値は `task.md:39` および `benchmarks/log.md:305-310, 363-366` による。

| KV 枠 | `N_gpu` | 結果 | 根拠 |
| :---: | :---: | :--- | :--- |
| **200K（`-c 204800 -np 2`）** | **240** | **安定起動**。空き GPU0 `1,667 MiB` / GPU1 `3,583 MiB` / GPU2 `16,171 MiB` | `task.md:39`、`logs/m4_ab_probe_240.log`（OOM なし） |
| 200K | 248 | カスタムエンジン初期化時に失敗 | `task.md:39`、`logs/m4_ab_probe_248.log:8446`（`CUDA error: out of memory`） |
| 200K | 256 | コンテキスト確保時に GPU0 が OOM | `task.md:39`、`logs/m4_ab_probe_256.log:3356-3359`（`GGML_ASSERT(meta_buf_ctx->bufs[i]) failed`、CUDA0 への 375 MiB 確保失敗） |
| 300K | 224 | 空き 4.3〜5.0 GB を確保し完走 | `benchmarks/log.md:308-310` |
| 300K | 240 | 300K KV の最大境界（C=2 で 60.5〜62.3 tok/s） | `task.md:41-42` |
| 300K | 248 / 256 | 計算グラフワークスペース（2,347 MiB）確保時に OOM | `benchmarks/log.md:365-366` |

エキスパート 32 個の増減が約 3.77 GB（1 個あたり約 118 MiB）に対応する（`benchmarks/log.md:306-307`）。したがって 200K の f16 → q8_0 で節約できる **302.344 MiB** は、およそ **2〜3 個分のエキスパート**に相当する。ただし GPU0 の空きは 1,667 MiB なので、片 GPU あたりの削減（約 151 MiB）から実質 1 個分程度と見るのが安全である。

**`-kvu` を付けてはいけない理由**: DSV4 は `unified_raw` / `unified_compressed` を内部で無効化する（`llama-kv-cache-dsv4.cpp:1258-1261, 1371`）。一方 `src/llama-context.cpp:428-432` は `kv_unified = true` のとき `n_ctx_seq = n_ctx`（= 204800）を返す。つまり `-kvu` を付けると、サーバは「共有 200K」と判断しつつ DSV4 は 2 ストリームそれぞれに 204800 cells を確保し、**KV 消費が 2 倍（f16 で 645 → 1,290 MiB）** になる。`task.md:39` の「Unified KV」はこのフラグではない。

---

## 3. DSpark 受理率の差: 仮説と根拠

Strata の 83.3% は `docs/phase4_diagnosis.md:43` に参考実績として記録されている。提示された生カウント `100,794 / 120,993` はローカルファイルからは検出できなかったが、同種の実績として長時間運用ログの **3,180,255 / 3,972,923 = 80.05%**（`arms/s1_preparation/engine.log` 集計）を確認した。現在の `llama.cpp` 側は 30.2%（29/96）、初期 TP=2 は 22.32%（25/112）、TP=1 は 57.35%（39/68）である。

| 仮説 | 根拠の強さ | 根拠 |
| :--- | :---: | :--- |
| **TP 分割方式の差**。Strata は 2 GPU を実質レイヤ分割（起動ログ `tensor parallel 2 -> 1`）で使い、llama.cpp の `-sm tensor` TP=2 は KLD 0.0417〜0.0449 の乖離を起こす。ドラフターは layer 37〜39 の補助 hidden state を参照するため、1 トークン目のずれが 3 連鎖不発（`0/3` 連続）を招く。 | **強** | `arms/baseline/engine.log:2`、`docs/phase4_diagnosis.md:54`、`benchmarks/log.md:180`、vLLM issue #63157（DSpark + PP は明示的に拒否、TP は可） |
| **`n_draft` / 検証方式の差**。Strata は `--dspark-block 3` ＋ `--dspark-conf 0.65` で確度が高い間だけ検証し、位置別 76〜88% を維持。llama.cpp は `n_max` 既定 3、`p_min` 既定 0（ confidence 打ち切りなし）、greedy ドラフトで、確度閾値による動的検証を使っていない。ドラフト独立性と検証バッチの構成が一致していない。 | **強** | Strata 0.1.58 `config.json:12-17`、Strata-DeepSeek README、`common/speculative.cpp:1396-1435, 1597-1625` |
| **並列時の draft バイパス**。llama.cpp はアクティブなテキスト要求が 2 件以上で draft 生成を丸ごと無効化する。本運用が `-np 2` である以上、DSpark は事実上寄与しない。Strata は 2 会話・3 会話の長時間運用実績がある。 | **強** | `server-context.cpp:3824-3850`、`arms/s1_preparation/engine.log` |
| **検証バッチのコスト増**。4 トークン検証は 243.87 ms（1 トークン比 9.5 倍）に膨張し、CPU ミスエキスパートが最大 4 倍に増える。これは受理率そのものよりスループット劣化の説明力が強い。 | 中（速度）/ 弱（受理率） | `docs/phase4_diagnosis.md:47-51`、`benchmarks/log.md:384, 394` |
| **KV 圧縮状態のロールバック差**。Strata は FP4 latent KV と SWA bounded replay をネイティブ実装。llama.cpp は CSA/HCA の `comp_plan`（restore → snapshot → persist）をカスタム検証経路に接続したばかりで、KLD 0.061920 が品質ゲート不合格。状態復元の僅差が受理率に効く可能性。 | 中 | `benchmarks/log.md:380, 385, 395, 409-417`、DeepSeek 技術報告 |
| **モデル量子化の差**。Strata は UD-IQ2_XXS（公開 KL 0.170）、我々は UD-IQ1_M（公開 KL 0.217）。目的分布がドラフター学習分布から離れると受理率が下がる。 | 中 | `benchmarks/results/strata_iq2xxs.json:18-21`、`benchmarks/log.md:10` |
| **サンプリング条件の差**。同一 `--temp 0 --seed 42` と記録されるが、Strata 側は推論 OFF・reasoning effort 固定で、生成分布の A/B は未実施。 | 弱 | `docs/phase4_diagnosis.md:38` |

公開情報の補足: DeepSeek 公式モデルカードでは DSpark を「確度スケジュール検証付きの準自己回帰ドラフト生成」と定義し、FP4 グローバル KV を 890 bytes/token とする。vLLM recipe は学習済み 5-token block、`num_speculative_tokens = 5`、block rejection、golden acceptance length 3.51 を推奨する。Strata-DeepSeek README は MTP block drafter で約 60% 保持（位置別 76〜88%）と記載する。ローカルの 80〜90% との差はワークロード差と位置別集計の違いによる推測で、同一条件比較は未実施。

---

## 4. 我々のエンジンへ取り込むべき具体アクション（優先度順）

### 優先度 1: 200K の起動設定を固定し、`-kvu` を明示的に禁止する

`-c 204800 -np 2` ＋ `N_gpu=240` を既定にする。DSV4 は unified を内部で無効化するため `-kvu` を付けると KV が 2 倍になり OOM の直接原因になる（2.4 節）。`--kv-unified-per-slot` もスロット上限を下げる方向にしか使わない。起動ログで `n_ctx_slot = 102400`、`kv_unified = 'false'`、KV 内訳が 20 / 375 / 250 MiB（f16）であることを確認するチェックを常駐スクリプトに追加する。

### 優先度 2: DSpark に確度スケジュール検証を導入する（受理率 80% への最大のてこ）

Strata の `--dspark-conf 0.65` に相当する `--spec-draft-p-min` を 0.5〜0.65 で A/B する。draft GGUF は confidence head を持つため `p_min > 0` が使える（`common/speculative.cpp:1415-1423`）。同時に `--spec-draft-n-max` を 3 → 5（draft の `block_size` 上限）へ上げ、`n_rs_seq` も 5 に追従させて部分 `seq_rm` の経路を維持する。カスタム検証ショートカットは `n_tokens <= 8` なので、sampled 1 ＋ draft 5 = 6 トークンで収まる。位置別受理率をログに残し、Strata の位置別 76〜88% と比較する。

### 優先度 3: TP 分割を DSpark に適合させる

まず TP=1 で 57.35% が再現できることを基準ゲートにし、その上で `-sm tensor` TP=2 の KLD 0.0417〜0.0449 を FP32 P2P AllReduce のカスタムフォワード（KLD < 0.005 を目標）へ置き換える。ドラフターが layer 37〜39 の補助 hidden state を読む制約上、PP 的分割は使えない（vLLM issue #63157 も DSpark + PP を拒否）。`N_gpu=240` のまま GPU0 の空き 1,667 MiB をワークスペースに充てる必要があるため、AllReduce バッファの追加確保量を先に見積もる。

### 優先度 4: 検証バッチの CPU MoE を並列化し、2 並列でも DSpark を生かす

4 トークン検証の 243.87 ms は 1 トークン比 9.5 倍で、ここを潰さないと受理率が上がってもスループットが改善しない。既存の小バッチ AVX2 共有カーネル（Batch-4 で 4.77 ms、2.3 倍高速化）を検証経路へ適用し、4 トークンのルーティング和集合を層内で重複排除する。並行して `server-context.cpp:3824-3850` のバイパス条件を見直し、C=2 でも限定された draft を許可できるか（検証バッチが 6 トークン以内ならカスタム経路に載る）を実験する。

### 優先度 5: q8_0 KV と state 永続化の往復を品質ゲート付きで採用判断する

200K の q8_0 は 342.656 MiB（f16 比 −302.344 MiB、約 2〜3 エキスパート分）で、GPU0 の空き 1,667 MiB に余裕を生む。ただし圧縮 K の 640 次元には indexer K も含まれ、コンプレッサ状態は F32 のままなので、KLD / PPL / Greedy 一致率の劣化を実測してから採用する。あわせて `--cache-ram` と `--slot-save-path` の DSV4 完全 state（CSA/HCA state を含む）の save → load 往復テストと、`--cache-reuse` が無効であることの明示的なドキュメント化を行う。

---

## 5. 未確認事項と出典

### 未確認

- 提示された `100,794 / 120,993 = 83.3%` の生カウントの出力元（ファイル・日時・構成）。83.3% 自体は `docs/phase4_diagnosis.md:43` に参考実績として存在する。
- 「2 並列 52.7 tok/s」がどの config（parallel = 2 か 3 か）の値か。`calibration_v1/baseline/server.log:134` と `arms/confirm_baseline/server.log:273` に `[strata] ... 52.7 tok/s` の文字列はあるが、並列数の対応は確定できなかった。
- Strata 0.1.59 のローカル記述。確認できたのは 0.1.58 と、再起動スクリプトの 0.1.67 / 0.1.68 のみ。
- `--cache-ram` / `--slot-save-path` の DSV4 圧縮状態の実機往復、`state_snapshot_*` / `state_restore_*` の連続ラウンド動作。コードパスのみの確認。
- llama.cpp 側に `--dspark-conf` の「確度が閾値以上の間だけ検証する」挙動がそのまま存在するか。`p_min` は confidence による前方打ち切りとして実装されている（`common/speculative.cpp:1597-1625`）。

### 主な出典

**ローカル**

- `third_party/llama.cpp/src/llama-kv-cache-dsv4.cpp`（化学式・容量計算・state・ロールバック）
- `third_party/llama.cpp/src/llama-context.cpp:426-441`（`n_ctx_seq` の算出）
- `third_party/llama.cpp/tools/server/server-context.cpp`（スロット、`--cache-ram`、draft バイパス、検証）
- `third_party/llama.cpp/common/speculative.cpp`（DSpark の draft / 検証）
- `benchmarks/results/strata_iq2xxs.json`、`benchmarks/log.md`、`docs/phase4_diagnosis.md`、`task.md`
- `reports/model-comparison-20261108/runtime/deepseek/config.json`（Strata 0.1.58 の実起動オプション。リポジトリ外のローカル記録）
- `reports/model-comparison-20261108/arms/baseline/engine.log`、`arms/s1_preparation/engine.log`（同上）

**公開情報**

- DeepSeek-V4.1-Flash モデルカード: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash
- 技術報告: https://arxiv.org/html/2609.19969v1
- Strata DeepSeek エンジン資料: https://raw.githubusercontent.com/Decentralised-AI/Strata/main/docs/DEEPSEEK41.md
- Strata-DeepSeek README: https://raw.githubusercontent.com/gopinath87607/Strata-DeepSeek/main/README.md
- vLLM recipe: https://raw.githubusercontent.com/vllm-project/recipes/main/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml
- vLLM issue #63157（DSpark + PP 非対応）: https://github.com/vllm-project/vllm/issues/63157
