# DSpark 位置別受理率の急落: 原因調査と判定

- **調査日**: 2026-11-30
- **制約**: 読み取り専用調査のみ。GPU 起動・ビルド・既存ファイル編集・コミットは行っていない。
- **問い**: Strata 0.1.58 が位置別 76〜88% を出せていたのに、llama.cpp ベースでは `-sm layer` でも 2〜3 文字目が急落するのはなぜか。量子化限界か、実装差・バグか。

---

## 0. 最初に訂正すべき 2 つの前提

### 0.1 「位置別受理率」は累積確率であって条件付き確率ではない

`tools/server/server-context.cpp:5021-5026` で、受理数 `n_accepted` 個だけ `n_accepted_per_pos[i]++` し、最後に検証ステップ数で割る。すなわち値は **「位置 i まで全て受理されたステップの割合」= P(pos0..i すべて受理)** である。

したがって提示された `0.500 / 0.229 / 0.043` の条件付き受理率は比率を取って:

| 位置 | 累積（ログの値） | 条件付き |
| :---: | :---: | :---: |
| 0 | 0.500 | 0.500 |
| 1 | 0.229 | 0.229 / 0.500 = **0.458** |
| 2 | 0.043 | 0.043 / 0.229 = **0.188** |

「50% → 22.9% → 4.3% と急落」に見えるのは半分が指標の読み方による。「本当に急落している」のは 3 文字目の `q2 = 0.188` だけである。数学ベンチの同条件では `0.610 / 0.237 / 0.136` → 条件付き `0.610 / 0.389 / 0.574` で、**ほぼ平坦**。つまり急落は universal ではなく coding 固有である。

### 0.2 「Top-1 87.1%」はドラフト対ターゲットの一致率ではない

Unsloth ガイド（https://unsloth.ai/docs/models/deepseek-v4.1-flash ）の UD-IQ1_M KL 0.314 / Top-1 87.1%、UD-IQ2_XXS KL 0.203 / Top-1 90.5% は、**量子化モデル対 DeepSeek 公式 F32 参照**の Teacher-Forced 値である。投機受理に必要な `P(DSpark の argmax == ターゲットの argmax)` ではない。これを `p` として `0.87^3 = 0.658` を期待し、実測 0.043 と比べるのはカテゴリ誤りである。

量子化形式を IQ1_M → IQ2_XXS に替えても `p³` の変化は最大 `0.741 − 0.661 = +0.080` で、0.618 のギャップの約 1/8 にすぎない。**量子化差だけでは説明できない**。

### 0.3 §20 の比較条件に注意

`benchmarks/log.md:856-885` の `-sm layer` 結果は、`DS41_CUSTOM_FORWARD=0`、`DS41_GPU_EXPERTS=240`、**`-ts 40,40 -c 8192 -np 1`** のフォールバック起動（当初の `-ts 40,48 -c 204800 -np 1` は CUDA1 で OOM）。Strata の 200K／2 GPU 実測と同一条件ではない。また Step 4-4b のカスタム隠れ状態書き戻しは `-sm tensor` かつ `DS41_CUSTOM_FORWARD=1` のときだけ動く（`src/llama-context.cpp:2451-2458`）ので、**§20 の低迷を Step 4-4b に帰属させることはできない**。

---

## 1. llama.cpp vs Strata / vLLM の DSpark 実装差分チェック表

| 項目 | Strata 0.1.58 / vLLM / 公式 | llama.cpp `2e1471d` | 差分判定 |
| :--- | :--- | :--- | :--- |
| **Attention mask** | DSpark 论文 Eq.3 と ATOM 文書で block 内は**双方向（非因果）**。anchor ＋最大 5 proposal が互いと target context を見る | `common/speculative.cpp:1061-1063` が `dflash.attention.causal` を読み、既定 `false`。`:1140` で `llama_set_causal_attn(ctx_dft, causal_attn)`。`src/models/dspark.cpp:742-763` が block_uniform、`llama-kv-cache.cpp:1827-1851` が未来マスク非適用 | **一致**。因果マスク誤りの証拠なし |
| **Position ID / seq_id** | anchor 起点に連続位置、1 block = 1 系列 | `common/speculative.cpp:1525-1526` が `batch.add(id_last または mask, n+i, seq_id, true)`。`:1515-1516` で anchor-first は `n_block_tokens = n_draft`。`llama-context.cpp:2437-2447` が `n_seqs_unq == 1` を assert | **一致**。誤 pos / seq_id なし |
| **draft KV の更新** | ATOM: 検証後 **accepted prefix だけ commit**、draft window 3 個＋133-row ring。Strata 本体の実装はクローズドで未確認 | `accept()` は no-op（`common/speculative.cpp:1368-1370`）。更新は `process()`（`:1180-1284`）で target 層入力を注入。サーバが次ラウンド前に `seq_rm(ctx_dft, ckpt.pos_max+1, -1)`（`server-context.cpp:3939-3949`）。MTP/EAGLE3 は明示 seq_rm するが DFlash/DSpark はしない | **最重要の未取込差分**。上流 PR #32045（open draft）が同じ問題を報告 |
| **hidden state 連結** | 層 37, 38, 39 の **attention input**、hyper-connection 4 流の平均（论文 Eq.2/3）。vLLM も同じ | `common/speculative.cpp:1046-1048, 1117-1120` が `target_layer_ids` と `llama_set_embeddings_layer_inp`。`deepseek41.cpp:843-848` と `ds41-forward.cu:96-113, 1939-1947` が hc 平均を書き出し。`speculative.cpp:1232-1250` が元位置を保持して注入 | **層・正規化前・位置・全トークン注入は一致**。複数受理時の行抜けはコード上なし。ただし DSV41 グラフの `tok_norm` / embedding scale 未適用は未確認 |
| **confidence 判定** | Strata `--dspark-conf 0.65` = "draft の confidence (sigmoid) が F 以上なら**検証を継続**"。论文は条件付き生存確率 `c_k` の累積 `a_j=Πc_i` ＋ SPS による hardware-aware scheduler。vLLM は `enable_adaptive_verification: true` | `--spec-draft-p-min`（既定 0）。`common/speculative.cpp:1597-1604` が**最初に `conf < P` になった位置で `break` してドラフト生成を打ち切る**。`:1602` は位置ごと `idx = beg+i` を読んでおり位置巡回バグなし | **意味が異なる**。Strata は検証側、llama.cpp は生成側。静的閾値の近似で STS 較正なし |
| **ドラフト分布** | 学習済み MTP block ＋ confidence scheduling | `common/speculative.cpp:1504` で `sampled = has_markov_context && probabilistic && result_q && temp>0`。本 GGUF は `has_markov_context=false`（`logs/m4_ab_gen_generic.log:7226`）→ **確率的描画は常に無効**。`dspark.cpp:424-425` は `prev = ggml_argmax(col)` の greedy Markov 連鎖 | **大差**。greedy 自己回帰と確率的 block 生成では 2 文字目以降の分布が異なる |
| **block 長** | Strata は trained block=5 を `--dspark-block 3` に切り詰め。vLLM recipe は 5 | 本 GGUF `block_size=5`、`sample_from_anchor=true`、`n_max` 既定 3（`:1430-1435`）。`n_max=5` も上限内 | **同等**。Strata も block=5 実験で尾部が不安定になり 3 に戻している。`n_max` 増は無益 |
| **p_min と確率併用** | — | `common/speculative.cpp:3481-3484` に警告。greedy 実行必須 | 我々のベンチは `temp=0` で問題なし |

補足: mask embedding について、DSV41 backbone（`dspark.cpp:700`）は `ggml_get_rows(tok_embd, inp_tokens)` を使い、BASE 版（`dflash.cpp:448-456`）の `tok_norm` / `f_embedding_scale` を適用しない。学習側と一致するかは**未確認**。

---

## 2. 「3 文字目が 4% しか当たらない」原因ランキング

| 順位 | 原因 | 確度 | 根拠（ファイル行／URL） |
| :---: | :--- | :---: | :--- |
| **1** | **指標の取り違え**: 累積確率を条件付き確率として読み、さらに F32 対比 Top-1 をドラフト対比一致率として `p³` に代入した | **高** | `server-context.cpp:5021-5026`。条件付き分解は `0.500 / 0.458 / 0.188`。Unsloth 87.1% は公式 F32 参照との一致（https://unsloth.ai/docs/models/deepseek-v4.1-flash ） |
| **2** | **ドラフト分布の設計差**: 確率的描画が無効（`has_markov_context=false`）で greedy Markov 連鎖。Strata は確率的 MTP block ＋ conf scheduling | **高** | `common/speculative.cpp:1504`、`src/models/dspark.cpp:424-425`、`logs/m4_ab_gen_generic.log:7226`。`p_min=0` の pos0=0.500 が `p_min=0.5` で 0.692/0.821 に上がる一方、pos1 は 0.205/0.308 のまま（`benchmarks/log.md:869-870`） |
| **3** | **層 37〜39 hidden state 書き戻し忘れ（現在は修正済み）と残る CPU MoE 数値ドリフト** | **高** | 修正前 `16.8% / 0.9% / 0%`（§14.4）→ 修正後 `55.1% / 20.3% / 8.7%`（§15.5、`m4_ab_hidden_p0.json`）。`DS41_SKIP_CPU=1` では rollback をまたいでも一致（§16.2）。§20 は `-sm layer` で Step 4-4b 経路外 |
| **4** | **draft KV の受理時ロールバック未実装**（`accept()` no-op） | **中** | `common/speculative.cpp:1368-1370`。上流 PR #32045（https://github.com/ggml-org/llama.cpp/pull/32045 、open draft）が「受理前に P+1..P+K−1 を注入し拒否位置が残る」と報告。我々は次ラウンドの `seq_rm` で軽減されるが残存影響は未検証 |
| **5** | **p_min の意味違いと選択バイアス**: 生成打ち切りなので `p_min` を上げると pos0 だけ 0.94 に跳ね、coding の q1/q2 は 0.06/0 に潰れる | **中** | `common/speculative.cpp:1597-1604`、`benchmarks/log.md` §15〜19 の `m4_ab_*_p65.json`。论文の累積確率＋SPS スケジューラ（https://arxiv.org/html/2607.05147 ）とは別物 |
| **6** | **残存 KLD 0.043 と CPU expert の数値差** | **中** | `benchmarks/log.md:881`「`-sm layer` でも KLD 0.043 残った。`DS41_GPU_EXPERTS=240` により CPU expert が残る」。位置 0 の下限は下げるが、位置 1 以降の連鎖不発は 2 と合成 |
| **7** | **ドメ差と標本ノイズ**: coding q2=0.188 に対し math q2=0.574（同条件）。pos3/4 は 1〜3 件 | **中** | `benchmarks/log.md:867-872`。短い 8 トークン run は代表値にならない（§14.5） |
| **8** | **DSV41 グラフの mask embedding 前処理差**（`tok_norm` / scale 未適用） | **低〜中** | `src/models/dspark.cpp:700` 対 `src/models/dflash.cpp:448-456`。学習前処理との一致は未確認 |
| **—** | **因果マスク誤り / 誤 pos / 誤 seq_id** | **否定** | `speculative.cpp:1061-1063, 1140, 1525-1526`、`llama-kv-cache.cpp:1827-1851` で非因果・連続位置・単一系列を確認 |
| **—** | **BF16 AllReduce** | **否定（確定）** | ユーザー A/B で KLD 不変 |
| **—** | **量子化形式そのもの** | **低** | `p³` への寄与は最大 +0.080。IQ1_M と IQ2_XXS の同一条件 A/B は未実施 |
| **—** | **ドラフト生成速度** | **低（除外）** | 4.34〜5.02 ms/回で律速ではない（§14.5, §18.3, §19.4） |

上流の関連事例: vLLM issue #51009「DSpark acceptance collapses after position 0」（pos0 85.7% → pos3 0%）は random-token ベンチのアーティファクトとしてクローズ（https://github.com/vllm-project/vllm/issues/51009 ）。位置別数字だけではエンジンバグと断定できない点に注意。llama.cpp issue #31472（temp=0 で draft-dspark が AR と不一致、184/184 受理でも出力が違う）と #25618（量子化 target で greedy 不一致）は unopen のまま（https://github.com/ggml-org/llama.cpp/issues/31472 、 https://github.com/ggml-org/llama.cpp/issues/25618 ）。

---

## 3. 判定と次のアクション

### 3.1 修正可能な実装差（工数順）

| 優先 | 箇所 | 修正内容 | 期待効果 |
| :---: | :--- | :--- | :--- |
| 1 | `common/speculative.cpp:1597-1604` | `p_min` を「生成の前方打ち切り」から「Strata 型の検証スケジュール」へ変更する。具体的には `break` でドラフトを捨てるのではなく、位置ごと conf `c_k` の累積 `a_j=Πc_i` を計算し、`a_j >= 閾値` の間だけ検証対象に残す（论文的 SPS は後段）。まずは `p_min=0` で生ドラフトを残し、検証側で切る A/B から始める | pos0 を犠牲にせず pos1/2 を維持。`m4_ab_hidden_p0.json` の条件付き `0.551 / 0.368 / 0.429` を Strata 水準へ近づける |
| 2 | `common/speculative.cpp:1368-1370` | `accept()` の no-op をやめ、PR #32045 の draft KV `seq_rm(first_rejected, -1)` を port する（2 ファイル・小〜中工数） | 拒否位置の KV 汚染を除去し、2 文字目以降の連鎖不発を抑える |
| 3 | `common/speculative.cpp:1504` と `src/models/dspark.cpp:424-425` | `has_markov_context=false` を前提にした greedy 連鎖を、drafter の確率的描画（`softmax(top_k * inv_temp)`）へ切り替える経路を用意する。GGUF に `dspark_joint_proj` が無い場合は再学習が必要で、**ここが「修正余地が乏しい」分岐点** | ドラフト分布を Strata 側へ寄せる。再学習が要るなら DSPark 継続のコストが跳ね上がる |
| 4 | `src/models/dspark.cpp:700` | DSV41 backbone でも `tok_norm` / `f_embedding_scale` を適用する A/B（学習前処理が一致する場合のみ） | mask embedding の位置ずれを解消できる可能性 |
| — | `n_max` | **触らない**。Strata も block=5 → 3 に戻しており、我々も `n_max=3 < block_size=5` で余分な mask row は出ていない | 検証コスト増のみ |

### 3.2 「DSpark 卒業」判断の根拠と切り替え先

以下の事実が揃った時点で、DSpark 継続より **RTX 3090 の空き 14 GiB へ CPU expert を移す** 方が合理的と判断する。

- 最良条件でも平均受理長は 2.48（`m4_ab_q2_p65` math）／2.21（§20 math）で、Strata の実効 4.4〜4.7、SGLang TPU の 4.20（https://github.com/sgl-project/sglang-torchtpu/pull/2096 ）に届かない。
- `-np 2` では `server-context.cpp:3824-3850` が新規 draft を丸ごとバイパスするため、**本運用 2 並列では DSpark の寄与がゼロ**。
- 上流の未修正課題が複数残る（#32045 draft KV、#31472 出力不一致、#25618 量子化不一致、#32773 `LLAMA_SPEC_ADAPT` 未取込）。
- 確率的描画が GGUF 側で無効（`has_markov_context=false`）で、分布を変えるには再学習が必要になりうる。

**切り替え先の収支**（既存実測からの試算）:
- 3090 は DSpark `Q8_0` 使用時 7,602〜7,956 MiB、空き **16,171 MiB**。DSpark を外せば約 24.3 GiB が空く。
- 1 エキスパートあたり約 118 MiB（32 個で約 3.77 GB、`benchmarks/log.md:306-307`）。112 個で約 13.2 GiB。
- 24.3 − 13.2 = **約 11.1 GiB が残り、「空き 10 GiB 死守」を満たす**。
- 効果: CPU ミスが 16 個減るだけでも KLD が改善する可能性があり（`N_gpu=256` 側で 0.0396 の記録）、Prefill の CPU MoE 律速も緩む。ただし前回レポートで指摘したとおり 0.0396 vs 0.0636 は非対照なので、改善量は実測で確認する必要がある。

**推奨判定フロー**: まず 3.1 の 1 と 2 を適用し、同一条件（`n_max=3`、`temp=0`、`-np 1`、同一プロンプト）で `acc_per_pos` を**条件付き確率に変換して**再測する。平均受理長が 3.0 を超えなければ 3 は見送り、3090 への 112 expert 配置へ切り替える。

---

## 4. 未確認事項

- §20 の `-sm layer` データの生 JSON / サーバーログ（log.md にのみ記載）。
- ドラフト対ターゲットの直接 Top-1 一致率。ローカル・公開とも計測なし。
- `UD-IQ2_XXS` を同一ハードウェア・同一プロンプトでロードした受理率 A/B（未実施）。
- `n_max=3` と `n_max=5` の同一 `p_min`・同一 `-sm` での直接比較。
- 本 GGUF が `sample_from_anchor=true` で学習されたか（アンカー行を予測スロットとして使う前提か）。
- `graph_dsv41` の token embedding 前処理が学習と一致するか。
- PR #32045 の draft KV 汚染が我々のリビジョンで実際に起きているか（次ラウンドの `seq_rm` で軽減されている可能性）。
- Strata 0.1.58 の draft KV 実装（クローズドエンジンで特定不能）。

---

## 5. 主な出典

**ローカル**: `third_party/llama.cpp/common/speculative.cpp`、`src/models/dspark.cpp`、`src/models/dflash.cpp`、`src/models/deepseek41.cpp`、`src/llama-context.cpp`、`src/llama-kv-cache.cpp`、`tools/server/server-context.cpp`、`ggml/src/ggml-cuda/ds41-forward.cu`、`benchmarks/log.md`、`benchmarks/results/m4_ab_*.json`、`logs/m4_ab_gen_generic.log`、`benchmarks/results/strata_iq2xxs.json`、`reports/model-comparison-20261108/runtime/deepseek/{config.json, engine.log}`。

**公開情報**:
- DSpark 论文: https://arxiv.org/html/2607.05147
- llama.cpp DSpark / DFlash / Inkling2 PR: https://github.com/ggml-org/llama.cpp/pull/22105 、 #25173 、 #25784 、 #31178 、 #31294 、 #32218
- draft KV 汚染 PR: https://github.com/ggml-org/llama.cpp/pull/32045
- 受理率崩壊の既知事例: https://github.com/vllm-project/vllm/issues/51009 、 https://github.com/ggml-org/llama.cpp/issues/31472 、 https://github.com/ggml-org/llama.cpp/issues/25618
- vLLM recipe / ATOM 文書: https://raw.githubusercontent.com/vllm-project/recipes/main/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml 、 https://rocm.docs.amd.com/projects/atom/en/latest/deepseek_v41_dspark.html
- Unsloth 量子化分析: https://unsloth.ai/docs/models/deepseek-v4.1-flash
