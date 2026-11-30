# DSpark 網羅監査（6 観点）

- **調査日**: 2026-11-30
- **制約**: 完全読み取り専用。GPU 起動・ビルド・既存ファイル編集・コミット・パッケージ導入は行っていない。
- **対象リビジョン**: `third_party/llama.cpp` HEAD `2e1471d` に加え、未コミットの Step 4-4b / 4-6 系差分が適用された作業ツリー。
- **総評**: 「DSpark を殺す決定的バグ」は見つからなかった。ただし **問題あり・要確認が 4 件**（グラフキャッシュキー、RoPE 値、累積確度パッチ未同期、view 相対 index）あり、うち 1 件は受理率に直結しうる。**オフバイワンとトークン欠落はゼロ**と断言できる。

---

## 1. 6 観点の監査結果一覧

| # | 観点 | 判定 | 根拠（ファイル・行番号） | 補足 |
| :---: | :--- | :--- | :--- | :--- |
| **1** | GGUF メタと `dspark.cpp` の演算式・重みマッピング | **一部「問題あり・要確認」**、その他は確認済み | 下記 1.1 | RoPE の freq_base / YaRN 値のみ不一致。他は全件一致 |
| **2** | 検証 ↔ ドラフト間のトークン／位置／ロジットズレ | **問題なし・確認済み** | `server-context.cpp:3893-3928, 654-672, 4757-4769, 4919-5036`、`common/speculative.cpp:1185-1288, 1373-1391, 1499-1575`、`llama-context.cpp:2325-2333, 2490-2513` | 「2 トークン受理＋3 個目拒否」を位置 127 から追跡。オフバイワン・欠落なし |
| **3** | カスタム verifier と `server-context.cpp` の受け渡し境界 | **境界ロジックは問題なし**。ただし **グラフキャッシュキーに問題あり** | `ds41-forward.cu:96-113, 1936-1947, 2836-2844, 2888-2946`、`llama-context.cpp:2490-2513` | 全 4 行を元バッチ index で書き、拒否分を draft KV 側でロールバックする設計。受理最後だけを選ぶ処理は不要で不存在 |
| **4** | ドラフト 1 回 `4.4 ms` の内訳 | **確認済み（ボトルネック特定）** | `common/speculative.cpp:1502-1575, 1621-1627`、`llama-context.cpp:2451-2458, 4929-4930`、`ggml-cuda.cu:869, 3054, 3555-3600` | GPU 実行約 3.0 ms ＋ 同期／コピー 0.6〜1.0 ms ＋ 残差 0.5〜1.0 ms ＋ CPU 約 0.1 ms |
| **5** | ターゲット検証と 3090 ドラフトの非同期オーバーラップ | **直列箇所を特定、重ね余地あり（未実装）** | `server-context.cpp:3567-3653, 3925-3928, 4691-4699, 4757-4769, 4961-4995` | 案 A〜C で 1〜2 ms/ステップ（3〜6%）の短縮見込み |
| **6** | `UD-IQ1_M` の DSpark 対ターゲット分布ギャップ | **実測でギャップを確認**。`has_markov_context=false` 単独の寄与は未分離 | `common/speculative.cpp:1525`、`src/models/dspark.cpp:425`、`logs/m4_ab_*.log`、`benchmarks/results/m4_ab_*.json` | 拒否位置でターゲット token がドラフト top-3 に入らない割合 38〜59% |

### 1.1 観点 1 の詳細（GGUF 直接 parse との照合）

**問題なし（全件一致）**: `q_lora_rank=1280`、`sliding_window=128`、`expert_feed_forward_length=2304`、`expert_used_count=3`、`swiglu_clamp=[10,10,10]`、`output_group_count=8`、`sinkhorn_iterations=20`、hyper-connection count=4、`compress_ratios=[0,0,0]`、`single_pass=true`、`target_layers=[37,38,39]`、`block_size=5`、`sample_from_anchor=true`、`has_confidence_head=true`、`mask_token_id=128799`。テンソル形状も `conf_proj.weight=(5376,1)` F32、`fc.weight=(15360,5120)` Q8_0、expert 128 個などすべてコード期待値どおり。`mask_embd` / `token_embd_norm` / `embedding_scale` は GGUF に存在せず、`graph_dsv41`（`dspark.cpp:700-701`）が生 `tok_embd` を使うのは自己整合（论文も埋め込み・LM head 共有・凍結のみで正規化の記載なし）。SwiGLU は gate を上側のみ、up を ±10 で clamp（`llama-graph.cpp:2616-2620`、`ggml-cpu/ops.cpp:3733-3735`）。confidence head は `dspark.cpp:407-416` で论文 Eq.7 と一致し、bias テンソルも無い。

**問題あり・要確認（RoPE）**: ドラフト側 `graph_dsv41` の rope lambda（`dspark.cpp:659-663`）は `freq_base=10000`、`freq_scale=1.0`、`ext_factor=0`、`n_ctx_orig=0`。一方ターゲット層 37-39 は `compress ratio=1` で `freq_base=160000`、YaRN（`ext_factor=1`、`n_ctx_orig=65536`、`beta_fast=32`、`beta_slow=1`、`deepseek41.cpp:430-445`）。`dspark.cpp:658` のコメントは「ratio-0 layers」と書いているが 37-39 層は ratio=1 で、**コメント自体が誤り**。ただし draft は独立学習モデルで GGUF 側 rope_theta=10000 が学習設定を反映している可能性が高く、即座にバグとは断定しない。

**未確認**: mask 行の position `n+i` が学習時と同じか。`graph_dsv41` の stage 内 pre-mix 再利用（`dspark.cpp:728, 790`）が single-pass mHC の正しい実装か。

### 1.2 観点 2 のタイムライン要約（位置 127 の実例、`logs/m4_ab_fix2_p0.log:9341-9362`）

1. `server-context.cpp:3906-3916` — `pos0 = pos_next() = 127`、`id_last = sampled`（位置 126 のトークン）。
2. `speculative.cpp:1534-1575` — draft を 127/128/129 に生成、`last_draft_pos = 128`。
3. `server-context.cpp:3939-3949` — 前ラウンド残留 draft KV を `seq_rm(127, -1)` で削除。
4. `server-context.cpp:654-672` — 検証バッチ 127/128/129/130 の 4 行、全行 `output=true`・`ds41_speculative=true`。
5. `llama-context.cpp:2325-2333, 2490-2513` — 層 37/38/39 の入力を列 0,1,2、`row = batch_idxs[t]` で書き込み。
6. `server-context.cpp:4757-4769` → `speculative.cpp:1237-1255` — 検証バッチ全 4 行分の hidden を draft KV へ注入。
7. `server-context.cpp:4956` — 受理 `[d1, B]`（d2 拒否）、`n_rollback = 4 - 2 = 2`。
8. `common/speculative.cpp:1373-1391` — `rm_from = last_draft_pos + n_accepted = 129` で 129 以降を削除。**上流 PR #32045 の `first_rejected = verify_pos_first + i_g + 1` と数式一致**。
9. `server-context.cpp:5029-5036` — `keep_first(128)` ＋ d1 を挿入、`slot.sampled = ids.back() = B`、`pos_next() = 129`、target も 129 以降を削除。
10. 次ラウンド `server-context.cpp:3909-3910` — `pos0 = 129`、`id_last = B`。更新順序正しく、B の隠れ状態は `process()` が位置 129 へ再注入（#22）。**1 トークン分のズレも欠落もなし**。

---

## 2. 問題あり／バグ疑い: 優先度順の修正案

### P1（最優先・受理率に直結しうる）: CUDA グラフキャッシュキーに層入力列情報が無い

- **ファイル**: `third_party/llama.cpp/ggml/src/ggml-cuda/ds41-forward.cu:2836-2844`（キー構築）、`:1936-1947`（export カーネル起動）、`:2865-2873`（capture 時）
- **ズレ内容**: キーは `nt, n_kv_raw, n_comp_*, write/persist, restore/snapshot, skip_cpu_moe, raw_k_offs` のみで、`layer_inp_cols_n` と `layer_inp_cols[]` の値が入っていない。export カーネルは capture 時に引数を焼き込むため、同じキーのグラフが「export 無し」または別列構成でキャッシュされると、リプレイ時に `d_layer_inp` が更新されず `:2913-2921` が古い／ゼロの pinned バッファを送る。結果として `layer_inp_dev` に古い隠れ状態が入り、DSpark の 1 トークン目受理率が落ちる。
- **修正案**: `graph_key_t`（`ds41-forward.cuh` の tuple）に `int32_t layer_inp_cols_n` と列 id のハッシュ（例 `Σ(layer_inp_cols[i] << (i*3))`）を追加し、`:2836-2844` のキー構築へ入れる。
- **発火条件**: 通常は spec 初期化（`speculative.cpp:1122-1142`）が全リクエスト前に走るため最初の capture から export 有効。warmup／`-sm`／`-np` 変更や列構成の動的変更で同じキーが再利用された場合に再現し得る。**未確認（実測なし）**。

### P2: 累積確度パッチがソースと不一致（設定漏れ）

- **ファイル**: `patches/step4_6_dspark_kv_and_cumconf.patch:60-81` 対 `common/speculative.cpp:1621-1627`
- **ズレ内容**: パッチは `cum_conf *= conf_i` による累積生存確率 `a_j = Π c_i` を実装しているが、現行ソースは `if (conf[idx*n_embd_dec] < p_min) break;` のまま。`cum_conf` という文字列はソースに存在しない。draft KV の `accept()` ロールバック（`speculative.cpp:1015, 1097, 1373-1390, 1545`）は適用済み。
- **修正案**: パッチの第 5 ハンクを再適用するか、パッチ側を現行に合わせて更新する。ベンチは `p_min=0` なので実行時挙動への影响はないが、**§21 の数値は「パッチ適用時の測定値」として扱うこと**。

### P3: `embd_row` が view 相対 index（現行設定では無害）

- **ファイル**: `common/speculative.cpp:1241-1244`、`server-context.cpp:249-265, 3617-3624`
- **ズレ内容**: `layer_inp_dev` の行はバッチグローバル index だが、`add_embd_row(row)` の `row` は `batch.view` 内の 0 ベース index。`off != 0` の部分バッチでは `off` だけズレる。
- **現状**: `dspark_drafting_allowed`（`server-context.cpp:3824-3850`）が実質単一リクエストに制限し、`-b 16` の 4 トークン検証では `off = 0`。`:4805-4811` が複数 ubatch にまたがる spec index を例外にするため現行設定では問題なし。
- **修正案（一般化するなら）**: `render()` で view に `off` を保持させ `add_embd_row(off + row, ...)`、または `off != 0` を明示拒否。

### P4: RoPE コメントと値の不一致（要確認・バグ断定は保留）

- **ファイル**: `src/models/dspark.cpp:658-663`
- **内容**: コメントの「ratio-0 layers」は誤り（37-39 層は ratio=1）。学習側の draft `rope_theta` / scaling を確認し、10000・scaling なしが正なら現状維持、160000 / YaRN が期待されるなら rope lambda に `dsv4_compress_rope_base` と YaRN パラメータを渡す（重み整合性要確認）。

### P5（軽微）: export カーネルのコメントが stale

- **ファイル**: `ds41-forward.cu:94-95`。コメントは `rows[t] は元の batch index` と書くが引数に `rows` は無く、実際の変換は `llama-context.cpp:2500`。「コンパクト行を出力し、呼び出し側が `batch_idxs[t]` へ変換する」に修正。

---

## 3. 「決定的バグゼロ」の場合に残る速度余地と数値限界

P1 は潜在的で未実証だが、観点 2・3 の境界ロジック自体は**バグなし**と結論できる。したがって残る課題は「4.4 ms の内訳」と「分布ギャップ」である。

### 3.1 ドラフト 4.4 ms の内訳（実測 Based）

| 要素 | 推定 ms | 根拠 |
| :--- | --: | :--- |
| ブロック forward の GPU 実行 | 約 3.0 | `logs/m4_ab_200k_prof.log` の `[DS41_PROFILE] gpu_ms=2.94〜3.05`（中央 2.99） |
| 入力コピー／D2H／イベント同期 | 0.6〜1.0 | 同ログ `sync_copy_ms=0.63〜1.06`（中央 0.65） |
| `ctx->synchronize()` による完了待ち | 0.5〜1.0 | `4.48 − (3.0 + 0.65)` の残差（個別計測なし） |
| CPU バッチ構築・キュー往復・サンプリング | 約 0.1 | `logs/m4_ab_final_p50.log:17859-17867` の 10 μs ＋ 36 μs、`dur(b)=0.074 ms` |
| **合計** | **約 4.4** | `dur(g)/#calls(g)` = 4.34〜4.56 ms と整合 |

「3 層なら 1〜2 ms」にならない理由:
- `common/speculative.cpp:1502-1575` がアンカー＋mask 3 を 1 バッチ化し、`:1575` で一気に実行。**`p_min` の打ち切りは forward 後**（`:1621-1627`）なので、候補 0 個でも 4.4 ms を払う。
- `ctx_dft` は MTP コンテキスト（`llama-context.cpp:118` の `LLM_GRAPH_TYPE_DECODER_MTP`）かつ `embeddings_nextn` 有効（`speculative.cpp:1144`）で、`llama-context.cpp:2451-2458` の DS41 単一 CUDA Graph 経路から**除外**される。
- CUDA Graph 自体は形状固定（4 トークン）＋ポインタ安定（`speculative.cpp:1431, 1510`）で再利用条件を満たす可能性が高いが、ヒット／ミスの直接ログは無く**未確認**。
- 128 experts のうち `expert_used_count=3` で帯域律速ではないが、`hc=4` / `sinkhorn_iterations=20` / 非 causal block attention など小規模カーネルが多く、**4 トークンでは起動レイテンシが支配的**。

### 3.2 オーバーラップ余地（案 A〜C は低リスク、案 D は非推奨）

現状 `server-context.cpp:3567-3653` の `pre_decode → decode → post_decode` が単一スレッド順次で、以下が直列化している: draft 呼び出し（`:3925-3928`）、チェックポイント作成（`:3932-3977`）、target 検証 forward（`:4691-4699`）、draft KV 注入（`:4757-4769`）、受理判定（`:4919-4957`）、ロールバック（`:4961-4995`）。

| 案 | 内容 | 期待短縮 | リスク |
| :--- | :--- | :--- | :--- |
| **A** | チェックポイント D2H を非同期 stream ＋ event 化（`ds41-cuda-mailbox.cu:351-388` の既存機構を流用） | 0.5〜1.5 ms/ステップ | 低 |
| **B** | draft KV 注入のホスト側 event 待ち（`speculative.cpp:2390`）を CUDA device-side wait へ | 0.5〜1.0 ms/ステップ | 低（Metal 回避用分岐の CUDA 限定化が必要） |
| **C** | `llama-context.cpp:4929-4930` の全バックエンド同期を event 待ち＋pinned D2H へ | 0.3〜0.8 ms/回 | 中（CPU 側 `p_min` 判定との整合が必要） |
| **D** | ルックアヘッド・ドラフト（前回受理トークンをアンカーに先行開始） | 4.4 ms をほぼ丸ごと隠せる | **高・非推奨**。レイテンシと KV/確度の意味変更を伴う |

案 A〜C の合計は **1〜2 ms/ステップ（全体の 3〜6%）** の見込み（すべて設計推定・未実測）。

### 3.3 数値限界（既存データからの実測）

- `acc_per_pos` は累積確率（`server-context.cpp:5021-5026`）。条件付きに変換すると hidden 修正後 `p_min=0` は coding `0.551 / 0.368 / 0.429`、math `0.661 / 0.513 / 0.401`。「3 文字目 4.3%」は `-sm layer`・`p_min=0`・coding の累積値で、条件付きは 0.188。
- `p_min` を上げると pos0 は 0.551 → 0.711 → 0.941 と上がる一方、coding の q1/q2 は 0.368 → 0.297 → 0.063 / 0.429 → 0.123 → 0.000。**Strata の conf 0.65 は検証継続、我々の `p_min` は生成打ち切りで意味が異なる**（`speculative.cpp:1621-1627`）。
- ドラフト側 top-1 確率は pos0 0.712 / pos1 0.630 / pos2 0.594（`logs/m4_ab_hidden_p0.log` 平均）で、位置が進んでも大きく下がらない。一方**拒否位置でターゲット token がドラフト top-3 に含まれる割合は 37.9〜58.8%**（`m4_ab_hidden_p0/fix2_p0/q2_p50.log` のアドホック解析）。残り 4〜6 割は top-3 の外で、これが分布ギャップの実証。
- `has_markov_context=false`（`common/speculative.cpp:1525`、GGUF にキーなし）で確率的描画は無効、`dspark.cpp:425` の `ggml_argmax` による greedy 連鎖。**この単独の寄与を分離する A/B はローカルに存在しない**。
- Strata と異なるのは位置 1 以降の条件付き受理率、平均受理長（我々 1.85〜2.48 対 golden 3.51）、conf の意味、ドラフト分布、量子化と分割方式。量子化差の寄与は `p³` で最大 +0.080 にすぎない。

---

## 4. 未確認事項

- P1 のグラフキャッシュキー衝突が実際に起きたか（`DS41_LAYER_INP_DUMP` との突き合わせ未実施）。
- `ctx_dft` の CUDA Graph がヒットしているか、および `ggml_cuda_mul_mat_id_needs_sync()`（`ggml-cuda.cu:2298-2322`）の判定。
- draft RoPE を 10000 のままにすべきか（学習 config 未確認）。mask 行 position と single-pass pre-mix 再利用の学習側一致。
- `off > 0` の部分バッチが本運用で本当に起きないか（コードとガードからの推定）。
- チェックポイント経路（`n_draft > 3`）で `last_draft_pos` が stale のまま replay されるケースの実機挙動。
- `has_markov_context=false` の寄与、conf 生値のヒストグラム、全位置の draft 対 target 直接一致率、`n_max=3` 対 5 の同一条件 A/B。
- §20 の `-sm layer` 生 JSON／サーバーログ（log.md に記載のみ）。

---

## 5. 主な出典

**ローカル**: `third_party/llama.cpp/src/models/dspark.cpp`（全 1012 行）、`src/models/dflash.cpp`、`src/models/deepseek4.cpp`、`src/models/deepseek41.cpp`、`common/speculative.cpp`、`src/llama-context.cpp`、`src/llama-graph.cpp`、`tools/server/server-context.cpp`、`ggml/src/ggml-cuda/ds41-forward.cu`、`ggml/src/ggml-cuda/ggml-cuda.cu`、`ggml/src/ggml-cuda/ds41-cuda-mailbox.cu`、`ggml/src/ggml-cpu/ops.cpp`、`patches/step4_4b_dspark_hidden_export.patch`、`patches/step4_4_dspark_verifier_connection.patch`、`patches/step4_6_dspark_kv_and_cumconf.patch`、`benchmarks/log.md`、`benchmarks/results/m4_ab_*.json`、`logs/m4_ab_*.log`。draft GGUF は自前パーサでヘッダ／KV／テンソル情報のみ読み取り。

**公開情報**: DSpark 论文 https://arxiv.org/html/2607.05147 、vLLM recipe https://raw.githubusercontent.com/vllm-project/recipes/main/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml 、ATOM 文書 https://rocm.docs.amd.com/projects/atom/en/latest/deepseek_v41_dspark.html 、上流 PR #32045 https://github.com/ggml-org/llama.cpp/pull/32045 。
