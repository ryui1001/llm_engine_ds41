# TP=2 の KLD 乖離（0.04〜0.06）根本原因調査

- **調査日**: 2026-11-30
- **制約**: 読み取り専用調査のみ。GPU 起動・ビルド・既存ファイル編集・コミットは行っていない。
- **確定済みの前提（ユーザー実機 A/B による）**: BF16 AllReduce（`GGML_CUDA_AR_BF16_THRESHOLD`）は主因ではない。自作 CPU `IQ1_S` カーネルは純正 `ggml_vec_dot_iq1_s_q8_K` と `max_err = 0` で完全一致する。
- **現状の数値**: 純正 TP=2 単体で Pure TP=1（CE-PPL 2.7641）に対し KLD 0.0417 / CE-PPL +6.01%。`N_gpu=240` で KLD 0.061〜0.065。
- **ローカル HEAD**: `2e1471d3ce207ef37c4ecb777e2560e25776ae49`（upstream ベース `15fcfc7`、shallow clone）。

---

## 0. 先に明示すべき 2 つのデータ問題

1. **`N_gpu=256` の 0.0396 と `N_gpu=240` の 0.0636 は対照実験ではない**（確度 高）。前者は Step 4-3b の `-np 1`・generic 経由（KLD 0.039582 / PPL +6.18% / Top-1 93.75%）、後者は M4 の custom verifier・DSpark・200K 構成（KLD 0.061112 / PPL −0.11% / Top-1 95.31%）。**PPL と Top-1 は逆方向に改善しており、+0.024 を N_gpu 単独に帰属させることはできない**（`benchmarks/log.md:269, 500, 549`、各 `eval_gate.json`）。KLD 悪化の説明にはまず条件統一が必要である。
2. **tok 46 の KLD 0.3926 は現行 JSON では再現されない**。`scripts/eval_step2_3.py:60-69, 145-164` の構成で再計算すると tok 23 = 0.4872、tok 46 = 0.5569（隣接 Decode は 0.0001〜0.0018）。0.3926 はログ上の記録として扱い、現行データでの値は約 0.56 とする。**「ドメイン先頭で跳ねて Decode で減衰する」定性パターンは両者で一致**する。

---

## 1. 容疑者ランキング（確度 高 / 中 / 低）

| 順位 | 容疑者 | 確度 | ズレる仕組みと根拠（ファイル・行番号） |
| :---: | :--- | :---: | :--- |
| **1** | **比較条件が非対照（N_gpu / 経路 / DSpark / -np が異なる）** | **高** | 0.039582 と 0.061112 は別Step・別経路。PPL と Top-1 が逆方向。`benchmarks/log.md:269, 500, 549`。これが +0.024 の最大の説明要因。修正ではなく**再計測が必要**。 |
| **2** | **TP=2 の部分和 AllReduce が Prefill の大きなテンソルに入ること** | **中** | `ggml-backend-meta.cpp:612-643` が src0/src1 とも axis0 分割のとき出力を PARTIAL に設定。`:2331-2333` の `max_tmp_size = ggml_nbytes(node)` は n_tokens に比例。TP=1 には AllReduce 自体が存在しない。BF16 の丸めは否定済みだが、**「AllReduce が存在すること」は否定していない**。 |
| **3** | **Attention の gather / dense 分岐** | **中** | `src/models/deepseek41.cpp:652-654` の `gather = sparse && flash_attn && ... && ((n_stream==1 && nt<=32) || nt==n_stream)`。Prefill は dense ＋ `build_top_k_mask`（`:718-745`）、Decode は gather ＋ `ggml_argsort` で top-k をソート（`:657-665`）、`:688-705` は Prefill のみ量子化 K を concat。TP=2 では Q/K が head 分割、KV/sink/mask が MIRRORED / axis0 で、`handle_flash_attn_ext`（meta `:838-856`）の split state が経路ごとに異なる。TP=1 も同じ分岐を通るため、順位 2 との組み合わせで初めて差が出る。 |
| **4** | **`MUL_MAT_ID` のカーネル切替** | **中〜低** | `ggml-cuda.cu:2348-2376`。`n_tokens=1` は MMVQ（GEMV）、Prefill は MMQ few（上限 24 列）または通常 MMQ。TP=2 では `ffn_down_exps` の `ne[0]` が 2304 → 1024/1280 に変わり tiling も異なる。各出力要素は同じ K 次元で加算されるため要素差は小さいが、SwiGLU 後に増幅されうる。 |
| **5** | **split-K の加算順序変化** | **中（推測）** | `ffn_*_exps` の 1024+1280、`wo_b` の 3+5 / 4+4、`ffn_*_shexp`。TP=1 は 2304 行を 1 カーネルで累積、TP=2 は部分和を AllReduce で合成。分割自体は QK_K=256 境界で整合しており構造バグではない。直接証拠なし。 |
| **6** | **`output.weight` の語彙分割（フォーク変更）＋ custom `output_split=1` 経路** | **低〜中** | commit `18de324` が `llama-model.cpp:697-699` の `if (is_dsv4) return MIRRORED` 特例を削除。数式上は各行の内積が独立なので無害なはずだが、カスタム側は `output_split=1`（`logs/m4_ab_200k_on.log:8445`）で別経路を取り、meta 側との bitwise 一致は未検証。 |
| **7** | **GPU `Q8_1` 対 CPU `Q8_K` の入力量子化差** | 実在 **高** / 説明力 **中** | GPU は 32 要素ブロック（`ggml-quants.c:299-301`）、CPU は 256 要素ブロック（同 `:2784-2786`）。相対誤差は約 0.57% 対 0.68%、dot 差 0.7〜0.9%、down 入力の外れ値で 1〜2% まで拡大しうる（推算）。ただし追加 16 expert のルーティング質量は 0.56〜2.45 ポイントで、線形には +0.024 を説明しきれない。 |
| **8** | **`get_i_delayed_branch` のパターン不一致** | **低〜中** | `ggml-backend-meta.cpp:2161-2267`。`:2237` の `n_used != node->ne[1]` は n_expert_used 判定で n_tokens ではない。グラフ形状変化で MUL/VIEW/ADD 連鎖の検出が変わる余地はあるが未確認。 |
| **—** | **BF16 AllReduce の丸め** | **低（除外）** | ユーザー A/B で KLD 不変。`allreduce.cu:432-435` の既定 1 バイトは事実だが主因ではない。 |
| **—** | **`ffn_down_exps.bias` の `AXIS_PARTIAL`** | **なし（否定）** | `deepseek41.cpp:130-219` は当テンソルを生成せず、実ログにも存在しない。`llama-model.cpp:692-694` は他モデル向けデッドコード。一般処理自体は `ggml-backend-meta.cpp:1617-1642` で contributor 数で割って配布→AllReduce で足し直す設計で二重加算なし。 |
| **—** | **DSV4.1 固有テンソルの誤分割 / 誤 MIRRORED** | **なし（否定）** | `hc_*`, `hc_ffn_*`, `attn_comp_*`, `indexer_*`, `engram_*`, `exp_probs_b`, 各种 norm はすべて既定の `MIRRORED`（`llama-model.cpp:706-707`）。meta backend の `handle_lightning_indexer`（`:858-864`）は 4 入力 MIRRORED 必須、`attn_sinks` は AXIS_0 必須（`:854`）で、割り当てと整合。 |
| **—** | **量子化ブロック境界の跨ぎ** | **なし（否定）** | `lcm(256,128)=256`（`llama-model.cpp:1013-1024`）、分割点は `:1062-1070` で 256 境界へ切り捨て。2304 → 1024+1280 は常に境界整合。 |
| **—** | **自作 CPU `IQ1_S` カーネルの数値差** | **なし（否定）** | `max_err = 0` 確定。重みデコード部（`iq1s_grid` / `delta` / スケール）も GPU と数学的に等価（`ggml-common.h:1135, 1650`、`vecdotq.cuh:1336-1342`、`quants.c:1221-1235, 3723-3733`）。 |
| **低** | **Prefill が layer 0 の mailbox scratch を流用する潜在競合** | **低** | `ds41-hybrid-moe.cpp:1294-1296`。Prefill と Decode が同時走行すると競合しうるが、観測例なし。 |

---

## 2. DeepSeek-V4.1 テンソル分割一覧表

### 2.1 モデル共通

| テンソル | 定義 | 割り当て | 粒度 | 判定箇所 | フラグ |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `token_embd.weight` | deepseek41.cpp:145 | MIRRORED | — | llama-model.cpp:706-707 | 正常 |
| `output_norm.weight` | :146 | MIRRORED | — | :706-707 | 正常 |
| `output.weight` | :147 | **AXIS_1（語彙）** | 1 | :697-699, :1033-1035 | **要注意**: フォークが DSV4 の MIRRORED 特例を削除（`18de324`） |
| `per_layer_token_embd.weight`（Engram） | :155-163 | MIRRORED | — | :706-707 | 正常（110.6 GiB を複製、遅延読込） |

### 2.2 レイヤ内（40 層すべて同一規則）

| テンソル | 定義 | 割り当て | 粒度 | 判定箇所 | フラグ |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `attn_norm.weight` | :169 | MIRRORED | — | :706-707 | 正常 |
| `attn_sinks.weight` | :170 | AXIS_0 | 8（= n_head/o_groups） | :567-568, :936-940 | 正常（meta `:854` が AXIS_0 必須） |
| `attn_q_a.weight` / `attn_q_a_norm.weight` | :171-172 | MIRRORED | — | :706-707 | 正常 |
| `attn_q_b.weight`（wq_b） | :173 | AXIS_1（ヘッド） | 4096（= 8×512） | :570-571, :945-949 | 正常 |
| `attn_kv.weight` / `attn_kv_a_norm.weight` | :174-175 | MIRRORED | — | :706-707 | 正常（MQA 単一ヘッド） |
| `attn_output_a.weight`（wo_a） | :176 | AXIS_2（グループ） | 1 | :573-574, :951-953 | 正常 |
| `attn_output_b.weight`（wo_b） | :177 | AXIS_0（LoRA rank） | 1024 | :576-577, :955-959 | 正常（`1024 % 256 == 0` assert） |
| `hc_attn_fn/base/scale.weight` | :179-181 | MIRRORED | — | :706-707 | 正常 |
| `hc_ffn_fn/base/scale.weight` | :182-184 | MIRRORED | — | :706-707 | 正常 |
| `attn_compressor_kv/norm/gate.weight` | :187-190 | MIRRORED | — | :706-707 | 正常 |
| `indexer.attn_k / k_norm / attn_q_b / proj` | :192-197 | MIRRORED | — | :706-707 | 正常（meta `:858-864` が MIRRORED 必須） |
| `engram_kv.weight` / `engram_gate.weight` | :201-202 | MIRRORED | — | :706-707 | 正常 |
| `ffn_gate_inp.weight`（ルーター） | :205 | MIRRORED | — | :706-707 | 正常（F32 指定 :207 と併せ全 device 同一） |
| `exp_probs_b.bias`（`ffn_exp_probs_b`） | :208-209 | MIRRORED | — | :706-707 | 正常 |
| `ffn_norm.weight` | :210 | MIRRORED | — | :706-707 | 正常 |
| `ffn_gate_exps.weight` | :212 | AXIS_1（n_ff） | 256 | :677-679, :1014-1023 | 正常（split-K の順序差は残る） |
| `ffn_down_exps.weight` | :213 | AXIS_0（n_ff） | 256 | :686-688 | 同上 |
| `ffn_up_exps.weight` | :214 | AXIS_1（n_ff） | 256 | :677-679 | 同上 |
| `ffn_gate_shexp.weight` | :216 | AXIS_1 | 256 | :600-602 | 正常 |
| `ffn_down_shexp.weight` | :217 | AXIS_0 | 256 | :604-606 | 正常 |
| `ffn_up_shexp.weight` | :218 | AXIS_1 | 256 | :600-602 | 正常 |
| **`ffn_down_exps.bias`** | **生成されない** | （AXIS_PARTIAL 該当） | — | :692-694 | **デッドコード。KLD 寄与ゼロ** |

### 2.3 KV / 圧縮状態

| テンソル | 生成 | 割り当て | 判定 | フラグ |
| :--- | :--- | :---: | :--- | :--- |
| `cache_k_l<N>` | llama-kv-cache.cpp:236 | MIRRORED | llama-model.cpp:563-565 | 正常 |
| `dsv4_csa/hca/lid_state_kv/score_l<N>` | llama-kv-cache-dsv4.cpp:992-993 | MIRRORED | :563-565 | 正常（V4.1 では lid 実体なし） |
| `cache_idx_k/v_l<N>` | llama-kv-cache-dsa.cpp | MIRRORED | :609-612 | V4.1 では不使用 |

MIRRORED が必須の理由: lightning indexer の top-k 選択（`deepseek41.cpp:533-612`）と `ggml_get_rows` による圧縮 K の gather が全 device 同一である必要があり、`handle_set_rows`（meta `:818-822`）も indices に MIRRORED を要求する。

### 2.4 `-ts 40,48` のグループ境界（実数）

| テンソル | ne_s | 粒度 | `-ts 1,1` | `-ts 40,48` rotation=0 | rotation=1 |
| :--- | ---: | :---: | :--- | :--- | :--- |
| `attn_sinks` (axis0) | 64 | 8 | 32+32（4+4） | 24+40（3+5） | 32+32（4+4） |
| `attn_q_b` (axis1) | 32768 | 4096 | 4+4 | 3+5 | 4+4 |
| `wo_a` (axis2) | 8 | 1 | 4+4 | 3+5 | 4+4 |
| `wo_b` (axis0) | 8192 | 1024 | 4+4 | 3+5 | 4+4 |
| `ffn_*_exps` | 2304 | 256 | 1024+1280 | 1024+1280 | 1024+1280 |

4 テンソルのグループ数は常に一致し、量子化ブロック跨ぎは起きない。`rotation = get_il_eff(kv_source(il)) % 2`（`:535-537`）。`-ts 1,1` との KLD A/B は未実施。

---

## 3. 上流 `llama.cpp` の関連 Issue / PR

| 番号 / URL | タイトル | 状態 | 症状・数値 | 修正内容 | 我々のリビジョン |
| :--- | :--- | :---: | :--- | :--- | :--- |
| [PR #32751](https://github.com/ggml-org/llama.cpp/pull/32751) | model: enable inkling2 tensor split | open | IQ4_NL の TP=2 で Mean KLD 0.002838、top 一致 97.753%。単一 device では KLD≈0 | view offset / permuted view の修正提案（fix 1〜4） | PR 本体未取込。fix 1 类似処理は `ggml-backend-meta.cpp:1330-1348` にあり、fix 4 は #32669 で対応済み。**fix 3（permuted view span）は未取込** |
| [PR #32669](https://github.com/ggml-org/llama.cpp/pull/32669) | model: apply .scale tensors automatically + fix correctness | merged 2026-11-21 | per-expert scale 未適用 558〜589 件 | `absorb_muls()`、`sum_j(s*p_j + b/n) == s*sum_j(p_j)+b` の遅延 AllReduce | **取込済み**（`ggml-backend-meta.cpp:2199-2235`） |
| [PR #32983](https://github.com/ggml-org/llama.cpp/pull/32983) | TP: can assign data to single device | merged 2026-11-28 | 単一ヘッド等の縮退 RESHAPE で assert（Issue #24015） | `GGML_BACKEND_SPLIT_AXIS_SINGLE_DEV` 追加（2 ファイル +156/-19） | **未取込**（ローカル全域に同軸定数なし） |
| [PR #28898](https://github.com/ggml-org/llama.cpp/pull/28898) | quant scales for fp8 / nvfp4 | merged 2026-11-27 | 精度報告ではないが view handling 修正を含む | meta scale split など 224 ファイル | 未取込。IQ1_M とは無関係で優先度低 |
| [PR #22299](https://github.com/ggml-org/llama.cpp/pull/22299) | internal AllReduce kernel for CUDA | merged 2026-05-10 | layer 3.4044 / internal 3.4044 / NCCL 3.4043 / butterfly 3.4028（誤差範囲内） | `allreduce.cu` と `GGML_CUDA_AR_BF16_THRESHOLD` | 取込済み（`:310, 432-435, 765-772`） |
| [PR #26502](https://github.com/ggml-org/llama.cpp/pull/26502) | tensor-split meta backend fixes | merged 2026-08-19 | buffer_usage 未伝播、init_tensor 未呼び、CPU fallback 効かず | meta の init_tensor / set_usage / supports_op | 取込済み |
| [PR #33080](https://github.com/ggml-org/llama.cpp/pull/33080) | refuse SPLIT_MODE_TENSOR for Hadamard-folded models | merged | assert 回避の安全策 | `llama-model.cpp:2558` に拒否チェック | 取込済み |
| [Issue #32367](https://github.com/ggml-org/llama.cpp/issues/32367) | DeepSeek-V4.1 UD-IQ1_M emits garbage with op offload (sm_120) | open / 未修正 | GSM8K 0/8 vs 8/8、`--no-op-offload` で正常 | なし | sm_120 固有だが構成類似で参考 |
| [Issue #30075](https://github.com/ggml-org/llama.cpp/issues/30075) | split-mode tensor で 2〜3 要求後に反復ゴミ出力 | open / stale | 最初は 130 t/s、以降 `//////`、MTP 受理率 0 | なし | 我々の DSpark 受理率暴落と症状が類似 |
| [Issue #28185](https://github.com/ggml-org/llama.cpp/issues/28185) | tensor-split で長文 MoE 出力劣化 | closed / not_planned | 長文マルチターンで機械的出力 | なし | 参考事例 |
| [Issue #27122](https://github.com/ggml-org/llama.cpp/issues/27122) | MTP + split-mode tensor で CUDA lockup | closed / not_planned | `n_max` 大で早期発生、`-sm layer` では出ない | なし | DSpark 検証経路の参考 |
| [Issue #32696](https://github.com/ggml-org/llama.cpp/issues/32696) | mirrored cache view への set_rows assert | open / 未修正 | `split_states_equal` assert、レプリカ発散 | なし | 未取込・上流未修正 |
| [Issue #28777](https://github.com/ggml-org/llama.cpp/issues/28777) / [PR #27858](https://github.com/ggml-org/llama.cpp/pull/27858) | DFlash2 + split-mode tensor assert | open / draft | in-graph top_k が AXIS_0 lm_head を扱えず | lm_head を MIRRORED 化または selector を CPU へ | 未取込。DSpark も in-graph selector を持つ点で参考 |
| [Issue #26475](https://github.com/ggml-org/llama.cpp/issues/26475) | draft-dspark を `-devd CUDA0` でロードするとクラッシュ | closed / stale | `output.weight` の buffer 不一致 | なし | 参考 |
| [PR #25442](https://github.com/ggml-org/llama.cpp/pull/25442) | MoE down-projection の f16 overflow 防止 | closed / 未マージ | Metal で SwiGLU 活性化が NaN | amax scaling | CUDA 非該当 |
| [PR #25860](https://github.com/ggml-org/llama.cpp/pull/25860) | Deepseek V4: split-mode tensor | open draft | 8x3090 で PP 283→713 t/s | ドラフト PR、KV 全 GPU 複製の制限 | 未取込 |

**上流との照合**: 上流が「正常な数値差」として示している TP の KLD は 0.0028 程度で、我々の 0.0417 はその約 15 倍。上流既知の TP 丸めだけでは説明できない。また「IQ1_S / IQ1_M の量子化ブロック境界に起因する上流バグ」「MUL_MAT_ID の TP 分割精度修正」は**該当なし**。追加要因は我々のフォーク固有経路、不均等 `-ts`、またはカスタム MoE 構成にあると考えるのが妥当である。

---

## 4. 最小検証実験プラン（工数最小順・3 ステップ）

### Step 1: 比較条件を統一した A/B（コード変更 0 行・最優先）

**なぜ最初か**: 現状の 0.0396 / 0.0636 は別構成どうしの比較で、+0.024 の原因を語れない。ここを確定させないと、以降の修正が無駄になる確度が高い。

- 同一バイナリ・同一プロンプト（64 token・3 ドメイン）・同一 `N_gpu`・同一 `-np`、DSpark **OFF**、KV 200K で以下を比較:
  1. `-sm layer`（TP=1 基準）
  2. `-sm tensor -ts 1,1`（均等 TP=2）
  3. `-sm tensor -ts 40,48`（現行・不均等 TP=2）
- 同時に `GGML_CUDA_AR_BF16_THRESHOLD=0` を 2 と 3 にだけ適用し、Pure TP=2 Prefill での再確認を行う（既存 A/B は N_gpu=240 / DSpark ON の別構成）。
- 評価は KLD / CE-PPL / Top-1 を主指標とし、Long-gen Greedy は単独根拠に使わない。
- **判定**: `-ts 1,1` で KLD が 0.02 以下に下がれば原因はグループ 3+5 / rotation で、修正は `-ts 1,1` 採用（または rotation 固定）で完了。下がらなければ順位 2〜5 へ進む。

### Step 2: `output.weight` を再 MIRRORED 化（1 行修正）

- commit `18de324` で削除された `if (is_dsv4) return GGML_BACKEND_SPLIT_AXIS_MIRRORED;` を `llama-model.cpp:697-699` に復活させ、Step 1 の条件で KLD を再測。
- あわせて custom 側の `output_split=1` を OFF にした A/B も実施し、meta 側 AXIS_1 と custom 側の経路差を切り分ける。
- **判定**: ここで 0.02 以下になれば修正完了。ならなければ lm_head は除外し、Step 3 へ。

### Step 3: AllReduce 直前直後のテンソルを直接同定し、Prefill 側を FP32 P2P へ（中工数・決定的）

- `ffn_down_exps`、`wo_b`、`ffn_down_shexp` の各 PARTIAL ノードについて、TP=1 と TP=2 で **AllReduce 直前と直後のテンソルをダンプ**し、どの op で誤差が生まれるかを同定する（`GGML_DEBUG` / meta の SPLIT_STATE ダンプ、`ggml-backend-meta.cpp:1204-1235` を利用）。
- 同時に、`deepseek41.cpp:652-654` の `gather` を強制 OFF にした Prefill（`LLAMA_DSV41_SPARSE=0` 相当の分岐）と、`MUL_MAT_ID` カーネルを固定した A/B を行い、順位 3・4 を切り分ける。
- 誤差が split-K の加算順序と確定した場合、Prefill も Decode と同じ **FP32 決定的 P2P AllReduce** 経路へ載せる（Decode 側は既に 0 bit 誤差を達成済み、`benchmarks/log.md:187-189`）。前段として上流 PR #32983（`SPLIT_AXIS_SINGLE_DEV`）と PR #32751 の fix 3 を取り込むと、縮退 RESHAPE と `n_rs_seq > 0` の view 問題を先に潰せる。
- **期待**: split-K 由来の丸めが原因なら、ここで KLD 0.06 → 0.02 以下へ落下し、DSpark の 1 トークン目受理率（現状 8.6〜16.8%）が改善する。2〜3 トークン目が回復するかは再計測で確認する。

---

## 5. 未確認事項

- `ffn_down_exps` AllReduce 前後の実テンソルダンプ、および `SPLIT_STATE` の Prefill（23 token）対 Decode（1 token）比較。
- `-ts 40,48` 対 `-ts 1,1` の直接 KLD A/B。`output.weight` 再 MIRRORED 化の A/B。
- Pure TP=2 Prefill 単独での `GGML_CUDA_AR_BF16_THRESHOLD=0` A/B（既存 A/B は別構成）。
- 0.3926 という記録値がどの実行・評価式に対応するか（現行 JSON では約 0.5569）。
- 全レイヤの `swiglu_clamp_exp` が厳密に 10.0 か（先頭 3 要素のみ確認）。
- `gather` 強制 OFF / `MUL_MAT_ID` カーネル固定の A/B、カスタム `output_split=1` と meta AXIS_1 の bitwise 一致。
