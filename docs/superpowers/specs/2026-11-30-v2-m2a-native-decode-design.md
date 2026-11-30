# V2-M2a ネイティブ Decode 設計

- 日付: 2026-11-30
- 対象ブランチ: `feat/v2-native-engine`
- ベース: `d7ab263`
- 正本: V1 最終コードとモデル側実装。依頼文や設計書との差異は本文書へ記録する。

## 1. 目的

`engine_v2/` の `GgufLoader` / `ModelWeights` を使い、DeepSeek-V4.1-Flash 専用の 40 層ネイティブ Decode を実装する。`nt=1..8`、GPU ごとに 40 層を 1 本の CUDA Graph へ収容し、Graph OFF/ON の数値一致と V1 リファレンスに対する Top-1・Top-10 KLD を確認する。

## 2. 目標

- `libllama` / `libggml` と `third_party/llama.cpp` のヘッダを参照しない。
- 40 層の Attention、HC Sinkhorn、Engram、Lightning Indexer、MoE、Shared Expert を実装する。
- GPU 0 / GPU 1 の非対称 EP を維持し、`n_ff_exp=2304` を分割しない。
- CPU 担当 expert を AVX2 で計算し、CPU/GPU ハイブリッドを単一 Graph と同期する。
- DSV4 KV を実装し、単一シーケンス `max_seq_len=204800` で K 本体約 635 MiB、状態・mask を含めても 645 MiB 枠を厳守する。workspace 320 MiB は別枠とする。
- `nt=1..8` の Graph OFF/ON Logits 差分を `max_abs <= 1e-5` にする。
- V1 リファレンスに対して Top-1 一致、Avg Top-10 KLD `<= 0.02` を達成する。
- GPU 2 へ新規割当しない。`MemAvailable >= 16 GiB` を維持する。

## 3. 非目標

- 動的 LRU expert cache
- CED Prefill
- RTX 3090 drafter
- OpenAI 互換 HTTP server
- sampling、chat template、BPE encode/decode
- V1 の `ggml` tensor 型や backend の再利用

## 4. 正本と検出した差異

| 項目 | 依頼文・旧設計書 | V1 最終コード・モデル仕様 | V2-M2a の決定 |
| :--- | :--- | :--- | :--- |
| Router | `sigmoid(logits)` | `sqrt(softplus(logits))`。`deepseek4.cpp` は `SQRT_SOFTPLUS` 以外を拒否 | `sqrt(softplus)` |
| Candidate Block Selection | Layer 20 の 2 段選択 | モデル側にあるが V1 custom は省略 | モデル仕様を実装 |
| Routed MoE | V1 の `n_ff` TP split | V2-M1 は GPU 0 = 121、GPU 1 = 127 の EP | EP のまま full `n_ff=2304` を計算 |
| CPU expert 型 | IQ1_S / IQ1_M 中心 | 実モデルは IQ2_XXS / IQ2_XS / IQ2_S も使用 | IQ2 系も CPU/GPU 実装 |
| KV の位置づけ | ロードマップでは M3 | 今回の依頼で M2a に含む | M2a で実装 |
| tokenizer | 未実装 | 64-token JSON には token ID がない | 既存 V1 dump の既知 token 列と Top-10 を固定参照へ埋め込む |

V1 custom の `nt>1` compressed K gather はクエリ別 K を渡していない疑いがある。V2 では `[k_sel, nt]` を明示し、各クエリの選択 K を独立に読む。

## 5. 制約

- C++17、CUDA 13.5、`sm_86`、Zen 2 AVX2/FMA/F16C。
- GPU 0 / GPU 1 以外を CUDA API の対象にしない。
- 各 GPU の KV は 645 MiB、workspace は 320 MiB、追加固定 buffer は安全余裕内に収める。
- Router と正規化は F32。Top-6 の同値順は expert ID 昇順。
- `weights_scale=1.5`、正規化分母は `sum + 1e-20`。
- AllReduce は 1 層 2 回、40 層で 80 回。FP32 の加算順を両 GPU で固定する。
- CPU 出力は rank 0 のみ AllReduce #2 の前へ加算する。
- `GgufLoader`、`ModelWeights`、`DecodeEngine` の順に生成し、逆順に破棄する。

## 6. 検討した実装方針

### A. 数式からの完全クリーン実装

V1 を読まずに CUDA/AVX2 カーネルを書き直す。独立性は高いが、Attention、RoPE、量子化、KCache の誤差をすべて自分で検証する必要があり、期間とリスクが大きい。

### B. V1 custom forward の機械的コピー

`ds41-forward.cu` をそのまま移植する。数式は近いが、`ggml_tensor`、backend pool、meta split、generic op への依存が深く、禁止事項を満たせない。

### C. 自己完結カーネルと V2 orchestration のハイブリッド

V1 の検証済みカーネル・演算順序・P2P 同期を `engine_v2/` 内へ移植し、重み descriptor、KV、Graph、CPU mailbox は V2 用に実装する。V1 の数式再現性と V2 の配置独立性を両立できる。今回の継続指示に基づき C を採用する。

## 7. アーキテクチャ

### 7.1 API と寿命

```cpp
struct DecodeOptions {
    size_t max_seq_len = 204800;
    bool use_graph = true;
    bool enable_cpu_moe = true;
    uint32_t cpu_threads = 32;
};

struct DecodeResult {
    std::vector<uint32_t> token_ids;
    std::vector<float> logits; // [nt, 129280]
    double forward_ms = 0.0;
};

class DecodeEngine {
public:
    bool initialize(const GgufLoader & loader, const ModelWeights & weights,
                    const DecodeOptions & options);
    bool forward(const std::vector<uint32_t> & tokens, uint32_t position,
                 DecodeResult & result);
    // ...
};
```

`forward()` は連続する `nt` トークンと開始 position を受け取り、KV を更新して各トークンの最終 logits を返す。Prompt も 1 token ずつ Decode として処理する。

### 7.2 メタデータ

`DeepSeek41Metadata` を初期化時に GGUF raw metadata から構築する。head、RoPE、HC、indexer、KV source、Engram、clamp を検証し、実行中の `find_key()` を避ける。

### 7.3 重みアクセス

- `DeviceTensor::ne`、`row_bytes`、`source->type` を必ず使う。
- `token_embd` は各 GPU が担当語彙を dequant し、双方向 peer access で同じ embedding を得る。
- `output.weight` は GPU 0 = 80640、GPU 1 = 48640 を descriptor から読み、host で連結する。
- mirrored 固定重みは GPU 1 のポインタを GPU 0 から直接読む。P2P 双方向を有効化する。
- expert は `ExpertRef::location` と各ポインタを使い、固定 128 枠を作らない。

### 7.4 EP と AllReduce

各 GPU は自分の resident expert だけを full `n_ff=2304` で計算する。Attention AllReduce 後は両 GPU の入力が一致するため、remote expert を別 GPU へコピーする必要はない。各 GPU の routed expert 部分和と Shared Expert 部分和を加え、rank 0 は CPU expert 出力を加える。AllReduce #2 が両 GPU の総和を返す。

### 7.5 CPU MoE と Graph 同期

- CPU pool は active 時のみ短時間 spin、idle 時は `std::condition_variable` で sleepする。
- GPU Graph 内の dispatch kernel が pinned mailbox へ要求を書き、rank 0 の CPU worker が計算する。
- combine kernel は完了 sequence まで待ち、timeout を device flag へ記録する。
- `forward()` は timeout flag を確認し、失敗時に stale 出力を使わない。
- IQ1_S / IQ1_M の 1/2/4-tok に加え、実モデルの IQ2_XXS / IQ2_XS / IQ2_S をネイティブ対応する。

### 7.6 DSV4 KV

- raw SWA K: 40 層 × 256 cells × 512 × FP16
- CSA K: owner 2/8/14、`pad(ceil(N/2),256)` × 640 × FP16
- HCA K: owner 20、`pad(N,256)` × 640 × FP16
- compressor state: FP32、CSA は 2 token、HCA は 1 token
- V は確保しない。K latent を Attention の value として使う。
- `max_seq_len=204800` の単一シーケンスでは K 本体 635 MiB。state/mask を含め 645 MiB 以内に収める。
- mask、position、write index、Top-K ID は Graph 外で固定バッファへ更新する。

### 7.7 Lightning Indexer と Attention

- Layer 20 で block size 8 の Candidate Block Selection を実装する。
- Layer 24/28/32/36 は candidate block 内だけを再スコアする。
- 各クエリの Top-512 ID を昇順に並べ、selected K を `[512,512,nt]` で保持する。
- raw SWA K と selected compressed K を結合し、`attn_sinks` 付き online-softmax FlashAttention を実行する。
- RoPE は raw / compressed / indexer の別定数を使い、De-RoPE は sin 符号を反転する。

### 7.8 CUDA Graph

- GPU ごとに 40 層全体を 1 本の Graph として capture する。
- Graph key は `nt`、`enable_cpu_moe`、KV の mode。position/mask/Top-K は動的 buffer で更新する。
- Graph OFF は同じ kernel を順次 launch する。
- 両 GPU の Graph を同時に launch し、P2P sequence と CPU mailbox で同期する。

### 7.9 量子化と GEMV

`quant_types.hpp` に全型の構造体、サイズ、grid 定数を定義する。GPU は各型の dequant + F32 dot を基本実装とし、Router は F32 累積、CPU は Q8_K 量子化入力を使う。まず数値一致を優先し、速度ボトルネックは層別プロファイルで判定する。

## 8. ファイル構成

- `engine_v2/quant_types.hpp`
- `engine_v2/p2p_allreduce.hpp` / `.cu`
- `engine_v2/cpu_moe_avx2.hpp` / `.cpp`
- `engine_v2/kv_cache_dsv4.hpp` / `.cu`
- `engine_v2/decode_kernels.cuh` / `.cu`
- `engine_v2/decode_engine.hpp` / `.cu`
- `engine_v2/tests/test_decode.cu`
- `engine_v2/CMakeLists.txt`

## 9. テスト戦略

### Unit

- 全量子化型の `sizeof` / offset / grid static_assert
- P2P AllReduce の 0 bit 誤差と Graph capture
- CPU IQ1_S / IQ1_M 1/2/4-tok のスカラ参照 `max_abs <= 1e-5`
- IQ2 系 CPU 参照
- Q2 融合 `max_abs <= 1e-6`
- KV capacity と owner 層の純粋テスト

### Verify reference

既存 V1 dump の token 列 `19923,2058,14,8470,40492,120988,16` と後続 `1004`、`1004,100`、`201` を固定入力にする。V1 dump から Top-10 token ID と確率を抽出して `test_decode.cu` に埋め込む。

参照 dump は `test-ds41-dump-ref.cpp` の `llama_decode` 経路で生成された TP=1 reference として扱う。V1 custom は既定 OFF で、Candidate Block Selection とクエリ別 K gather を含むモデル仕様経路を基準にする。生成時の環境変数の直接証跡はないため、系統的な差分が出た場合は閾値を緩めず、`CUDA_VISIBLE_DEVICES=0,1` で custom OFF の参照を再キャプチャする。

- Graph OFF vs ON: full logits `max_abs <= 1e-5`
- V1 リファレンス: Top-1 一致、Avg Top-10 KLD `<= 0.02`
- `nt=1,2,4` で実行
- 既存 `v2-test-loader` と Python/C++ テストを再実行

### Bench

- GPU-only `nt=1`
- CPU+GPU `nt=1,4`
- layer 別 CUDA event profile
- 最終 VRAM、RAM、GPU 2 新規割当、idle CPU を記録

## 10. リスクと executor の判断

- CPU IQ2 対応は依頼の明示ファイル名を超えないが、実モデルの数値一致に必須なため追加する。
- KV を M3 から前倒しする。ユーザーの今回の指示を優先する。
- V1 custom の Candidate 省略と `nt>1` K gather は再現しない。モデル仕様を優先する。
- 最初の GEMV は dequant + F32 dot とし、V1 の量子化入力との差で KLD が不合格なら、該当 kernel のみ V1 の量子化経路へ置き換える。
- workspace が 320 MiB を超える場合、共通 buffer を再利用して削減する。KV と safety reserve は削らない。

## 11. 完了条件

- `v2-test-decode --unit` PASS
- `v2-test-decode --verify-ref` PASS
- `v2-test-decode --bench` 計測完了
- CTest、既存 loader、Python 9 件 PASS
- `readelf -d` / `ldd` に `libllama` / `libggml` なし
- GPU 2 新規割当 0 MiB、`MemAvailable >= 16 GiB`
- `docs/v2_log.md` と `docs/roadmap_v2.md` に実測と差異を記録
