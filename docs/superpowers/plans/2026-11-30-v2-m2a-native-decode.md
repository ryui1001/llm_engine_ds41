# V2-M2a ネイティブ Decode Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** V2-M1 の上に、`llama.cpp` 非依存の 40 層ネイティブ Decode、単一 CUDA Graph、CPU/GPU ハイブリッド MoE を実装し、数値一致ゲートを通す。

**Architecture:** V1 最終コードの数式と AVX2/P2P カーネルを自己完結移植し、重み descriptor、DSV4 KV、Graph、CPU mailbox は V2 用に実装する。GPU 0 / GPU 1 は非対称 EP のまま full `n_ff=2304` を計算し、AllReduce #2 で総和する。

**Tech Stack:** C++17、CUDA 13.5 / `sm_86`、AVX2/FMA/F16C、CMake、pthread、CUDA Graph。

**Spec:** `docs/superpowers/specs/2026-11-30-v2-m2a-native-decode-design.md`

## Global Constraints

- `third_party/llama.cpp` のヘッダ参照、`libllama` / `libggml` へのリンクを禁止する。
- Router は `sqrt(softplus(logits)) + exp_probs_b`、Top-6、F32、`weights_scale=1.5`、分母 `+1e-20`。
- `n_ff_exp=2304` を分割しない。
- GPU 2 へメモリ確保・カーネル起動しない。
- `MemAvailable >= 16 GiB` を維持する。
- V2-M1 のテンソル分割・配置を変更しない。
- KV は 645 MiB、workspace は 320 MiB、safety 1536 MiB を削らない。
- AllReduce は 1 層 2 回、40 層で 80 回。
- CPU expert は IQ1_S / IQ1_M に加え IQ2_XXS / IQ2_XS / IQ2_S を実装する。
- 人間が読む文書とコミットメッセージは日本語で書く。

## Review Focus

- `nt=2..8` の compressed K はクエリ別 `[512,512,nt]` を読み、先頭クエリの K を共有しない。Task 7 の合成 K テストで固定する。
- Candidate Block Selection は Layer 20 と Layer 24/28/32/36 で model 仕様どおりに効く。Task 7 の境界テストで固定する。
- CPU mailbox の timeout は forward を失敗させ、stale 出力を加算しない。Task 4 の timeout テストで固定する。
- Graph replay ごとに P2P sequence と KV position/mask が更新され、2 ステップ目以降も一致する。Task 10 の連続 replay テストで固定する。
- KV `max_seq_len=204800` の単一シーケンスで容量・境界・owner 層が正しい。Task 5 の容量・境界テストで固定する。

## 固定参照データ

`/tmp/ds41_ref_dump` の V1 TP=1 reference から抽出した Top-10。prob は FP32 logits を FP64 softmax した値。

```text
step 0: pos=0, tokens=[19923,2058,14,8470,40492,120988,16]
ids=[1004,223,1162,455,539,8060,1999,5715,4588,10177]
probs=[0.0607623329,0.0466902195,0.0243972322,0.0185913842,0.0171669392,0.0170547033,0.0169582352,0.0153731046,0.0133246548,0.0129785561]

step 1: pos=7, tokens=[1004]
ids=[1004,30,19923,671,9854,539,2337,3085,5,19]
probs=[0.0413534353,0.0226002259,0.0198822632,0.0193536866,0.0190695053,0.0138461715,0.0131842043,0.0127932013,0.0126025267,0.0118226634]

step 2: pos=8, tokens=[1004,100]
ids=[201,539,1004,160,28,223,1,161,136,271]
probs=[0.116844776,0.114716767,0.0530311151,0.0402766698,0.0339686341,0.0199980024,0.0149732416,0.0138357873,0.0127061467,0.0117154685]

step 3: pos=10, tokens=[201]
ids=[1,1004,539,160,223,54921,86,4341,65106,369]
probs=[0.320833053,0.0953717414,0.0258110862,0.0202014355,0.0163022295,0.0159752109,0.00919000018,0.0055524341,0.00478684432,0.0046619269]
```

Task 11 の KLD は `scripts/eval_step2_3.py` の Top-10 補間式を使う。ref/cand の Top-10 をそれぞれ正規化し、ref token が cand にない場合は `tail_q=min(min(cand_top10), max(1-cand_sum,1e-5))` を使う。

---

### Task 1: ビルド足場と量子化型

**Files:**
- Create: `engine_v2/quant_types.hpp`
- Create: `engine_v2/tests/test_decode.cu`
- Modify: `engine_v2/CMakeLists.txt`

**Interfaces:**
- Produces: `ds41::quant::QuantType`、各 block 構造体、`block_bytes()`、`quant_row_bytes()`。
- Produces: `v2-test-decode`。

- [ ] **Step 1: 量子化型とサイズの失敗テストを書く**

`test_quant_types()` で次を確認する。

```cpp
require(ds41::quant::block_bytes(ds41::quant::QuantType::Q8_0) == 34);
require(ds41::quant::block_bytes(ds41::quant::QuantType::Q6_K) == 210);
require(ds41::quant::block_bytes(ds41::quant::QuantType::IQ1_S) == 50);
require(ds41::quant::block_bytes(ds41::quant::QuantType::IQ2_S) == 82);
require(ds41::quant::block_bytes(ds41::quant::QuantType::Q8_K) == 292);
```

- [ ] **Step 2: テストを実行して失敗を確認する**

Run: `cmake --build build_v2 -j4 --target v2-test-decode && build_v2/v2-test-decode --unit`
Expected: `quant_types.hpp` と API が未定義で失敗。

- [ ] **Step 3: `quant_types.hpp` と CMake target を実装する**

V1 `ggml-common.h` の field layout を移植し、`sizeof` / `offsetof` / trivially copyable を `static_assert` する。`QK_K=256`、IQ1 delta `0.125f`、`iq1s_grid[2048]` を含める。`v2-test-decode` は `ds41_v2_core` / `ds41_v2_weights` にリンクし、`--unit` を CTest に登録する。`ds41_v2_decode` は Task 2 で追加する。

- [ ] **Step 4: テストを実行して PASS を確認する**

Run: `build_v2/v2-test-decode --unit && ctest --test-dir build_v2 --output-on-failure`
Expected: 量子化型テストと既存 smoke が PASS。

- [ ] **Step 5: コミットする**

```bash
git add engine_v2/quant_types.hpp engine_v2/tests/test_decode.cu engine_v2/CMakeLists.txt
git commit -m "feat(v2): Decode 量子化型とテスト基盤を追加"
```

### Task 2: 決定的 P2P AllReduce

**Files:**
- Create: `engine_v2/p2p_allreduce.hpp`
- Create: `engine_v2/p2p_allreduce.cu`
- Modify: `engine_v2/CMakeLists.txt`

**Interfaces:**
- Produces: `ds41::P2pAllReduceRing`。
- `P2pAllReduceRing(int rank, int peer, size_t max_elems, uint32_t calls_per_step)`。
- `bool initialize()`、`bool launch(float * partial, uint32_t call_index, cudaStream_t stream)`、`bool set_step(uint32_t step, cudaStream_t stream)`、`bool timeout_flag()`。

- [ ] **Step 1: P2P 0 bit 誤差テストを書く**

GPU 0 / GPU 1 に既知 FP32 配列を用意し、`launch()` 後に両配列が `buf0 + buf1` と bitwise 一致することを確認する。`cudaStreamBeginCapture` から `launch()` を 2 回記録し、Graph replay 後も一致することを確認する。

- [ ] **Step 2: テストを実行して失敗を確認する**

Run: `build_v2/v2-test-decode --unit`
Expected: P2P API が未定義で失敗。

- [ ] **Step 3: V1 同期方式を移植する**

双方向 peer access、4 slot ring、VRAM sequence、512 thread float4 kernel、timeout flag を実装する。加算順は `buf0 + buf1` に固定する。`set_step()` は Graph 外の H2D で step base を更新する。CMake に `ds41_v2_decode` を追加し、`CUDA_SEPARABLE_COMPILATION` と `CUDA_RESOLVE_DEVICE_SYMBOLS` を有効化する。

- [ ] **Step 4: 通常実行と Graph capture のテストを実行する**

Run: `build_v2/v2-test-decode --unit`
Expected: P2P 通常実行・Graph capture ともに 0 bit 誤差。

- [ ] **Step 5: コミットする**

```bash
git add engine_v2/p2p_allreduce.* engine_v2/CMakeLists.txt engine_v2/tests/test_decode.cu
git commit -m "feat(v2): CUDA Graph 対応 P2P AllReduce を追加"
```

### Task 3: CPU 量子化 dot と Q8_K

**Files:**
- Create: `engine_v2/cpu_moe_avx2.hpp`
- Create: `engine_v2/cpu_moe_avx2.cpp`

**Interfaces:**
- Produces: `ds41::cpu::quantize_q8_k()`。
- Produces: `ds41::cpu::dot_iq1_s()`、`dot_iq1_m()`、`dot_iq2_xxs()`、`dot_iq2_xs()`、`dot_iq2_s()`。
- 各 dot は `const uint8_t * weights, const block_q8_K * input, size_t blocks` を受け、F32 を返す。
- Produces: `dot_iq1_s_dual_1/2/4()`、`dot_iq1_s_single_2/4()`。

- [ ] **Step 1: スカラ参照テストを書く**

決定的な 1 ブロックと 20 / 9 ブロックの入力を使い、全 CPU dot を scalar dequant 参照と比較する。IQ1 の 1/2/4-tok は `max_abs <= 1e-5`、IQ2 系も同じ閾値にする。

- [ ] **Step 2: テストを実行して失敗を確認する**

Run: `build_v2/v2-test-decode --unit`
Expected: CPU dot API が未定義で失敗。

- [ ] **Step 3: Q8_K 量子化と AVX2 dot を実装する**

`quantize_row_q8_K_ref` の nearest-even と `bsums` を移植する。IQ1_S / IQ1_M は V1 の FMA 順序を維持し、IQ2 系は V1 / 上流 x86 の decode を自己完結移植する。全ゼロブロックの `bsums` は 0 で初期化する。

- [ ] **Step 4: 全 dot テストを実行する**

Run: `build_v2/v2-test-decode --unit`
Expected: 全 CPU dot が `max_abs <= 1e-5`。

- [ ] **Step 5: コミットする**

```bash
git add engine_v2/cpu_moe_avx2.* engine_v2/tests/test_decode.cu
git commit -m "feat(v2): CPU MoE AVX2 量子化 dot を追加"
```

### Task 4: CPU pool と pinned mailbox

**Files:**
- Modify: `engine_v2/cpu_moe_avx2.hpp`
- Modify: `engine_v2/cpu_moe_avx2.cpp`

**Interfaces:**
- Produces: `ds41::CpuMoeRequest` と `ds41::CpuMoePool`。
- `bool start(uint32_t threads)`、`void submit(const CpuMoeRequest &)`、`bool wait_idle()`、`void stop()`。
- `CpuMoeRequest` は expert pointer/type、hidden input、routing weight、output、timeout flag を保持する。device mailbox kernel は Task 6 で追加する。

- [ ] **Step 1: pool の idle と timeout テストを書く**

`start()` 後、`wait_idle()` が true で返ること、worker が condvar で sleep することを CPU 時間で確認する。timeout flag を事前に立てた synthetic request では `wait_idle()` が false を返し、stale output を書かないことを確認する。モデルロードは不要にする。

- [ ] **Step 2: テストを実行して失敗を確認する**

Run: `build_v2/v2-test-decode --unit`
Expected: pool / mailbox API が未定義で失敗。

- [ ] **Step 3: pool と mailbox を実装する**

active 時は generation atomics + short spin、idle 時は condvar を使う。CPU expert の型は request から取得し、IQ2 系も Task 3 の dot を使う。output は rank 0 の固定バッファへ書き、timeout 時は出力を更新しない。

- [ ] **Step 4: pool テストを実行する**

Run: `build_v2/v2-test-decode --unit`
Expected: idle、submit、timeout 伝播が PASS。

- [ ] **Step 5: コミットする**

```bash
git add engine_v2/cpu_moe_avx2.* engine_v2/tests/test_decode.cu
git commit -m "feat(v2): CPU MoE pool と mailbox を追加"
```

### Task 5: DSV4 KV layout と buffer

**Files:**
- Create: `engine_v2/kv_cache_dsv4.hpp`
- Create: `engine_v2/kv_cache_dsv4.cu`

**Interfaces:**
- Produces: `ds41::Dsv4KvConfig { uint32_t max_seq_len; }`。
- Produces: `ds41::Dsv4KvLayout` と `ds41::kv_layout(config)`。
- Produces: `ds41::Dsv4KvCache`。
- `bool initialize(int rank, const Dsv4KvConfig &)`、`size_t bytes() const`、`cudaStream_t stream() const`、raw/CSA/HCA/state の accessor。

- [ ] **Step 1: capacity と owner 層テストを書く**

`max_seq_len=204800` で K 本体 635 MiB、state/mask を含め 645 MiB 以内であることを確認する。owner は CSA `[2,8,14]`、HCA `[20]`、raw は 40 層であることを確認する。

- [ ] **Step 2: テストを実行して失敗を確認する**

Run: `build_v2/v2-test-decode --unit`
Expected: KV API が未定義で失敗。

- [ ] **Step 3: layout と GPU buffer を実装する**

単一 sequence を前提に raw 256 cells、CSA `pad(ceil(N/2),256)`、HCA `pad(N,256)` を確保する。K-only、FP16、state は FP32。mask は固定最大 capacity を使わず、Graph 外で必要な長さを更新する。

- [ ] **Step 4: capacity テストを実行する**

Run: `build_v2/v2-test-decode --unit`
Expected: 645 MiB 枠と owner 層が PASS。

- [ ] **Step 5: コミットする**

```bash
git add engine_v2/kv_cache_dsv4.* engine_v2/tests/test_decode.cu
git commit -m "feat(v2): DSV4 KV layout を追加"
```

### Task 6: 基本 Decode kernel

**Files:**
- Create: `engine_v2/decode_kernels.cuh`
- Create: `engine_v2/decode_kernels.cu`

**Interfaces:**
- Produces: `launch_rms_norm()`、`launch_hc_mixes()`、`launch_hc_pre()`、`launch_hc_post()`、`launch_rope()`、`launch_derope()`、`launch_q2_swiglu()`、`launch_gemv()`、`launch_cpu_dispatch()`、`launch_cpu_combine()`。
- `launch_gemv(const DeviceTensor & weight, const float * input, float * output, uint32_t nt, cudaStream_t)`。
- `launch_q2_swiglu(const float * gate, const float * up, float * output, size_t count, cudaStream_t)`。

- [ ] **Step 1: RMSNorm / HC / RoPE / Q2 の失敗テストを書く**

CPU scalar 参照と CUDA 出力を比較する。RMSNorm `eps=1e-20`、HC Sinkhorn 20 iter、raw/compressed/indexer RoPE 定数、Q2 の `gate=min(g,10)` / `up=clamp(u,-10,10)` を固定する。Q2 は `max_abs <= 1e-6`。

- [ ] **Step 2: テストを実行して失敗を確認する**

Run: `build_v2/v2-test-decode --unit`
Expected: kernel API が未定義で失敗。

- [ ] **Step 3: 基本 kernel を実装する**

V1 の reduction 順序と RoPE 式を移植する。`launch_gemv()` は F32/F16/BF16/Q8_0/Q6_K/Q5_K/IQ4_NL/IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S/Q8_K の dequant + F32 dot を実装する。CPU mailbox の dispatch/combine kernel も実装し、timeout を device flag へ伝播する。

- [ ] **Step 4: 基本 kernel テストを実行する**

Run: `build_v2/v2-test-decode --unit`
Expected: RMSNorm/HC/RoPE/Q2/GEMV が PASS。

- [ ] **Step 5: コミットする**

```bash
git add engine_v2/decode_kernels.* engine_v2/tests/test_decode.cu
git commit -m "feat(v2): Decode 基本 CUDA kernel を追加"
```

### Task 7: Engram / Indexer / Attention

**Files:**
- Modify: `engine_v2/decode_kernels.cuh`
- Modify: `engine_v2/decode_kernels.cu`

**Interfaces:**
- Produces: `launch_engram_gather()`、`launch_indexer_score()`、`launch_candidate_blocks()`、`launch_topk_rows()`、`launch_gather_compressed_k()`、`launch_flash_attention()`。
- compressed K gather は `const int32_t * topk_ids [512,nt]` を受け、`float * selected_k [512,512,nt]` を返す。

- [ ] **Step 1: クエリ別 K と Candidate の失敗テストを書く**

`nt=2` で異なる Top-512 ID を与え、selected K がクエリごとに異なることを確認する。Layer 20 の candidate pin、Layer 24 の candidate mask、Top-512 の昇順 ID を境界入力で確認する。

- [ ] **Step 2: テストを実行して失敗を確認する**

Run: `build_v2/v2-test-decode --unit`
Expected: Attention/indexer API が未定義で失敗。

- [ ] **Step 3: Engram と Attention kernel を実装する**

Engram の 24 row gather と IQ4_NL decode、indexer score、Candidate Block Selection、クエリ別 Top-K、raw+compressed K、`attn_sinks` 付き online softmax を実装する。K は FP16、accumulator は F32。

- [ ] **Step 4: Attention テストを実行する**

Run: `build_v2/v2-test-decode --unit`
Expected: クエリ別 K、Candidate、Top-K、Attention が PASS。

- [ ] **Step 5: コミットする**

```bash
git add engine_v2/decode_kernels.* engine_v2/tests/test_decode.cu
git commit -m "feat(v2): Engram と Lightning Attention を追加"
```

### Task 8: DecodeEngine と 1 層実行

**Files:**
- Create: `engine_v2/decode_engine.hpp`
- Create: `engine_v2/decode_engine.cu`

**Interfaces:**
- Produces: `ds41::DecodeOptions`、`ds41::DecodeResult`、`ds41::DecodeEngine`。
- `bool initialize(const GgufLoader &, const ModelWeights &, const DecodeOptions &)`。
- `bool forward(const std::vector<uint32_t> &, uint32_t position, DecodeResult &)`。
- `bool run_layer(uint32_t layer, uint32_t rank, cudaStream_t)` は内部実装。

- [ ] **Step 1: 初期化と 1 層の失敗テストを書く**

実モデルをロードし、Layer 0 まで実行して finite logits と GPU reserve を確認する。`nt=0` と `nt=9` を拒否すること、割当て前に KV/workspace を含む RAM/VRAM 予算を確認することをテストする。Router logits が V1 dump の `ffn_moe_logits-0.bin` と近いことを開発時に確認する。最終テストでは finite と shape を固定する。

- [ ] **Step 2: テストを実行して失敗を確認する**

Run: `build_v2/v2-test-decode --verify-ref`
Expected: `DecodeEngine` が未定義で失敗。

- [ ] **Step 3: metadata、workspace、Layer 0 を実装する**

GGUF metadata を型付き構造体へ読み、token embedding、HC、Q/KV、raw SWA、compressor state、router、local EP expert、Shared Expert、AllReduce #1/#2 を Layer 0 まで実装する。CPU MoE は Layer 0 から mailbox を使う。Q2 融合は routed expert だけに使い、Shared Expert は独立 gate/up 経路を保つ。KV/workspace 割当て前に RAM/VRAM 予算を検査する。

- [ ] **Step 4: Layer 0 確認テストを実行する**

Run: `build_v2/v2-test-decode --verify-ref`
Expected: Layer 0 が finite、shape と VRAM reserve が PASS。40 層未完なので最終参照ゲートはまだ FAIL。

- [ ] **Step 5: コミットする**

```bash
git add engine_v2/decode_engine.* engine_v2/tests/test_decode.cu
git commit -m "feat(v2): DecodeEngine と Layer 0 を実装"
```

### Task 9: 40 層 Decode と Logits

**Files:**
- Modify: `engine_v2/decode_engine.cu`
- Modify: `engine_v2/tests/test_decode.cu`

**Interfaces:**
- `forward()` が 40 層を実行し、`DecodeResult.logits [nt,129280]` を返す。

- [ ] **Step 1: 40 層 Logits の失敗テストを書く**

固定 token 列を `nt=1` で処理し、full logits shape、finite、Top-1 を確認する。Graph OFF の結果を保存し、Task 10 の ON と比較できるようにする。

- [ ] **Step 2: テストを実行して失敗を確認する**

Run: `build_v2/v2-test-decode --verify-ref`
Expected: Layer 1..39 が未実装で失敗。

- [ ] **Step 3: Layer 1..39 を実装する**

Layer 1/14 の Engram、Layer 2/8/14/20 の compressor、Layer 24/28/32/36 の candidate、全層の EP expert、output head を実装する。`output.weight` の行数は descriptor から取得し、host で 129280 へ連結する。

- [ ] **Step 4: 40 層 Logits テストを実行する**

Run: `build_v2/v2-test-decode --verify-ref`
Expected: 40 層 Logits が finite、Top-1 と KLD を計測できる。

- [ ] **Step 5: コミットする**

```bash
git add engine_v2/decode_engine.cu engine_v2/tests/test_decode.cu
git commit -m "feat(v2): 40 層 Decode と Logits を実装"
```

### Task 10: 単一 CUDA Graph capture / replay

**Files:**
- Modify: `engine_v2/decode_engine.cu`
- Modify: `engine_v2/tests/test_decode.cu`

**Interfaces:**
- `DecodeOptions.use_graph` で OFF/ON を切替える。
- Graph key は `nt` と `enable_cpu_moe`。

- [ ] **Step 1: Graph OFF/ON 一致テストを書く**

`nt=1,2,4` で同じ KV 初期状態から OFF/ON を実行し、full logits の `max_abs <= 1e-5` を確認する。2 ステップ連続 replay でも sequence と KV が更新されることを確認する。

- [ ] **Step 2: テストを実行して失敗を確認する**

Run: `build_v2/v2-test-decode --verify-ref`
Expected: Graph capture が未実装で失敗。

- [ ] **Step 3: Graph capture / replay を実装する**

GPU ごとに 40 層を 1 本へ capture する。P2P step base、tokens、position、write index、mask、Top-K ID は Graph 外で更新する。CPU mailbox は external worker と同期する。

- [ ] **Step 4: Graph 一致テストを実行する**

Run: `build_v2/v2-test-decode --verify-ref`
Expected: `nt=1,2,4` と連続 2 ステップで `max_abs <= 1e-5`。

- [ ] **Step 5: コミットする**

```bash
git add engine_v2/decode_engine.cu engine_v2/tests/test_decode.cu
git commit -m "feat(v2): 40 層単一 CUDA Graph を追加"
```

### Task 11: V1 リファレンス数値一致

**Files:**
- Modify: `engine_v2/tests/test_decode.cu`

**Interfaces:**
- 固定 token 列と Top-10 token ID / probability を `test_decode.cu` に埋め込む。
- `--verify-ref` が Top-1、Avg Top-10 KLD、Graph OFF/ON を報告する。

- [ ] **Step 1: 参照ゲートの失敗テストを書く**

`/tmp/ds41_ref_dump` から抽出した 4 ステップの Top-10 を埋め込む。Top-1 一致率と KLD を計算し、KLD `<= 0.02` を要求する。

- [ ] **Step 2: テストを実行して失敗を確認する**

Run: `build_v2/v2-test-decode --verify-ref`
Expected: 現状の数値差で FAIL する。

- [ ] **Step 3: 数値差を修正する**

layer 0/1/2/20 の router、Attention、MoE を V1 dump と比較し、最初にずれる演算から修正する。閾値は緩めない。系統的な差が出た場合は custom OFF の TP=1 参照を再キャプチャする。参照ゲートは `nt=1,2,4` で実行する。

- [ ] **Step 4: 参照ゲートを実行する**

Run: `build_v2/v2-test-decode --verify-ref`
Expected: Graph OFF/ON `max_abs <= 1e-5`、Top-1 一致、KLD `<= 0.02`。

- [ ] **Step 5: コミットする**

```bash
git add engine_v2/tests/test_decode.cu engine_v2/decode_engine.cu engine_v2/decode_kernels.cu engine_v2/cpu_moe_avx2.cpp
git commit -m "fix(v2): V1 リファレンス数値一致を実装"
```

### Task 12: 速度・安全性・記録

**Files:**
- Modify: `engine_v2/tests/test_decode.cu`
- Modify: `docs/v2_log.md`
- Modify: `docs/roadmap_v2.md`
- Modify: `task.md`

**Interfaces:**
- `--bench` が GPU-only `nt=1`、hybrid `nt=1,4`、layer profile、idle CPU を出力する。

- [ ] **Step 1: bench 出力の失敗テストを書く**

`--bench` が ms/tok、tok/s、layer 別時間、VRAM/RAM、GPU 2 新規割当を出力することを確認する。

- [ ] **Step 2: テストを実行して失敗を確認する**

Run: `numactl --interleave=all build_v2/v2-test-decode --bench`
Expected: bench 実装が未定義で失敗。

- [ ] **Step 3: bench と safety gate を実装する**

CUDA event で layer 時間を測り、CPU skip と hybrid を比較する。終了時に `readelf -d`、VRAM、RAM、GPU 2、idle CPU を確認する。

- [ ] **Step 4: 全テストと bench を実行する**

Run:

```bash
build_v2/v2-test-loader --unit
build_v2/v2-test-loader --metadata
build_v2/v2-test-decode --unit
build_v2/v2-test-decode --verify-ref
numactl --interleave=all build_v2/v2-test-decode --bench
ctest --test-dir build_v2 --output-on-failure
uv run --with pytest pytest -q tests
readelf -d build_v2/v2-test-decode | grep NEEDED
ldd build_v2/v2-test-decode | grep -E 'lib(llama|ggml)' || true
```

Expected: 全 PASS、依存なし、GPU 2 新規割当 0 MiB、`MemAvailable >= 16 GiB`。

- [ ] **Step 5: 実測と差異を記録してコミットする**

`docs/v2_log.md` に実測、layer profile、P2P 遅延、保留事項を書く。`docs/roadmap_v2.md` と `task.md` を更新する。

```bash
git add engine_v2/tests/test_decode.cu docs/v2_log.md docs/roadmap_v2.md task.md
git commit -m "docs(v2): V2-M2a 実測結果を記録"
```
