# V2 ネイティブエンジン V2-M1 実装計画

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `llama.cpp` に依存しない GGUF `mmap` ローダーと非対称 EP メモリ配置を実装し、実機の安全上限を測定する。

**Architecture:** GGUF v3 のメタデータだけを `mmap` してパースし、テンソルデータは元ファイルのポインタを保持する。非 MoE 重みは V1 と同じ TP 分割方針で A6000 × 2 へ配置し、MoE エキスパートは各 GPU の残り空きから個別の常駐数を決める。GPU 転送後は元ページへ `POSIX_MADV_DONTNEED` を適用する。

**Tech Stack:** C++17、CUDA 13.5 / `sm_86`、CMake、pthread、標準ライブラリ。

**Spec:** `docs/roadmap_v2.md`

## Global Constraints

- `third_party/llama.cpp` のヘッダ参照、`libllama` / `libggml` へのリンクを禁止する。
- 5 シャードは `MAP_SHARED` で開き、`MAP_POPULATE` を使用しない。
- C++ は `-O3 -march=znver2`、CUDA は `sm_86 -use_fast_math` を使用する。
- `MemAvailable < 16 GiB` では処理を停止する。
- RTX 3090 にはアクセスせず、使用量 0 MiB を維持する。
- 各 GPU で 200K KV 645 MiB、ワークスペース 320 MiB、安全余裕 1536 MiB を差し引く。
- 配置合計 256 個以上を目標し、物理最大値が 248〜255 個ならその値を合格値として記録する。
- 40 層 × 384 エキスパートの gate / up / down ポインタをすべて解決する。
- 人間が読む文書とコミットメッセージは日本語で書く。

## Review Focus

- 壊れた GGUF の長さ・配列数・オフセットでも領域外読み取りしないこと。Task 2 の合成 GGUF テストで固定する。
- 量子化型の行サイズを誤えると GPU コピーが破綻すること。Task 2 の全実在型テーブルテストで固定する。
- 非対称容量計算で予約分を食いつぶさないこと。Task 4 の純粋関数テストと Task 5 の実機測定で固定する。
- `mmap` ページキャッシュと GPU 転送で RAM が枯渇しないこと。Task 5 の RAM ガードと転送後 `DONTNEED` で固定する。
- エキスパート配置 JSON が短い・重複する場合でも欠損ポインタを作らないこと。Task 4 の配置検証テストで固定する。

---

### Task 1: V2 ビルド基盤と依存ゼロガード

**Files:**
- Create: `engine_v2/CMakeLists.txt`
- Create: `engine_v2/gguf_loader.hpp`
- Create: `engine_v2/model_weights.hpp`
- Create: `engine_v2/tests/test_loader.cu`
- Modify: `.gitignore`

**Interfaces:**
- Produces: CMake target `v2-test-loader` と library `ds41_v2_core` / `ds41_v2_weights`。
- Produces: `build_v2/v2-test-loader`。

- [ ] **Step 1: `build_v2/` を Git 管理対象外にする**
- [ ] **Step 2: CUDA 13.5、C++17、`sm_86`、Zen 2 最適化、任意 `ccache` を設定する CMake を作成する**
- [ ] **Step 3: `third_party/llama.cpp` を参照しない CMake ターゲットを作成する**
- [ ] **Step 4: 空の `v2-test-loader` をビルドする**

Run: `source scripts/setup_env.sh && cmake -S engine_v2 -B build_v2 -DCMAKE_BUILD_TYPE=Release && cmake --build build_v2 -j4 --target v2-test-loader`
Expected: ビルド成功。

- [ ] **Step 5: 依存を確認する**

Run: `ldd build_v2/v2-test-loader | grep -E 'llama|ggml' && exit 1 || true`
Expected: 一致行なし。

- [ ] **Step 6: コミットする**

```bash
git add engine_v2 .gitignore
git commit -m "build(v2): ネイティブエンジンのビルド基盤を追加"
```

### Task 2: GGUF v3 `mmap` ローダー

**Files:**
- Create: `engine_v2/gguf_loader.cpp`
- Modify: `engine_v2/gguf_loader.hpp`
- Test: `engine_v2/tests/test_loader.cu`

**Interfaces:**
- Consumes: CUDA に依存しないファイル I/O と `mmap`。
- Produces: `ds41::GgufLoader::open(const std::vector<std::string> &)`、`find_tensor()`、`find_key()`、`tensors()`。
- Produces: `ds41::TensorInfo { name, type, ne[4], offset, data, row_bytes, nbytes, shard_index }`。
- Produces: `ds41::gguf_type_traits(uint32_t)`、`gguf_row_bytes(uint32_t, int64_t)`、`gguf_tensor_bytes()`。

- [ ] **Step 1: 合成 GGUF でヘッダ、KV、テンソル情報、32 byte アラインメントを検証する失敗テストを書く**
- [ ] **Step 2: テストを実行し、未実装で失敗することを確認する**
- [ ] **Step 3: GGUF v3 の bounds check 付きパーサーを実装する**
- [ ] **Step 4: `F32` / `F16` / `BF16` / `Q5_K` / `Q6_K` / `Q8_0` / `IQ2_XXS` / `IQ2_XS` / `IQ1_S` / `IQ2_S` / `IQ4_NL` / `IQ1_M` のブロックテーブルを実装する**
- [ ] **Step 5: 列サイズと総バイト数のテストを通す**
- [ ] **Step 6: 不正 magic、版、配列数、dimension、type、offset を拒否するテストを追加する**
- [ ] **Step 7: ローダーテストを実行する**

Run: `build_v2/v2-test-loader --unit`
Expected: 全合成 GGUF テスト PASS。

- [ ] **Step 8: コミットする**

```bash
git add engine_v2/gguf_loader.* engine_v2/tests/test_loader.cu
git commit -m "feat(v2): GGUF v3 mmap ローダーを実装"
```

### Task 3: トークナイザメタデータとモデル構造の検証

**Files:**
- Modify: `engine_v2/gguf_loader.hpp`
- Modify: `engine_v2/gguf_loader.cpp`
- Test: `engine_v2/tests/test_loader.cu`

**Interfaces:**
- Produces: `ds41::TokenizerMetadata { model, pre, tokens, token_types, merges, bos_id, eos_id, pad_id }`。
- Produces: `ds41::GgufLoader::tokenizer_metadata()`。
- Produces: `ds41::ModelMetadata { architecture, alignment, layer_count, expert_count, expert_ffn, embedding_size }`。

- [ ] **Step 1: シャード 1 から GPT-2 トークナイザと `deepseek41` メタデータを取得するテストを書く**
- [ ] **Step 2: `tokens == 129280`、`merges == 127741`、BOS=0、EOS=1 を検証する**
- [ ] **Step 3: KV 配列の文字列・数値アクセスを実装する**
- [ ] **Step 4: 40 層・384 エキスパート・`n_ff_exp=2304`・`n_embd=5120` をメタデータから検証する**
- [ ] **Step 5: テストを実行する**

Run: `build_v2/v2-test-loader --metadata`
Expected: メタデータ検証 PASS。

- [ ] **Step 6: コミットする**

```bash
git add engine_v2/gguf_loader.* engine_v2/tests/test_loader.cu
git commit -m "feat(v2): トークナイザとモデルメタデータを追加"
```

### Task 4: 配置 JSON と非対称容量計画

**Files:**
- Create: `engine_v2/placement.hpp`
- Create: `engine_v2/placement.cpp`
- Modify: `engine_v2/CMakeLists.txt`
- Test: `engine_v2/tests/test_loader.cu`

**Interfaces:**
- Produces: `ds41::PlacementPlan { std::array<std::vector<uint32_t>, 40> gpu0, gpu1; }`。
- Produces: `ds41::load_placement_json(const std::string &)`。
- Produces: `ds41::CapacityInput { free_bytes[2], fixed_bytes[2], expert_bytes, reserve_bytes[2] }` と `ds41::compute_capacities()`。

- [ ] **Step 1: 40 層・ID 0〜383・重複なしを検証する配置パーサーテストを書く**
- [ ] **Step 2: 短い配置リストを残り ID で補完し、重複や範囲外を拒否するテストを書く**
- [ ] **Step 3: 非対称空き容量から `n0 != n1` を計算する純粋関数テストを書く**
- [ ] **Step 4: 予約後に空きが負になる場合は 0 に丸め、合計上限 384 を守るテストを書く**
- [ ] **Step 5: 配置パーサーと容量計算を実装する**
- [ ] **Step 6: テストを実行する**

Run: `build_v2/v2-test-loader --unit`
Expected: 配置・容量テスト PASS。

- [ ] **Step 7: コミットする**

```bash
git add engine_v2/placement.* engine_v2/CMakeLists.txt engine_v2/tests/test_loader.cu
git commit -m "feat(v2): 非対称 EP 配置計画を実装"
```

### Task 5: GPU メモリ配置と `mmap` ページ解放

**Files:**
- Create: `engine_v2/model_weights.cu`
- Modify: `engine_v2/model_weights.hpp`
- Test: `engine_v2/tests/test_loader.cu`

**Interfaces:**
- Consumes: `ds41::GgufLoader`、`ds41::PlacementPlan`、CUDA Runtime。
- Produces: `ds41::ModelWeights::load(loader, options)`、`expert(layer, id)`、`fixed_tensor(layer, rank, name)`、`free_bytes()`、`resident_counts()`。
- Produces: `ds41::ExpertRef { host_gate, host_up, host_down, device_gate, device_up, device_down, location }`。

- [ ] **Step 1: GPU 0 / GPU 1 の空きを測定し、RAM ガードを確認する**
- [ ] **Step 2: 非 MoE テンソルを V1 と同じ mirror / column split / row split / third-dimension split 方針で GPU へ配置する**
- [ ] **Step 3: `token_embd` / `output` は列分割、`attn_q_b` / `ffn_*_shexp` は V1 の分割比、`attn_output_b` / `ffn_down_shexp` は行分割にする**
- [ ] **Step 4: CPU 担当エキスパートと `per_layer_token_embd.weight` は `mmap` ポインタを保持する**
- [ ] **Step 5: 各 GPU の実空きから常駐数を決め、gate / up / down のエキスパート slab を連続 arena に配置する**
- [ ] **Step 6: GPU 転送後に元範囲へ `POSIX_MADV_DONTNEED` を適用する**
- [ ] **Step 7: `per_layer_token_embd.weight` へ `MADV_HUGEPAGE` を適用する**
- [ ] **Step 8: 40 層 × 384 エキスパートの全ポインタと常駐数を検証する**
- [ ] **Step 9: 実機統合テストを実行する**

Run: `numactl --interleave=all build_v2/v2-test-loader --load models/UD-IQ1_M`
Expected: 60 秒以内、欠損ポインタ 0、RAM 16 GiB 以上、各 GPU の予約後の余裕 1.5 GiB 以上。

- [ ] **Step 10: コミットする**

```bash
git add engine_v2/model_weights.* engine_v2/tests/test_loader.cu
git commit -m "feat(v2): 非対称 GPU 重み配置を実装"
```

### Task 6: 実機合格ゲート、記録、プッシュ

**Files:**
- Create: `docs/v2_log.md`
- Modify: `task.md`
- Modify: `docs/roadmap_v2.md`

**Interfaces:**
- Consumes: Task 1〜5 の実装と実測結果。

- [ ] **Step 1: `ldd` で `llama` / `ggml` が含まれないことを確認する**
- [ ] **Step 2: 5 シャードのロード時間、`(N_gpu0, N_gpu1)`、最終空き VRAM、`MemAvailable` を記録する**
- [ ] **Step 3: RTX 3090 の使用量が 0 MiB であることを `nvidia-smi` で確認する**
- [ ] **Step 4: 合計 256 以上、または 248〜255 の物理最大値であることを確認する**
- [ ] **Step 5: `docs/v2_log.md` に実測結果を書く**
- [ ] **Step 6: `task.md` の V2-M1 を `[x]` に更新する**
- [ ] **Step 7: 最終差分とテスト結果を確認する**
- [ ] **Step 8: コミットして `feat/v2-native-engine` へプッシュする**

```bash
git add docs/v2_log.md docs/roadmap_v2.md task.md
git commit -m "docs(v2): V2-M1 実機検証結果を記録"
git push -u origin feat/v2-native-engine
```
