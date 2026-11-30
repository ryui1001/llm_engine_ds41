# Project Rules: DeepSeek-V4.1-Flash (UD-IQ1_M) 専用ローカル推論エンジン開発

## 0. コミュニケーションと安全ルール
- 回答、実装計画（Implementation Plan）、タスクリスト、ベンチマーク記録はすべて **日本語** で記述すること。
- ストレージは SSD 1 TB しかないため、50 GB を超えるモデルのダウンロードや大規模な中間ファイル生成を行う前に、必ず空き容量を確認し、破壊的な削除コマンドを実行する前はユーザーに確認すること。
- **システム RAM 圧迫・OOM による PC クラッシュ／フリーズの絶対防止（最重要）**:
  - 本環境の物理 RAM は **128 GB** である一方、ターゲットモデルは本体 139.8 GB＋Engram 110.6 GB（計 250.4 GB）と物理 RAM を大幅に上回るため、作業中は **常に RAM 消費量に細心の注意を払い、PC を落とさないこと**。
  - **起動前の空きメモリ確認**: `llama-server` / `llama-cli` / モデルをロードするテストを実行する前は、必ず `free -h` や残留プロセス（`pgrep -a llama` 等）を確認し、不要なメモリ占有プロセスが残っていない状態で実行すること。**推論サーバーや重いテストを複数同時に多重起動してはならない。**
  - **並列ビルド（`cmake --build -j`）のメモリ上限管理**: `nvcc` による CUDA カーネルの並列コンパイルは 1 ジョブあたり数 GB の RAM を消費する。モデルが RAM に常駐している状態や空き RAM に余裕がない状態では並列数を抑え（目安: 通常 `-j 8`〜`-j 16`、RAM 逼迫時は `-j 4` 以下）、無制限な `-j` 指定を行わないこと。
  - **Engram / `mmap` / 再量子化の安全ガード厳守**: Engram（110.6 GB）は必ず `-lzm on`（`--lazy-mode on`）＋ `mmap` でオンデマンド参照し、`-lzm off` による全量ロードや OS スラッシングを起こさないこと。また、`DS41_RAM_GUARD`（`MemAvailable < 6 GiB` 停止や 95 GiB 上限）および GPU 転送後の `MADV_DONTNEED` 解放を絶対にバイパスしないこと。
  - **異常検知時の即時停止**: スワップ多発や `MemAvailable` の急減（10 GiB 未満への低下など）が見られた場合は、即座に対象プロセスを停止し、原因を解消してから再開すること。
- すべての最適化ステップは Git コミット単位で再現可能にし、計測結果を `benchmarks/log.md` に記録すること。

## 1. ミッション（汎用性皆無の極限特化）
- 目的: 下記の **特定ハードウェア × 特定モデル1種のみ** で、既存の汎用エンジンを上回る推論速度（Prefill / Decode tok/s）を達成する専用推論エンジンを構築・最適化する。
- **V2 絶対ルール**: `third_party/llama.cpp` の `libllama` / `libggml` をリンク・呼び出し・インクルードしない。V1 で検証済みの数式・CUDA/AVX2 カーネルのコード片だけを `engine_v2/` へ自己完結形で移植する。
- **汎用性は完全に捨ててよい**。他モデル・他GPU世代・他量子化形式の互換性を維持する必要はない。

## 2. ターゲット環境（ハードウェア仕様）
- **CPU**: AMD EPYC 7402P（24コア / 48スレッド、8ch DDR4、PCIe Gen4 128レーン）
- **RAM**: 128 GB DDR4
- **GPU 0 & GPU 1**: NVIDIA RTX A6000 48 GB × 2（Ampere `sm_86`、各 768 GB/s、**NVLink 接続済み**）
- **GPU 2**: NVIDIA RTX 3090 24 GB × 1（Ampere `sm_86`、936 GB/s、PCIe 4.0 x16）
- **合計 VRAM**: 120 GB
- **ストレージ**: SSD 1 TB
- **アーキテクチャ制約**: 全GPUが `sm_86`（Ampere）のため、FP8 / NVFP4 のネイティブ Tensor Core は非搭載。最適化は **W4A16 / INT8 (DP4A) / `IQ1_M` 専用展開＋融合GEMV/GEMM・FlashAttention-2・CUDA Graph** に集中させること。

## 3. ターゲットモデル仕様
- **モデル**: `unsloth/DeepSeek-V4.1-Flash-1017-GGUF` の **`UD-IQ1_M`**（Dynamic V3.1）
- 構造: 552B MoE バックボーン（40層 × 384エキスパート = 15,360個、Causal Encoder-Decoder）＋ 196B Engram n-gram テーブル
- サイズ内訳: 合計 250.4 GB ＝ **本体 139.8 GB** ＋ **Engram (`IQ4_NL`) 110.6 GB**
- **投機的デコード**: V2 では RTX 3090 専用の 3 層 CUDA ドラフターを自作する。`DFly2` を優先し、`DSpark` SPS を検討する。
- **推奨サンプリング設定**: `temperature=1.0`, `top_p=1.0`, `top_k=0`, `min_p=0.0`（検証時の決定論チェックは `temp=0` を併用）。

## 4. 目標アーキテクチャ（V2 ネイティブ・3GPU 非対称構成）
OpenAI 互換 API サーバー常駐運用（OpenCode ＋ Antigravity 同時接続）を前提とした以下を最終目標構成とする（詳細は `docs/roadmap_v2.md` を参照）：
1. **Tier-1（RTX A6000 × 2 / NVLink 96 GB）**:
   - Attention・**200K 分の Unified KV キャッシュ（均等時 100K × 2、偏り時 140K＋60K）**・Dense層・Router・Shared Expert を **TP=2**（NVLink P2P FP32 決定的 AllReduce）で並列実行する。
   - 高頻度な MoE Routed Expert を **非対称 EP** で配置する。GPU 0 / GPU 1 の実空きに応じて `N_gpu0 != N_gpu1` を許可し、`n_ff_exp = 2304` を分割しない。メタバッファは使用しない。
   - V2-M1 は合計 256 個以上を目標とし、物理最大値が 248〜255 個ならその最大値を合格値として記録する。
2. **Tier-2（RTX 3090 / PCIe 4.0 24 GB / 936 GB/s）**:
   - **A6000 の TP グループには混ぜないこと**。
   - V2 では 3 層 CUDA ドラフターのみを常駐させ、単独（C=1）時に高速にドラフト生成する。`DFly2` を優先し、`DSpark` SPS を検討する。
   - **RTX 3090 への MoE エキスパート配置は全面禁止**とする。空き **14 GiB 以上を常時死守**する。
3. **Tier-3（EPYC 7402P + 128 GB RAM）**:
   - VRAM から溢れたコールドな MoE Expert は `mmap` ポインタを保持し、世代番号同期 Pinned CUDA Mailbox 経由で Zen 2 AVX2 カーネルと GPU を非同期並列実行する。
   - 常駐アイドル時は condvar スリープとし、CPU 使用率 0% を目標にする。
   - Engram テーブルは `mmap` のまま保持し、`MADV_HUGEPAGE` と `numactl --interleave=all` を活用する。`MemAvailable < 16 GiB` では停止する。
4. **Tier-4（SSD 1 TB）**:
   - Engram テーブル（110.6 GB, `IQ4_NL`）を `mmap` でオンデマンド参照する。

## 5. 品質ゲートと禁止事項（最重要・絶対厳守）
速度のためなら何でもしてよいわけではない。以下を破る最適化は即座に却下する：
- **ルーティング改変の全面禁止**: MoE の Top-K ルーティング結果を「VRAM に常駐しているエキスパート優先」にバイアスする等の近似ハック（Residency-level hack）は禁止。ベースラインと同一のエキスパートを選択すること。
- **自動品質テストの必須化**: 最適化候補を1つ作るたびに、ベースライン（`llama.cpp` 標準実行）と比較し、以下を自動検証すること。
  - Greedy（`temp=0`）でのトークン一致率および出力ロジットの誤差確認
  - 固定評価テキストでの **Perplexity 悪化が +0.5% 以内**、かつ **平均 KL Divergence がベースライン比 0.02 以内** であること
- 品質テストをスキップして `tok/s` だけを報告してはならない。

## 6. 開発フェーズ・ロードマップ（必ず順番に進めること）
詳細仕様と合格基準は [`docs/roadmap_v2.md`](docs/roadmap_v2.md) を参照。

- **V2-M1（進行中）: 自前 GGUF `mmap` ローダーと非対称 EP**
  - 5 シャードの高速パース、量子化ブロック計算、GPU 0 / GPU 1 の個別常駐数決定、CPU/Engram の `mmap` 保持、RAM 安全ガードを実装する。
- **V2-M2: 自前 Decode**
  - 40 層 CUDA Graph、NVLink P2P FP32 AllReduce、Zen 2 AVX2 1 / 2 / 4-token、動的 LRU エキスパートキャッシュを実装し、単独 80+ tok/s と品質ゲート PASS を達成する。
- **V2-M3: CED 専用 Prefill と 200K DSV4 KV**
  - 21〜39 層中間スキップ、FP32 P2P、Grouped GEMM、自前 200K KV を実装し、`KLD <= 0.02` を根治する。
- **V2-M4: RTX 3090 専用ドラフター**
  - 3 層 CUDA ドラフターを実装し、単独 100〜150+ tok/s を達成する。3090 空き 14 GiB 以上を死守する。
- **V2-M5: OpenAI 互換常駐サーバー**
  - condvar によるアイドル時 CPU 0%、RAM/VRAM 安全ガード、systemd 化、耐久検証を完了する。
