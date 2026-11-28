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
- 目的: 下記の **特定ハードウェア × 特定モデル1種のみ** で、既存の汎用エンジン（`llama.cpp` / `Strata`）を上回る推論速度（Prefill / Decode tok/s）を達成する専用推論エンジン（または `llama.cpp` ベースの最小特化パッチ系列）を構築・最適化する。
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
- **投機的デコード**: 公式 **DSpark** ドラフター（`Q8_0` 約 8 GB または `BF16` 約 8.5 GB）を活用する。
- **推奨サンプリング設定**: `temperature=1.0`, `top_p=1.0`, `top_k=0`, `min_p=0.0`（検証時の決定論チェックは `temp=0` を併用）。

## 4. 目標アーキテクチャ（非対称4階層ハイブリッド実行）
汎用エンジンの単純な層分割（PP）では A6000×2 の NVLink 帯域を遊ばせるため、以下を最終目標構成とする：
1. **Tier-1（RTX A6000 × 2 / NVLink 96 GB）**:
   - Attention・KVキャッシュ・Dense層・Router・Shared Expert を **TP=2**（NVLink P2P AllReduce）で並列実行。
   - 高頻度（ホット）な MoE Routed Expert（約 75〜80 GB 分）を **EP=2**（Expert Parallelism）で2枚に分散常駐させる。
2. **Tier-2（RTX 3090 / PCIe 4.0 24 GB / 936 GB/s）**:
   - **A6000 の TP グループには混ぜないこと**（PCIe 同期律速を防ぐため）。
   - **DSpark（8 GB）を常駐**させ、高速にドラフト生成を行う。
   - 残り約 14〜15 GB に準ホットな MoE Expert を配置し、A6000×2 の計算裏で **数KBの隠れベクトルのみ** を PCIe 転送して並列計算する。
3. **Tier-3（EPYC 7402P + 128 GB RAM）**:
   - VRAM から溢れたコールドな MoE Expert（約 35〜40 GB）をピン留め RAM に配置し、24コア CPU で GPU と非同期並列計算して合流する。
   - 余剰 RAM（約 70〜75 GB）は SSD 上の Engram テーブルのホット行キャッシュに充てる。
4. **Tier-4（SSD 1 TB）**:
   - Engram テーブル（110.6 GB）を `mmap` / `O_DIRECT` / `io_uring` でオンデマンド読み込みする。

## 5. 品質ゲートと禁止事項（最重要・絶対厳守）
速度のためなら何でもしてよいわけではない。以下を破る最適化は即座に却下する：
- **ルーティング改変の全面禁止**: MoE の Top-K ルーティング結果を「VRAM に常駐しているエキスパート優先」にバイアスする等の近似ハック（Residency-level hack）は禁止。ベースラインと同一のエキスパートを選択すること。
- **自動品質テストの必須化**: 最適化候補を1つ作るたびに、ベースライン（`llama.cpp` 標準実行）と比較し、以下を自動検証すること。
  - Greedy（`temp=0`）でのトークン一致率および出力ロジットの誤差確認
  - 固定評価テキストでの **Perplexity 悪化が +0.5% 以内**、かつ **平均 KL Divergence がベースライン比 0.02 以内** であること
- 品質テストをスキップして `tok/s` だけを報告してはならない。

## 6. 開発フェーズ（必ず順番に進めること）
1. **Phase 0（実機計測・環境診断）**:
   - `nvidia-smi topo -m` で A6000 間の `NV4` 接続と GPU インデックスを確認。
   - CUDA P2P 帯域テスト（片道 50 GB/s 以上出るか）、EPYC メモリ帯域、SSD ランダムリード、ディスク空き容量を計測し `docs/hardware_profile.md` に記録。
2. **Phase 1（ベースライン構築 & 品質ハーネス作成）**:
   - `llama.cpp`（DeepSeek-V4.1 + Engram SSD オフロード対応ビルド）で `UD-IQ1_M` を動かし、Prefill / Decode `tok/s`・VRAM/RAM 使用量・基準ロジット／出力を保存。
   - 以降すべての候補を自動採点する検証スクリプト `scripts/eval_gate.py`（速度＋KLD/PPL＋Greedy一致率）を先に完成させる。
3. **Phase 2（方針決定 & 最小プロトタイプ）**:
   - Phase 0–1 のボトルネック分析をもとに、「`llama.cpp` への最小特化パッチ系列」か「C++/CUDA 独立エンジン（または `crit` 基盤）」かの実装計画を提示し、ユーザーの承認を得る。
   - まず A6000×2（NVLink）での TP=2 / EP=2 動作と品質ゲート通過を達成する。
4. **Phase 3（3GPU 非対称オフロード & DSpark 統合）**:
   - RTX 3090 への DSpark 固定配置＋Tier-2 MoE 並列実行、EPYC での Tier-3 非同期実行、RAM 上の Engram キャッシュを順に組み込み、毎回 `eval_gate.py` を通す。
5. **Phase 4（プロファイラ駆動のカーネル最適化）**:
   - `nsys` / `ncu` のプロファイル結果に基づき、`sm_86` 特化 `IQ1_M` 展開＋融合カーネル、CUDA Graph 化、通信と計算のオーバーラップを反復改善する。
