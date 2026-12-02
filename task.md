# DeepSeek-V4.1-Flash V2 ネイティブエンジン 開発タスクリスト

> 詳細な仕様と合格条件: [`docs/roadmap_v2.md`](docs/roadmap_v2.md)
>
> 出発点: `v1-llamacpp-hybrid` / `54f3c74`
>
> 絶対ルール: `libllama` / `libggml` のリンク・呼び出し・ヘッダ参照禁止

## V2-M1: 自前 GGUF `mmap` ローダーと非対称 EP

- [x] **実装・実機検証完了**
  - [x] `feat/v2-native-engine` ブランチ作成
  - [x] `docs/roadmap_v2.md` 新規作成
  - [x] `GEMINI.md` と `task.md` を V2 方針へ更新
  - [x] `engine_v2/` 独立プロジェクトと `build_v2/` ビルド構成
  - [x] GGUF v3 `mmap` ローダー
  - [x] 量子化ブロックサイズ・行バイト数テーブル
  - [x] トークナイザメタデータ取得
  - [x] GPU 0 / GPU 1 非対称 EP メモリ配置
  - [x] 非 MoE 全 40 層の A6000 × 2 配置
  - [x] CPU エキスパートと Engram の `mmap` 保持
  - [x] GPU 転送後の `POSIX_MADV_DONTNEED`
  - [x] `MADV_HUGEPAGE` / `numactl --interleave=all` 対応
  - [x] `MemAvailable >= 16 GiB` 安全ガード
  - [x] `v2-test-loader` 実装
  - [x] `ldd` で `llama` / `ggml` 非依存確認
  - [x] 5 シャードを 60 秒以内にパース
  - [x] 40 層 × 384 エキスパートのポインタ欠損ゼロ確認
  - [x] 200K KV + 320 MiB ワークスペース + 1.5 GiB 余裕を差し引いた最大 `(N_gpu0, N_gpu1)` を実測
  - [x] 合計 256 個以上、または物理最大値 248〜255 個を合格値として記録
  - [x] `MemAvailable >= 16 GiB` と RTX 3090 の V2 ジョブ使用量 0 MiB を確認
  - [x] `docs/v2_log.md` に結果を記録

## V2-M2: 自前 Decode

- [ ] 40 層 CUDA Graph
- [ ] NVLink P2P FP32 AllReduce
- [ ] Zen 2 AVX2 1 / 2 / 4-token カーネル
- [ ] 動的 LRU エキスパートキャッシュ
- [ ] 単独 Decode 80+ tok/s
- [ ] `KLD <= 0.02` / CE-PPL 悪化 `<= +0.5%`

## V2-M3: CED 専用 Prefill と 200K DSV4 KV

- [ ] 21〜39 層中間スキップ（FLOPs -47.5%）
- [ ] FP32 P2P
- [ ] Grouped GEMM
- [ ] 自前 200K DSV4 KV（約 645 MiB）
- [ ] `eval_step2_3.py` で `KLD <= 0.02` 根治

## V2-M4: RTX 3090 専用ドラフター

- [ ] 3 層 CUDA ドラフター自作
- [ ] `DFly2` 優先 / `DSpark` SPS 検討
- [ ] RTX 3090 空き `>= 14 GiB` を死守
- [ ] 単独 100〜150+ tok/s

## V2-M5: OpenAI 互換常駐サーバー

- [ ] 自前 OpenAI 互換 API
- [ ] condvar でアイドル時 CPU 0%
- [ ] RAM 空き `>= 16 GiB` を死守
- [ ] RTX 3090 空き `>= 14 GiB` を死守
- [ ] systemd 化
- [ ] キャンセル耐性・長時間リーク・別 CUDA ジョブ無干渉を検証
