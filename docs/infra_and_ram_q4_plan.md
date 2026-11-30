# 超基礎レイヤー診断・開発サイクル短縮・部分 Q4_0 展開の事前試算

- **調査日**: 2026-11-30 15:44 JST
- **制約**: 読み取り専用診断のみ。GPU モデル起動、ビルド、パッケージ導入、既存ファイル編集、コミットは行っていない。
- **重要**: 計測時点で Step 4-4d のセッションが `llama-server`（PID 1545700）を GPU0/1 で稼働中だった。本レポートはそのプロセスに一切触れていない。GPU の実測値は「その時点の値」であり、Step 4-4d 完了後の再計測が必要である。

---

## 1. 超基礎環境診断チェック表

| 項目 | 現状の実測値 | 問題の有無 | 改善アクション（Step 4-4d 完了後） |
| :--- | :--- | :---: | :--- |
| CPU ガバナー | 48 CPU すべて `schedutil`。`scaling_cur_freq` = 2,793,958 kHz | **あり** | 高頻度計測時のみ `performance` へ切替を検討（システム全体変更のため事前承認が必要） |
| CPU ブースト | `/sys/devices/system/cpu/cpufreq/boost = 0`。`cpupower` の `boost state: Supported yes / Active no` | **あり** | ハードウェア上限 3.35 GHz に対してポリシー上限が 2.80 GHz。ブースト有効化で最大約 20% のクロック余地（要承認・熱と電力を再確認） |
| CPU 周波数レンジ | ハードウェア 1.50〜3.35 GHz／現在のポリシー 1.50〜2.80 GHz／ステップ 2.80・2.40・1.50 GHz | 同上 | 同上。A/B 中は設定を固定し、途中で切り替えないこと |
| CPU 構成 | EPYC 7402P、24 コア / 48 スレッド、AVX2 / FMA / F16C あり、AVX-512・AMX なし、L3 128 MiB（8×16 MiB） | なし | 現行の `ds41_vec_dot_iq1_s_dual_q8_K` は AVX2 前提で整合。`-t 32` が最速という既存知見を維持 |
| NUMA | 4 ノード（0: CPU 0-5,24-29 / 1: 6-11,30-35 / 2: 12-17,36-41 / 3: 18-23,42-47）。距離は local 10 / remote 12 | 注意 | Q4_0 キャッシュは 4 ノードへインターリーブ配置する必要がある（71 GiB は 1 ノード 32 GiB に収まらない） |
| NUMA 空き | node0 3,595 MB / node1 1,056 MB / node2 917 MB / node3 272 MB | 注意 | 見かけの空きは小さいが、大半が file-backed ページキャッシュで回収可能。`--interleave=all` 起動を維持 |
| RAM | 123 GiB 総量／used 10 GiB／free 5.6 GiB／buff-cache 109 GiB／**available 113 GiB**／swap 5.5 GiB 使用 | 注意 | 「余っている約 60 GiB」は available 113 GiB のことと解釈する。swap が 5.5 GiB 使われており、キャッシュ追加でスラッシングしないよう注視 |
| RAM ガード | 現行 `MemAvailable < 6 GiB` で停止、CPU 再量子化 95 GiB 上限（`AGENT.md`、`benchmarks/log.md:153`） | **あり** | 新ルール「空き 16 GiB 絶対死守」に合わせてしきい値を 16 GiB へ厳格化。既存ガードの無効化は禁止 |
| GPU 0 | A6000、Persistence **Off**、P2、SM 1,905 MHz（max 2,100）、電力 49 W / 300 W 上限、44,354 MiB を `llama-server`、約 2.5 GiB を Xorg/gnome/ブラウザ、合計 46,907 / 49,140 MiB（空き約 2.2 GiB） | 注意 | Xorg 分は固定コスト。Persistence On は起動レイテンシ短縮に効くが、設定変更は承認が必要。計測中は電力上限を触らない |
| GPU 1 | A6000、Persistence Off、P2、SM 1,920 MHz、44,920 / 49,140 MiB（空き約 4.2 GiB） | なし | GPU0 との不均衡は既知。`-ts 40,48` と `WORK_BYTES` の見直し対象 |
| GPU 2 | RTX 3090、Persistence Off、P8、210 MHz、300 / 24,576 MiB。DSpark 用に 256 MiB のみ計上 | なし | 14 GiB 以上の空きガードを維持。別 CUDA ジョブと競合させない |
| GPU クロック設定 | A6000 の power limit は既定 300 W、SW Power Cap / Thermal Slowdown は計測時点で Non-Active（P8 時の履歴カウンタはあり） | なし |  throttling は見られず。速度取りこぼしの主因ではない |
| NCCL | `CMakeCache.txt` は `GGML_CUDA_NCCL:BOOL=ON`。一方旧ログには `NCCL not compiled in` の記録 | **要確認** | 現行バイナリが NCCL 有効かを Step 4-4d 完了後に起動ログで再確認。KLD 調査の前提が変わりうる |
| C++ フラグ | `Release` / `-O3 -DNDEBUG`／`ds41-hybrid-moe.cpp` に `-mavx2 -mfma -mf16c` | 小 | `-march=znver2` / `-mtune=znver2` は明示されていない。GGML_NATIVE=ON でもこの 3 フラグのみ。追加チューニングの余地はあるが効果は未知 |
| CUDA フラグ | `-O3`、`-use_fast_math`、`--generate-code=arch=compute_86,code=[compute_86,sm_86]`（`ds41-forward.cu` / `mmvq.cu`） | なし | sm_86 向け設定は適切。変更不要 |
| ccache | `command -v ccache` は**空**（未インストール） | **あり** | C++ / CUDA 両方の launcher として導入（パッケージ導入は承認後） |
| ビルド構成 | CMake 4.4.5 / g++ 15.2.0 / gmake 4.4.1 / ninja なし。ビルドディレクトリ 380 MB | なし | ninja は任意。まずは ccache と増分ビルドを優先 |
| ビルドスクリプト | `scripts/build_llamacpp.sh` が**毎回 `rm -rf "$BUILD_DIR"`** してから configure、`-j24` | **大** | この 1 行が開発サイクルを最も伸ばしている。削除して増分ビルド化。`-j` は 16 へ（モデル稼働中は `-j 4〜8` の既存ルールを維持） |
| Git | `.gitignore` は `*.log` の後に `!logs/*.log` でログを追跡。未追跡の成果物が多数 | 小 | Step 4-4d 完了後に `logs/` を無視へ変更し、ステータスを軽量化。今回は触らない |

**総評**: 速度の取りこぼしは CPU クロック（ブースト無効・2.80 GHz 制限）とビルド運用（毎回 full clean）に集中している。GPU 側のクロック・電力・sm_86 フラグに大きな問題はない。

---

## 2. 開発サイクル短縮アクション案（Step 4-4d 完了後・5 分で適用）

### 2.1 ccache ＋ 増分ビルド

1. 承認を得て `ccache` を導入（`apt install ccache`）。 CUDA は `nvcc` を直接 launcher にすると効果が薄い場合があるため、`CMAKE_CUDA_COMPILER_LAUNCHER=ccache` を試し、効かなければ C++ 側だけでも導入する。
2. `scripts/build_llamacpp.sh` の `rm -rf "$BUILD_DIR"` を削除する（**最大の効果**）。configure は初回のみ実行し、2 回目以降は `cmake --build` のみにする。
3. `-j24` を `-j16` へ。`AGENT.md` のルールに従い、モデルサーバ稼働中は `-j 4〜8` に落とす。
4. 必要なら `CCACHE_DIR` を `/tmp/opencode` 配下ではなくホーム配下の永続領域に置き、`ccache -M 20G` で上限を設定する。

期待効果: 380 MB のビルドツリーを再利用するため、差分ビルドは数秒〜数十秒規模へ短縮される（※実測は未実施）。

### 2.2 テストの 2 段構え（1 秒ゲート → 1 回起動まとめ計測）

1. **第 1 ゲート（毎回・計 1 秒程度）**: `test-ds41-mailbox`（`max_err = 0` と `nt=4` 速度）と `test-ds41-layer` を先に走らせる。ここで失敗したら 55 秒のモデルロードに進まない。
2. **第 2 ゲート（1 回起動で全ケース）**: `llama-server` を 1 回だけ起動し、`scripts/bench_m4_ab.py` のケース（`coding_512` / `math_512`、DSpark OFF / `p_min` 0.50・0.65 × `n_max` 3・5、`nt=1/4`）を同一プロセス・同一 KV 状態で順番に流す。ケースごとにサーバ再起動しない。
3. 起動 parameters は `-c 204800 -np 2 -kvu 禁止 -b 16 -ub 8` に固定し、`N_gpu` と `DS41_GPU_EXPERTS` だけを変える A/B に絞る。
4. ログは `logs/` へ集約し、ケース ID をファイル名に埋め込む。後で `benchmarks/log.md` へ転記する。

期待効果: 従来「ケース数 × 55 秒」だったロード待ちを「1 × 55 秒」へ圧縮できる。

### 2.3 Git 操作の軽量化

- Step 4-4d のコミット完了後、`.gitignore` の `!logs/*.log` を削除し `logs/` を無視対象にする。
- 今回の未追跡レポート（`docs/kv_and_strata_research.md`、`docs/bottleneck_countermeasures_research.md`、本ファイル）は意図的に残す。ステータス整理の名目で削除・追加しない。

---

## 3. 部分 Q4_0 展開シミュレーション（空き 16 GiB 絶対死守）

### 3.1 算出方法と前提

- ルーティング実データ: `logs/routing_unseen_real.json`（未見テキスト、主指標）と `logs/routing_val_mixed.json`（交差検証）。40 層 × 384 エキスパートのヒストグラム。
- GPU 常駐集合: `models/UD-IQ1_M/ds41_expert_placement_240.json`（240 個）および `_248.json`（248 個）。CPU に落ちるのは各層 144 / 136 個。
- 選択方式: 各エキスパート ID について「その ID が CPU 担当である層のルーティング回数」を全層で合計し、上位 K 個を Q4_0 展開対象とする。
- カバー率: CPU フォールバック全体のルーティング回数のうち、上位 K 個が占める割合。
- 容量: Q4_0 は 32 重みあたり 18 バイト（4 bit 重み ＋ 2 バイト scale）＝ 0.5625 B/重み。1 expert = `3 × 5120 × 2304 × 0.5625 = 19,906,560 B`、40 層合計 **0.7416 GiB/expert**（ご提示の 0.78 GiB と同水準）。
- RAM 会計: 現行サーバの RSS は 102.5 GiB だが、そのうち約 102 GiB が file-backed の mmap（`Pss_File = 107,010,796 kB`）で回収可能。したがって **MemAvailable 基準**で試算する。現状 available 113 GiB、`--cache-ram` 8 GiB を差し引いた 105 GiB が Q4_0 ＋ 16 GiB 予備の元手。
- 速度比: ローカル実測では、最適化後 IQ1_S が 54 expert で 6.06 ms（0.112 ms/expert）、Q4_0 が 5.09 ms（0.094 ms/expert）で、**比は約 1.19 倍**のみ（`benchmarks/log.md:155, 256`）。3.8 倍という数字は未最適化 IQ1_M に対するもので、現行の専用 AVX2 カーネルには適用できない。

### 3.2 シミュレーション表（未見テキスト `routing_unseen_real.json` ベース）

| K | カバー率 (N_gpu=240) | カバー率 (N_gpu=248) | Q4_0 追加 RAM | 総 RAM 消費（available 基準） | 空き RAM (MemAvailable) | 16 GiB 死守 | 期待短縮 Decode (nt=1) | 期待短縮 verifier (nt=4) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 32 | 20.59% | 21.45% | 23.73 GiB | 31.73 GiB | 81.27 GiB | **PASS** | 0.26 ms/tok | 約 3 ms/step |
| 48 | 28.06% | 28.84% | 35.60 GiB | 43.60 GiB | 69.40 GiB | **PASS** | 0.36 ms/tok | 約 4 ms/step |
| 64 | 34.62% | 35.52% | 47.46 GiB | 55.46 GiB | 57.54 GiB | **PASS** | 0.44 ms/tok | 約 5 ms/step |
| 80 | 40.75% | 41.53% | 59.33 GiB | 67.33 GiB | 45.67 GiB | **PASS** | 0.52 ms/tok | 約 6 ms/step |
| 96 | 46.45% | 47.09% | 71.19 GiB | 79.19 GiB | 33.81 GiB | **PASS** | 0.59 ms/tok | 約 8 ms/step |

- 総 RAM 消費 = `cache-ram 8 GiB + K × 0.7416 GiB`。空き RAM = `113 - 8 - K × 0.7416`。
- 16 GiB 死守の上限は `K ≈ 120` で、試算した K = 32〜96 はすべて余裕を持って通過する。
- Decode 短縮は「N_gpu=240 の CPU MoE 約 7.6 ms/tok × カバー率 × (1 − 1/1.19)」で算出。verifier は CPU MoE 中央値 65 ms/step を同様に換算。
- 速度比が 1.19 ではなく 2.0 だった場合の楽観値は K=96 で約 1.8 ms/tok（verifier 約 25 ms/step）。逆に 1.0 なら短縮はゼロ。

**検証データ（`routing_val_mixed.json`）**: カバー率は K=32 で 17.56%、48 で 24.54%、64 で 30.93%、80 で 36.85%、96 で 42.35%（N_gpu=240）。未見テキストより 2〜4 ポイント低いが、順位付けは概ね同じ。上位 ID は双方で差がある（未見: 352, 131, 347, …／検証: 355, 298, 6, …）ため、**訓練側の統計で選ぶと未見テキストで外れる**。 unseen_real を選択元にするのが安全。

### 3.3 期待効果の解釈と推奨 K

- **カバー率は最大でも約 47%**。上位 96 個を載せても CPU ミスの半分しか Q4_0 化できない。しかも現行の IQ1_S 専用カーネルは Q4_0 とほぼ同等の速度なので、**Decode 短縮は最大 0.6 ms/tok 程度（約 3〜4%）** に留まる見込み。
- Prefill はさらに効果が小さい。Hot-312 構成の CPU MoE 約 0.26 ms/tok なら K=96 でも 0.04 ms/tok 短縮で 540 → 約 545 tok/s。N_gpu=240 の 7.6 ms/tok でも 130 → 約 136 tok/s。**Grouped GEMM や N_gpu 回復に比べると費用対効果は低い**。
- VRAM への影響はゼロ（CPU RAM のみ）。GPU1 の 4.2 GiB 余剰を活かす手段にはならない。
- 推奨は **K = 64〜80**。カバー率 35〜41%、追加 RAM 47〜59 GiB、空き 46〜58 GiB を維持でき、16 GiB ルールに対して 3 倍以上のマージンがある。K=96 は空き 33.8 GiB まで減るため、swap 使用（現状 5.5 GiB）が増える傾向なら避ける。
- 実装時は 4 NUMA ノードへインターリーブ配置し、`DS41_MAX_CPU_EXPS_GB` の 95 GiB 上限と新しい 16 GiB ガードの両方を満たすこと。Q4_0 展開キャッシュは anonymous メモリになるため、既存の file-backed mmap とは会計が異なる点に注意。

---

## 4. 未確認事項

- 計測時点で Step 4-4d のサーバが稼働中のため、ビルド時間・アイドル電力・ブースト有効時のクロックは実測していない。
- `GGML_CUDA_NCCL=ON` と旧ログの `NCCL not compiled in` の矛盾は、現行バイナリの起動ログで未確認。
- Q4_0 / IQ1_S の速度比 1.19 は小型ベンチ（2048×1536）からの外挿で、本番形状 5120×2304 および `nt=4` での実測はない。
- RSS 102.5 GiB の回収可能性は `/proc/<pid>/smaps_rollup` の `Pss_File` からの推定で、実際に Q4_0 用 anonymous 確保時にどこまで page cache が解放されるかは未検証。
- swap 5.5 GiB の内訳と、Q4_0 キャッシュ追加時の swap 増加量は未計測。
