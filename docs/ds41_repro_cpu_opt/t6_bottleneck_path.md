# T6：律速別最適化と物理コア割当のノート

- 実施日：2026-12-03（Asia/Tokyo）
- 判定：部分対応（共通の物理コア割当のみ実装。経路 A / B の選択は T3 の実測待ち）

## 選択した経路

| 項目 | 値 |
|---|---|
| T3 の結論 | **CPU 律速（経路なし：露出 CPU 25.0486 ms/tok > 10.0 ms）** |
| 選択経路（A / B） | **経路なし（推測禁止：判定は CPU 律速に従う）** |
| prefetch 距離（A の場合） | 実装しない（T3 が経路 A と判定しないため） |
| NUMA 割当（B の場合） | 実装しない（T3 が経路 B と判定しないため） |

## 本 worktree で実装した共通部分

- `engine_v2/cpu_topology.hpp/.cpp`
  - `read_cpu_topology()`：`/sys/devices/system/cpu/cpu*/topology/` の
    `core_id`、`physical_package_id`、`thread_siblings_list` と
    `/sys/devices/system/node/node*/cpulist` から対応表を作る。
  - `select_physical_cpus()`：1 物理コアにつき 1 論理 CPU を選び、NUMA ノード 0 → 1 の順に
    並べる。SMT 兄弟は二重に選ばない。
  - 合成 sysfs ツリーでの単体テストを `engine_v2/tests/test_loader.cu::test_cpu_topology()` に追加。
- `engine_v2/cpu_moe_avx2.cpp`
  - `DS41_PHYSICAL_CORE_PIN=1` のときだけ上記の選択結果を使う。既定は従来の
    `worker_index % 48` を維持し、既定挙動を変えない。
  - スレッド数の探索は行わない（R4）。48 / 40 / 24 の再試行禁止を遵守。
  - アンロール段数の調整は行わない（R6・R14）。

## 経路 A（計算律速）の予定：実装していない

1. 複数行同時処理で q8b ロードを行間再利用する。
2. IQ1_S の delta 項を bsums でスカラ化し内側ループから除去する。
3. `_MM_HINT_T0` プリフェッチは 2〜3 候補を比較して採用値を記録する。

T3 が計算律速と判定されるまで実装しない。ビルド検証なしで計算経路を変更するリスクを避ける。

## 経路 B（メモリ律速）の予定：実装していない

1. 匿名 hugepage へのコピー（`MAP_ANONYMOUS` + `madvise(MADV_HUGEPAGE)`）。
   コピー中に `MemAvailable ≥ 16 GiB`（S3）を監視し、下回る見込みなら中止。
2. NUMA ノードごとの `mbind` 行範囲割当。
3. 各スレッドが自ノードの行を担当するスケジュール。

## 物理コア対応表（実機計測値）

取得コマンド（読み取りのみ、2026-12-03 実行）：

```bash
for c in /sys/devices/system/cpu/cpu*/topology; do
  printf '%s ' "$c"; cat "$c/core_id" "$c/physical_package_id" "$c/thread_siblings_list"
done
```

実機（2026-12-03 実測、1 package × 4 NUMA ノード、48 論理 CPU = 24 物理コア × 2 SMT）：

| 物理コア | NUMA ノード | 論理 CPU（兄弟ペア） |
|---|---|---|
| 0 | node0 | cpu0 / cpu24 |
| 1 | node0 | cpu1 / cpu25 |
| 2 | node0 | cpu2 / cpu26 |
| 4 | node0 | cpu3 / cpu27 |
| 5 | node0 | cpu4 / cpu28 |
| 6 | node0 | cpu5 / cpu29 |
| 8 | node1 | cpu6 / cpu30 |
| 9 | node1 | cpu7 / cpu31 |
| 10 | node1 | cpu8 / cpu32 |
| 12 | node1 | cpu9 / cpu33 |
| 13 | node1 | cpu10 / cpu34 |
| 14 | node1 | cpu11 / cpu35 |
| 16 | node2 | cpu12 / cpu36 |
| 17 | node2 | cpu13 / cpu37 |
| 18 | node2 | cpu14 / cpu38 |
| 20 | node2 | cpu15 / cpu39 |
| 21 | node2 | cpu16 / cpu40 |
| 22 | node2 | cpu17 / cpu41 |
| 24 | node3 | cpu18 / cpu42 |
| 25 | node3 | cpu19 / cpu43 |
| 26 | node3 | cpu20 / cpu44 |
| 28 | node3 | cpu21 / cpu45 |
| 29 | node3 | cpu22 / cpu46 |
| 30 | node3 | cpu23 / cpu47 |

- `select_physical_cpus(topo, 32)` の結果: cpu0〜cpu23（**24 個のみ** — 物理コアが 24 個しか存在しない）。
- `--unit` 単体テスト（合成 sysfs ツリー）: `build_v2/v2-test-loader --unit` → `v2-test-loader cpu topology PASS` / `v2-test-loader unit PASS`。

## 実機計測（control → candidate → control）

| 区間 | ms/tok（中央値、8 サンプル） |
|---|---|
| control 前（`DS41_PHYSICAL_CORE_PIN` 不設定） | **49.926 ms/tok** |
| candidate（`DS41_PHYSICAL_CORE_PIN=1`） | **78.518 ms/tok**（+57.3%） |
| control 後（`DS41_PHYSICAL_CORE_PIN` 不設定） | **49.517 ms/tok** |

- 前後 control 中央値の差: |49.926 − 49.517| / 49.926 = **0.82%**（±2%以内、採否判定の前提成立）。
- candidate は control 前比 **+57.3%**（78.518 vs 49.926）と大幅に悪化。品質不変どころか性能で大きく負けているので**採否 = 不採用**（`DS41_PHYSICAL_CORE_PIN=1` は既定の `% 48` を維持）。
- 計測条件: `V2_BENCH_MODE=hyb1`（nt=1、V2_CPU_TIMING=1、発行 `logs/t6_run_*.log`）、8 サンプル中央値。全 24 サンプル実測値は `/tmp/opencode/t6_runs.tsv`。

### 観測メモ（candidate が悪化した理由の推測）

- 物理コアが 24 個しか存在しない（24 物理コア × 2 SMT = 48 論理 CPU）。
- `select_physical_cpus(topo, 32)` は 32 個ではなく 24 個を返す（物理コア 24 で頭打ち）。
- `worker_index % 24` により worker 24〜31 は cpu0〜7 に再割当され、cpu0〜7 のみ 2 スレッド複数に同一先頭スレッドに振られる。
- 現行 `% 48` は worker 0〜31 が cpu0〜31 に割当され、cpu24〜31 は SMT 兄弟として cpu0〜7 と対を成すため、SMT 兄弟ペアを2 スレッドで効率的に使う。物理コア化はこの利点を捨てる。
- これは実測結果として結論づける（推測ではなく実測差 ±57%）。

採否: **不採用**。`% 48` 既定を維持（`DS41_PHYSICAL_CORE_PIN` は既定不使用）。

### distractor 観察

- 32 worker に対し 24 物理コアのため `worker_index % 24` で worker 24〜31 は cpu0〜7 に再割当される。
- 現行 `% 48` は論理 CPU 固定で SMT 兄弟を同時に使用し得る（cpuX と cpuX+24 が同一コア）。
- `V2_CPU_THREADS` 既定は 32（変更なし、R4 遵守）。
