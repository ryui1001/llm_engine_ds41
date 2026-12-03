# T6：律速別最適化と物理コア割当のノート

- 実施日：2026-12-03（Asia/Tokyo）
- 判定：部分対応（共通の物理コア割当のみ実装。経路 A / B の選択は T3 の実測待ち）

## 選択した経路

| 項目 | 値 |
|---|---|
| T3 の結論 | `<>`（実機検証待ち） |
| 選択経路（A / B） | `<>` |
| prefetch 距離（A の場合） | `<>` |
| NUMA 割当（B の場合） | `<>` |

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

## 物理コア対応表（実機側で記入）

| 論理 CPU | 物理コア | NUMA ノード |
|---|---|---|
| `<>` | `<>` | `<>` |

取得コマンド（読み取りのみ）：

```bash
for c in /sys/devices/system/cpu/cpu*[0-9]/topology; do
  printf '%s ' "$c"; cat "$c/core_id" "$c/physical_package_id" "$c/thread_siblings_list"
done
```
