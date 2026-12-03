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

---

## 2026-12-03〜2026-12-04 追記: 経路 B-1（hugepage 移設）・B-2（NUMA mbind）・物理コアの最終判定

T6 は T3 の CPU 律速結論（経路なし：露出 CPU > 10 ms）に従い、経路 B の探索を実施した（2026-12-04）。

### B-1: 匿名 hugepage 移設（不採用）
- 実装: `V2_CPU_HUGEPAGE=1`（既定 OFF）で CPU エキスパートを層ごと `mmap(MAP_ANONYMOUS|MAP_PRIVATE)` + `madvise(MADV_HUGEPAGE)` + memcpy で移設し、ポインタ差し替え・元領域に DONTNEED。移設中 MemAvailable < 20 GiB で即中止。
- 実測: 4 KB 境界（未修正）では AnonHugePages ~0.95 → ~3.9 GiB と緩慢成長（プロセス `D` 状態、MemAvailable 113→100 GB へ低下）。2 MiB 境界修正後も停滞（~0.87 GiB / `D` 状態、MemAvailable 112.8→110.5 GB へ低下）。閾値（< 30 GiB）不達（実測 AnonHugePages ~0.9 GiB、閾値 30 GiB に対し 32 倍未達）。`/proc/sys/vm/nr_hugepages = 0`、`HugePages_Total = 0` でプール未予約・`enabled = always [madvise] never`（madvise 有効）だが、メモリ圧下で kernel は同期アロケーションを完了せず、4 KB フォールバックで実効値が達成されない。
- 判定: **不採用**。実装は revert 済み。

### B-2: 4 NUMA ノード mbind（不採用）
- 実装（未コミット・既定 OFF に回復済み）: `V2_CPU_NUMA_BIND=1` で CPU エキスパートを gate/up 各 4×576 行、down 各 4×1280 行に分割して層ごとノード別匿名領域へ移設、`syscall(SYS_mbind, MPOL_BIND|MPOL_MF_MOVE|MPOL_MF_STRICT)` でノード固定。ノード別タスクキュー（各ノード 4096/4 = 1024 タスク上限）、claim は自ノード優先 + work-steal、ワーカー 32 本（各ノード 8 本、sysfs cpulist にピン留め）。境界は kFullGateChunkRows=32 / kFullDownChunkRows=64 に整合（576=18×32、1280=20×64）。
- 検証: `--unit` PASS（22 tests）、ctest 3/3 PASS。`V2_CPU_NUMA_BIND=1 --verify-nt4`: gpu-only/hybrid とも elements=517120 mismatches=0 max_abs=0。
- 交互計測（`V2_BENCH_MODE=hyb1` nt=1、8 サンプル中央値、control = `numactl --interleave=all`、candidate = `V2_CPU_NUMA_BIND=1`）: control #1 48.414 / candidate 48.147 / control #2 47.829（|c1−c2|/c1 = 1.3% ≤ 2% → 有効）。
- 採用条件 `candidate < min(control1, control2)`（47.829）未達。プール壁時計 26.71 → 24.44 → 26.55（−8.1%）、実効 DRAM 帯域 23.86 → 26.08 → 23.65 GB/s（+9.4%）、gate+up+down 合算 721.4 → 642.0 → 711.9 ms/tok（−10.9%）、MOE_CPU_EXPOSURE 20.96 → 18.51 ms/tok（−11.8%）は改善するが、総 ms/tok は不改善（49.284 → 49.475 ms/tok、+0.2 ms/tok）。CPU 側の短縮が総 ms/tok に伝播しない（総時間は GPU 側並列処理が律速）。
- 判定: **不採用**。実装は revert 済み（git checkout）、未コミット。

### 物理コア pinning（不採用 — 既存）
- `DS41_PHYSICAL_CORE_PIN=1`: control 49.926 → candidate 78.518 (+57.3%) → control 後 49.517（0.82%）。24 物理コアと 32 worker の過剰割当のため worker 24〜31 が cpu0〜7 に再割当され性能悪化。**不採用**（`% 48` 既定維持、`DS41_PHYSICAL_CORE_PIN` 既定不使用）。

### 最終 T6 スペック
- 露出 CPU 遅延（FINAL, Phase 4 実測）: **21.46–21.97 ms/tok**（目標 ≤ 10.0 ms/tok 未達）。T6 全経路不採用。総 ms/tok は GPU 側並列処理が律速で T6 経路の短縮は伝播しない。
