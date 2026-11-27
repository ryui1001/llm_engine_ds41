# Phase 0: 実機計測・環境診断 実装計画

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** DeepSeek-V4.1-Flash (UD-IQ1_M) 専用推論エンジンの開発に先立ち、対象マシンの GPU トポロジ、NVLink/PCIe P2P 帯域、CPU/RAM 帯域、SSD 性能、CUDA/コンパイラ環境を詳細に診断・実測し、`docs/hardware_profile.md` に集約する。

**Architecture:** 
1. Git リポジトリとプロジェクト基本構成を初期化。
2. OS・CPU・RAM・コンパイラ・CUDA環境を調査。
3. `nvidia-smi` および `nvidia-smi topo -m` で GPU インデックスと NVLink トポロジを取得。
4. C++ CUDA 生 API（`cudaMemcpyPeerAsync`）による P2P ベンチマーク（`p2p_bench.cu`）をコンパイル・実行し、NVLink 帯域（片道 50+ GB/s、双方向 95+ GB/s）および PCIe 帯域を精密計測。
5. CPU メモリ帯域および SSD ランダム/シーケンシャルリード性能を実測。
6. 計測結果を分析・統合して `docs/hardware_profile.md` を作成し、Phase 1（ベースライン構築 & 品質ハーネス作成）の具体的手順を提示する。

**Tech Stack:** C++ / CUDA Runtime API (`sm_86`), Bash, GCC/G++, NVIDIA Driver / NVCC (`cu13`), Linux (`numactl`, `lscpu`, `dd` / `fio`)

**Spec:** `GEMINI.md` (Phase 0: 実機計測・環境診断)

## Global Constraints
- 回答、実装計画、タスクリスト、ベンチマーク記録はすべて **日本語** で記述すること。
- ストレージは SSD 1 TB のため、大容量ファイル生成前に必ず空き容量を確認し、破壊的削除はユーザーに確認すること。
- すべての最適化ステップは Git コミット単位で再現可能にし、計測結果を `benchmarks/log.md` に記録すること。
- モデルファイルのダウンロードやビルドは Phase 0 では開始しないこと。

## Review Focus
1. **NVLink P2P 通信可否と帯域**: RTX A6000 同士で `P2P=YES`、片道 50〜53 GB/s、双方向 95〜105 GB/s が出ているか（IOMMU/ACS によるブロックがないか）。
2. **GPU インデックスの同定**: どの GPU 番号（0, 1, 2）が A6000（NVLink ペア）であり、どれが RTX 3090（PCIe 接続）であるかを確定すること。
3. **NVCC / CUDA ツールチェーンの確実な動作**: システム環境における `nvcc` の配置とコンパイル・リンクの正常性。
4. **SSD 空き容量とランダムリード性能**: モデル本体（139.8 GB）＋Engram（110.6 GB）の配置・オンデマンド読み込みに耐えうる空き容量と I/O 速度の確保。
5. **CPU / RAM 帯域**: EPYC 7402P 8ch DDR4 のメモリ帯域と NUMA トポロジの把握。

---

### Task 1: プロジェクト基本構成・Git リポジトリ・ベンチマークログの初期化

**Files:**
- Create: `.gitignore`
- Create: `benchmarks/log.md`
- Create: `docs/.gitkeep`
- Create: `scripts/.gitkeep`

**Interfaces:**
- Consumes: None
- Produces: Git リポジトリ初期状態、記録用ログフォーマット

- [ ] **Step 1: Git リポジトリの初期化と `.gitignore` の作成**

```bash
git init
```
`.gitignore` にはビルド生成物（`*.o`, `p2p_bench`, バイナリ）、キャッシュ、一時ファイルを含める。

- [ ] **Step 2: ベンチマークログ `benchmarks/log.md` の作成**

`benchmarks/log.md` に初期ヘッダーと Phase 0 記録用テーブルを定義。

- [ ] **Step 3: 初期コミットの作成**

```bash
git add .gitignore benchmarks/log.md docs/ scripts/
git commit -m "chore: initialize repository and benchmark log structure"
```

---

### Task 2: システム基本情報・CPU/RAM・コンパイラ環境の診断

**Files:**
- Create: `scripts/diag_system.sh`
- Test: コマンド実行結果の確認

**Interfaces:**
- Consumes: システムコマンド (`lscpu`, `uname`, `free`, `numactl`, `gcc`, `nvcc` 等)
- Produces: システム構成情報（OS, Kernel, CPU, NUMA, RAM, NVCC パス）

- [ ] **Step 1: 環境診断スクリプト `scripts/diag_system.sh` の作成**

以下の情報を収集・フォーマット出力するスクリプトを作成：
- OS バージョン、Kernel バージョン (`uname -a`, `/etc/os-release`)
- CPU 型番、ソケット数、コア数、スレッド数、キャッシュ構成 (`lscpu`)
- NUMA ノード構成および各ノードのメモリ配置 (`numactl -H`)
- システム RAM 容量および空き容量 (`free -h`)
- ディスク容量およびマウントポイントの空き容量 (`df -h .`)
- GCC / G++ バージョン (`gcc --version`, `g++ --version`)
- NVCC のパスとバージョン（`cu13` ツールチェーンのパスを含む）
- Make / CMake / Python / uv のバージョン

- [ ] **Step 2: 診断スクリプトの実行と出力確認**

```bash
bash scripts/diag_system.sh
```
期待値: すべての情報が正常に標準出力されること。

- [ ] **Step 3: コミット**

```bash
git add scripts/diag_system.sh
git commit -m "feat(phase0): add system diagnostic script"
```

---

### Task 3: GPU トポロジと NVLink 接続状態の診断

**Files:**
- Create: `scripts/diag_gpu_topo.sh`
- Test: コマンド実行結果の確認

**Interfaces:**
- Consumes: `nvidia-smi`
- Produces: GPU 一覧、各 GPU の PCIe アドレス、VRAM 容量、ドライババージョン、相互トポロジマトリクス

- [ ] **Step 1: GPU トポロジ診断スクリプト `scripts/diag_gpu_topo.sh` の作成**

スクリプト内容:
- `nvidia-smi` のサマリ出力（ドライババージョン、CUDA バージョン、GPU モデル、VRAM）
- `nvidia-smi --query-gpu=index,name,pci.bus_id,memory.total --format=csv`
- `nvidia-smi topo -m`（NVLink / PCIe 接続関係）
- `nvidia-smi topo -p2p r` および `nvidia-smi topo -p2p w`（ドライバ視点での P2P 可否）

- [ ] **Step 2: スクリプトの実行と NVLink トポロジの確認**

```bash
bash scripts/diag_gpu_topo.sh
```
期待値:
- GPU 0 と GPU 1 が RTX A6000 で `NV4` 接続されていること。
- GPU 2 が RTX 3090 で PCIe 経由（SYS/NODE）となっていること。

- [ ] **Step 3: コミット**

```bash
git add scripts/diag_gpu_topo.sh
git commit -m "feat(phase0): add GPU topology diagnostic script"
```

---

### Task 4: CUDA P2P 帯域ベンチマーク（`p2p_bench.cu`）の実装と計測

**Files:**
- Create: `scripts/p2p_bench.cu`
- Test: `scripts/p2p_bench` バイナリの実行

**Interfaces:**
- Consumes: CUDA Runtime API (`cudaMemcpyPeerAsync`, `cudaDeviceCanAccessPeer`, `cudaEvent*`)
- Produces: 全GPUペアの P2P アクセス可否、片道帯域 (GB/s)、双方向同時帯域 (GB/s)

- [ ] **Step 1: `scripts/p2p_bench.cu` の配置**

ユーザー提示の `p2p_bench.cu` ソースコードを `scripts/p2p_bench.cu` に保存。

- [ ] **Step 2: コンパイルスクリプトの作成とビルド**

システム内の `nvcc`（`cu13` ツールチェーン）を使用してビルド：
```bash
/home/inui/デスクトップ/interests/local_llm/reports/rans-hllc-runtime-20261108/llama-toolchain/lib/python3.12/site-packages/nvidia/cu13/bin/nvcc \
  -O3 -arch=sm_86 scripts/p2p_bench.cu -o scripts/p2p_bench
```
期待値: エラーなく `scripts/p2p_bench` が生成されること。

- [ ] **Step 3: P2P 帯域ベンチマークの実行と判定ライン検証**

```bash
./scripts/p2p_bench
```
判定ライン:
- A6000 同士（GPU 0 ↔ GPU 1）:
  - `P2P=YES`
  - 片道帯域: 50〜53 GB/s
  - 双方向帯域: 95〜105 GB/s 前後
- A6000 ↔ RTX 3090:
  - PCIe 4.0 経由で片道 20〜26 GB/s、P2P=NO の場合でもホスト経由の挙動を確認

- [ ] **Step 4: コミット（バイナリは含めずソースのみ）**

```bash
git add scripts/p2p_bench.cu
git commit -m "feat(phase0): add CUDA P2P bandwidth benchmark script"
```

---

### Task 5: CPU メモリ帯域および SSD ストレージ性能の計測

**Files:**
- Create: `scripts/bench_mem_io.sh`
- Test: メモリ読み書き帯域、SSD シーケンシャル/ランダムリード帯域の取得

**Interfaces:**
- Consumes: `dd`, Python/NumPy, `numactl`, システム I/O
- Produces: CPU メモリ帯域（GB/s）、SSD シーケンシャル読込帯域（GB/s）、SSD ランダム読込性能（MB/s / IOPS）

- [ ] **Step 1: メモリおよびストレージベンチマークスクリプト `scripts/bench_mem_io.sh` の作成**

- EPYC 7402P 8ch DDR4 のメモリ帯域計測（Python / C による大容量配列の連続メモリアクセス計測）
- SSD 1 TB の性能計測:
  - キャッシュを介さないダイレクト I/O または同期 I/O によるシーケンシャルリード
  - 4KB / 64KB ランダムリードの計測（Tier-4 Engram テーブルのオンデマンドアクセス指標）
  - ※空き容量を圧迫しないよう、一時テストファイル（1〜2 GB程度）を使用し、計測完了後に即座に自動削除する。

- [ ] **Step 2: スクリプトの実行と計測値の確認**

```bash
bash scripts/bench_mem_io.sh
```
期待値: メモリ帯域および SSD 読込速度が正常に算出され、一時ファイルが消去されていること。

- [ ] **Step 3: コミット**

```bash
git add scripts/bench_mem_io.sh
git commit -m "feat(phase0): add RAM and SSD benchmark script"
```

---

### Task 6: `docs/hardware_profile.md` の作成と Phase 1 手順の整理

**Files:**
- Create: `docs/hardware_profile.md`
- Modify: `benchmarks/log.md`

**Interfaces:**
- Consumes: Task 1〜5 の全計測結果
- Produces: ハードウェアプロファイル仕様書、Phase 1 実行ロードマップ

- [ ] **Step 1: `docs/hardware_profile.md` の執筆**

以下の項目を整理して詳細に記述：
1. **ハードウェア構成要約**: CPU (EPYC 7402P), RAM (128GB), GPU 0 (A6000 48GB), GPU 1 (A6000 48GB), GPU 2 (RTX 3090 24GB), SSD (1TB)
2. **GPU & NVLink 診断結果**:
   - `nvidia-smi topo -m` マトリクス
   - `p2p_bench` による実測帯域（片道・双方向）
   - NVLink 接続の正常性判定（50+ GB/s片道、100 GB/s双方向の充足確認）
3. **ホストシステム & メモリ診断結果**:
   - NUMA トポロジと CPU メモリ実効帯域
   - 空き RAM 容量（約 120+ GB の確認）
4. **ストレージ診断結果**:
   - 現在の SSD 空き容量（1TB 中の残量確認）
   - シーケンシャルおよびランダムリード帯域（Engram 110.6 GB 読み込みへの影響度）
5. **ソフトウェア環境**:
   - Linux Kernel, NVIDIA Driver, CUDA / NVCC バージョン, GCC/G++
   - 推論エンジンビルドに必要な環境変数・パス設定の整理
6. **アーキテクチャ設計への示唆**:
   - Tier-1 (A6000×2 TP=2 / EP=2) の通信コスト試算
   - Tier-2 (RTX 3090) へのドラフター (DSpark) 常駐と PCIe 隠れ層転送の適合性
   - Tier-3 (EPYC + RAM) および Tier-4 (SSD) のオフロード戦略
7. **Phase 1 へのロードマップ提案**:
   - Phase 1（ベースライン構築 & 品質ハーネス作成）の具体的手順

- [ ] **Step 2: `benchmarks/log.md` への記録**

Phase 0 の実測値を初期ベースラインとして記録。

- [ ] **Step 3: コミット**

```bash
git add docs/hardware_profile.md benchmarks/log.md
git commit -m "docs(phase0): add comprehensive hardware profile and benchmark log"
```
