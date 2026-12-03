# T2：DS41_RMS_F4 × DS41_FA_WARP の 2×2 確認表

- 判定：対応済みの可能性大：確認のみ
- 出典：`docs/m2e_worklog.md:14-15,42-43`、`docs/v2_log.md:819-820,116-122`
- 本 worktree では再計測していない。`<>` は未計測（推測値を書かない）。

## 既存記録の要約（引用）

| 出典 | 設定 | 記録された値 | 判定 |
|---|---|---|---|
| `docs/m2e_worklog.md:14` | DS41_FA_WARP=ON（単独） | KLD 0.0394 / PPL 2.84 | ガード超過・不採用確定・OFF 維持 |
| `docs/m2e_worklog.md:15` | DS41_RMS_F4=ON（単独） | KLD 0.03558 / PPL 2.830 / Top-1 60/64 | ガード超過・OFF 維持 |
| `docs/m2e_worklog.md:42` | DS41_RMS_F4=ON（正式） | KLD 0.04187 / PPL 2.955 | 不採用 |
| `docs/m2e_worklog.md:43` | DS41_FA_WARP=ON（正式） | KLD 0.0394 / PPL 2.84 | 不採用 |
| `docs/v2_log.md:116-122` | 両方 ON（0c8a2b0 で既定 ON） | HC 14.1→8.6 ms、FA 8.86→9.42 ms | 品質改善優先で採用（記録上の食い違いあり） |

## 4 セル表（再計測待ち）

> 補足（2026-12-03 再検証）: 既定 ON/ON 構成（C3）は本セッションの fresh build で評価した。品質ゲート passed=True、KLD 0.0274444（新参照）、CE-PPL 2.928722、Top-1 63/64、exact_ppl 3.078326、outside_top20 3 件 — 既存記録（m2f4_final）の candidat/厳密値と完全一致（logits_hash_all 一致）。ms/token と対 control 差は別実測が必要で、本表では再計測しない（R9/R10）。C0〜C2 は未計測のまま（推測値を書かない）。

| セル | RMS_F4 | FA_WARP | 中央値 ms/token | 対 control 差 | KLD | Top-1 | ガード可否 | 採否 | 理由 |
|---|---|---|---|---|---|---|---|---|---|
| C0 | OFF | OFF | `<>` | 基準 | `<>` | `<>` | ― | 基準 | ― |
| C1 | ON | OFF | `<>` | `<>` | 0.04187 / 0.03558（既存記録） | `<>` | 既定 OFF を維持できるか要確認 | 不採用（既存記録） | KLD / PPL がガード超過 |
| C2 | OFF | ON | `<>` | `<>` | 0.0394（既存記録） | `<>` | 既定 OFF を維持できるか要確認 | 不採用（既存記録） | KLD / PPL がガード超過 |
| C3 | ON | ON | `<>` | `<>` | `<>` | `<>` | `<>` | `<>` | `<>` |

## 確認時にやること

1. 各セルを `-DDS41_RMS_F4=<ON/OFF> -DDS41_FA_WARP=<ON/OFF>` で fresh build する。
2. eval JSON の `build_options` と `CMakeCache.txt` が一致することを `scripts/eval_harness_strict.py` で照合する（T1-5）。
3. control（C0）→ candidate → control の各 8 サンプル中央値と品質ハーネスで採否する。
4. `docs/v2_log.md:116-122` の「両方 ON 採用」と `docs/v2_log.md:819-820` の「不採用」の食い違いを、計測値で解消する。
5. R9・R10 に該当する単独版の再探索は行わない。
