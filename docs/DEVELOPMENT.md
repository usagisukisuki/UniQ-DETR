# Development

## Records

開発中の M-OWODB Task 1 の記録です。推論設定を選ぶための半分割の report 側の値なので、`docs/RESULTS.md` の値（テスト全体）とは直接比べられません。推論はすべて topk のみです。詳細は `analysis/G4_PLAN.md` にあります。

| 日付 | 段階 | 変更点 | Known AP50 | U-Recall |
|---|---|---|---:|---:|
| 2026-10-28 | 案 G3 | 1 対 1 ヘッド r ＋ OW-DETR の疑似ラベル（300 クエリ） | 62.61 | 23.92 |
| 2026-11-02 | G4-1 | 疑似ラベルを学習初期の自分自身を教師にしたものに置き換え | 62.17 | 25.99 |
| 2026-11-04 | G4-4 | 600 クエリで学習 | 62.87 | 27.24 |
| 2026-11-05 | G4-4（推論の改良） | 900 クエリで推論、未知スコアに箱の面積の項を追加 | 63.53 | 28.69 |
| 2026-11-06 | G4-6 | r も疑似ラベルの箱で学習、未知スコアの r の指数を 0.5 → 1、900 クエリで推論 | 63.78 | 29.63 |
| 2026-11-08 | G4-8 | エンコーダの提案も疑似ラベルの箱で学習、推論は学習と同じ 600 クエリ（w 12） | 64.16 | 30.76 |
| 2026-11-19 | **UniQ-DETR**（G4-16） | 未知スコアの重み w を学習で決める（12.5、未知物体の正解は使わない） | 63.64 | 30.69 |

## Configs

`configs/uniq_detr.yml`（推論）
→ `g4_16.yml`（w を学習）
→ `g4_8.yml`（エンコーダも疑似ラベルで学習）
→ `g4_6.yml`（r も疑似ラベルで学習）
→ `g4_4.yml`（600 クエリ）
→ `g4_1.yml`（疑似ラベル）
→ `m0_primary_owdetr.yml`（r、unknown クラス）
→ `m0_owdetr.yml` → … → `include/rtdetrv2_r50_ow.yml`

| 段階 | 設定 | 内容 |
|---|---|---|
| M₀ | `configs/f1_quality_50ep.yml` | o・u・q のヘッド |
| 案 G | `configs/m0_primary.yml` | + 1 対 1 ヘッド r |
| 案 G3 | `configs/m0_primary_owdetr.yml` | + unknown クラスと OW-DETR の学習信号 |
| G4-1 | `configs/g4_1.yml` | 疑似ラベルを、学習初期の自分自身を教師にしたものに置き換え |
| G4-4 | `configs/g4_4.yml` | 600 クエリで学習 |
| G4-6 | `configs/g4_6.yml` | + r も疑似ラベルの箱で学習 |
| G4-8 | `configs/g4_8.yml` | + エンコーダの提案も疑似ラベルの箱で学習 |
| G4-16 | `configs/g4_16.yml` | + 未知スコアの重み w を学習（UniQ-DETR の学習設定） |
| **UniQ-DETR** | `configs/uniq_detr.yml` | G4-16 の重みを 600 クエリで推論、面積の項を含む未知スコア、学習した w |

## Project Structure

| パス | 中身 |
|---|---|
| `owod/zoo/ow_decoder.py` | デコーダとヘッド（o・u・q・r）、学習する log w（`unk_log_w`）、疑似ラベルの DN 除外 |
| `owod/zoo/ow_criterion.py` | 損失（`loss_primary` = r、`_ext_pseudo` = 疑似ラベルの割り当て、`enc_pseudo` = エンコーダへの疑似ラベル、`loss_unk_w` = w） |
| `owod/zoo/ow_postprocessor.py` | 推論のスコア（`unk_score: learned_qr`、`unk_r_gamma`、`unk_q_exp`、`unk_area_exp`、`learned_unk_weight`）と topk |
| `owod/eval/owod_eval.py` | 評価器。PROB の `open_world_eval.py` の移植で、PROB 公式重みで論文値を再現済み（`docs/EVAL_VALIDATION.md`） |
| `tools/` | 学習、疑似ラベル作成（`make_pseudo_unk.py`）、推論設定の掃引（`sweep_pp.py`）、分析（`diag_unk_*.py`）、速度（`bench_fps.py`） |
| `configs/baselines/` | 比較手法の RT-DETRv2 への移植（OW-DETR、CAT、RandBox、OrthogonalDet）。PROB は `configs/b_prob_rt.yml` |
| `analysis/`（リポジトリには含めていません） | 最新の実験の記録。`G4_PLAN.md` は UniQ-DETR に至る経緯と全結果、`G3_SUMMARY.md` は前段のまとめ |
| `docs/` | 手法・結果・開発の説明（`METHODS.md`、`RESULTS.md`、`DATA.md`、`BASELINES_SETUP.md`、`DEVELOPMENT.md`、`UNIQ_DETR.md`）と、それ以前の記録（実装メモ、比較手法の移植、評価器の検証） |
| `assets/` | README に載せる図（ロゴ、検出例、グラフ） |

## TODO

- [ ] **Known AP50 の向上：** OrthogonalDet-RT の 65.13 にはまだ届いていません。閉集合でも 64.06 なので、検出器そのものを強くする必要があります。
- [ ] **A-OSE の増加：** G4-8 で A-OSE が 3,656 → 7,200 に増えました（report 側）。原因を調べています（`tools/diag_aose.py`）。
- [ ] **小さい未知物体：** エンコーダの全提案でも 57% しか覆えていません。エンコーダの箱の回帰が課題です（`tools/diag_small_cov.py`）。
- [x] **G4-6：** r の学習に疑似ラベルの箱も入れました（U-Recall 28.69 → 29.63）。
- [x] **疑似ラベルの更新・数：** 更新の模擬（`tools/sim_pseudo_update.py`）と、数を増やした学習（G4-7）では改善しませんでした（`analysis/G4_PLAN.md`）。
