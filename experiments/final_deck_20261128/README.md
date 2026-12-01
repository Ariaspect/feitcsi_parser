# experiments/final_deck_20261128

> **Superseded on 2026-11-30 by [`../final_deck_20261130/`](../final_deck_20261130/README.md)** for the verdict (the smallest P of
> four 40-s crops), the environment rows (the original calibration and seed-3 nets are back), the scenarios, the 30-s
> model, the delays, the board time and the deployment (the backend now runs the final model). Still the source for
> the PoC, E2E and dataset-count slides, the p9 / p10 figures and the lg scripts the new package builds on.

The code, models and results behind every number in the final presentation deck (Wi-Fi CSI 재실/부재 감지 최종 발표),
new-calibration version: https://docs.google.com/presentation/d/1RRFsmpjQCIEv6jbgyR-VsuI7N3mHECJTqaYpzPE6-Cw/edit
(text export of 2026-11-29). The other deck (1uurD6aNXSX13p1isQP3rNT6WxawAfTz4OQZ9dqfAv8E) differs only in the calibration
of the environment rows.

This is a reproduction package, not a deployment change. The web's Physics and Realtime tabs (`backend/tfm_phys*.py`,
`stream_phys.py`, `realtime_presence.py`) are unchanged: the 2026-11-12 seq13pw / seq15pwu nets, the five install empty
minutes, MAD shrunk halfway to the pool (w 0.5), 5-seed mean.

Files are verbatim copies from where they were run (lg `/home/lg_csi/ml_lab`, lg `/tmp`, two laptop session scratchpads), so
their absolute paths are the original ones. `MANIFEST.tsv` lists every file here with its origin, size and sha256 (all
checked equal to the origin on 2026-11-29), and the external inputs too large or too raw to commit (caches, nets of the
ablation, raw `.bin` captures are not listed one by one).
On 2026-12-01 five laptop scorers were edited to read this repo's files instead of the scratchpads, so they run from a
checkout: `laptop/prov/poc13.py` (also: the 80 MHz pass only, as its other inputs are not here), `poc_demo_segments.py`
(also: the final deck's rule, points from 17:06:25, 45.7 %), `p18_wrap.py`, `laptop/lp5/p18_counts.py`, `laptop/rtp/score5s.py`;
their MANIFEST rows give the edited size and sha256.

## Models in the deck

| Used for | Model | Training rooms | Calibration | Nets |
|---|---|---|---|---|
| Environment rows (작은 방, 큰 방, 가정집), 1 min | 13F seq13pw Transformer, **seed 3** | the other rooms (LOEO; env1, env2, env3, env3-1) | new: see below | `lg/nets/vaccal_inst_nets.pkl` (DD 60, rule `floor_in`; trained by `cy_vaccal_inst.py`) |
| Environment rows, 30 s | same on 31 tokens, **seed 1** | same | new | `lg/nets/deck_newcal_inst_nets30.pkl` (`N30`, rule `floor`; trained by `cy_deck_newcal_inst.py`) |
| Day 1, Day 2, Discussion 1-3, Limitation 1-3, demo, 1 min | 13F seq13pw, **seed 3** (`seq13pw_all12_s3_*`) | env1 + env2, 892 min (no 실생활룸 data) | old: install 5 min, w 0.5 (`backend/stream_phys.calibrate`) | `lg/nets/tfm_phys_all12_seq13pw.npz` (trained by `cy_all12.py`) |
| same, 30 s (p44, p45) | seed 1 | env1 + env2 | old | not saved; `cy_scn5s30_seed.py` retrains it in-process (deterministic, see `scn5s30_seed.out`) |
| p50 ablation | 18 configs × seeds 0-4 | LOEO | new and old, one per deck | lg `embed/ablation_deck.pkl` (external) |

New calibration (environment rows only), z = (x − med) / sd on the 7 calibrated channels (s025, s2, g15_res, sT, u_g15v,
pk_w, bs_w):
- Training rooms: per channel, the room's minutes at or below its 10 % quantile of the per-minute level, over all the room's
  training minutes including its install minutes; med and MAD from those minutes, no shrink.
- Room being judged: the 5 lowest motion-rank minutes among those with below-median breathing rank (`cy_featpick.pick`,
  "motion+breath"), picked without labels from its scored minutes plus its 5 install minutes (candidates only, never
  scored); med from them, sd = the training rooms' pooled MAD (w 0). Each picked minute is judged with the other four.

## Slide → source

`lg:` = lg host, `S/` = `lg/scripts/`, `R/` = `lg/results/`, `rtp/` = `laptop/rtp/`. Accuracy is rounded half up.

| Slide | Numbers | Script | Output (in this package) | Check on 2026-11-29 |
|---|---|---|---|---|
| p2, p19, p20 Ours, p27, p28, p34, p44, p45, p47, p48 (environment rows) | 1 min env1 100 / 81.9 / 89.1, env2 98.6 / 97.6 / 98.1, env3 99.0 / 88.1 / 92.5, env1-3 99.2 / 88.5 / 93.3 (746/800), spread 9.0 %p; 30 s 100 / 76.3 / 85.7, 97.6 / 78.4 / 88.7, 100 / 83.1 / 89.8, 99.0 / 79.3 / 88.1 | `S/cy_deck_newcal_pool.py` | `R/deck_newcal_pool_rows.csv` | re-run on lg with the output redirected: byte-identical; `laptop/newcal/review_deck.py` (via `laptop/prov/review_wrap.py`) passes on the deck text |
| p11 | 파라미터 약 3.7천 개 (3,665), 61 × 16, 2 heads, FFN 16 → 32 → 16 | — | seed-3 net in `lg/nets/vaccal_inst_nets.pkl` | counted |
| p40 | pooled condition accuracy (env1-3 rows + Day 1 / Day 2 windows, a 5-s window = 1/12 min) | `laptop/newcal/bylabel_newcal.py` with `ROWS=deck_newcal_pool_rows.csv` (the default first-pass rows give wrong values) | printed | recomputed, exact |
| p41-43 | per-room condition accuracy | same run | printed | exact |
| p20 PoC, p49 thresholds | env1 43.8 / 35.6 / 38.9, env2 69.0 / 42.4 / 56.7, env3 60.0 / 36.9 / 46.0, mean 58.9 / 38.0 / 47.3; 37 / 26 / 37 dB | `laptop/poc/score_loeo.py` (80 MHz) on `poc_tstar80.py` outputs | `laptop/poc/poc_loeo_table.csv` (4-room total only); env1-3 row via `laptop/prov/poc13.py` | exact |
| p22 Day 1 accuracy | 94.5, 100, 98.6, 96.4, 100, 97.9, 96.7, 97.9; 97.2 | `S/cy_scn5s_seed.py`, then `rtp/seed_score.py p_s3` | `R/scn5s_seed_C.csv` | exact |
| p23 Day 2 | 100, 100, 98.1, 99.4, 100, 45.1, 100; 90.6 | `rtp/all_replay.py` (windows), `rtp/seed_replay.py`, `rtp/seed_score.py p_s3` | `rtp/seed_replay.csv` | exact |
| p24 Discussion 1 | -, 100, 95.8 | `S/cy_scn5s_seed.py`, `rtp/seed_score.py` | `R/scn5s_seed_B.csv` | exact |
| p25, p26, p29, p30 | lying side 100; ceiling fan empty 97.9; lying ceiling 62.5; ceiling fan + still 60.4 (and their minutes) | `rtp/seed_score.py p_s3` | `rtp/seed_replay.csv` | exact |
| p31 Limitation 3 | 100, 91.7, 0.0 | `S/cy_scn5s_seed.py`, `rtp/seed_score.py` | `R/scn5s_seed_A.csv` | exact |
| p36 demo, Ours | 88.9, 100, 100, 100, 100, 93.1; 95.9 | `rtp/seed_score.py p_s3` (also `rtp/demo_replay_s3.py`) | `rtp/seed_replay.csv`, `rtp/demo_replay_s3.csv` | exact |
| p36 demo, PoC | 100, 75.0, 22.2, 77.8, 100, 0.0; 48.5 (21 dB) | was an unsaved inline run; recreated as `laptop/prov/poc_demo_segments.py` on `rtp/poc_demo_t21_80.json` (`rtp/poc_replay80.py demo.bin 21`); 21 dB from `rtp/poc_stat_series.csv.gz` | printed | recreation exact |
| p44, p45 Day 1 / Day 2 at 30 s | Day 1 82.3 / 70.3 / 76.6, Day 2 98.4 / 71.8 / 84.4 | `S/cy_scn5s30_seed.py`, then `laptop/prov/s30.py` (column `p_s1`) | `R/scn5s30_seed_{C,D}.csv` | exact |
| p47, p48 E2E environment rows | 100 / 70.0 / 81.9, 93.8 / 88.0 / 91.1, 100 / 85.6 / 91.3; 97.5 / 80.7 / 88.1 | `lg/e2e/xt_loeo.py` (nets from `lg/e2e/xt_fit.py`; code `lg/e2e/e2e.py`, `configs.py`, the rest as `experiments/e2e`) | `R/e2e_loeo_sbo.B.lfhftl.st16.att.noaug.xt.csv` | recomputed, exact |
| p47, p48 E2E Day 1 / Day 2 | 52.8 / 94.0 / 72.4; 100 / 69.5 / 83.4 | `rtp/e2e_5s_xt.py` (bundle converted from the lg `.pt` weights; lg backup `data/final_deck_20261128/e2e_xt_bundle`) | `rtp/e2e5s_xt_{C,D}.csv` | exact via `rtp/score5s.py` |
| p50 ablation | 21 rows, Δ, * (session sign-flip test) | `S/cy_ablation_deck.py`, `S/cy_ablation_deck_table.py` | `R/ablation_deck_table.csv` (stars from here), `R/ablation_deck.csv`, `R/ablation_deck.out` | stored outputs only (not retrained) |
| p12, p27 board time | 60 s 1.88 s, 30 s 0.63 s (one core) | `laptop/opt/bench_2core.py` via `laptop/opt/run_board.sh`; `S/bench_dlag_board.py` via `S/run_dlag_board.sh` (also `S/bench_phys30_board.py`: 1.891 / 0.624) | `laptop/opt/board_2core.txt`, `board_final_2proc.txt`; `R/cy_dlag_board_timing.{json,log}`, `R/cy_phys30_board_timing.log` | logs |
| p12, p27, p28 delays | entry ≤ 5 s; exit ~60 s (1 min model) / ~45 s (30 s model) | inline; from `rtp/seed_replay.csv` (p_s3) and `rtp/cy_demo30_all.csv` (s1, `S/cy_demo30_all.py`) | — | demo exit 17:11:40: 65 s and 45 s |
| p18 | 340 / 552 / 275 / 157 / 90 min; KPI#1 613, KPI#2 801 by condition | `laptop/lp5/p18_counts.py` (`laptop/prov/p18_wrap.py` runs it without writing) | `laptop/lp5/p18_counts.csv` | exact |
| p37-39 | per-room dataset tables | typed in (`laptop/lp5/p36_counts.py` holds env1 and env3) | — | agree with `data/gt_tables.csv` (env1, env2) and `data/ml_heads_train.csv` (env3) |
| p49 | 892 min = env1 340 + env2 552 | — | `R/all12_seq13pw.out` | — |

Deck-editing scripts (they produce no numbers): `laptop/newcal/gen_*.py`, `gen_sync.py`, `deck_diff_fin.py`; figures:
`fig_p9_calib_new.py` (p9), `tfm_pipeline_fig_v6.py` (p10).

## Re-running

- lg: `/home/lg_csi/feitcsi_parser-ml/.venv/bin/python`, `OMP_NUM_THREADS=1`, run from `/home/lg_csi/ml_lab/scripts` with the
  scripts in place. The whole lg chain imports `/tmp/cy_*.py` (copies in `lg/tmp/`) and, through cy_short_eval → cy_znorm →
  cy_calib4 / cy_curve_eval, loads `/tmp/cy_brsep.pkl` and `/tmp/cy_curve.pkl` at import; backups of the two in lg
  `/home/lg_csi/ml_lab/data/final_deck_20261128/lg_tmp/`. Restore them to `/tmp` if lg's `/tmp` was cleared.
- Laptop scorers (`rtp/`, `laptop/newcal/`, `laptop/poc/`): the repo `.venv`, `TZ=Asia/Seoul` (they use `time.mktime`).
  Importing `rtp/score5s.py` runs its whole report, so all `scn5s*`, `scn5s30*`, `e2e5s*` and `all_replay2.csv` must sit
  beside it. The PoC replays need the numpy 1.26.4 board venv.
- `rtp/poc_stat_series.csv.gz` and `rtp/status_1546.json.gz` are gzipped here; the scripts read them unzipped.

## Caveats

- The new calibration was chosen after seeing the LOEO results.
- env3 and env3-1 are the same room (가정집); their folds train on each other.
- The environment rows and the scenarios use different nets and calibrations (table above). With the floor-in nets
  Day 1 would be 73.3 %.
- The 30 s model was not validated separately from the 1 min choices.
- The env1 reference minutes hold one robot-vacuum minute.
- p22's 분 column was typed in before 11-25; three rows differ from the interval lengths (13 vs 12, 15 vs 16, 5 vs 4).
- Recomputed from stored outputs, not retrained end to end: the ablation rows, the 30 s old-model nets.
