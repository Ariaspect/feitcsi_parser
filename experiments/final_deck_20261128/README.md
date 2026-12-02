# experiments/final_deck_20261128

> **Superseded on 2026-11-30** by the final model, [`../final_window_swa_20261130/`](../final_window_swa_20261130/README.md)
> (whole 61-s window + SWA, seed 0, one P per window; deployed as `backend/tfm_deck.*`). The 11-28 deck's own models and
> numbers (the seed-3 floor-in nets of the "new calibration", the env1 + env2 seed-3 net of the scenarios, their 5-s rows,
> scorers, deck generators, ablation and board timing) were removed on 2026-12-02; they are in git history at `f6f885d`.
> What is left is listed below, each file with the reason it stays.

The 2026-11-28 package of the final presentation deck (new-calibration version, text export of 2026-11-29). It stays the
source of the final deck's numbers that did not change with the final model (the 25년도 LG PoC, the E2E model, the dataset
counts) and holds the lg modules the final model's training imports. Slide numbers below are the final deck's
(보정수정후, text of 2026-11-30 "수정 3"), as in `DELIVERABLES.md`.

Files are verbatim copies from where they ran (lg `/home/lg_csi/ml_lab`, lg `/tmp`, two laptop session scratchpads), so
their absolute paths are the original ones. The exceptions are five laptop scorers edited on 2026-12-01 to read this
repo's files: `laptop/prov/poc13.py` (also: the 80 MHz pass only, as its other inputs are not here), `poc_demo_segments.py`
(also: the final deck's rule, points from 17:06:25), `p18_wrap.py`, `laptop/lp5/p18_counts.py`, `laptop/rtp/score5s.py` (its
inputs from its folder); the two that read clock times read them as Korean time whatever the process's time zone.
`MANIFEST.tsv` lists every file here with its origin, size and sha256 (rows of the remaining files, 2026-12-02; the
unedited files were checked equal to their origin on 2026-11-29), and the external inputs of the remaining scripts that
are too large or too raw to commit.

## Slide → source

`R/` = `lg/results/`, `rtp/` = `laptop/rtp/`, `poc/` = `laptop/poc/`. Accuracy (KPI#1 / KPI#2 / all) is rounded half up.
Every check runs from a checkout (repo root, the repo `.venv`; the commands are in `DELIVERABLES.md` section 2).

| Slide | Numbers | Script | Output (in this package) | Check (2026-12-02) |
|---|---|---|---|---|
| p20 PoC, p49 thresholds | env1 43.8 / 35.6 / 38.9, env2 69.0 / 42.4 / 56.7, env3 60.0 / 36.9 / 46.0, mean 58.9 / 38.0 / 47.3; 37 / 26 / 37 dB | `poc/score_loeo.py` (80 MHz records only) on the `poc/poc_tstar80.py` outputs `poc/{poc,ref,extra}_tstar80.jsonl` (capture lists `stems.txt`, `ref_paths.txt`, `extra_stems.txt`); training rows `poc/train_rows.csv` (`poc/train_rows.py`: the captures `cy_all12_loeo` trains on) | `poc/poc_loeo_table.csv` (4-room total); the env1-3 row by `laptop/prov/poc13.py` | `laptop/prov/poc13.py`: exact |
| p36 demo, PoC | 100, 75.0, 22.2, 77.8, 100, 0.0; **45.7** (21 dB; points from 17:06:25: the first 5 windows, which still hold the person who left at 17:05:20, are not scored, as for Ours). Every point from 17:06:00: 48.5 (the 11-26 deck; the report's "넣어서 채점하면" figure) | `rtp/poc_replay80.py demo.bin 21` → `rtp/poc_demo_t21_80.json` (37 dB: `_t37_80`); clock offset `rtp/poc_off.json`; 21 dB = just above the demo's empty-minute peak in `rtp/poc_stat_series.csv.gz` (`rtp/poc_stat_series.py`) | printed | `laptop/prov/poc_demo_segments.py`: exact |
| p47, p48 E2E environment rows | 100 / 70.0 / 81.9, 93.8 / 88.0 / 91.1, 100 / 85.6 / 91.3; 97.5 / 80.7 / 88.1 | `lg/e2e/xt_loeo.py` on `R/loeo_testsets.csv` (nets from `lg/e2e/xt_fit.py`, log `lg/e2e/xt_fit.log`; the study's code is `../e2e/`) | `R/e2e_loeo_sbo.B.lfhftl.st16.att.noaug.xt.csv` | recomputed from the rows: exact |
| p47, p48 E2E Day 1 / Day 2 | 52.8 / 94.0 / 72.4; 100 / 69.5 / 83.4 | `rtp/e2e_5s_xt.py` (the scnC nets of `xt_fit.py` as a numpy bundle; lg backup `data/final_deck_20261128/e2e_xt_bundle`) | `rtp/e2e5s_xt_{A,B,C,D}.csv` | `rtp/score5s.py`, rows "E2E xt 61 s": exact |
| p18 | 340 / 552 / 275 / 157 / 90 min; KPI#1 613, KPI#2 801 by condition | `laptop/lp5/p18_counts.py` (reads `poc/train_rows.csv`, `R/loeo_testsets.csv`, `laptop/lp5/ml_heads_keys.csv`, `data/gt_tables.csv`) | `laptop/lp5/p18_counts.csv` | `laptop/prov/p18_wrap.py` (runs it without writing): exact |
| p37-39 | per-room dataset tables | typed in (`laptop/lp5/p36_counts.py`, the request that edited them, holds env1 and env3) | — | agree with `data/gt_tables.csv` (env1, env2) and `data/ml_heads_train.csv` (env3) |
| p49 | 892 min = env1 340 + env2 552 (the env1 + env2 training set) | `lg/scripts/cy_all12.py` | `R/all12_seq13pw.out` | — |

## The other files

| Path | Why it stays |
|---|---|
| `lg/scripts/` (26 modules), `lg/tmp/` (8) | the import closure of the final model's training: `../final_window_swa_20261130/lg/scripts/cy_v2_eval.py` imports `cy_short_eval`, `cy_all12_loeo`, `cy_env2data13`; `cy_final30.py` imports `cy_lowp5`, `cy_env2data13` and `../final_deck_20261130/lg/scripts/cy_deck_cropmin30.py` (→ `cy_scn5s30_seed`, `cy_vac_posthoc` → `cy_vaccal`); `cy_v2_ablation.py` imports `cy_ablation_deck` (its `CONFIGS` and `make_net` only); and what those import (`lg/tmp/` was lg's `/tmp`). `../final_window_swa_20261130/lg/reproduce/setup.sh` copies both folders. Their own `__main__` parts are the 11-28 runs and read lg files that are not in git |
| `R/scn5s30_seed_{A,B,C,D}.csv`, `rtp/cy_demo30_all.csv` | copied by `setup.sh`: the 11-28 30-s rows (seed 1 `p_s1`, demo `s1`) that `cy_deck_cropmin30.scenarios30` reads during the final 30 s training to assert the same window times and print its difference to |
| `R/loeo_testsets.csv` | the LOEO test sets (`cy_all12_loeo.test_sets`); read by the PoC, E2E and p18 scripts above |
| `rtp/status_1546.json.gz` | the 11-23 Realtime status (the live rows that give each stream's wall clock); read, unzipped, by `../final_window_swa_20261130/laptop/extract/*_extract_d.py` |
| `rtp/scn5s_{A,B,C}.csv`, `rtp/scn5s30_{A,B,C,D}.csv`, `rtp/all_replay2.csv`, `rtp/e2e5s_{A,B,C,D}.csv` | the other rows `rtp/score5s.py` prints next to "E2E xt 61 s": the 11-25 13F rows of the env1 + env2 nets (5-seed mean, 61 s and 30 s) and the earlier E2E bundle's rows (`e2e_5s_xt.py` without its bundle override). Superseded numbers, kept so that the scorer's table is unchanged |
| `laptop/newcal/fig_p9_calib_new.py`, `tfm_pipeline_fig_v6.py` | the scripts that drew the p9 (calibration before / after) and p10 (pipeline) figures of the 11-28 deck, which show its new calibration; kept in case the final deck still carries those figures (their data `calib_viz_new.csv` is not here) |

Removed on 2026-12-02 (git history at `f6f885d`): the environment-row nets and scripts of the new calibration (`lg/nets/`,
`cy_deck_newcal*.py`, `cy_vaccal_{demo,dual,inst,inst_pool,scn}.py`, `deck_newcal_*`, `vaccal_inst.out`), the scenario rows
of the seed-3 net and their scorers (`cy_scn5s.py`, `cy_scn5s_seed.py`, `scn5s_seed*`, `rtp/seed_*`, `rtp/all_replay.py`,
`rtp/demo_replay_s3.*`, `laptop/prov/s30.py`, `laptop/newcal/bylabel_newcal.py`), this deck's p50 ablation
(`ablation_deck*`), the board timing (`laptop/opt/`, `bench_dlag_board.py`, `bench_phys30_board.py`, `run_dlag_board.sh`,
`cy_*_board_timing*`), the deck-editing scripts (`laptop/newcal/gen_*.py`, `gen_sync.py`, `deck_diff_fin.py`,
`review_deck.py`, `laptop/prov/review_wrap.py`), the PoC variants the deck does not use (`poc/poc_tstar.py`: all records;
`rtp/poc_thr80_env12.py`, `cy_poc_thr.py`, `poc_fast.py`: an env1 + env2 demo threshold), `cy_demo30_all.py` (it wrote
`rtp/cy_demo30_all.csv`), `rtp/e2e_5s.py` (it wrote `rtp/e2e5s_{A,B,C,D}.csv`), the unreferenced `day2_gt_plan.csv` and
the logs of removed runs; `R/pick.csv` (the same file is `../final_window_swa_20261130/lg/inputs/data/env2data13/pick.csv`,
which the training reads) and `lg/e2e/e2e.py`, `lg/e2e/configs.py` (byte-identical to `../e2e/e2e.py`, `configs.py`,
which `xt_fit.py` and `xt_loeo.py` import).

## Re-running

- lg training: `../final_window_swa_20261130/lg/reproduce/setup.sh` puts `lg/scripts` and `lg/tmp` together with the other
  packages' scripts and the inputs (`cy_brsep.pkl`, `cy_curve.pkl`, which `cy_short_eval` → `cy_znorm` → `cy_calib4` /
  `cy_curve_eval` load at import, are in `../final_window_swa_20261130/lg/inputs/tmp/`); `run.sh` retrains the final
  models. By hand on lg: `/home/lg_csi/feitcsi_parser-ml/.venv/bin/python`, `OMP_NUM_THREADS=1`, from
  `/home/lg_csi/ml_lab/scripts`.
- E2E: `lg/e2e/xt_fit.py` and `xt_loeo.py` ran in lg `/home/lg_csi/ml_lab/data/e2e`, the folder that is `../e2e/` here
  (they import its `e2e`, `configs`, `run`, `tta_study`), and need its `out/` (input tensors, weights, logits; not in git).
- Laptop scorers (`laptop/prov/`, `rtp/score5s.py`): the repo `.venv` from the repo root; no time zone setting needed. The
  PoC replays (`poc/poc_tstar80.py`, `rtp/poc_replay80.py`, `rtp/poc_stat_series.py`) need the numpy 1.26.4 board venv,
  the raw captures and `scripts/lg_detect_replay.py` (loaded from the session's worktree path written in them).
- `rtp/poc_stat_series.csv.gz` and `rtp/status_1546.json.gz` are gzipped here; their producers wrote them unzipped.

## Caveats

- env3 and env3-1 are the same room (가정집); their folds train on each other (PoC thresholds, E2E nets).
- The PoC thresholds are picked per held-out room on the other rooms' training captures; the demo's 21 dB was set by
  looking at the demo recording.
- E2E used all 270 큰 방 minutes (no 30 Hz rate filter); the final model's rows have 268.
