# experiments/e2e

The end-to-end (E2E) study: human presence from the raw antenna ratio of every live subcarrier, no hand-made features
(cyphy sessions 2026-11-15 to 11-18, refit 11-25). The final deck compares it with the final model (p46-p48, report 7.8);
the deck's E2E model is `sbo.B.lfhftl.st16.att.noaug.xt`, deployed as `backend/e2e_deploy/` (numpy, runs on the board:
`backend/e2e_np.py`, `stream_e2e.py`, `stream_run_e2e.py`). Its LOEO and Day 1 / Day 2 rows and their scoring are in
`../final_deck_20261128/` (`lg/e2e/`, `lg/results/e2e_loeo_*.xt.csv`, `laptop/rtp/e2e5s_xt_*.csv`, `laptop/rtp/score5s.py`).

The files ran in lg `/home/lg_csi/ml_lab/data/e2e` (this folder there); paths inside are lg's. Only the files on the
deliverable model's path are kept; the exploratory scripts of the study (architecture rounds, board benches, smoke tests,
the like-for-like tables) and its `out/` results were removed on 2026-12-02 (git history at `f6f885d`).

## Files

| File | What |
|---|---|
| `jobs.py` | the window list: the 1,426 windows of the Physics-tab check (`bench_rows.csv.gz`), scenario A / B and 11-09 windows (`fresh`), unlabelled single-room minutes (`unlab`) |
| `bench_rows.csv.gz` | those 1,426 windows: capture, set, room, fold, condition, labels and the physics models' P (`p_seq13pw`, `p_seq15pwu`, `p_seq17`); read by `jobs.py`, `fair_compare.py` |
| `extract.py` | raw-CSI input tensors, no feature extraction: the antenna ratio on every live bin, the capture's own uniform grid, resampled to 40 Hz -> `out/x_40.npy` + `out/meta_40.csv` |
| `e2e.py` | the models (SCNet / SBOnly with spectral branches lf / hf / tf / tl, bin attention), training (rooms balanced, random 40-s crops and bin subsets, augmentations from the window itself), fixed5 calibration (each room's noise level on its five install empties), prediction (mean logit over 3 crops x bin offsets) |
| `configs.py` | the configuration registry; `sbo.B.lfhftl.st16.att.noaug.xt` = the deploy candidate `sbo.B.lfhftl.st16.att.noaug` with `xtrain` (the 13F all-data training set: env1 + env2 892 minutes for the scenario fold) |
| `run.py` | task runner: fit every (config, room set, seed) and write every window's logits (`out/pred/`) |
| `ssl_pre.py` | self-supervised pretraining (imported by `run.py` for configs that use it; not by the deck model) |
| `tta_study.py` | the board setting (3 crops x 2 bin offsets x seeds 0-2): `task` fits and saves the weights `out/weights/<cfg>/<room set>__s<k>.pt` and per-input logits `out/tta/`; `../final_deck_20261128/lg/e2e/xt_fit.py` ran it for the `.xt` nets (the four LOEO room sets + env1 + env2, seeds 0-2) |
| `evaluate.py`, `fair_compare.py` | scores; `deploy_bundle.py` uses `fair_compare`'s rows and KPI functions for its check |
| `deploy_bundle.py` | torch weights -> numpy bundle and its check (below); `CFG` = `sbo.B.lfhftl.st16.att.noaug`, the earlier bundle |
| `deploy_bundle_xt.py` | the same with `CFG` = the `.xt` config and the five deployed room sets: made `backend/e2e_deploy/` |
| `e2e_np.py` | numpy-only inference (the board has numpy 1.26 and no torch / scipy): `prep`, `Net`, `judge`, `judge_fast`; `backend/e2e_np.py` has the same functions and arithmetic, with docstrings, without the study's several-core `judge_par` / `_fork_map` (the board runner spreads a judgment over cores with `Pool` and `backend/stream_e2e.py`'s `_judge_pool`) |
| `verify_np.py` | `e2e_np` against `e2e.py` / `extract.py` on lg: `resample_poly` vs scipy, `prep()` vs the stored `x_40` rows, random-weight nets numpy vs torch per config; writes a board bundle of those nets |
| `verify_cols.py` | `prep_cols` vs `x_40` on the used bins of every window (and all 16 bin offsets) |
| `verify_fast.py` | `prep_fast` vs `x_40` on every window, as float16 bit patterns (and bins 0-239 on 1 window in 10); lists the windows that fell back to `prep_cols` |
| `verify_index.py` | `fast_index` vs `backend.mtk.MTKIndex` on every capture of the windows: every published field equal |

## How `backend/e2e_deploy/` was made

On lg, in `/home/lg_csi/ml_lab/data/e2e` (2026-12-01): `python deploy_bundle_xt.py OUTDIR [N_PROC]`. It runs
`deploy_bundle.main` with `CFG = sbo.B.lfhftl.st16.att.noaug.xt`:

1. the training scales of every window (fixed5 per room, scenario B its own first five minutes) and, from the rooms'
   install empties, `glob` (the dataset constant) and each room's scale; asserts that the deployment formula (median noise
   level over the install empties / `glob`) gives every room's training scale;
2. the torch state dicts `out/weights/<cfg>/<room set>__s{0,1,2}.pt` -> `<fold>__s<k>.npz`, fold = the room the net never
   saw (env1, env2, env3, env3-1: trained on the other three) or scnC (env1 + env2; scenarios, demo, Realtime);
   `meta.json` = cfg, seeds, bin offsets 0 / 8, crops, folds -> rooms, `glob`, room scales;
3. the check: every scored window through `e2e_np.judge_fast` (numpy float32) against the evaluated torch logits ->
   `check.json`: 1,458 windows, no verdict differs, max |Δlogit| 0.047, the KPI table equal on both sides.

`backend/e2e_deploy/` holds the 15 `.npz`, `meta.json` and `check.json` (not `train_scales.npy` or `logits.csv.gz`).

## Re-running

Not from this branch alone: the scripts need `out/` (the input tensors `x_40.npy`, `meta_40.csv`, `self_noise.npy`, the
weights and logits), the raw captures, lg `ml_lab/data` files (`lgg_scnA_41.csv`, `cy_phys_fresh.csv`,
the challengers manifests and predictions that `fair_compare.py` reads) and, for `jobs.py fresh`, lg's
`ml_lab/scripts/cy_tfm_fine.py`, which was never in git. Python with torch, scipy, numpy, pandas (lg's ml venv). The
judgment needs none of it: `backend/e2e_np.py` and the bundle run on numpy alone.
