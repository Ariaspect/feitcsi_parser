# experiments/final_window_swa_20261130

The final model and the code, outputs and checks behind every number of the final presentation deck
(Wi-Fi CSI 기반 사람 재실·부재 감지, 보정수정후 version:
https://docs.google.com/presentation/d/1RRFsmpjQCIEv6jbgyR-VsuI7N3mHECJTqaYpzPE6-Cw/edit, text of 2026-11-30 "수정 3"),
plus the final report (`report/final_report.md`). It supersedes `experiments/final_deck_20261130/` (the crop-min
version: nets trained on 40-s crops, P = the smallest of four 40-s crops); the board load tests stay there.

## The final model

seq13pw (13 physics channels a second, `backend/tfm_phys_fast.py`), the one-layer Transformer of `backend/tfm_model.py`
(d 16, 2 heads, FFN 32, CLS, 3,665 parameters), and:

| | |
|---|---|
| Training window | the whole 61-s window (61 tokens), no crop: train = judge |
| Weights | SWA: the equal mean of the weights after epochs 13 to 25 of a 25-epoch run (AdamW 2e-3, wd 0.1, balanced BCE) |
| Seed | 0, fixed before training (one net, no ensemble) |
| Data | windows whose CSI rate, (frames − 1) / span, is under 30 Hz left out (two 18.4 Hz env2 minutes) |
| Verdict | one forward over the window, person if P > 0.5; the streaming deployment does not judge a window under 30 Hz |
| Calibration | unchanged: training rooms by their 5 install empty minutes; a judged room by its label-free low-P5 reference (LOEO) or its own install minutes (scenarios, Realtime) |

Deployed as `backend/tfm_deck.npz` + `tfm_deck.json` (folds env1, env2, env3, env3-1 = LOEO; scnC = the env1 + env2 net
for scenarios, Realtime and the board).

## Why this recipe (20 seeds, same features, calibration and rate filter; `lg/results/compare/`)

| Training and verdict | three rooms | seed sd | KPI#1 | KPI#2 | vacuum only | env2 large move | entry max | exit max |
|---|---|---|---|---|---|---|---|---|
| 40-s crops, min of four 40-s crops (the previous deck) | 88.4 | 2.3 | 93.6 | 84.3 | 71.1 | 53.8 | 27 s | 61 s |
| whole window, one window | 86.1 | 5.3 | 92.0 | 81.5 | 73.5 | 54.8 | 17 s | 67 s |
| **whole window + SWA, one window (final)** | **89.3** | **1.8** | **95.4** | **84.5** | **77.7** | **63.8** | **19 s** | **67 s** |

Final minus previous (paired by seed, mean ± 95 % interval): KPI#1 +1.8 ± 1.2, vacuum only +6.6 ± 5.1, lying facing the
ceiling +10.3 ± 4.7, ceiling fan + still +5.7 ± 3.5, env2 large move +10.0 ± 7.3, three rooms +0.9 ± 1.4 (n.s.), KPI#2
+0.2 ± 2.0 (n.s.), entry max −8 s, exit max +5.5 ± 2.8 s. The feature-pipeline variants of the same study (40 Hz
resampling, one-STFT breathing, unified 20-s breathing windows, 1-s breathing hop; `cy_v2_eval.py` VARIANTS) were equal
or lower (83.9–89.4 %) and were not adopted. 30 s model, 10 seeds: whole 30-s window + SWA 81.4 ± 2.2 % vs 20-s crops +
min of four crops 77.4 ± 1.8 % (`lg/results/final30/seeds_*.csv`).

## Deck numbers (seed 0)

Three rooms 92.1 % (KPI#1 96.9, KPI#2 88.3, spread 6.0 %p over 89.1–95.1), Day 1 94.4, Day 2 93.2, demo 100 (the first 5 windows, which still hold the person who left 40 s before the demo, not scored); 30 s model
78.7; delays: 1 min entry 2–30 s, exit 57–75 s, 30 s entry 6–25 s, exit 5–50 s; board 1.88 s a judgment (30 s 0.63 s).
Every number: `TZ=Asia/Seoul .venv/bin/python experiments/final_window_swa_20261130/laptop/deck/print_values.py`. The
demo's PoC column (45.7 % at 21 dB, the same 5 points left out) is `experiments/final_deck_20261128/laptop/prov/poc_demo_segments.py`.

## Contents

| Path | What |
|---|---|
| `lg/scripts/cy_v2_extract.py`, `cy_v3_extract.py`, `cy_v4_extract.py`, `cy_v5_extract.py`, `phys_v2.py` | features of every capture and scenario window (lg; v1 = the deployed seq13pw code, the others the rejected variants) |
| `laptop/extract/*_extract_d.py` | the same for Day 2 / demo (the 11-23 stream, on the laptop) |
| `lg/scripts/cy_v2_eval.py` | train + score one variant x seed: LOEO (low-P5 reference), scenarios A/B/C/D; `v1_full_swa` is the final recipe; `SAVE=1` writes the nets |
| `lg/scripts/cy_v2_summary.py`, `values_v2.py` | every deck quantity per variant x seed x verdict -> `lg/results/compare/summary.csv` |
| `lg/scripts/cy_v2_ablation.py` | the 18-config ablation on the final recipe (gate: base seed 0 = the deployed rows) -> `lg/results/ablation/` |
| `lg/scripts/cy_final30.py`, `cy_final30_seeds.py` | the 30 s model on the final recipe (seed 0; 10-seed comparison) -> `lg/results/final30/` |
| `lg/scripts/export_final_model.py` | writes `backend/tfm_deck.npz` / `.json`; recomputes every P with the backend's arithmetic first |
| `lg/scripts/export_final30_model.py` | the 30 s model's nets (2026-12-01, for the deliverable): re-runs `cy_final30.py` (deterministic), records every net, checks the re-run against the stored rows (all P equal, max \|ΔP\| 0) and numpy against torch (max \|Δlogit\| 2.8e-6) |
| `models/tfm_deck30.npz`, `tfm_deck30.json` | the 30 s model's weights in `backend/tfm_deck.npz`'s layout (folds env1, env2, env3, env3-1, scnC; 31 tokens, 3,185 parameters); `backend.tfm_model.forward` runs them |
| `lg/reproduce/` | retrain both final models from this checkout (2026-12-01): `setup.sh WORK [FEAT] [CAP] [LABDATA]` copies the lg scripts of the three packages into WORK with only their paths changed, `run.sh WORK PYTHON` trains the 60 s and 30 s models and `compare.py` checks every P and both weight files against this branch; the inputs outside git are listed in `setup.sh` |
| `lg/inputs/` | the small inputs the lg training reads (11 MB): `data/` = files of lg `ml_lab/data` (series and feature tables imported by the shared modules, `env2data13/rate_survey.csv` for the 30 Hz filter, `pick.csv`, the demo reference) and `ml_heads.json`, `tmp/` = `cy_brsep.pkl`, `cy_curve.pkl` (were lg `/tmp`), `scripts/fit_ml_heads.py` (main's file; `cy_proto.py` and `cy_curve_eval.py` import it and its `ml_heads.json` at import time, so they stay out of `scripts/` and `backend/`) |
| `lg/results/final60/` | the deployed seed-0 rows: `loeo_rows.csv` (903 minutes), `scn_{A,B,C,D}.csv` (5-s windows), `model.json` |
| `laptop/demo/` | the demo judgment video of the deck (p21; Ours = this model, PoC 21 dB) and the script that drew it (verbatim, scratchpad paths; inputs `lg/results/final60/scn_D.csv` p_base and `experiments/final_deck_20261128/laptop/rtp/poc_demo_t21_80.json`, `poc_off.json`) |
| `laptop/deck/` | `print_values.py` prints every deck number, the entry / exit delays included; `delays.py` writes `delays_{60,30}.csv` from `lg/results/final60`, `final30` (p_base); `gen_final.py` built the deck update (with `gen.py`, `gen30.py`, `values.py`, `deck.py` and reads of the deck, not included) |
| `verify/` | `scripts/verify_deck_model.py` on lg from the raw captures through the committed backend (903 minutes max |ΔP| 1.8e-7, Day 1 1,877 windows 4.4e-7, no verdict differs, every window ≥ 36.5 Hz); `board_final_run{1,2}.json`, `.log` = the board timing in the report (`scripts/bench_deck_board.py` with the committed final model, 2026-11-30 18:30, two runs of 8 captures × 3 repetitions: 1.860 / 1.883 s, 30 s 0.629 / 0.633 s, calibrate + forward 2.2 ms); `board_vs_laptop_p.py` -> `board_vs_laptop_p.txt` = their P against the laptop's (max \|ΔP\| 1.6e-8); `board_final.json` = the earlier 11-30 run's full-window columns (seed 3 weights, same path; 1.882 s, 0.631 s) |
| `report/final_report.md` | the final report |
| `MANIFEST.tsv` | every file with its size and sha256 |

The lg scripts import modules of /home/lg_csi/ml_lab/scripts (cy_short_eval, cy_all12_loeo, cy_env2data13, cy_all12_30,
cy_lowp5, cy_deck_cropmin30, cy_ablation_deck, ...; in `experiments/final_deck_20261128/lg/` and `final_deck_20261130/lg/`);
`lg/reproduce/setup.sh` puts them together. cyphy session 2026-11-30.
