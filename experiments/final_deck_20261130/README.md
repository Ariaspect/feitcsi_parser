# experiments/final_deck_20261130

> Superseded on 2026-11-30 by [`../final_window_swa_20261130/`](../final_window_swa_20261130/README.md): the final model is now
> trained on the whole 61-s window with SWA (seed 0) and judged by one forward per window; the crop-min verdict below
> is no longer deployed. The board load tests here stay valid (the verdict costs a few ms either way).

The final model and the code, outputs and checks behind every number of the final presentation deck
(Wi-Fi CSI 기반 사람 재실·부재 감지, 보정수정후 version:
https://docs.google.com/presentation/d/1RRFsmpjQCIEv6jbgyR-VsuI7N3mHECJTqaYpzPE6-Cw/edit, text of 2026-11-30), plus the
final report (`report/final_report.md`).

This package supersedes `../final_deck_20261128/` for everything that changed on 2026-11-29 and 2026-11-30:

| | 2026-11-28 package | this package (final) |
|---|---|---|
| Verdict | one full-window P > 0.5 | **P = the smallest of the four 40-s crops of the 61-s window (0 / 7 / 14 / 21 s), person if P > 0.5** |
| Environment rows' calibration | "new" (floor-in training, label-free motion + breathing pick, pooled MAD) | back to the original: training rooms on their 5 install empty minutes; the judged room on its label-free low-P5 reference (below) |
| Nets | floor-in nets | the original seed-3 nets (`cy_lowp5` LOEO nets; the env1 + env2 `f5` net for scenarios) |
| 30-s model | one full-window P | the same rule on 20-s crops at 0 / 4 / 7 / 11 s of the 31-token window |
| Deployment | unchanged (5-seed mean) | **the backend runs the final model** (`backend/tfm_phys.py`, `backend/tfm_deck.npz`) |

Unchanged since the 2026-11-28 package, and documented there: the 25년도 LG PoC numbers (p20, p37 PoC column), the E2E
model (p47-p49, `experiments/e2e`), the dataset counts (p18, p38-p40) and the figures of p9 / p10.

## The final model

13 physics channels per second (`backend/tfm_phys_fast.py`) → empty-room calibration → one-layer Transformer (d 16, 2
heads, FFN 32, CLS; 3,665 parameters; `backend/tfm_model.forward`) → **crop-min verdict** (`backend/tfm_phys.predict`).

Why crops: the nets are trained on 40-s crops of the training minutes. A person shows in every 40-s part of a minute
they are in, while a passing machine burst (a robot vacuum) fills only part of the window, so requiring all four
crops to say "person" removes most vacuum false alarms. The rule was chosen among about 50 post-hoc rules on the three
environments (`lg/results/vac_posthoc/`); a nested choice (each room's rule picked on the other rooms) picked it in every
room. Cost: people who move nonstop for the whole minute look machine-like in one crop (큰 방 큰 움직임 90.0 → 76.7 %).

| Fold (`backend/tfm_deck.json`) | Used for | Net (seed 3) | Calibration reference (5 minutes) |
|---|---|---|---|
| env1, env2, env3, env3-1 | environment rows (작은 방, 큰 방, 가정집), the Physics tab | trained on the other rooms (LOEO; `cy_lowp5`, install-empty `f5` training) | label-free low-P5: the 5 minutes with the lowest pass-1 P among the room's scored minutes and its 5 install minutes; a picked minute is judged with the other four |
| scnC | Day 1, Day 2, Discussion, Limitation, demo, **Realtime tab, board** | trained on 작은 방 + 큰 방 only (env1 + env2, 892 min; `cy_vaccal_demo` `f5`) | the room's 5 install empty minutes |

Calibration formula for every fold: log on the step channels; on the 7 calibrated channels (s025, s2, g15_res, sT, u_g15v,
pk_w, bs_w) z = (x − reference median) / exp(½ log MAD + ½ log pool), pool = the training rooms' MAD.

`backend/tfm_deck.npz` was exported by `lg/scripts/cy_export_deck_model.py` (copy in `laptop/export/`), which checked
before writing that the exported arrays give the deck's P on every scored minute (|ΔP| < 1e-9) and on every Day 1
window (stored install reference vs the deck's fresh one: |ΔP| ≤ 1.1e-6, no verdict flips).

`TFM_PHYS_MODELS=legacy` restores the 2026-11-12 deployment (5 seeds averaged, one full-window forward).

### Check from the raw captures

`scripts/verify_deck_model.py` runs every environment-row minute and every Day 1 window from the `.bin` capture through
the backend (`tfm_phys_fast.series` + `tfm_phys.judge`) and compares with the deck's P
(`verify/verify_deck_summary.json`, rows in `verify/verify_deck_rows.csv.gz`):

| Set | n | largest \|ΔP\| crop-min | largest \|ΔP\| one full window | verdicts that differ |
|---|---|---|---|---|
| environment rows (env1, env2, env3, env3-1) | 905 | 1.9e-7 | 1.5e-7 | 0 |
| Day 1 windows (scnC fold, install reference) | 1,877 | 7.8e-7 | 1.1e-6 | 0 |

Accuracy from the backend's own P (KPI#1 / KPI#2 / all): 작은 방 100 / 81.9 / 89.1, 큰 방 94.5 / 94.4 / 94.4, 가정집 100 /
89.4 / 93.6, the three rooms 97.7 / 88.1 / 92.4 (739 / 800) -- the deck's. Run on lg on 2026-11-30 (the laptop lacks 130
큰 방 captures): `CSI_CAPTURES=/home/lg_csi/lg_csi_captures`, 16 processes, log `verify/verify_deck_lg.log` (its printed
accuracies are rounded to 0.01; the summary was rescored from the saved rows to 4 places). `tests/test_tfm_phys.py` checks
the same on the four check minutes stored in `backend/tfm_phys.json` without captures.

## Slide → source

`lg:` = the lg host (`/home/lg_csi/ml_lab`), `S/` = `lg/scripts/`, `R/` = `lg/results/`, `../28/` = `../final_deck_20261128/`.
Accuracy is rounded half up. `laptop/deck/print_values.py` prints the scenario and environment numbers below from
`R/cropmin/` (`TZ=Asia/Seoul`).

| Slide | Numbers | Script | Output |
|---|---|---|---|
| p19, p20 Ours, p34, p45 / p46 1-min, p48 / p49 Ours, p28 | 작은 방 100 / 81.9 / 89.1, 큰 방 94.5 / 94.4 / 94.4, 가정집 100 / 89.4 / 93.6, 세 환경 97.7 / 88.1 / 92.4 (739 / 800); KPI#3 5.3 %p; "학습 외 환경 89.1~94.4 %" | `S/cy_deck_cropmin.py` (LOEO part, `cy_vac_posthoc.build`), `S/cy_deck_cropmin_lowp5.py` (same picks, also 30 s) | `R/cropmin/loeo_rows.csv`, `R/cropmin/lowp5_rows.csv` (`p_cmin`; `p_base` = the earlier deck, reproduced to 1e-16) |
| p41-p44 | condition accuracy per room and pooled (env rows + Day 1 / Day 2 windows at 1/12 min); p43 note: 큰 움직임 76.7 % (90.0 % with one full window) | `laptop/deck/values.py` | printed; the p43 reason in `R/cropmin/cy_cropmin_why.out` (`S/cy_cropmin_why.py`) |
| p22 Day 1 | segments 89.9, 100, 100, 92.3, 100, 93.8, 95.0, 96.1; KPI#1 93.9, KPI#2 95.9, 전체 94.8 | `S/cy_deck_cropmin.py` (scenario C windows, env1 + env2 net, env3-1 install reference), `laptop/deck/values.py` | `R/cropmin/scn_C.csv` |
| p23 Day 2 | 100, 100, 100, 98.8, 95.5, 52.8, 100; KPI#1 100, KPI#2 83.7, 전체 91.1 | `S/cy_deck_cropmin.py` (the 11-23 stream windows, live install reference) | `R/cropmin/scn_D.csv` |
| p24 Discussion 1 | 100, 95.8 | `S/cy_deck_cropmin.py` (its own minutes 0-4 as reference) | `R/cropmin/scn_B.csv` |
| p25, p26 Discussion 2, 3; p29, p30 Limitation 1, 2 | lying side 100; ceiling fan empty 100 (was 97.9); lying ceiling 35.4 (62.5 with one full window); ceiling fan + still 54.2 (60.4) | `laptop/deck/values.py` (hard runs by window-end minute) | from `R/cropmin/scn_D.csv` |
| p31 Limitation 3 | 100, 95.8, 0.0 | `S/cy_deck_cropmin.py` | `R/cropmin/scn_A.csv` |
| p37 demo, Ours | 83.3, 100, 100, 100, 100, 96.6; 95.9 | `laptop/deck/values.py` (demo windows of the 11-23 stream) | from `R/cropmin/scn_D.csv` |
| p12, p27, p28 delays | 1 min: entry 5~26 s (7 entries), exit 56~75 s (5 exits); 30 s: entry 11~35 s, exit 11~70 s | `laptop/deck/delays.py` (first window end with the new state minus the event; an event counts only if the previous verdict was the old state) | `laptop/deck/delays_60.csv`, `delays_30.csv` |
| p45, p46 30 s, p27, p28 | 작은 방 98.1 / 75.6 / 84.5, 큰 방 78.3 / 73.6 / 76.1, 가정집 97.1 / 81.6 / 87.7, 세 환경 89.7 / 77.2 / 82.8 (84.6 with one full window); Day 1 74.6 / 66.6 / 70.8, Day 2 95.4 / 68.0 / 81.0 | `S/cy_deck_cropmin_lowp5.py` (environment rows, seed 1), `S/cy_deck_cropmin30.py` (scenarios; the 30-s net retrained in-process, deterministic) | `R/cropmin/lowp5_rows.csv` (DD 30), `R/cropmin/scn30_*.csv`, `cy_deck_cropmin30*.out` |
| p12, p27 board time | 1 min 1.88 s, 30 s 0.63 s (one core) | `scripts/bench_deck_board.py` (backend as committed) | `laptop/board_single/` |
| p51 ablation | 18 configs × seeds 0-4, crop-min; base 88.9; significantly lower d4, d24, L2, L3, FFN16, FFN64 | `S/cy_ablation_cropmin.py` (stored ablation nets of `../28/`, re-judged with crop-min) | `R/ablation_cropmin/ablation_cropmin_table.csv` |
| p11 | 3,665 parameters, 61 × 16 positions, 2 heads, FFN 16 → 32 → 16 | — | `backend/tfm_deck.npz` (any fold) |
| p20 PoC, p37 PoC, p18, p38-p40, p47-p49 E2E | unchanged | see `../28/README.md` | `../28/` |

Report-only numbers: the 6.1 single-threshold split before / after calibration (s025 82.9 → 82.7, s2 88.4 → 87.9, sT
90.8 → 91.6; `S/cy_calib_sep_s3.py` → `R/cropmin/cy_calib_sep_s3.out`); the rule selection (`R/vac_posthoc/`: base vs
crop-min per seed in `vac_posthoc_seeds.out`, the nested choice in `vac_posthoc3.out`).

## Board

All on the LG O26 board, one core (`taskset -c 3`), numpy 1.26.4 without BLAS.

**One judgment** (`laptop/board_single/`; 8 one-minute captures × 3 repetitions, median per capture, then over the
captures):

| Run | Code | 1 min, crop-min | 1 min, one full window | network part | 30 s, crop-min |
|---|---|---|---|---|---|
| `board_deck.json` (13:02, right after the load tests; the Realtime stream on in both runs) | `scripts/bench_deck_board.py`, the committed backend | 1.885 s | 1.882 s | 4.7 ms vs 1.9 ms | 0.643 s |
| `board_deck2.json` (a few minutes later) | same | **1.885 s** | 1.882 s | 4.7 ms vs 1.8 ms | **0.633 s** |
| `board_cropmin.json` (12:20, 7 min after a reboot) | `bench_cropmin_board.py`, its own crop forward, the 11-28 floor-in seed-3 weights | 1.874 s | 1.872 s | 4.2 ms vs 2.1 ms | 0.634 s |

The slides say 1.88 s (1 min) and 0.63 s (30 s). The four crops add about 3 ms; the feature series (1.79 s) is the cost.

**Always-on streaming** (`laptop/board_stream/`; `cm_stream_run.py` = `backend.stream_run` with the crop-min verdict or one
full window, `run_all.sh` → `run_cm.sh`; the 2026-11-24 sampler and parsers; seq13pw, fold scnC, the 11-24 reference;
judgments every 5 s; TV on the home app / screen saver, no video):

| Condition | Verdict | Judgment s, median / p95 / max | Over 5 s | Runner, % of one core | Runner PSS | Board CPU, % of 4 cores |
|---|---|---|---|---|---|---|
| idle (5 min) | crop-min | 1.42 / 1.85 / 1.90 | 0 / 63 | 30.0 | 59 MB | 18.5 |
| idle (5 min) | one full window | 1.62 / 2.09 / 2.15 | 0 / 64 | 33.8 | 47 MB | 19.8 |
| 4 CPU-bound workers, L4 (3 min) | crop-min | 2.64 / 3.43 / 4.07 | 0 / 42 | 34.9 | 69 MB | 99.9 |
| L4 | one full window | 2.55 / 3.32 / 3.75 | 0 / 42 | 35.5 | 42 MB | 99.9 |
| 2 memory-copy workers, M2 (3 min) | crop-min | 3.55 / 4.69 / 5.40 | 2 / 46 | 63.8 | 66 MB | 87.6 |
| M2 | one full window | 4.05 / 4.50 / 5.21 | 1 / 45 | 68.6 | 70 MB | 88.7 |

The judge stage itself is 4.6 / 6.9 / 11.5 ms with crop-min vs 2.1 / 2.4 / 4.8 ms with one window; the differences between
the rows are run-to-run variation (frame rate 42-47 /s, the screen saver), not the verdict. The streaming runs used the
11-28 floor-in seed-3 weights (same shapes as the final nets; the weights do not change the time). The YouTube rows of
2026-11-24 were not repeated (a video needs the TV remote), and the 2026-11-24 L4 / M2 levels ran with YouTube playing,
these without. The laptop Realtime stream was stopped for the runs (one reader of the board stream) and restarted.

## Layout

| Path | What |
|---|---|
| `lg/scripts/` | lg scripts added since `../28/` (they import the `../28/lg/scripts/` ones: `cy_lowp5`, `cy_vaccal`, `cy_vaccal_demo`, `cy_scn5s`, ...) |
| `lg/results/` | their outputs; `deck_model/` = the exported weights (identical to `backend/tfm_deck.*`) |
| `laptop/deck/` | the deck scorers and the scripts that edited the deck (`gen.py`, `gen30.py`, `review*.py`; they produce no numbers) |
| `laptop/export/` | the export script and this package's builder |
| `laptop/board_single/`, `laptop/board_stream/` | board timing (one judgment) and the streaming load tests |
| `verify/` | `scripts/verify_deck_model.py` output |
| `report/final_report.md` | the final report (Korean) |
| `MANIFEST.tsv` | every file: origin, size, sha256 |

Files are verbatim copies from where they ran (lg, the laptop session scratchpad), so absolute paths inside are the
original ones; `print_values.py` is the exception, written to run here. Re-running the lg scripts: see `../28/README.md`
("Re-running"); the new ones run the same way from `/home/lg_csi/ml_lab/scripts`.

## Caveats

- The crop-min rule was chosen after seeing the three environments' results. The nested choice also picked it, but the
  vacuum-only empty minutes it fixes are only 60, so it needs an independent check. Over seeds 0-4 the vacuum-only
  accuracy rose for every seed (mean 69.0 → 80.0 %), people without machines fell (94.2 → 90.8 %), and the overall rose
  for seeds 0 and 3 only (mean 89.6 → 88.9 %).
- env3 and env3-1 are the same room (가정집), so their folds train on each other.
- The judged room's reference minutes were all empty by GT but many had a machine on; 작은 방's are 5 static-fan minutes.
- The 30-s model got the same rule without a separate choice or check.
- Day 1, Day 2 and the demo use no 실생활룸 data in training (env1 + env2 net).
