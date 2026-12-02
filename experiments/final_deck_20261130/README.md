# experiments/final_deck_20261130

> **Superseded on 2026-11-30** (the same evening) by [`../final_window_swa_20261130/`](../final_window_swa_20261130/README.md):
> the final model is trained on the whole 61-s window with SWA (seed 0) and judged by one forward per window. The
> crop-min version this package held (nets trained on 40-s crops, P = the smallest of four 40-s crops of the window) is
> not deployed; its verdict files, exported weights, deck scorers, ablation, rule search, raw-capture check and report
> draft were removed on 2026-12-02 (git history at `f6f885d`). The final report is
> `../final_window_swa_20261130/report/final_report.md`.

What is left: the board load tests the final report cites (5.4), and the scripts and files the final model's scripts
import or read. Files are verbatim copies from where they ran (lg `/home/lg_csi/ml_lab`, the laptop session scratchpad),
so absolute paths inside are the original ones. `MANIFEST.tsv`: every file with its origin, size and sha256 (rows of
the remaining files, 2026-12-02).

## Contents

| Path | Why it stays |
|---|---|
| `laptop/board_stream/` | the report's always-on streaming and load rows (5.4; below) |
| `laptop/board_single/board_deck2.json`, `.log` | one judgment on the board (`scripts/bench_deck_board.py`, 8 one-minute captures × 3 repetitions, the backend as committed on 2026-11-30, a few minutes after 13:02): 1 min 1.885 s crop-min, 1.882 s one full window, 30 s 0.633 s crop-min, 0.631 s one full window; the source of `../final_window_swa_20261130/verify/board_final.json` (its full-window columns). The final model's own runs are `../final_window_swa_20261130/verify/board_final_run{1,2}.json` |
| `lg/scripts/cy_deck_cropmin30.py`, `cy_vac_posthoc.py` | imported by the final 30 s model's training: `../final_window_swa_20261130/lg/scripts/cy_final30.py` uses `cy_deck_cropmin30.scenarios30` (the scenario and demo pieces, references and the env1 + env2 net's job) and `cy_vac_posthoc`'s numpy forward; `cy_vac_posthoc` imports `../final_deck_20261128/lg/scripts/cy_vaccal.py`. `lg/reproduce/setup.sh` copies them. Their own `__main__` parts are the crop-min runs |
| `lg/results/cropmin/scn_{A,B,C}.csv` | the scenario A / B / C window starts (`t0`) that `../final_window_swa_20261130/lg/scripts/cy_v2_extract.py` and `cy_v{3,4,5}_extract.py` cut the feature caches at (lg `data/env2data13/cropmin/`) |
| `lg/results/cropmin/scn_D.csv` | the Day 2 / hard-run / demo window ends (`t`) that `../final_window_swa_20261130/laptop/extract/*_extract_d.py` replay |
| `lg/results/cropmin/lowp5_rows.csv` | the crop-min deck's environment rows (DD 60 and 30); read by the optional gate of `../final_window_swa_20261130/lg/scripts/cy_final30_seeds.py` (`NOFILTER=1 RECIPE=crop20 SEEDS=1`: the 20-s crop recipe must give these DD 30 `p_base`); `setup.sh` does not copy it |

The P columns of the `cropmin/` files (`p_base`, `p_cmin`) are the superseded crop-min deck's; the files stay as inputs.

## Board load tests

All on the LG O26 board, one core (`taskset -c 3`), numpy 1.26.4 without BLAS. `cm_stream_run.py` = `backend.stream_run`
with the crop-min verdict (`CM_MODE=cropmin`) or one full window (`base`), `run_all.sh` → `run_cm.sh`; the 2026-11-24
sampler and parsers (`board_sample2.sh`, `parse_sample2.py`, `judge_stats.py`); seq13pw, fold scnC, the 11-24 reference;
judgments every 5 s; TV on the home app / screen saver, no video. Per run: `perf_*` (samples), `sum_*` (summary), `judg_*`
(judgments), `jstat_*` (judgment timing), `marks_*` (sampling window); log `run_all.log`.

| Condition | Verdict | Judgment s, median / p95 / max | Over 5 s | Runner, % of one core | Runner PSS | Board CPU, % of 4 cores |
|---|---|---|---|---|---|---|
| idle (5 min) | crop-min | 1.42 / 1.85 / 1.90 | 0 / 63 | 30.0 | 59 MB | 18.5 |
| idle (5 min) | one full window | 1.62 / 2.09 / 2.15 | 0 / 64 | 33.8 | 47 MB | 19.8 |
| 4 CPU-bound workers, L4 (3 min) | crop-min | 2.64 / 3.43 / 4.07 | 0 / 42 | 34.9 | 69 MB | 99.9 |
| L4 | one full window | 2.55 / 3.32 / 3.75 | 0 / 42 | 35.5 | 42 MB | 99.9 |
| 2 memory-copy workers, M2 (3 min) | crop-min | 3.55 / 4.69 / 5.40 | 2 / 46 | 63.8 | 66 MB | 87.6 |
| M2 | one full window | 4.05 / 4.50 / 5.21 | 1 / 45 | 68.6 | 70 MB | 88.7 |

The report quotes the one-full-window rows, the final model's verdict. The judge stage itself is 4.6 / 6.9 / 11.5 ms with
crop-min vs 2.1 / 2.4 / 4.8 ms with one window; the differences between the rows are run-to-run variation (frame rate
42-47 /s, the screen saver), not the verdict. The runs used the 11-28 floor-in seed-3 weights (`deck_seed3_60.npz` on the
board, from the removed `../final_deck_20261128/lg/nets/vaccal_inst_nets.pkl`; same shapes as the final nets, and the
weights do not change the time). The YouTube rows of 2026-11-24 were not repeated (a video needs the TV remote), and the
2026-11-24 L4 / M2 levels ran with YouTube playing, these without. The laptop Realtime stream was stopped for the runs (one
reader of the board stream) and restarted.

Removed on 2026-12-02 besides the crop-min results: `laptop/board_stream/run_ours.sh` (the 11-24 runner `run_cm.sh` was
made from) and `throughput.py` (the 11-24 synthetic-load parser, unused here), the other single-judgment runs
(`board_deck`, `board_cropmin`, `bench_cropmin_board.py`).
