# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

The team handing over and taking over a Wi-Fi CSI presence detector built
for an LG TV board (O26, MediaTek MT7921). They record captures on the board
with webcam labels, check the CSI and the model's channels on a capture, and
watch the board's live presence judgments while people enter and leave the
room. Their job: confirm a capture is usable, see why the model judged a
window the way it did, and check the deployed model in a real room.

Secondary: readers of the final report who want to see the signals the model
reads (the CSI ratio, its Doppler, the breathing and machine channels).

## Product Purpose

A web app over the presence project: the CSI of any capture as linked
heatmaps and Doppler spectrograms, the final model (`seq13pw`, a small
Transformer on 13 per-second channels) on one 61-s window of a capture, the
capture controls that record on the board, and the board's always-on stream
judged every 5 s.

Success: an operator starts a batch of captures at the board, opens one,
sees the person in the camera strip and the ratio panels, opens the Physics
tab to read the channels and the verdict for that minute, and on the
Realtime tab sees the judgment change after the room empties.

## Positioning

Bounded-cost exploration plus the deployed model's own view. Captures are
indexed structurally (header scan only), decoded in vectorised batches,
cached in an LRU, and never returned with more cells than the plot has
pixels, so a 211 MB capture and a 1 MB one open at the same speed. The
Physics and Realtime tabs run the same code as the board, so what the page
shows is what the board decides.

## Operating Context

- Captures are MediaTek `.bin` from the board (self-delimiting TLV records,
  ~42 Hz of CSI at the 0.02 s stimulus, 80 MHz, the ratio of the AP's two
  transmit chains), with `_meta.json`, `_cv.json` and `_frames.tar`
  sidecars. FeitCSI `.dat` (Intel AX200/AX210) captures still open in the
  Channel and Doppler tabs.
- The capture laptop is wired to the board and serves the app on `:8002`
  (`scripts/csi-web.service`); the collection host `lg` serves it on `:8000`
  and forwards the capture and realtime calls to the laptop through a
  reverse tunnel.
- Captures directory is gitignored — files are large and environment-specific.
- The operator may be watching a live capture grow or exploring a finished one.

## Capabilities and Constraints

- Channel tab: amplitude (dB, AGC-corrected on MediaTek), phase, CSI ratio
  amplitude and phase (swap-corrected on request), time-unwrapped ratio
  phase, and the ratio's impulse response, on one linked time axis, with the
  webcam's person detections as a strip.
- Doppler tab: complex-ratio (signed) and time-unwrapped-phase spectrograms,
  window in seconds, dB on a fixed scale.
- Physics tab: the final model's 13 channels raw and calibrated, the room's
  reference, P and the verdict on one window; windows under 30 Hz flagged.
- Realtime tab: a judgment every 5 s on the last 61 s of the board's
  stream; an install reference from five empty minutes.
- Capture controls in the toolbar: length, delay, count, start/stop,
  preflight dots, scenario fields, operator ground truth, sync.
- Tile API: pre-aggregated display-resolution grids on a fixed time
  lattice. Stride-sampled ranges marked `X-Tile-Exact: 0`. Real dropouts
  stay NaN. MIMO and source MAC filters leave NaN holes, not filled from
  neighbours.
- The model's runtime is numpy only (the board has no torch or scipy); the
  server runs one uvicorn worker (per-process caches, capture job and stream).

## Brand Commitments

- Product name: none beyond the repository's (`feitcsi-parser`, historical).
- Hardware: LG TV board O26 with MediaTek MT7921; Intel AX200/AX210 for the
  older FeitCSI captures.
- No logo, no color palette, no voice constraints.

## Evidence on Hand

- The dataset: one-minute captures in three rooms (작은 방 env1, 큰 방 env2,
  가정집 env3 / env3-1) and the scenario recordings, labelled in `data/`
  (see `data/README.md`); the raw captures are delivered separately.
- The final model's results and the scripts behind them:
  `experiments/final_window_swa_20261130/`.
- MediaTek CSI format: `backend/mtk.py`; FeitCSI format spec:
  https://feitcsi.kuskosoft.com/csi_format/

## Product Principles

1. **Cost tracks the viewport, not the file.** Never re-decode what the user
   can't see.

2. **Live and explore are the same machinery.** The only difference is
   what triggers a refetch. A frozen view survives any number of polls;
   a live view slides forward preserving duration.

3. **One time axis.** The Channel panels and the camera strip read against
   each other at one instant. Zooming one mirrors the time window on all.

4. **Honest visualization.** Stride-sampled tiles are marked. Real
   dropouts stay NaN. Filtered-out frames leave holes. A window the model
   was not trained for (under 30 Hz) is flagged, not judged silently.

5. **The page runs the board's code.** The Physics and Realtime tabs call
   the same functions the board runs, so a verdict on the page is the
   verdict the board would give.

## Accessibility & Inclusion

General best practices: contrast, keyboard navigation, screen reader
support where reasonable. Data visualization uses perceptually-uniform
colormaps (viridis for amplitude, twilight for phase) chosen for
color-vision-deficiency safety. No institutional WCAG mandate.
