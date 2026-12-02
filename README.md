# CSI presence detection on an LG TV board

Wi-Fi CSI human-presence detection on an LG TV board (O26, MediaTek MT7921):
every 5 s the last 61 s of the board's CSI stream is judged "person" or
"empty", and machines (fans, a robot vacuum) are not called people.

What is here:

- **the final model** and its runtime, numpy only so it runs on the board
  (`backend/tfm_phys*.py`, `tfm_model.py`, `stream_*.py`; the laptop server's
  `realtime*.py` runs the same code on the board's stream);
- **the capture pipeline** that records CSI from the board, with webcam
  frames as labels (`scripts/`, [`docs/capture_tab.md`](docs/capture_tab.md));
- **a web app** over both: FastAPI (`backend/app.py`) and React + Vite
  (`frontend/`). It shows the CSI of a capture, runs the final model on one
  window of it, starts captures on the board, and shows the board's live
  judgments.

This is the deliverable branch (`deliverable/csi-presence-final`): main with
only the models of the final deck and their code paths. What is where, per
deliverable and per model: [`DELIVERABLES.md`](DELIVERABLES.md). Results,
the scripts behind every number of the final deck, and the final report:
[`experiments/final_window_swa_20261130/README.md`](experiments/final_window_swa_20261130/README.md).

The name `feitcsi-parser` is historical: the project began in August 2026 as
a heatmap viewer for FeitCSI captures (Intel AX200/AX210). Everything here
reads the board's MediaTek `.bin` captures only.

## The final model

| Part | Where |
|---|---|
| 13 physics channels per second (motion, breathing, machine-vs-person) | `backend/tfm_phys_fast.py` (`series`, `series_grid`); reference arithmetic in `backend/tfm_phys.py` |
| Empty-room calibration (log, − reference median, ÷ MAD shrunk halfway to the training rooms') | `backend/tfm_phys.py` `calibrate`; streaming: `backend/stream_phys.py` `Reference`, `calibrate` |
| Network: one-layer Transformer, d 16, 2 heads, FFN 32, CLS, 3,665 parameters | `backend/tfm_model.py` `forward` |
| **Final model** (`seq13pw`): one net (seed 0, fixed before training) trained on the whole 61-s window with SWA (the mean of the weights after epochs 13–25); P = that net on the whole window, person if P > 0.5; a window whose CSI rate is under 30 Hz is not judged when streaming (the training had none) | `backend/tfm_phys.py` `predict`, `judge`, `rate_ok` (`THRESHOLD`, `MIN_RATE_HZ`, read from `tfm_deck.json`'s `verdict`), weights `backend/tfm_deck.npz` + `tfm_deck.json` |
| Physics tab (one window of a capture) | `backend/tfm_phys.py` `evaluate`, `GET /api/tfm-phys` |
| Realtime tab (laptop server, the board's stream) | `backend/realtime.py` (the stream), `backend/realtime_presence.py` (13F = the final model, scnC fold: trained on 작은 방 + 큰 방 only) |
| On the board itself (always-on capture + a judgment every 5 s) | `python3 -m backend.stream_run --out DIR --fold scnC --install 5`; the laptop pulls with `scripts/stream_pull.py` |
| Check against the final deck from the raw captures | `scripts/verify_deck_model.py` |
| Board timing | `scripts/bench_deck_board.py` |
| The deck's 30 s model (same recipe, 31 tokens) | weights `experiments/final_window_swa_20261130/models/tfm_deck30.npz` + `.json`; `backend/tfm_model.py` `forward` runs them |
| The deck's E2E model (raw CSI, `sbo.B.lfhftl.st16.att.noaug.xt`) | bundle `backend/e2e_deploy/` (`experiments/e2e/deploy_bundle_xt.py`); `backend/e2e_np.py`, `stream_e2e.py`, `stream_run_e2e.py` |
| The LG PoC detector (the comparison) | `backend/vendor/csi_dump_parsing.py` as received, replayed over a capture by `scripts/lg_detect_replay.py` under `.venv-board` (numpy 1.26.4, see `backend/vendor/__init__.py`) |

The channels, the calibration folds and the weights file are described in
`backend/tfm_phys.py`'s module docstring.

**Training** is not part of the runtime. It ran on the collection host
(`lg`) with PyTorch and scikit-learn, which are deliberately not dependencies of this package:
the scripts are under `experiments/final_window_swa_20261130/lg/scripts/`, and
`lg/reproduce/` (`setup.sh`, `run.sh`, `compare.py`) retrains the 60-s and
30-s models from this checkout with a Python that has numpy, pandas,
scikit-learn and torch. The backend only runs the exported weights. The board
load tests are in the earlier crop-min package (superseded on 2026-11-30; its
other results were removed on 2026-12-02 and are in the git history at
`f6f885d`): [`experiments/final_deck_20261130/`](experiments/final_deck_20261130/README.md).

## Layout

| Path | What |
|---|---|
| `backend/` | FastAPI app, the capture reader (`mtk.py`, MediaTek `.bin`), heatmap tiles and Doppler, the final model and its streaming runtime, the capture and realtime controllers |
| `frontend/` | React + Vite app (`src/App.tsx`: the toolbar and the four tabs) |
| `scripts/` | board capture, webcam labelling, ground-truth tables, model checks (see [Scripts](#scripts)) |
| `tests/` | pytest suite, split into parts in `tests/parts.py` |
| `data/` | label tables (see [`data/README.md`](data/README.md)) |
| `docs/` | `capture_tab.md` (capture controls), `farsense.md` (the FarSense breathing pipeline the model's `pk_w` / `rpm` channels use), `literature.md` (survey of CSI presence work) |
| `experiments/` | the final deck's training, evaluation and results (see `DELIVERABLES.md`) |
| `captures/` | not in git: the captures, or a symlink to them (see [Capture paths](#capture-paths)) |

## Prerequisites

Install once on your system:

| Tool | Why | Install |
|---|---|---|
| [Python](https://www.python.org/) ≥3.12 | Backend runtime | `pyenv install 3.12` or system package |
| [uv](https://docs.astral.sh/uv/) | Python dependency management | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| [Node.js](https://nodejs.org/) ≥18 | Frontend build | `nvm install 18` or system package |
| [npm](https://www.npmjs.com/) ≥9 | Frontend dependency management | bundled with Node |

## Setup

Backend (Python, `uv`):

```bash
uv sync                      # runtime + the dev group (pytest, httpx)
uv sync --group cv           # also the webcam labelling (YOLO); only where scripts/cv_presence.py runs
```

Frontend + root dev tools (Node, `npm`):

```bash
npm install
npm --prefix frontend install
```

## Run

### Development (single command from repo root)

Both backend (`:8000`) and frontend (`:5173`) in parallel:

```bash
npm run dev:all
```

Open http://localhost:5173

### Development (separate terminals)

Backend on `:8000`:

```bash
npm run dev:backend
```

Frontend on `:5173` (proxies `/api` → `:8000`):

```bash
npm run dev:frontend
```

### On a remote server (backend and frontend, one port)

The way to run this on the collection host. uvicorn serves `/api` **and** the
built frontend from the same origin, so there is nothing to proxy, no CORS, and
no backend port for the client to know about.

```bash
# once, on the server
uv sync                      # backend deps
npm install                  # root: concurrently
npm --prefix frontend install
npm run build                # frontend/dist

# run
HOST=0.0.0.0 npm run serve   # :8000; PORT=9000 to move it
```

Open `http://<host>:8000` — e.g. http://lg:8000. Every tab works over this
one port. The capture controls and the Realtime tab need the board: a server
that cannot reach it forwards them to the capture laptop when started with
`CAPTURE_PROXY_URL` (see [`docs/capture_tab.md`](docs/capture_tab.md)).

Four things decide whether it stays working:

- **Build before you start, rebuild after frontend changes.** The static mount
  is made at import time only if `frontend/dist` exists, so a server started
  before the first build serves the API and nothing else. `npm run build` then
  restart.
- **One worker.** The frame index, the decoded-block cache (256 MB cap), the
  capture job and the realtime stream are per-process state. A second uvicorn
  worker does not share any of it: it re-decodes every capture into its own
  copy, so memory multiplies and the cache the panels depend on stops hitting.
  Leave `--workers` alone.
- **Point it at the captures.** `captures/` in the repo is always readable —
  a symlink into a data mount is the simplest option. To name the directory
  instead, set `CSI_CAPTURE_ROOTS` to an `os.pathsep`-separated list of
  extra roots (`CSI_CAPTURE_ROOTS=/data/csi:/mnt/lab`). Requests for paths
  outside every root are refused. `scripts/csi_live_ship.sh` writes growing
  captures here, and a live view works on them as it does locally.
- **Open the port.** The server binds `0.0.0.0`; the firewall still has to
  allow it, and nothing in the app authenticates — put it on a trusted network,
  or behind something that does.

Under systemd:

```ini
# /etc/systemd/system/csi-presence.service
[Unit]
Description=CSI presence web app
After=network-online.target

[Service]
User=csi
WorkingDirectory=/srv/feitcsi_parser
Environment=HOST=0.0.0.0 PORT=8000
Environment=CSI_CAPTURE_ROOTS=/data/csi
ExecStart=/usr/bin/npm run serve
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

On the capture laptop the app runs as a user unit instead, bound to
localhost: `scripts/csi-web.service` (see [`docs/capture_tab.md`](docs/capture_tab.md)).

Behind nginx or Caddy, pass the client address through
(`uvicorn --proxy-headers --forwarded-allow-ips=127.0.0.1`) and let the proxy
terminate TLS. Tiles are ordinary single responses — a few hundred kB of
float32 — so no streaming or buffering settings are involved.

Tile latency is CPU, not network: a full-extent tile is ~0.4 s on a laptop core
and the panels ask at once, so a slower box just refreshes more slowly.
Live polls do not cancel requests that are still in flight, so a slow server
falls behind gracefully instead of showing nothing.

### From another machine (dev server)

For editing on the box rather than deploying, the Vite dev server also binds
`0.0.0.0`:

```bash
# on the collection host
npm run dev:all
```

Open `http://<host>:5173` — e.g. http://lg:5173. The page fetches only relative
`/api` URLs and Vite forwards that prefix to uvicorn, so the browser sees one
origin here too. uvicorn stays on loopback; nothing but Vite needs to be
reachable.

Two environment variables adjust it:

| Variable | Default | Effect |
| --- | --- | --- |
| `API_TARGET` | `http://localhost:8000` | Where `/api` is forwarded. Point it elsewhere to drive a backend on another box. |
| `VITE_ALLOWED_HOSTS` | unset — any host | Comma-separated hostnames allowed to reach the dev server. A leading dot matches subdomains (`lg,.example.com`). |

Vite rejects requests whose `Host` header it does not recognise, which would
otherwise block every LAN name the machine answers to; unset, the check is off,
which is what a lab network wants. Set `VITE_ALLOWED_HOSTS` on anything less
trusted. `vite preview` (`:4173`) carries the same proxy and binding, so a
production build can be checked over the network the same way.

### Production (single port, local)

```bash
npm run build         # builds frontend into frontend/dist
npm run serve         # uvicorn serves API + static frontend at :8000
```

Open http://localhost:8000. Binds loopback by default; see
[On a remote server](#on-a-remote-server-backend-and-frontend-one-port) to
expose it.

### Server environment

| Variable | Default | Effect |
| --- | --- | --- |
| `CSI_CAPTURE_ROOTS` | unset | Extra capture roots besides `captures/` (see [Extra roots](#extra-roots)). |
| `CAPTURE_PROXY_URL` | unset | Forward `/api/capture/*` and `/api/realtime/*` to the capture laptop's server (proxy mode). |
| `CAPTURE_BOARD`, `CAPTURE_DIR`, `CAPTURE_LOCK`, `CAPTURE_SCRIPT`, `CAPTURE_SYNC_SCRIPT`, `CAPTURE_REMOTE`, `CAPTURE_REMOTE_DIR` | see `backend/capture_control.py` | The board address, where captures go, the capture lock, the scripts, the collection host. |
| `REALTIME_AUTOSTART` | `1` | `0` keeps the Realtime stream off at startup. |
| `REALTIME_DIR` | `/tmp/csi-realtime` | Segment files of the Realtime stream (deleted once read). |
| `REALTIME_REF` | `~/.cache/csi-realtime/reference.npz` | The Realtime tab's install reference, kept across restarts. |
| `REALTIME_STREAM_SECONDS` | `3601` | Length of one board stream before the next starts. |

## The web app

A toolbar over four tabs. The toolbar: **Capture** (a capture from the
picker, or a path), **ms** (poll interval), **Live** / **Pause** (keep
reading a growing capture; while the capture controls record, move to each
new capture as it starts), **MIMO** and **MAC** filters, the capture
controls ([`docs/capture_tab.md`](docs/capture_tab.md)), **Interpolate**
(see [Interpolation](#interpolation)), **AGC Correction** (see
[AGC correction](#agc-correction)), and the theme. Under it, the
capture's ground truth: the operator's label, the recorded condition (the GT
table's words, else the scenario typed at capture) and the camera's occupied
fraction.

| Tab | Shows | API |
|---|---|---|
| **Channel** | Heatmaps of the open capture on one time axis: amplitude (dB), phase (rx0, folded by default), CSI ratio amplitude and phase (rx1/rx0: on these captures the AP's second transmit chain over its first, see [MediaTek captures](#mediatek-captures)), the time-unwrapped ratio phase (see [Phase views](#phase-views)), the ratio's impulse response (see [Channel impulse response](#channel-impulse-response)). A camera strip under the amplitude panel shows the webcam's person detections. | `/api/meta`, `/api/filters`, `/api/tile`, `/api/labels` |
| **Doppler** | Spectrograms of the complex CSI ratio (signed) and of the time-unwrapped ratio phase; the window is set in seconds (see [Doppler](#doppler)). | `/api/doppler` |
| **Physics** | The final model on one 61-s window of the open capture: its 13 channels raw and calibrated, the room and its reference minutes, P and the verdict, the window's CSI rate (under 30 Hz is flagged), the GT and the camera. | `/api/tfm-phys` |
| **Realtime** | The server's always-on stream from the board, judged every 5 s by the final model (13F), with the sampling rate, the install reference (**Install reference** takes the next five complete minutes, room empty) and start / stop. Runs whether or not the tab is open. | `/api/realtime/*` |

`/api/meta` reads the frame index only and never decodes payloads; pixels
come from `/api/tile`, which is fetched only when the view actually changes.
The four base plots are never modified by any derived view.

Navigation:
- **Wheel** / **drag** — zoom and pan the time axis. The heatmaps share it, so
  they always show the same instant.
- **Shift + wheel** — zoom the subcarrier axis. This stays per-plot.
- **Double-click** — reset to full extent and resume following the newest
  packet.

Zooming or panning freezes the view (the plot is labelled *frozen*); live polls
then leave it exactly where you put it instead of snapping back. Double-click to
resume following.

## API

| Route | What |
|---|---|
| `GET /api/captures` | Capture files under `captures/`, newest first, with the conditions they were recorded under |
| `GET /api/capture_conditions?path=` | One capture's conditions, read fresh from its sidecars |
| `GET /api/meta?path=` | Frame index only: geometry, frame count, time range |
| `GET /api/filters?path=` | The MIMO modes and source MACs present |
| `GET /api/tile` | A heatmap tile, bare float32 |
| `GET /api/doppler` | A Doppler spectrogram, bare float32 |
| `GET /api/labels?path=` | The webcam's person detections (`<stamp>_cv.json`) and the protocol phases (`<stamp>_meta.json`) |
| `GET /api/tfm-phys?path=&window=` | The Physics tab: the final model on one window |
| `GET /api/realtime/status`; `POST /api/realtime/install`, `install/cancel`, `start`, `stop` | The Realtime tab |
| `GET /api/capture/status`; `POST /api/capture/start`, `stop`, `sync` | The capture controls ([`docs/capture_tab.md`](docs/capture_tab.md)) |
| `GET /api/health` | `{"status": "ok"}` |

Every `path` goes through [one chokepoint](#capture-paths) that confines reads
to the capture roots.

### `GET /api/meta`

Query params:
- `path` — path to a capture (`.bin`)
- `mimo`, `source_mac` — optional filters, `'all'` or a specific value

Builds the frame index only — no payload is decoded — so it stays cheap on
large files (48 ms on a 211 MB capture). Returns `filename`, `chipset`,
`bandwidth`, `num_subcarriers`, `total_frames`, `t_min`, `t_max`, `num_rx`,
`num_tx`. The counts and time range follow the filters; the geometry is the
file's.

### `GET /api/tile`

Query params:
- `path` — path to a capture
- `t0`, `t1` — time window in seconds, **closed at both ends**
- `width` — output columns, normally the plot width in pixels
- `metric` — one of `amplitude`, `phase`, `csi_ratio_amplitude`,
  `csi_ratio_phase`, `csi_ratio_phase_time_unwrapped`
  (see [Phase views](#phase-views)),
  `csi_cir` (see [Channel impulse response](#channel-impulse-response))
- `mimo`, `source_mac` — optional filters, `'all'` or a specific value
- `interpolate` — default `true`; see [Interpolation](#interpolation) below
- `agc` — default `true`; see [AGC correction](#agc-correction)

Returns a bare `(rows, columns)` little-endian float32 array, row-major,
row 0 = highest subcarrier (rows are delay taps for `csi_cir`). The body
stays a buffer the client wraps in a `Float32Array`; metadata rides in
headers:

| Header | Meaning |
|---|---|
| `X-Tile-Width` / `X-Tile-Height` | Grid shape. Width is the **snapped** column count and is never more than requested. |
| `X-Tile-T0` / `X-Tile-T1` | The window this tile actually covers — see [the lattice](#the-lattice). Always contains `[t0, t1]`, rarely equals it. **Draw against these, not against the request.** |
| `X-Tile-DT` / `X-Tile-Level` | Seconds per column, and the lattice level that gave it. |
| `X-Capture-TMin` / `X-Capture-TMax` | The whole file's extent, not this tile's window, so a live view can track growth without a second round trip. |
| `X-Tile-Frames` | Frames decoded. |
| `X-Tile-Total` | Frames in `[t0, t1]` before sampling. |
| `X-Tile-Exact` | `1` if no chunk needed stride sampling. |
| `X-Tile-Agc` / `X-Tile-AgcStates` | `1` if the AGC correction applied, and how many gain states the capture has. |
| `X-Tile-VMin` / `X-Tile-VMax` | Finite extrema, measured on frames sampled across the capture. |
| `X-Tile-PLow` / `X-Tile-PHigh` | 1st/99th percentiles — the robust scale the amplitude plot locks to. |
| `X-Tile-Filled` | Columns filled from a neighbouring frame across a sampling gap. |

Columns are max-hold for amplitude and nearest-frame for phase (a maximum of an
angle is meaningless) and for the CIR. A column that receives no frame is
linearly interpolated between its two bracketing frames when within 2x the
95th-percentile inter-frame interval; beyond that, or with `interpolate=false`,
it stays NaN, so a real capture dropout stays visible instead of being painted
over. See [Interpolation](#interpolation).

#### The lattice

A tile's columns are quantised to a fixed grid: column *c* at level *L* covers
`[c·dt, (c+1)·dt)` with `dt = 1 ms · 2^L`, measured from the capture's own
`t=0`. The server picks the finest level whose columns still fit the requested
`width` — never finer than the capture's median frame spacing — snaps the
window outwards to column boundaries, and reports what it served in
`X-Tile-T0/T1/DT`. The client crops.

The columns are therefore a property of the capture, not of the window that
asked for them. That is the whole point:

- **Panning** shifts columns that keep their values, instead of re-aggregating
  every column over new boundaries. Before the lattice a one-pixel pan changed
  the picture rather than moving it.
- **Live follow** appends columns on the right instead of re-binning the whole
  grid on every poll — the crawl that made a growing capture unreadable.
- **Stride sampling** is anchored to each chunk's own frame range, so a pan no
  longer changes *which* frames a sampled column was built from.
- **Caching works.** Tiles are assembled from 256-column chunks keyed on
  `(capture, metric, level, chunk, filters, frames-in-chunk)`. A request keyed
  on an exact window could never hit; these hit constantly. On a
  64,559-frame capture: full extent 0.394 s cold and 0.008 s warm, a live poll
  0.007 s against 0.375 s before, a pan 0.013 s against 0.036 s.

The cost is that `dt` steps by 2x between levels rather than tracking the pixel
width continuously, and the window drawn is up to one column wider than the one
requested.

### `GET /api/doppler`

Subcarrier-averaged Doppler spectrogram. Same binary contract as `/api/tile` —
bare little-endian float32 body, metadata in headers — so the same canvas
renderer draws it. The body is row-major, **row 0 = highest Doppler
frequency** — `(win // 2 + 1, n_windows)` for the real metric, and `(win,
n_windows)` for the complex one, which is served two-sided. Values are dB,
normalised by the taper's coherent gain, so the same motion reads the same at
every window length.

Query params:
- `path`, `t0`, `t1` — as `/api/tile`
- `metric` — `csi_ratio_complex` (default) or `csi_ratio_phase_time_unwrapped`
- `win_seconds` — STFT window length in seconds (default 10, max 600). **Clamped** to what the range holds if longer, so zooming in never blanks the panel; `X-Doppler-WinSeconds` reports what was used
- `overlap` — window overlap fraction (default 0.5)
- `max_gap_fraction` — blank a column once more than this fraction of its window is interpolated across dropouts (default 0.5)
- `mimo`, `source_mac`, `interpolate` — as `/api/tile`

| Header | Meaning |
|---|---|
| `X-Doppler-Width` / `X-Doppler-Height` | Grid shape: windows × frequency bins. |
| `X-Doppler-Fs` | The capture's **own median frame rate** over the frames in range. |
| `X-Doppler-FMin` | Bottom of the axis: `0` for the real metric, about `-Fs/2` for `csi_ratio_complex`. |
| `X-Doppler-FMax` | Nyquist, `Fs/2`. This file's real ceiling. |
| `X-Doppler-Win` / `X-Doppler-Hop` | Window and hop, in samples. `Win` is always even. |
| `X-Doppler-WinSeconds` | The window actually used, in seconds — may be less than requested. |
| `X-Doppler-Blank` | Columns dropped for being mostly interpolated across dropouts. |
| `X-Doppler-Frames` | Frames that fed the transform. |
| `X-Doppler-ColT0` / `X-Doppler-ColT1` | First and last **column centres** — half a window inside the requested range. |
| `X-Doppler-ScaleMin` / `X-Doppler-ScaleMax` | The fixed dB colour range to draw with (measured over ten captures, not fitted per view). |

`X-Doppler-Fs` comes from frame timing, never from a requested width.
Resampling a 5 Hz capture onto a wider grid manufactures peaks above its own
Nyquist; the same mistake decimates a faster capture and truncates the top of
its band. It is measured over the whole (filtered) capture rather than the
frames in view, so the frequency axis does not rescale as you zoom — a short
slice that happens to be all burst would otherwise report a rate far above
the capture's.

Returns `400` for an unknown metric, or a range too short to hold even a
minimum 8-sample window.

### `GET /api/captures`

Lists capture files under `captures/`, newest first. Takes no parameters.
Populates the file picker.

```json
[{"filename": "20261023/20261023_132301.bin",
  "path": "/srv/csi/captures/20261023/20261023_132301.bin",
  "size_bytes": 144104752,
  "mtime": 1792729381.0,
  "room": "env3-1", "gt": "person", "gt_source": "operator", "camera_occupancy": 0.82}]
```

The walk is recursive, so captures may be organised into subdirectories.
`filename` is the path **relative to `captures/`** — a top-level file is a bare
name, a nested one carries its subdirectory, which keeps two files of the same
name apart in the picker. `path` is absolute and is what the client sends back
to the other endpoints; a `filename` works there too — see
[Capture paths](#capture-paths). The condition fields (`room`, `scenario`,
`gt`, `presence`, `camera_occupancy`, ...) come from the capture's
`_meta.json` and `_cv.json` sidecars and `data/gt_tables.csv`, and are absent
when nothing is recorded. `/api/capture_conditions?path=` returns the same
fields for one capture, read fresh.

Directory symlinks **are** followed, so a large archive can be mounted in with
`ln -s /mnt/data/csi captures/archive`. Symlink cycles terminate, dangling
links are skipped, and the walk stops at 8 levels deep. Only `.bin` files are
listed, and a file is read only if its bytes are a MediaTek capture
(`mtk.can_read`); anything else is a `400`.

### `GET /api/labels`

The ground-truth sidecars recorded with a capture: `<stamp>_cv.json`, the
webcam's per-frame person detections (`scripts/label_frames.sh`), and
`<stamp>_meta.json`, the run's intended protocol phases. Times are relative
to the capture's first sample. Absent sidecars return nulls, not an error.

### `GET /api/tfm-phys` (the Physics tab)

Query params: `path`, `window` (default 0: a capture under 90 s has one
window, `[0, 61)` s; a longer one is cut into `[60w, 60(w+1))` s).

Returns the window, the 13 channel names, the raw and calibrated series
(13 × 61), the swing period and weights, the room and the fold, the reference
minutes, the CSI rate and whether it passes 30 Hz, the verdict (`p`, `label`,
the rooms the net was trained on), the model's identity and the GT / camera
truth of the window. The net that judges a capture never saw its room; the
reference is that room's label-free low-P5 minutes (environment rooms) or the
install empty minutes (the scenario C session). See `backend/tfm_phys.py`.

### `GET /api/realtime/status` (the Realtime tab)

The server that reaches the board over the cable keeps its own CSI stream
open (`backend/realtime.py`: `/var/csi/csi_stream.sh` on the board, the
capture stimulus, a ping every 0.02 s) and every 5 s judges the last 61 s
with the final model (`backend/realtime_presence.py`: the scnC fold, trained
on env1 + env2, calibrated by the room's install reference). A window under
30 Hz is not judged. While a capture runs (its script holds
`/tmp/mtk-capture.lock`) the stream is handed to it and the capture's growing
`.bin` is read instead; the own stream resumes 5 s after the last capture.
The judgments are kept in memory for two hours; only the install reference
is saved.

Parameters: `window_s` (at most this far back, 10–7200, default 900),
`psince` (epoch s, judgments after it). Returns the stream's `state`,
`source`, `sampling_rate_hz` and `frames`, and `presence`: the model, fold,
threshold, hop and window, the install reference in force (`reference`,
`installing`, `install_done`) and the judgment `rows` (`t`, `p`, `rate_hz`,
`skipped`, `install_minute`, `compute_s`, ...). A row without `p` was not
judged: no reference yet, or the rate was under 30 Hz.

`POST /api/realtime/install` collects a new install reference from the next
five complete minutes (the room must be empty); `install/cancel` stops that
and keeps the reference in force. The reference is saved to `REALTIME_REF`.
`POST /api/realtime/start` / `stop` start and stop the stream (it starts with
the server unless `REALTIME_AUTOSTART=0`; stop also ends it on the board). A
proxy-mode server forwards these.

## Board and capture

The board (`root@192.168.50.80`) is wired to the capture laptop (`enp1s0`);
its serial console runs in `tio` inside the tmux session `tio`, which the
capture script uses to wake the board (`ka 01 01`, then `s` for a shell, then
eth0's address). CSI is measured on the board's wlan0, associated to the AP
`ASUS_00_5G`, from `/proc/net/wlan/csi_data`, with a ping every 0.02 s as the
stimulus (≈43 Hz of CSI). The webcam is `/dev/video2`. Captures land in the
capture directory (`CAPTURE_DIR`, default `/home/cyphy/feitcsi_parser/captures`)
as `<stamp>.bin` with `<stamp>_frames.tar` (1 JPEG/s), `<stamp>_meta.json`
and `<stamp>_cv.json`, and are uploaded to the collection host (ssh alias
`lg`) under `/home/lg_csi/lg_csi_captures/<YYYYMMDD>/`. The web's capture
controls run the same script: [`docs/capture_tab.md`](docs/capture_tab.md).

### Scripts

| Script | What |
|---|---|
| `capture_mtk_hourly.sh` | One capture from the board: preflight (link, serial wake, ssh, WiFi guard), deploy the board script, webcam frames, CSI streamed over ssh, live copy and upload to `lg`, labelling. `--duration SECS`; `--mode hourly\|30min\|10min\|calib` with `--show-cron` prints a crontab stanza. Header comments and `--help` hold the details |
| `webcam_capture.sh` | One JPEG per second from the webcam, beside a capture |
| `csi_live_ship.sh` | Live copy of a growing capture to `lg` |
| `sync_captures.sh` | Upload and label captures recorded while `lg` was unreachable (**Sync now** in the capture details) |
| `capture_continuous.sh` | Back-to-back capture supervisor; not in use |
| `csi-web.service`, `csi-web-tunnel.service` | systemd user units on the capture laptop: the web app on `:8002`, and the reverse tunnel that lets a server on `lg` drive it |
| `stream_pull.py` | Laptop side of the board's always-on run (`backend.stream_run`): pulls the segments and `judgments.jsonl` |
| `webcam_stream.sh`, `mjpeg_detect_relay.py` | Live webcam view on `lg` through an ssh tunnel; the relay draws YOLO person boxes |
| `label_frames.sh`, `cv_presence.py` | YOLO person detections for a capture's frames → `<stamp>_cv.json` (runs on `lg`, which has the GPU) |
| `gt_tables.py`, `build_ground_truth.py` | Build `data/gt_tables.csv` and `data/ground_truth.csv` |
| `set_meta.py`, `build_dataset_tree.py` | Set fields on capture sidecars; present the captures as a symlinked Room / Configuration / Scenario tree |
| `verify_deck_model.py`, `bench_deck_board.py` | The final model against the deck's numbers from the raw captures; its timing on the board |
| `lg_detect_replay.py` | The LG PoC detector replayed over a capture (run under `.venv-board`) |
| `test_changed.py` | Run only the tests a change can reach |

## Tests

```bash
uv run pytest                              # backend and scripts
uv run pytest -m app                       # one part of the suite (the parts: tests/parts.py)
uv run python scripts/test_changed.py      # only what the working-tree change reaches (--all, --base main, --dry-run)
npm --prefix frontend test                 # frontend (vitest)
```

Tests that need a capture (a labelled capture, the scenario C recording, a
ping or beacon capture) skip when it is absent.

## AGC correction

The receiver's automatic gain control holds the CSI level flat, but each gain
state has its own frequency response, so gain steps show in the amplitude
panel as single-frame vertical stripes that are the radio rather than the
room. With `agc=true` (the default; **AGC Correction** in the toolbar) the
amplitude of a MediaTek capture is corrected per gain state against the
dominant one (`backend/agc.py`). Nothing else changes: the CSI ratio divides
the common gain out, so the ratio panels and the CIR and Doppler built on the
ratio need no correction. `X-Tile-Agc` says whether the correction applied.

## Doppler

Two panels, in their own tab: an STFT of the **complex CSI ratio**, and one of
the time-unwrapped ratio phase. Both are subcarrier-averaged — each subcarrier
is transformed and the spectrograms are averaged, which lifts SNR without
asking you to pick a tone.

Raw wrapped phase is deliberately **not** offered. Its 2π jumps are broadband
steps that dominate an FFT and read as motion that is not there.

**The complex panel is signed; the phase panel is not.** A real series has a
conjugate-symmetric spectrum, so approaching and receding motion land on the
same row and the axis is one-sided, `0 … fs/2`. The complex ratio keeps both
halves: the axis runs `-fs/2 … +fs/2` with zero in the middle, and the sign is
real geometry rather than an artefact — both chains share an oscillator, so
the carrier frequency offset divides out of a ratio. It also never unwraps
anything, which the phase panel cannot avoid: measured on
`lg/20260825_185637.bin`, 0.027% of subcarrier-transitions step past 0.9π, and
each one the unwrapper misreads offsets that subcarrier by 2π for the rest of
the capture — the full-height bars at 29 s, 92 s and 390 s are those events.

The raw channel's amplitude is not offered. It carries the receiver's AGC: on that
capture `rssi_1` walks four levels in 3 dB steps, and its per-frame common
mode moves 2.34 dB at p99 against the ratio's 1.09. An AGC step is a
frame-wide impulse — broadband, every subcarrier at once, which is what the
vertical striping on that panel always was. Occupied-against-empty contrast in
0.1–0.6 Hz: **6.10 dB** on the raw channel against **15.18 dB** on the ratio
amplitude. The ratio divides the gain out; the raw channel cannot.

Respiration reaches this panel as a **symmetric pair** of sidebands about
zero, not as a single shifted peak: a chest oscillates in place rather than
traversing the wave, and the Bessel expansion of that puts matched pairs at
±f_b, ±2f_b. Measured over the occupied stretch of that capture, mean power in
0.1–0.6 Hz is within 2% of its mirror below zero.

### What it can see

Doppler shift is `f_d = 2v/λ`, so at 5 GHz a 1 m/s hand movement sits near
**33 Hz** — above the Nyquist of every capture here. Frame rate is the limit
(the dataset's captures since 2026-10, at a ping every 0.02 s, run at about
42 Hz: ±21 Hz):

| capture | frames | PRF | worst gap | Nyquist |
|---|---|---|---|---|
| `20260822_070002.bin` | 60,796 | 17.9 Hz | 116 ms | ±8.9 Hz |

So this is a respiration-and-presence instrument, not a gesture one. Measured
across six slices each: `20260821_170002.bin` (evening) carries a 0.08–0.28 Hz
line at 2.4–4.2× contrast; `20260822_070002.bin` (07:00 the next morning) is
flat at 1.05–1.23×. Occupied versus empty is legible. A flat panel is a real
reading, not a broken one.

Because the interesting band is a few percent of the axis — the bottom few on
the one-sided panel, the middle few on the signed one — **shift + wheel** to
zoom the frequency axis is how you actually read these.

### Windows and gaps

The window is set in *seconds*, not frames, because frame rate varies from 5 to
44 Hz across captures — a fixed frame count would mean a different physical
window per file. Longer window, finer frequency resolution, fewer columns.

Frames are resampled onto a uniform grid first, at the capture's median rate.
Dropouts are bridged by interpolation, but only proportionally: a column is
blanked once more than `max_gap_fraction` (default 50%) of its window was
invented.

Bridging *every* gap unconditionally is the tempting simplification and is
wrong. The August captures this was built against held six holes over 10
seconds, one of 22.9 s, and interpolating those produces a perfectly flat
stretch — and flat reads as "no motion", not "no data", which on a presence
panel is the one lie that matters. Blanking on *any* gap is equally wrong in
the other direction: on an overnight capture with 130 gaps, 66% of them under
a second (35 s in total), it blanked **32.3%** of columns against 6.3% real
dead time. The proportional rule leaves **3.8%** blank, and the 22.9 s hole
still shows as a hole.

Subcarriers that are non-finite for the whole capture (DC/guard band, dropped
pilots — 11 of 256 on an MTK file) are excluded from the average rather than
poisoning it. Each window is zero-padded before the FFT, which interpolates the
frequency axis for a smoother panel without claiming extra resolution.

## Capture paths

Every endpoint that takes a `path` runs it through one chokepoint,
`resolve_capture_path`, which confines reads to the capture roots. Requests
outside them are `404`, whatever they name.

Accepted spellings:

| Form | Example |
|---|---|
| Root-relative, nested included | `20261023_132301.bin`, `20261023/20261023_132301.bin` |
| Repo-root-relative | `captures/20261023_132301.bin` |
| Absolute, inside a root | `/srv/csi/captures/20261023/20261023_132301.bin` |

A `..` component is **rejected outright** rather than normalised, so no request
can climb out of a root. `/etc/passwd`, `../pyproject.toml`, and an absolute
path to anything outside the roots all return `404`.

Symlinks *inside* a root are followed wherever they point, including outside
it. Placing one requires filesystem access to the server, which is an
operator's deliberate act — unlike a path an HTTP caller supplies. So the
normal way to attach a large archive stays:

```bash
ln -s /mnt/data/csi captures/archive
```

### Extra roots

`captures/` is always a root. A deployment that would rather point at a data
mount than symlink it in can name more, separated by `:`:

```bash
CSI_CAPTURE_ROOTS=/mnt/data/csi:/srv/archive npm run serve
```

Only `captures/` is walked by `/api/captures`; extra roots are readable by
path but are not listed.

> **This is confinement, not authentication.** The API still has no login and
> `allow_origins=["*"]`. Anyone who can reach the port can read every capture
> under every root. Keep it on loopback behind an SSH tunnel, or put a reverse
> proxy with auth in front, before exposing it.

## Interpolation

One flag, `interpolate` (default `true`), governs filling gaps in two
different axes, and the frontend's **Interpolate** toolbar button toggles
both together:

- **Subcarrier axis.** Structural nulls — pilots, the DC/guard band — are
  filled by interpolation across neighbouring subcarriers within a frame.
  This is `backend.batch.decode_frames`'/`backend.mtk.decode_frames`'
  `interpolate` parameter; see their docstrings for the null-run and
  MAX_NULL_RUN details.
- **Time axis.** A display column with no decoded frame in it — a gap
  between samples, not a real capture dropout — is filled by linear
  interpolation between the two frames bracketing it, weighted by how far
  the column's centre sits between their timestamps. Only gaps within 2x the
  95th-percentile inter-frame interval are touched; a real dropout is wider
  than that and stays NaN regardless of the flag, so turning interpolation
  off never hides one.

`false` leaves both axes exactly as decoded off the wire — every structural
null and every sampling gap NaN. This is the honest view of what the hardware
actually reported; `true` (the default) is the smoothed one most panels are
easier to read in.

The time-axis fill is a plain weighted average for every metric except the
two wrapped-phase ones (`phase`, `csi_ratio_phase`). Averaging a wrapped angle directly is wrong at
the branch cut: a frame at +3.1 rad and its neighbour at -3.1 rad are 0.08 rad
apart on the circle, and a plain average lands near 0 rad — the long way
round. Those two metrics are blended as `exp(i*phase)` and converted back
with `atan2`, which follows the circle instead. Every other metric, including
the time-unwrapped ratio phase, is by construction no longer an angle on a
circle and takes the plain average.

## Phase views

Everything the decoder produces comes out of `np.angle`, so the four base
metrics are **wrapped** to (−π, π]. The ±π banding in those plots is the
branch cut, not structure in the channel. They use a cyclic colormap
(matplotlib's twilight) so a wrap does not paint a false hard edge.

One derived metric undoes that, `csi_ratio_phase_time_unwrapped`
(`backend.phase.unwrap_time`): the ratio phase unwrapped along **time**, so
each subcarrier's trace is continuous accumulated phase as the channel moves.
This is the motion view. It runs per subcarrier on full frame blocks, before
tile column aggregation — aggregation drops frames, and a phase sequence with
holes cannot be unwrapped — and restarts at every capture gap longer than ten
median frame intervals, so a misread step cannot shift the rest of the
capture.

It is built on the ratio because only the ratio's phase means anything across
frames: rx1/rx0 shares an oscillator and clock between the two chains, so the
division cancels the random per-packet offset (CFO/PLL) and most of the
sampling-time slope that make a single chain's phase incomparable from packet
to packet. (On a MediaTek capture the two halves are transmit chains rather
than receive ones, which cancels the same offsets but leaves a deliberate
ramp behind — see [MediaTek captures](#mediatek-captures).)

An unwrapped trace is not an angle on a circle any more, so the frontend
gives it a sequential palette and fits the color scale to the first tile's
1st/99th percentile band, exactly as amplitude does.

## Channel impulse response

`csi_cir` inverse-FFTs the **CSI ratio** (tpi1/tpi0, see
[MediaTek captures](#mediatek-captures)) along the subcarrier axis into delay
(`backend.cir`). Where every other panel reads the channel in frequency, this
one reads it in delay: a change at a different path length lands on a
different tap instead of showing up as ripples across subcarriers.

**The ratio, not the raw channel.** An IFFT of rx0/tx0 alone was served here
first and dropped: a single chain has nothing to cancel the receiver's
per-packet timing offset against, so its peak sat 14 taps off centre and
wandered 1.4 taps (5.3 m) frame to frame, and scored on a capture with a known
walk it separated motion from quiet 1.01 to 1 — no separation at any
smoothing. The ratio cancels that jitter, because both halves come out of one
packet and one timing recovery, and separates the same test 1.65 to 1. The
cost is the absolute read: the IFFT of a ratio is the *difference* of two
impulse responses, so a peak is a delay at which the two chains disagree.
Read it as "something changed about 10 m further out than the direct path",
never as "a reflector sits 10 m away".

What is drawn:

- **dB below each frame's own peak**, floored at −120 dB and drawn on a fixed
  −30 … 0 dB range. A delay response spans three orders of magnitude, so a
  linear scale saturates the direct path into one block.
- **±8 taps about the centre.** One tap is c / 80 MHz = 3.75 m of excess path;
  a 5 m room can fill about four. The far taps of a ratio's transform are
  arithmetic (a division in frequency is a deconvolution in time), not echoes,
  so they are cropped rather than drawn.
- **Nearest-frame columns**, not max-hold: every frame already sits at 0 dB
  on its strongest tap, so a maximum could only drag the other rows up.

Two things are undone around the IFFT, because every metric here is laid out
DC-centred rather than in FFT bin order (see [Data Format](#data-format)):
`ifftshift` before it (skipping it moves every echo to the wrong delay, it
does not blur), and `fftshift` after it, so the panel reuses the centred axis
of the frequency-domain panels, labelled in metres of excess path. Null subcarriers
(the guard band, DC and pilots) are read as zero energy on that tone; a frame
with no ratio stays NaN rather than becoming a confident flat zero. A CIR row is a delay tap, not a subcarrier, so the tile layer's
per-cell coverage check does not apply; per-*frame* coverage still holds.

## Data Format

### MediaTek captures

Captures pulled off the LG webOS board (`/var/iwtools/iw-priv`, read from
`/proc/net/wlan/csi_data`) are checked by sniffing the bytes (`mtk.can_read`),
not by extension. Records are self-delimiting TLVs —
`magic 0xAC | length u16 LE | tag(1) len(2 LE) value ...` — samples are 14-bit
signed rather than `int16`, and subcarriers arrive in raw FFT bin order, so
`fftshift` is applied on decode (index N/2 is then DC).
A frame is a *group* of up to four records closed by bit 15 of tag 18, never a
run sharing a timestamp: the millisecond clock ticks mid-group.

**The ratio is a transmit pair.** Records are indexed by `tpi` and `rpi`. The
axes are told apart by the transmitter's cyclic shift, which 802.11 applies
per transmit chain and to nothing else: dividing along `tpi` leaves a ramp,
dividing along `rpi` leaves none. So `tpi` indexes the AP's transmit chains,
and it is `tpi` that gets mapped onto the pipeline's rx axis, because
everything downstream reads the ratio off `rx1/rx0`. **The "CSI ratio"
therefore compares two antennas at the far end of the link**, not two on the
receiver. It cancels the receiver's CFO/SFO all the same — the two halves come
out of one packet, one receive chain and one timing recovery.

`rpi` plane 1 is real signal, not a dead chain (59.43 dB against plane 0's
59.95 dB, smooth across frequency at 0.995), so it is not obvious from the
file alone what it is on a board documented as 1x1. It is not used, because
its ratio is far noisier per frame: at the shortest frame gap the `tpi` ratio
moves 0.158 rad where the `rpi` ratio moves 0.896 rad, already most of the
1.571 rad a uniformly random phase would give.

**The cyclic shift is removed by default.** Because the two halves of the
ratio are two different transmit chains, the fixed per-chain delay the
standard mandates does not cancel; it survives as a pure linear phase ramp.
It measures 396.6–402.7 ns across all six captures on hand — the −400 ns the
standard specifies for a second stream — with no frame of any file dissenting
on the sign. At 80 MHz that wraps the phase about 30 times across the band,
which is enough to make any statistic taken along the subcarrier axis
meaningless: the raw ratio phase of `capture1.bin` has a circular resultant of
0.010, indistinguishable from uniform, where removing the ramp lifts it to
0.842.

The ramp is measured once per file — not per view, so panning or zooming
cannot change it — and subtracted about each
band's own DC bin, so a 20 MHz and an 80 MHz frame land on one phase
reference. Only `csi_ratio_phase` is affected; `ratio_amp` is unchanged
because the correction is a unit-magnitude rotation, and `amplitude`/`phase`
read rx0 and never see it. Pass `deslope=False` to `mtk.decode_frames` for the
ratio as decoded. A capture whose frames disagree on the ramp's sign, or whose
ramp is shallower than 0.05 rad/subcarrier, gets no correction at all rather
than a number not worth trusting.

Two things to watch when using this ratio. It depends on the AP continuing to
send two streams — 59 of `capture1.bin`'s 1290 groups are single-stream and
have no ratio at all — where a genuine receive pair is always present because
it is your own hardware. And no rate word exists in the format (tag 19 reads 0
on every record), so there is no way to confirm from the file whether the AP
ever applies beamforming; if it did, `tpi` would index precoded combinations
rather than antennas. Nothing in the captures here suggests it happens — no
frame-to-frame jump exceeds 0.664 rad — but it is not provable from the data.
