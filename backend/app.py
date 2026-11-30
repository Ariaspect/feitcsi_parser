"""FastAPI app serving FeitCSI parsed readings as JSON and binary tiles."""

from __future__ import annotations

import csv
import json
import os
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePath
from typing import NamedTuple

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import subprocess

from . import af8_explain, calib41, capture_control, classifier, farsense, framediff, hybrid, hybrid2, lgdetect, lgproc, ml_heads, motionsig, realtime, tfm_model, truth as truthmod
from .presence import CHANNELS
from .stream import get_stream
from .tiles import (
    DOPPLER_METRICS,
    TILE_METRICS,
    _presence_grid,
    compute_doppler,
    compute_presence,
    compute_tile,
    get_index,
    reset_tile_caches,
)
from .index import parse_mac_filter, parse_mimo_filter

DEFAULT_PATH = "captures/capture.dat"
DEFAULT_WINDOW = 200

CAPTURES_DIR = Path(__file__).resolve().parent.parent / "captures"
# The default window a calibration reference may sit from the capture it
# scores. Named rather than only defaulted, because /api/phase1 compares
# against it to flag a caller that widened it.
_DEFAULT_REF_AGE_H = 6.0
# .dat = FeitCSI, .bin = MediaTek.
CAPTURE_SUFFIXES = (".dat", ".bin")
# Depth cap on the captures/ walk. Deep enough for any sane layout, and a
# hard stop if a directory tree turns out to be pathological.
MAX_CAPTURE_DEPTH = 8

app = FastAPI(title="FeitCSI Parser API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    # X-Tile-* headers must be explicitly exposed, otherwise browsers hide
    # them from JavaScript and the tile body is unusable.
    expose_headers=[
        "X-Tile-Width",
        "X-Tile-Height",
        "X-Tile-T0",
        "X-Tile-T1",
        "X-Tile-DT",
        "X-Tile-Level",
        "X-Capture-TMin",
        "X-Capture-TMax",
        "X-Tile-Frames",
        "X-Tile-Total",
        "X-Tile-Exact",
        "X-Tile-Anchored",
        "X-Tile-VMin",
        "X-Tile-VMax",
        "X-Tile-PLow",
        "X-Tile-PHigh",
        "X-Tile-Filled",
        "X-Doppler-Width",
        "X-Doppler-Height",
        "X-Doppler-Fs",
        "X-Doppler-FMin",
        "X-Doppler-FMax",
        "X-Doppler-Win",
        "X-Doppler-Hop",
        "X-Doppler-WinSeconds",
        "X-Doppler-Frames",
        "X-Doppler-ColT0",
        "X-Doppler-ColT1",
        "X-Doppler-Blank",
        "X-Doppler-ScaleMin",
        "X-Doppler-ScaleMax",
    ],
)
# The bundle (550 kB) and the capture listing (350 kB of JSON) shrink to a
# fifth or less; the page is often opened over a slow remote link.
app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=5)


ROOTS_ENV_VAR = "FEITCSI_CAPTURE_ROOTS"


def capture_roots() -> list[Path]:
    """Directories the API is allowed to read captures from.

    ``captures/`` always, plus any ``os.pathsep``-separated paths named in
    ``$FEITCSI_CAPTURE_ROOTS``.  Empty by default, so a stock deployment
    reads from exactly one directory.

    The env var exists for deployments that keep captures on a data mount and
    would rather point at it than symlink it in; a symlink inside ``captures/``
    remains the simpler option and is still followed.
    """
    roots = [CAPTURES_DIR]
    extra = os.environ.get(ROOTS_ENV_VAR, "")
    roots.extend(Path(part) for part in extra.split(os.pathsep) if part.strip())
    return roots


def _under_root(target: Path, root: Path) -> bool:
    """True if *target* sits inside *root*, comparing both spellings.

    ``root`` is checked as written and as resolved, because ``captures/`` may
    itself be a symlink: an absolute path handed out by ``/api/captures`` is
    spelled with the unresolved root, so comparing only against the resolved
    one would reject the app's own output.
    """
    for base in {root, root.resolve()}:
        if target == base or base in target.parents:
            return True
    return False


def resolve_capture_path(path: str) -> Path:
    """Validate and resolve a capture file path.

    This is the single chokepoint for all filesystem access from the API, and
    it confines every request to :func:`capture_roots`.

    Accepted spellings, all of which ``/api/captures`` or the README produce:

    * root-relative, including nested — ``capture.dat``, ``2026-08/x.dat``
    * legacy repo-root-relative — ``captures/capture.dat`` (``DEFAULT_PATH``)
    * absolute, as long as it lies inside a root

    A ``..`` component is rejected outright rather than normalised, so no
    request can climb out of a root.  Symlinks *inside* a root are still
    followed wherever they point: placing one requires filesystem access to
    the server, which is a deliberate act by an operator, not something an
    HTTP caller can arrange.

    Rejects the empty string, anything outside every root, and anything that
    is not an existing regular file.
    """
    if not path or not path.strip():
        raise HTTPException(status_code=400, detail="path parameter is required")

    not_found = HTTPException(status_code=404, detail=f"File not found: {path}")
    roots = capture_roots()
    p = Path(path)

    if p.is_absolute():
        # Confine before touching the filesystem, and never on a resolved
        # path -- resolving first would let a symlink inside a root decide
        # the verdict, and those are allowed to point outside it.
        if not any(_under_root(p, root) for root in roots):
            raise not_found
        if not p.is_file():
            raise not_found
        return p.resolve()

    if ".." in p.parts:
        raise not_found

    candidates = [p]
    # 'captures/capture.dat' is how DEFAULT_PATH and the README spell it.
    if p.parts and p.parts[0] == CAPTURES_DIR.name:
        candidates.append(Path(*p.parts[1:]))

    for root in roots:
        for candidate in candidates:
            target = root / candidate
            if target.is_file():
                return target.resolve()

    raise not_found


@app.get("/api/snapshot")
def snapshot(
    path: str = Query(DEFAULT_PATH, description="Path to .dat file"),
    max_packets: int = Query(DEFAULT_WINDOW, ge=1, le=10000),
) -> dict:
    p = resolve_capture_path(path)

    # Cached per path: decodes only the bytes appended since the last poll,
    # so refresh cost tracks new frames rather than total capture size.
    stream = get_stream(p)
    try:
        stream.update()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Parse error: {exc}") from exc

    window = stream.snapshot(max_packets=max_packets)

    amp_finite = window.amplitude[np.isfinite(window.amplitude)]
    phase_finite = window.phase[np.isfinite(window.phase)]
    ratio_amp_finite = window.ratio_amplitude[np.isfinite(window.ratio_amplitude)]
    ratio_phase_finite = window.ratio_phase[np.isfinite(window.ratio_phase)]

    return {
        "filename": window.filename,
        "chipset": window.chipset,
        "bandwidth": window.bandwidth,
        "num_subcarriers": window.num_subcarriers,
        "total_packets": stream.total_frames,
        "window_packets": len(window),
        "time_seconds": window.time_seconds.tolist(),
        "amplitude": window.amplitude.tolist(),
        "phase": window.phase.tolist(),
        "ratio_amplitude": window.ratio_amplitude.tolist(),
        "ratio_phase": window.ratio_phase.tolist(),
        "amp_min": float(np.nanmin(amp_finite)) if amp_finite.size else 0.0,
        "amp_max": float(np.nanmax(amp_finite)) if amp_finite.size else 1.0,
        "phase_min": float(np.nanmin(phase_finite)) if phase_finite.size else -np.pi,
        "phase_max": float(np.nanmax(phase_finite)) if phase_finite.size else np.pi,
        "ratio_amp_min": float(np.nanmin(ratio_amp_finite)) if ratio_amp_finite.size else 0.0,
        "ratio_amp_max": float(np.nanmax(ratio_amp_finite)) if ratio_amp_finite.size else 1.0,
        "ratio_phase_min": float(np.nanmin(ratio_phase_finite)) if ratio_phase_finite.size else -np.pi,
        "ratio_phase_max": float(np.nanmax(ratio_phase_finite)) if ratio_phase_finite.size else np.pi,
    }


@app.get("/api/meta")
def meta(
    path: str = Query(..., description="Path to .dat file"),
    mimo: str | None = Query(None, description="MIMO filter: 'all' or 'NxM' (e.g. '2x1', '2x2')"),
    source_mac: str | None = Query(None, description="Source MAC filter, e.g. 'd8:3a:dd:29:22:f5'"),
) -> dict:
    """Cheap metadata endpoint — index only, never decodes payloads.

    Returns capture geometry and time range.  On a 211 MB capture this returns
    in well under a second because it only builds a FrameIndex.

    ``mimo`` and ``source_mac`` filter the reported counts and time range to
    frames that match. The full capture's geometry (num_subcarriers, num_rx,
    num_tx, bandwidth, chipset) is a property of the file and is reported
    unfiltered.
    """
    p = resolve_capture_path(path)
    idx = get_index(p)

    try:
        mimo_filter = parse_mimo_filter(mimo)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    mac_filter = parse_mac_filter(source_mac)
    mask = idx.filter_mask(mimo=mimo_filter, source_mac=mac_filter)
    filtered_count = int(mask.sum())

    if filtered_count > 0:
        idxs = np.flatnonzero(mask)
        t_min = float(idx.times[idxs[0]])
        t_max = float(idx.times[idxs[-1]])
    else:
        t_min = 0.0
        t_max = 0.0

    return {
        "filename": p.name,
        "chipset": idx.chipset,
        "bandwidth": idx.bandwidth,
        "num_subcarriers": idx.num_subcarriers,
        "total_frames": filtered_count,
        "t_min": t_min,
        "t_max": t_max,
        "num_rx": idx.num_rx,
        "num_tx": idx.num_tx,
    }


@app.get("/api/filters")
def filters(path: str = Query(..., description="Path to .dat file")) -> dict:
    """Distinct MIMO modes and source MACs present in a capture.

    Used to populate the frontend dropdowns. Cheap (header scan only).
    """
    p = resolve_capture_path(path)
    idx = get_index(p)

    if idx.count == 0:
        return {"mimo_modes": [], "source_macs": []}

    mimo_modes = sorted({
        f"{int(rx)}x{int(tx)}"
        for rx, tx in zip(idx.num_rx_arr, idx.num_tx_arr)
    })
    # Preserve first-seen order for MACs (stable in the index).
    seen: dict[str, None] = {}
    for m in idx.source_macs:
        seen.setdefault(m, None)
    return {"mimo_modes": mimo_modes, "source_macs": list(seen)}


@app.get("/api/tile")
def tile(
    path: str = Query(..., description="Path to .dat file"),
    t0: float = Query(..., description="Start of requested time window (seconds)"),
    t1: float = Query(..., description="End of requested time window (seconds)"),
    width: int = Query(1600, ge=1, description="Output columns (client plot width in pixels; capped at 4096)"),
    metric: str = Query("amplitude", description=f"One of: {', '.join(TILE_METRICS)}"),
    mimo: str | None = Query(None, description="MIMO filter: 'all' or 'NxM' (e.g. '2x1', '2x2')"),
    source_mac: str | None = Query(None, description="Source MAC filter, e.g. 'd8:3a:dd:29:22:f5'"),
    interpolate: bool = Query(
        True,
        description="Linearly interpolate gaps in both axes: structural "
        "nulls (pilots, DC/guard band) along subcarrier, and sampling gaps "
        "along time. False leaves both as NaN, as decoded on the wire.",
    ),
    agc: bool = Query(
        True,
        description="Remove the receiver's own per-gain-state amplitude "
        "distortion. The NIC's AGC holds the level flat but each gain state "
        "has its own frequency response, so gain steps show as single-frame "
        "vertical stripes in the amplitude view that are the radio, not the "
        "room. Affects amplitude and the CIR built on it; the CSI ratio "
        "divides the gain out and is left alone. MediaTek captures only.",
    ),
) -> Response:
    """Pre-aggregated grid at display resolution, as raw little-endian float32.

    The body is a bare ``(num_subcarriers, width)`` float32 array, row-major,
    with row 0 = highest subcarrier index.  Metadata rides in response headers
    so the body stays a buffer the client can wrap in ``Float32Array``.

    ``X-Capture-TMin``/``TMax`` are the whole file's extent, NOT this tile's
    window -- the client already knows the window it asked for, and what it
    cannot know is how far the capture has grown since. Returning it here lets
    a live view track the newest packet without a second /api/meta round trip.
    """
    if metric not in TILE_METRICS:
        raise HTTPException(
            status_code=400,
            detail="metric must be one of: " + ", ".join(f"'{m}'" for m in TILE_METRICS),
        )

    p = resolve_capture_path(path)

    try:
        mimo_filter = parse_mimo_filter(mimo)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    mac_filter = parse_mac_filter(source_mac)

    grid, meta = compute_tile(
        p, t0, t1, width, metric,
        mimo=mimo_filter, source_mac=mac_filter, interpolate=interpolate,
        agc_correct=agc,
    )

    body = grid.astype("<f4", copy=False).tobytes()

    return Response(
        content=body,
        media_type="application/octet-stream",
        headers={
            "X-Tile-Width": str(grid.shape[1]),
            "X-Tile-Height": str(grid.shape[0]),
            # The window this tile actually covers. Columns are quantised to
            # the lattice, so the tile spans the smallest aligned range
            # containing the request and the client crops -- which is what
            # stops a pan or a live poll re-quantising the whole picture. A
            # client that ignores these and assumes it got the window it asked
            # for will draw the tile shifted by up to one column.
            "X-Tile-T0": str(meta["t0"]),
            "X-Tile-T1": str(meta["t1"]),
            "X-Tile-DT": str(meta["dt"]),
            "X-Tile-Level": str(meta["level"]),
            "X-Capture-TMin": str(meta["t_min"]),
            "X-Capture-TMax": str(meta["t_max"]),
            "X-Tile-Frames": str(meta["frames_decoded"]),
            "X-Tile-Total": str(meta["total_in_range"]),
            "X-Tile-Exact": "1" if meta["exact"] else "0",
            # 0 when a correction metric had no absolute orientation to
            # anchor to, so its polarity is not comparable with another view.
            "X-Tile-Anchored": "1" if meta["anchored"] else "0",
            # 1 when the AGC correction actually applied. 0 means the values
            # are exactly as decoded -- the toggle is off, the metric is one
            # the table does not touch, the capture is not MediaTek, or it
            # never changed gain state.
            "X-Tile-Agc": "1" if meta["agc_corrected"] else "0",
            "X-Tile-AgcStates": str(meta["agc_states"]),
            "X-Tile-VMin": str(meta["vmin"]),
            "X-Tile-VMax": str(meta["vmax"]),
            "X-Tile-PLow": str(meta["p_low"]),
            "X-Tile-PHigh": str(meta["p_high"]),
            "X-Tile-Filled": str(meta["filled_columns"]),
        },
    )


@app.get("/api/doppler")
def doppler(
    path: str = Query(..., description="Path to capture file"),
    t0: float = Query(..., description="Start of requested time window (seconds)"),
    t1: float = Query(..., description="End of requested time window (seconds)"),
    metric: str = Query("csi_ratio_complex", description=f"One of: {', '.join(DOPPLER_METRICS)}"),
    win_seconds: float = Query(10.0, gt=0, le=600, description="STFT window length in seconds; clamped to the range if longer"),
    overlap: float = Query(0.5, ge=0.0, lt=1.0, description="Window overlap fraction"),
    max_gap_fraction: float = Query(0.5, gt=0.0, le=1.0, description="Blank a column once more than this fraction of its window is interpolated across dropouts"),
    mimo: str | None = Query(None, description="MIMO filter: 'all' or 'NxM'"),
    source_mac: str | None = Query(None, description="Source MAC filter"),
    interpolate: bool = Query(True, description="Fill structural subcarrier nulls before transforming"),
) -> Response:
    """Subcarrier-averaged Doppler spectrogram, as raw little-endian float32.

    The body is a bare ``(win // 2 + 1, n_windows)`` array, row-major, row 0 =
    highest Doppler frequency -- the same row order ``/api/tile`` uses, so the
    same client-side renderer draws it.

    The frequency axis runs ``X-Doppler-FMin`` to ``X-Doppler-FMax``, and
    whether it is one-sided depends on the metric. ``amplitude`` and
    ``csi_ratio_phase_time_unwrapped`` are real signals: their spectra are
    conjugate-symmetric, ``FMin`` is 0, and the sign of the Doppler shift is
    not recoverable -- approaching and receding motion land on the same row.
    ``csi_ratio_complex`` is the complex ratio itself, so the axis is
    two-sided, runs about -Nyquist to +Nyquist, and the sign is real: positive
    is one direction of radial motion and negative the other. Both chains
    share an oscillator, so the carrier frequency offset that would otherwise
    bias the whole axis divides out of a ratio, and what is left is geometry.

    ``X-Doppler-Fs`` is the capture's own median frame rate over the frames in
    range, so ``FMax`` is this file's true Nyquist rather than a function of
    any requested width. Motion above it aliases: at 5 GHz a 1 m/s movement
    sits near 33 Hz, well above every capture this was built against.

    A window longer than the range holds is clamped rather than refused, so
    zooming in never blanks the panel; ``X-Doppler-WinSeconds`` reports what
    was actually used. ``X-Doppler-Blank`` counts columns dropped for being
    mostly interpolated across dropouts.

    **Values are normalised dB, not raw magnitude.** An unnormalised FFT bin
    scales with the window length -- a unit tone reads 213.5 at a 600-sample
    window and 71.3 at 200, exactly the ratio of the two -- so the same motion
    changed brightness whenever the window was clamped by a zoom. Each branch
    is divided by its taper's coherent gain, which leaves the tone's own
    amplitude, and then expressed in dB because the values span five orders of
    magnitude. ``X-Doppler-ScaleMin``/``ScaleMax`` carry the fixed colour range
    that follows from this, measured over ten September captures rather than
    chosen: it spans the complex panel's 1st-to-99th percentile and contains
    the phase panel's whole range. A client that auto-fits instead will make
    two captures of the same room look different.
    """
    p = resolve_capture_path(path)

    try:
        mimo_filter = parse_mimo_filter(mimo)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        spec, meta = compute_doppler(
            p, t0, t1, metric,
            win_seconds=win_seconds,
            overlap=overlap,
            max_gap_fraction=max_gap_fraction,
            mimo=mimo_filter,
            source_mac=parse_mac_filter(source_mac),
            interpolate=interpolate,
        )
    except ValueError as exc:
        # Bad metric, or a window the requested range cannot hold. Both are
        # the caller's parameters rather than a server fault.
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return Response(
        content=spec.astype("<f4", copy=False).tobytes(),
        media_type="application/octet-stream",
        headers={
            "X-Doppler-Width": str(spec.shape[1]),
            "X-Doppler-Height": str(spec.shape[0]),
            "X-Doppler-Fs": str(meta["fs"]),
            "X-Doppler-FMin": str(meta["f_min"]),
            "X-Doppler-FMax": str(meta["f_max"]),
            "X-Doppler-Win": str(meta["win"]),
            "X-Doppler-Hop": str(meta["hop"]),
            "X-Doppler-WinSeconds": str(meta["win_seconds"]),
            "X-Doppler-Blank": str(meta["blank_columns"]),
            "X-Doppler-Frames": str(meta["frames_used"]),
            "X-Doppler-ColT0": str(meta["col_t0"]),
            "X-Doppler-ColT1": str(meta["col_t1"]),
            # The fixed dB range this panel should be drawn with. Values are
            # normalised by the taper's coherent gain, so the same number means
            # the same motion at every window length and every zoom -- which is
            # what makes a fixed scale possible at all.
            "X-Doppler-ScaleMin": str(meta["scale_min"]),
            "X-Doppler-ScaleMax": str(meta["scale_max"]),
            "X-Capture-TMin": str(meta["t_min"]),
            "X-Capture-TMax": str(meta["t_max"]),
            "X-Tile-VMin": str(meta["vmin"]),
            "X-Tile-VMax": str(meta["vmax"]),
            "X-Tile-PLow": str(meta["p_low"]),
            "X-Tile-PHigh": str(meta["p_high"]),
        },
    )


def _nullable(values: np.ndarray) -> list[float | None]:
    """Serialise a float array with non-finite entries as JSON ``null``.

    ``json.dumps`` writes a bare ``NaN``, which is not JSON and which
    ``JSON.parse`` rejects outright -- so a single blanked window would take
    the whole response down. ``null`` is also the right thing for a chart to
    receive: it draws a break in the line rather than a zero, which is exactly
    what a window with no verdict should look like.
    """
    return [float(v) if np.isfinite(v) else None for v in np.asarray(values, dtype=float)]


@app.get("/api/lgdetect")
def lg_detect(   # not `lgdetect`: that name is the module this calls
    path: str = Query(..., description="Path to the capture"),
    margin_s: float = Query(truthmod.DEFAULT_MARGIN_S, ge=0, le=60, description="Empty camera frames within this many seconds of a transition are not scored; 0 trusts every frame"),
    threshold: float = Query(26.0, gt=0, le=200, description="Its change-detection threshold in dB; 26 is the value the script ships with"),
    absence: float = Query(10.0, gt=0, le=600, description="Seconds without movement before it reports absence"),
) -> dict:
    """Replay the LG on-board detector over a capture and report what it said.

    The detector runs under a NumPy 1.x interpreter, matching the board. Its
    length arithmetic shifts a numpy uint8 left by 8, which NumPy 2 keeps as
    uint8 and evaluates to 0 -- the TLV walk then desynchronises at the first
    CSI field and produces frames with zeroed imaginary parts rather than an
    error. Replayed on the project venv it would be measuring the NumPy
    version rather than the detector, so it gets its own venv and a subprocess.

    A first run costs about 20 s per 5-minute capture -- it loops over 256
    subcarriers per record in pure Python -- and is cached thereafter.

    Where the capture carries webcam labels, its verdict is scored against
    them. The comparison is the point: the detector is a frame-to-frame
    amplitude-difference trigger, so it answers "is something changing", and
    the labels say whether anyone was actually there.
    """
    p = resolve_capture_path(path)
    try:
        result = lgdetect.run(p, threshold=threshold, absence=absence)
    except lgdetect.BoardEnvMissing as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(status_code=504, detail=f"replay timed out: {exc}") from exc
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    spans = lgdetect.intervals(result["events"], result["duration"])
    out = dict(result)
    out["intervals"] = [{"t0": a, "t1": b} for a, b in spans]

    # Score against the webcam labels when the capture has them.
    out["truth"] = None
    stem = p.with_suffix("")
    cv_path = stem.parent / f"{stem.name}_cv.json"
    meta_path = stem.parent / f"{stem.name}_meta.json"
    if cv_path.exists():
        try:
            cv = json.loads(cv_path.read_text())
            base = None
            if meta_path.exists():
                base = json.loads(meta_path.read_text()).get("capture_start_utc_epoch")
            frames = cv.get("frames") or []
            if base is None and frames:
                base = frames[0].get("epoch")
            if base is not None and frames:
                times, truth = [], []
                for f in frames:
                    if f.get("epoch") is None:
                        continue
                    times.append(float(f["epoch"]) - float(base))
                    truth.append(bool(f.get("boxes")))
                said = [any(a <= t < b for a, b in spans) for t in times]
                # Empty frames within margin_s of a transition are the seconds
                # the camera cannot vouch for -- see backend.truth -- and are
                # scored in neither direction.
                ambiguous = truthmod.ambiguous_frames(
                    np.asarray(times), np.asarray(truth, dtype=bool), margin_s
                )
                scored = [(s, t) for s, t, a in zip(said, truth, ambiguous) if not a]
                tp = sum(1 for s, t in scored if s and t)
                fp = sum(1 for s, t in scored if s and not t)
                fn = sum(1 for s, t in scored if not s and t)
                tn = sum(1 for s, t in scored if not s and not t)
                n = max(len(scored), 1)
                out["truth"] = {
                    "timeS": times,
                    "present": truth,
                    "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                    "excluded": int(ambiguous.sum()),
                    "marginSeconds": float(margin_s),
                    "accuracy": (tp + tn) / n,
                    "precision": tp / max(tp + fp, 1),
                    "recall": tp / max(tp + fn, 1),
                    # What it would score by always saying "present": the bar
                    # any detector has to clear to have said anything.
                    "baseRate": sum(t for _, t in scored) / n,
                }
        except (OSError, ValueError):
            out["truth"] = None
    return out


@app.get("/api/phase1")
def phase1(
    path: str = Query(..., description="Path to the capture"),
    grid: float = Query(1.0, gt=0.05, le=60, description="Seconds per verdict; 1 s is the camera's own rate and there is no ground truth finer"),
    margin_s: float = Query(truthmod.DEFAULT_MARGIN_S, ge=0, le=60, description="Empty camera frames within this many seconds of a transition are not scored -- the walk between door and chair, which the CSI sees and the camera's ROI does not; 0 trusts every frame"),
    k: float = Query(3.0, gt=0, le=100, description="Threshold as a multiple of the reference's dev_scale"),
    lg_threshold: float = Query(26.0, gt=0, le=200, description="LG's change-detection threshold in dB"),
    lg_absence: float = Query(10.0, gt=0, le=600, description="Seconds without movement before LG reports absence"),
    ref_age_h: float = Query(_DEFAULT_REF_AGE_H, gt=0, le=720, description="How far in time a calibration capture may sit from this one. LOAD-BEARING: the pool screen cannot replace it, see below"),
    pool: int = Query(5, ge=2, le=32, description="How many empty captures to calibrate against"),
) -> dict:
    """Both detectors on one grid, against the camera, honestly calibrated.

    The two are not comparable as they stand: ours reduces a window to a single
    verdict, LG's emits movement events and holds a state between them. So both
    are resampled onto the same grid before anything is counted.

    What makes this different from ``/api/presence`` is where the reference
    comes from. That endpoint takes ranges the caller names, and in the UI those
    are the capture's own empty stretches -- which is knowing the answer in
    advance. Here the reference is drawn only from OTHER captures the camera
    labelled completely empty, and never from this one. It also needs at least
    two of them: a single capture reports how far it wanders from itself (about
    0.04 dB overnight), not how far two captures sit apart (about 0.2 dB even
    ten minutes apart), and a threshold built on the former is roughly 5x too
    low. Measured on the 20260914 sessions, which have exactly one clean empty
    capture between them: every threshold from 0.08 to 3.7 dB gave either 100%
    recall at 0% specificity or the reverse.

    Two different failures are guarded, and NEITHER guard covers the other:

    ``ref_age_h`` bounds how far in time a reference may sit from the capture,
    and is the only thing standing between a verdict and a pool that describes
    a different room. ``screen_reference_pool`` cannot do that job: it is shown
    the reference profiles and never the capture's, so it can only ask whether
    the references agree with each OTHER. Measured -- five camera-empty captures
    from one 20260827 morning agree to 0.161 dB, give a healthy dev_scale of
    0.175 and a 0.524 dB threshold, and applied to a capture from 20260904 put
    100% of its windows above that threshold, its quietest one included, at 9x
    the threshold. The screen passes it; only the 6 h window stops it. Widening
    ref_age_h buys silently wrong verdicts, so treat the default as a limit
    rather than a starting point.

    The screen guards the other direction: a pool whose own members disagree
    makes dev_scale the gap between them instead of the wander within either.

    When no usable reference exists this returns ``calibrated: false`` and no
    verdict for our side, rather than falling back to something that would
    produce a number. LG needs no reference at all -- it compares each frame to
    the one before -- so its side is still scored, which is precisely the
    trade-off the two approaches make.
    """
    p = resolve_capture_path(path)
    out: dict = {"path": str(p), "gridSeconds": grid, "marginSeconds": margin_s}

    truth = _camera_truth(p)
    if truth is None:
        raise HTTPException(
            status_code=404,
            detail="this capture has no camera labels, so neither detector can be scored",
        )
    out["groundTruth"] = {"timeS": truth[:, 0].tolist(),
                          "present": [bool(v) for v in truth[:, 1]]}

    duration = float(truth[-1, 0])
    centres = np.arange(grid / 2, duration, grid)
    out["timeS"] = centres.tolist()

    # ---- ours, only if a reference exists that is not this capture ----------
    refs = _empty_reference_pool(p, ref_age_h, pool)
    ref_age = _nearest_reference_age_h(p, refs)
    if len(refs) < 2:
        out["ours"] = None
        out["calibrated"] = False
        out["calibrationNote"] = (
            f"needs 2 or more camera-empty captures within {ref_age_h:g} h that are "
            f"not this one; found {len(refs)}"
        )
    else:
        try:
            state, thr, scale, spread_out, min_dev = _score_ours(
                p, refs, grid, k, centres)
        except ValueError as exc:
            out["ours"] = None
            out["calibrated"] = False
            out["calibrationNote"] = str(exc)
        else:
            out["calibrated"] = True
            # ref_age_h is the only guard against a pool from another room, and
            # it is the caller's to widen. Widening it leaves no other trace --
            # 20260827 references against a 20260904 capture look healthy in
            # every reported number (poolSpread 0.283, devScale 0.445) and score
            # 0.006 specificity. So when the pool sits further out than the
            # default allows, say so in the payload rather than relying on a
            # reader to notice referenceAgeH is 197 instead of 6.
            if ref_age > _DEFAULT_REF_AGE_H:
                out["referenceWarning"] = (
                    f"nearest reference is {ref_age:.1f} h away, past the "
                    f"{_DEFAULT_REF_AGE_H:g} h default; nothing else here "
                    f"detects a pool that describes a different room"
                )
            out["ours"] = {
                "present": [bool(v) for v in state],
                "threshold": thr,
                "devScale": scale,
                "poolSpread": spread_out,
                "minDeviation": min_dev,
                # How far the capture's quietest window still sits from the
                # pool, in thresholds. DIAGNOSTIC ONLY -- it does not separate
                # a usable calibration from a broken one, and was briefly wired
                # to a warning that did. Measured over 22 calibrations from the
                # August protocol that scored 94% recall at 91% specificity, it
                # spans 0.09 to 5.65; two calibrations known to be broken
                # (20260827 references against 20260904 captures, specificity
                # 0.006) read 4.94 and 5.20, inside that range. It cannot
                # separate them because it mixes three things: how far the pool
                # is (wanted), how tight the pool is (the denominator), and how
                # occupied the capture is (the numerator -- every healthy case
                # above 5 is occupied 96-100% of the time and so is honestly far
                # from any empty reference).
                "applicability": (min_dev / thr) if thr > 0 else None,
                # Hours to the nearest reference. Unlike the two numbers above
                # this one actually guards against a pool from another room,
                # because it is the only thing that does -- see the endpoint
                # docstring.
                "referenceAgeH": ref_age,
                "references": [r.name for r in refs],
                "confusion": _confusion(centres, state, truth, grid, margin_s),
            }

    # ---- theirs, which never needs one --------------------------------------
    try:
        lg = lgdetect.run(p, threshold=lg_threshold, absence=lg_absence)
    except lgdetect.BoardEnvMissing as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    lg_state = _lg_state_on_grid(lg.get("events") or [], centres)
    out["lg"] = {
        "present": [bool(v) for v in lg_state],
        "threshold": lg_threshold,
        "absence": lg_absence,
        "events": len(lg.get("events") or []),
        "confusion": _confusion(centres, lg_state, truth, grid, margin_s),
    }
    return out


def _truth_exclusion(capture: Path) -> str | None:
    """The reason a capture's labels must not be scored, if its sidecar says so.

    A sidecar may carry a top-level ``exclude_from_eval`` (a string, or an
    object with ``reason``) when the user has judged the capture
    contaminated -- people outside the room, a mislabelled stretch. Such a
    capture keeps its frames for viewing but yields no truth, so every
    scorer and the corpus scripts drop it without a hand-kept list.
    """
    cv_path = capture.with_name(f"{capture.stem}_cv.json")
    if not cv_path.is_file():
        return None
    try:
        flag = json.loads(cv_path.read_text()).get("exclude_from_eval")
    except (OSError, ValueError):
        return None
    if not flag:
        return None
    if isinstance(flag, dict):
        return str(flag.get("reason") or "excluded from evaluation")
    return str(flag) if isinstance(flag, str) else "excluded from evaluation"


def _camera_truth(capture: Path) -> np.ndarray | None:
    """(time_s, present) per camera frame, relative to the capture's start.

    ``None`` when there is no sidecar, no frames, or the sidecar is flagged
    ``exclude_from_eval`` (see ``_truth_exclusion``).
    """
    cv_path = capture.with_name(f"{capture.stem}_cv.json")
    if not cv_path.is_file():
        return None
    data = json.loads(cv_path.read_text())
    if data.get("exclude_from_eval"):
        return None
    frames = (data.get("frames") or [])
    if not frames:
        return None
    base = frames[0].get("epoch")
    rows = []
    for f in frames:
        e = f.get("epoch")
        if e is None:
            continue
        rows.append([float(e) - float(base),
                     1.0 if truthmod.frame_occupied(f) else 0.0])
    return np.asarray(rows) if rows else None


def _empty_reference_pool(capture: Path, max_age_h: float, pool: int) -> list[Path]:
    """Captures the camera saw as completely empty, nearest in time, never this one.

    Both directions in time are allowed: a reference recorded an hour after a
    run describes the same room as one from an hour before, and requiring
    "before" alone discards half the evidence for no physical reason.
    """
    from datetime import datetime

    def stamp_of(q: Path) -> datetime | None:
        try:
            return datetime.strptime(q.stem[:15], "%Y%m%d_%H%M%S")
        except ValueError:
            return None

    here = stamp_of(capture)
    if here is None:
        return []
    found: list[tuple[float, Path]] = []
    seen: set[Path] = set()
    for root in capture_roots():
        for cand in _walk_captures(root, MAX_CAPTURE_DEPTH, seen):
            if cand == capture or cand.suffix not in CAPTURE_SUFFIXES:
                continue
            when = stamp_of(cand)
            if when is None:
                continue
            age = abs((here - when).total_seconds())
            if age > max_age_h * 3600:
                continue
            cv_path = cand.with_name(f"{cand.stem}_cv.json")
            if not cv_path.is_file():
                continue
            try:
                summary = json.loads(cv_path.read_text()).get("summary") or {}
            except (OSError, json.JSONDecodeError):
                continue
            if summary.get("fraction_occupied") == 0.0:
                found.append((age, cand))
    found.sort(key=lambda pair: pair[0])
    return [q for _, q in found[:pool]]


def _nearest_reference_age_h(capture: Path, refs: list[Path]) -> float:
    from datetime import datetime

    def when(q: Path) -> datetime | None:
        try:
            return datetime.strptime(q.stem[:15], "%Y%m%d_%H%M%S")
        except ValueError:
            return None

    here = when(capture)
    ages = [abs((here - w).total_seconds()) / 3600.0
            for w in (when(r) for r in refs) if here and w]
    return min(ages) if ages else float("nan")


def _score_ours(capture: Path, refs: list[Path], grid: float, k: float,
                centres: np.ndarray) -> tuple[np.ndarray, float, float, float, float]:
    from . import presence as presence_mod

    grids, fs_ref = [], None
    for r in refs:
        g, _, f, *_ = _presence_grid(r, 0.0, 120.0, mimo=None, source_mac=None,
                                     interpolate=True)
        grids.append(g)
        fs_ref = f if fs_ref is None else fs_ref
    g, _, fs, gtimes, *_ = _presence_grid(capture, 0.0, 1e9, mimo=None,
                                          source_mac=None, interpolate=True)
    grids = [x for x in grids if x.shape[1] == g.shape[1]]
    if len(grids) < 2:
        raise ValueError(
            "the reference captures do not share this capture's subcarrier width"
        )

    # Screen the pool before trusting it. A pool spanning two different room
    # states makes dev_scale measure the gap between them, not the wander
    # within either: 20260914_131846 and 20260914_193002 are both camera-empty
    # and sit 10.6 dB apart, which produced a 63 dB threshold and a detector
    # that never fired once across a capture with 122 s of occupancy. Silently
    # returning that is worse than returning nothing.
    all_profiles = [presence_mod.amplitude_profile(g_) for g_ in grids]
    keep, spread = presence_mod.screen_reference_pool(all_profiles)
    if len(keep) < 2:
        raise ValueError(
            f"the {len(grids)} empty captures nearest this one disagree by "
            f"{spread:.2f} dB, so they describe different room states rather "
            f"than one room twice; no subset of 2 or more agrees within "
            f"{presence_mod.DEFAULT_MAX_POOL_SPREAD_DB:g} dB"
        )
    grids = [grids[i] for i in keep]
    ref = presence_mod.presence_reference(grids, fs_ref, scale_mode="loo")
    thr = k * ref["dev_scale"]
    profiles = ref["profiles"]

    n = max(1, int(round(grid * fs)))
    times, devs = [], []
    for start in range(0, g.shape[0] - n + 1, n):
        w = presence_mod.amplitude_profile(g[start:start + n])
        near = [presence_mod.baseline_deviation(w, q) for q in profiles]
        near = [v for v in near if np.isfinite(v)]
        if not near:
            continue
        times.append(float(gtimes[0]) + (start + n / 2) / fs)
        devs.append(min(near))
    if not times:
        raise ValueError("no window in this capture carries a CSI ratio")
    devs_a = np.asarray(devs)
    state = np.interp(centres, np.asarray(times), devs_a,
                      left=np.nan, right=np.nan) > thr
    return (state, float(thr), float(ref["dev_scale"]), float(spread),
            float(devs_a.min()))


def _lg_state_on_grid(events: list[dict], centres: np.ndarray) -> np.ndarray:
    """Its +/- events are a step function; sample it. It starts absent."""
    state = np.zeros(centres.shape, dtype=bool)
    current, idx = False, 0
    for ev in sorted(events, key=lambda e: e.get("t", 0.0)):
        while idx < centres.size and centres[idx] < ev.get("t", 0.0):
            state[idx] = current
            idx += 1
        current = ev.get("kind") == "+"
    state[idx:] = current
    return state


def _confusion(centres: np.ndarray, state: np.ndarray, truth: np.ndarray,
               grid: float, margin_s: float = truthmod.DEFAULT_MARGIN_S) -> dict:
    """Counted only where the camera is unambiguous across the whole cell.

    ``margin_s`` removes the empty frames next to a transition before the
    cell is judged -- see ``backend.truth`` for why those are the label's
    error, not the detector's. What was removed comes back as ``excluded``.
    """
    cells, excluded = truthmod.cell_truth(
        centres, truth[:, 0], truth[:, 1] > 0.5, grid / 2, margin_s
    )
    return truthmod.confusion(cells, np.asarray(state, dtype=bool), excluded)


@app.get("/api/lgparse")
def lgparse(
    path: str = Query(..., description="Path to the capture"),
    max_frames: int = Query(4096, ge=64, le=20000, description="Frames sampled evenly across the capture"),
) -> dict:
    """Run the vendored MT7921 parser's processing over a capture.

    Their arithmetic, this project's reader: see ``backend/lgproc``. The point
    is a second opinion on the same bytes, so every number here comes from
    calling their functions rather than reimplementing them, and the axis
    convention is theirs -- ``H`` is (packet, rx, tx, subcarrier) with rx = our
    rpi and tx = our tpi.

    The comparison worth reading is ``coherence``: their ``feature_conj``
    conjugates across rx, this project divides along tx, and the two disagree
    about which is the usable phase signal. One capture settles it.
    """
    p = resolve_capture_path(path)
    try:
        return lgproc.summarise(p, max_frames=max_frames)
    except ValueError as exc:
        # A capture with no two-stream frame has nothing for them to work on.
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/labels")
def labels(
    path: str = Query(..., description="Path to the capture"),
) -> dict:
    """Ground-truth labels recorded alongside a capture, if any.

    Two sidecars, written by ``scripts/run_experiment.sh`` and the CV pass that
    follows it, sit next to the capture and share its stamp:

    ``<stamp>_cv.json``    per-frame person detections from the webcam
    ``<stamp>_meta.json``  the run's intended protocol phases

    Times come back relative to the capture's first sample, which is what every
    other endpoint here plots against. The frame filenames are stamped in local
    time while the sidecar carries a resolved UTC epoch per frame, so the
    conversion goes through ``capture_start_utc_epoch`` and never parses a
    local-time string -- a naive read of those names lands hours out.

    Phases are the operator's INTENDED protocol, not observed truth: measured
    transitions on the first labelled runs ran 2-18 s late in both directions.
    Where the two disagree the detections are the better evidence, which is why
    both are returned rather than reconciled here.

    Absent sidecars are not an error -- most captures have none.
    """
    p = resolve_capture_path(path)
    stem = p.with_suffix("")
    cv_path = stem.parent / f"{stem.name}_cv.json"
    meta_path = stem.parent / f"{stem.name}_meta.json"

    out: dict = {
        "present": None,
        "phases": None,
        "source": None,
        "captureStartUtcEpoch": None,
    }

    t0: float | None = None
    if meta_path.exists():
        try:
            m = json.loads(meta_path.read_text())
        except (OSError, ValueError):
            m = None
        if m:
            t0 = m.get("capture_start_utc_epoch")
            out["captureStartUtcEpoch"] = t0
            out["position"] = m.get("position")
            phases = m.get("phases") or []
            out["phases"] = [
                {
                    "label": str(ph.get("label", "")),
                    "t0": float(ph.get("start_s", 0.0)),
                    "t1": float(ph.get("end_s", 0.0)),
                }
                for ph in phases
            ]

    if cv_path.exists():
        try:
            c = json.loads(cv_path.read_text())
        except (OSError, ValueError):
            c = None
        if c:
            frames = c.get("frames") or []
            # Prefer the meta anchor; fall back to the first frame's own epoch
            # so a capture with a cv sidecar but no meta still plots.
            base = t0
            if base is None and frames:
                base = frames[0].get("epoch")
            if base is not None:
                times, present, conf = [], [], []
                for f in frames:
                    e = f.get("epoch")
                    if e is None:
                        continue
                    times.append(float(e) - float(base))
                    # The same rule the scorers use, so the strip a reader
                    # looks at is the truth the numbers came from -- manual
                    # corrections included. `maxConf` still reports what the
                    # detector saw, so a forced frame is visible as one.
                    present.append(truthmod.frame_occupied(f))
                    conf.append(float(f.get("max_conf") or 0.0))
                out["present"] = {
                    "timeS": times,
                    "present": present,
                    "maxConf": conf,
                    "roi": c.get("roi"),
                    "model": c.get("model"),
                }
                out["source"] = cv_path.name

    return out


@app.get("/api/presence")
def presence(
    path: str = Query(..., description="Path to capture file"),
    t0: float = Query(..., description="Start of requested time window (seconds)"),
    t1: float = Query(..., description="End of requested time window (seconds)"),
    channel: str = Query("complex", description=f"One of: {', '.join(CHANNELS)}"),
    window_seconds: float = Query(30.0, gt=0, le=600, description="Analysis window length in seconds; clamped to the range if longer"),
    hop_seconds: float = Query(1.0, gt=0, le=60, description="Step between windows in seconds"),
    rpm_lo: float = Query(9.0, gt=0, le=120, description="Slowest breathing rate considered"),
    rpm_hi: float = Query(30.0, gt=0, le=120, description="Fastest breathing rate considered"),
    bandpass_lo: float = Query(0.1, gt=0, le=5, description="Bandpass low edge (Hz)"),
    bandpass_hi: float = Query(0.6, gt=0, le=5, description="Bandpass high edge (Hz)"),
    motion_frac_lo: float = Query(0.10, gt=0, le=5, description="Fractional channel change below which the motion gate is fully open"),
    motion_frac_hi: float = Query(0.25, gt=0, le=5, description="Fractional channel change above which a window counts as gross motion"),
    max_gap_fraction: float = Query(0.5, gt=0.0, le=1.0, description="Report a window as unknown once more than this fraction of it is interpolated across dropouts"),
    smooth_windows: int = Query(3, ge=1, le=51, description="Windows averaged when smoothing the score"),
    present_threshold: float = Query(0.25, ge=0.0, le=1.0, description="Breathing score above which the rate found in a window is believed and reported; evidence only, it does not decide occupancy"),
    mimo: str | None = Query(None, description="MIMO filter: 'all' or 'NxM'"),
    source_mac: str | None = Query(None, description="Source MAC filter"),
    ref_t0: list[float] | None = Query(None, description="Start of a known-empty reference range (seconds); required with ref_t1. Repeat the parameter to pool several empty stretches -- a room that changes across a capture needs all of them, or the trailing empty phase reads as occupied"),
    ref_t1: list[float] | None = Query(None, description="End of a known-empty reference range (seconds); required with ref_t0. Repeat alongside ref_t0, in the same order"),
    ref_path: str | None = Query(None, description="Capture holding the reference range; defaults to path"),
    baseline_dev_k: float = Query(3.0, gt=0, le=50, description="Channel-state deviation that counts as an occupant, in multiples of the reference room's own variability"),
    motion_ratio_hi: float = Query(2.0, gt=1, le=100, description="Gross motion, as a multiple of the reference room's fractional-motion floor"),
    interpolate: bool = Query(True, description="Fill structural subcarrier nulls before transforming"),
) -> dict:
    """Motion level and static-presence verdicts over a time range, as JSON.

    One entry per analysis window in each series, on the capture's own clock,
    so the result drops straight onto the time axis the heatmaps share.

    JSON rather than the binary framing ``/api/tile`` and ``/api/doppler`` use:
    the payload is a handful of scalar series a few hundred entries long, not
    a grid, so binary would save nothing worth the loss of being able to read
    a response.

    ``state`` is the verdict per window and is the only field a caller needs
    to draw the strip; everything else is the evidence it was built from.
    ``unknown`` marks windows assembled mostly from samples interpolated
    across a capture dropout -- those report no score and no rate, because the
    alternative is reporting invented data as an empty room.

    **Filter by source MAC.** Frames from different transmitters are different
    channels, and interleaving two of them makes consecutive samples alternate
    between unrelated propagation paths. Measured on captures/capture.dat,
    that lifts the fractional motion level from 0.37-0.47 per transmitter to
    0.53 mixed -- decorrelation read as movement.
    """
    p = resolve_capture_path(path)

    try:
        mimo_filter = parse_mimo_filter(mimo)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        result = compute_presence(
            p, t0, t1,
            channel=channel,
            window_seconds=window_seconds,
            hop_seconds=hop_seconds,
            rate_band_rpm=(rpm_lo, rpm_hi),
            bandpass_hz=(bandpass_lo, bandpass_hi),
            motion_frac_lo=motion_frac_lo,
            motion_frac_hi=motion_frac_hi,
            max_gap_fraction=max_gap_fraction,
            smooth_windows=smooth_windows,
            present_threshold=present_threshold,
            ref_t0=ref_t0,
            ref_t1=ref_t1,
            ref_path=None if ref_path is None else resolve_capture_path(ref_path),
            baseline_dev_k=baseline_dev_k,
            motion_ratio_hi=motion_ratio_hi,
            mimo=mimo_filter,
            source_mac=parse_mac_filter(source_mac),
            interpolate=interpolate,
        )
    except ValueError as exc:
        # A band the capture's rate cannot reach, a window too short for the
        # rate band, an empty range: all the caller's parameters rather than
        # a server fault.
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "time_s": [float(v) for v in result["time_s"]],
        "state": result["state"],
        "score": _nullable(result["score"]),
        "periodicity": _nullable(result["periodicity"]),
        "tonality": _nullable(result["tonality"]),
        "motion_gate": _nullable(result["motion_gate"]),
        "motion_level": _nullable(result["motion_level"]),
        "motion_ratio": _nullable(result["motion_ratio"]),
        "baseline_dev": _nullable(result["baseline_dev"]),
        "breathing": [bool(v) for v in result["breathing"]],
        "rate_rpm": _nullable(result["rate_rpm"]),
        "unknown": [bool(v) for v in result["unknown"]],
        "fs_hz": result["fs_hz"],
        "win": result["win"],
        "hop": result["hop"],
        "window_seconds": result["window_seconds"],
        "rpm_floor_eff": result["rpm_floor_eff"],
        "baseline_dev_threshold": result["baseline_dev_threshold"],
        "reference": result["reference"],
        "frames_used": result["frames_used"],
        "frames_without_ratio": result["frames_without_ratio"],
        "t_min": result["t_min"],
        "t_max": result["t_max"],
        "params": result["params"],
        "warnings": result["warnings"],
    }


def _nullable_rows(values: np.ndarray, decimals: int = 5) -> list[list[float | None]]:
    """``_nullable`` over each row of a 2-D array, rounded to keep the JSON small."""
    arr = np.round(np.asarray(values, dtype=float), decimals)
    return [_nullable(row) for row in arr]


@app.get("/api/farsense")
def farsense_detector(   # not `farsense`: that name is the module this calls
    path: str = Query(..., description="Path to capture file"),
    t0: float = Query(..., description="Start of requested time window (seconds)"),
    t1: float = Query(..., description="End of requested time window (seconds)"),
    window_seconds: float = Query(farsense.WINDOW_SECONDS, gt=0, le=120, description="Projection window; the paper uses 12 s"),
    hop_seconds: float = Query(farsense.HOP_SECONDS, gt=0, le=60, description="Step between windows in seconds"),
    rpm_lo: float = Query(farsense.RATE_BAND_RPM[0], gt=0, le=120, description="Slowest breathing rate considered; the paper uses 10"),
    rpm_hi: float = Query(farsense.RATE_BAND_RPM[1], gt=0, le=120, description="Fastest breathing rate considered; the paper uses 37"),
    n_theta: int = Query(farsense.N_THETA, ge=2, le=720, description="Projection angles swept over 0..2pi; the paper uses 100"),
    keep_fraction: float = Query(farsense.BNR_KEEP_FRACTION, ge=0, le=1, description="Subcarriers with BNR below this fraction of the best are excluded; the paper uses 0.7"),
    savgol_seconds: float = Query(farsense.SAVGOL_SECONDS, ge=0, le=5, description="Savitzky-Golay window in seconds; 0 disables it"),
    savgol_order: int = Query(farsense.SAVGOL_ORDER, ge=1, le=7, description="Savitzky-Golay polynomial order"),
    highpass_hz: float = Query(0.0, ge=0, le=5, description="Zero-phase high-pass before smoothing, in Hz; 0 reproduces the paper"),
    motion_frac_hi: float = Query(farsense.MOTION_FRAC_HI, gt=0, le=5, description="Median fractional channel change above which a window is non-stationary and reports no rate"),
    min_peak: float = Query(farsense.MIN_PEAK, ge=-1, le=1, description="Rates whose normalised autocorrelation peak is below this are blanked; 0 reproduces the paper"),
    max_gap_fraction: float = Query(farsense.MAX_GAP_FRACTION, gt=0, le=1, description="A window more than this fraction interpolated across dropouts reports nothing"),
    detail_t: float | None = Query(None, description="Return the window nearest this time in full: I/Q trajectory, patterns, autocorrelation"),
    mimo: str | None = Query(None, description="MIMO filter: 'all' or 'NxM'"),
    source_mac: str | None = Query(None, description="Source MAC filter"),
    interpolate: bool = Query(True, description="Fill structural subcarrier nulls before transforming"),
) -> dict:
    """FarSense (Zeng et al. 2019) replayed over a capture range, as JSON.

    One entry per 12 s window: whether the target was stationary, the rate
    the paper's autocorrelation method reads, and the numbers it was read
    from. ``pattern`` is the best subcarrier's respiration pattern stitched
    across windows, on the sample grid, which is what the paper's GUI draws.
    See ``backend.farsense`` for what is copied and what is not.
    """
    p = resolve_capture_path(path)
    try:
        mimo_filter = parse_mimo_filter(mimo)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        result = farsense.compute_farsense(
            p, t0, t1,
            mimo=mimo_filter,
            source_mac=parse_mac_filter(source_mac),
            interpolate=interpolate,
            detail_t=detail_t,
            window_seconds=window_seconds,
            hop_seconds=hop_seconds,
            band_rpm=(rpm_lo, rpm_hi),
            n_theta=n_theta,
            keep_fraction=keep_fraction,
            savgol_seconds=savgol_seconds,
            savgol_order=savgol_order,
            highpass_hz=highpass_hz,
            motion_frac_hi=motion_frac_hi,
            min_peak=min_peak,
            max_gap_fraction=max_gap_fraction,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    detail = result["detail"]
    detail_out = None
    if detail is not None:
        detail_out = {
            "index": detail["index"],
            "start_s": detail["start_s"],
            "t_s": [float(v) for v in detail["t_s"]],
            "best_sc": detail["best_sc"],
            "best_theta": detail["best_theta"],
            "iq": [[float(a), float(b)] for a, b in np.nan_to_num(detail["iq"])],
            "pattern": _nullable(detail["pattern"]),
            "acf": _nullable(detail["acf"]),
            "lag_lo": detail["lag_lo"],
            "lag_hi": detail["lag_hi"],
            "lag": float(detail["lag"]) if np.isfinite(detail["lag"]) else None,
            "sc_index": [int(v) for v in detail["sc_index"]],
            "bnr": _nullable(detail["bnr"]),
            "theta": _nullable(detail["theta"]),
            "selected": [bool(v) for v in detail["selected"]],
        }

    return {
        "time_s": [float(v) for v in result["time_s"]],
        "stationary": [bool(v) for v in result["stationary"]],
        "motion_level": _nullable(result["motion_level"]),
        "unknown": [bool(v) for v in result["unknown"]],
        "rpm": _nullable(result["rpm"]),
        "lag": _nullable(result["lag"]),
        "acf_peak": _nullable(result["acf_peak"]),
        "acf_peak_norm": _nullable(result["acf_peak_norm"]),
        "bnr_max": _nullable(result["bnr_max"]),
        "n_selected": [int(v) for v in result["n_selected"]],
        "best_sc": [int(v) for v in result["best_sc"]],
        "best_theta": _nullable(result["best_theta"]),
        "sc_index": [int(v) for v in result["sc_index"]],
        "bnr_map": _nullable_rows(result["bnr_map"]),
        # A pure tone scores win / fft_size, so this factor puts BNR on a
        # 0..1 scale that does not move with the sample rate.
        "bnr_norm_factor": float(result["params"]["fft_size"]) / float(result["win"]),
        "pattern_t": [float(v) for v in result["pattern_t"]],
        "pattern": _nullable(np.round(result["pattern"], 4)),
        "detail": detail_out,
        "win": result["win"],
        "hop": result["hop"],
        "window_seconds": result["window_seconds"],
        "fs_hz": result["fs_hz"],
        "lag_lo": result["lag_lo"],
        "lag_hi": result["lag_hi"],
        "params": result["params"],
        "frames_used": result["frames_used"],
        "frames_without_ratio": result["frames_without_ratio"],
        "t_min": result["t_min"],
        "t_max": result["t_max"],
    }


@app.get("/api/hybrid")
def hybrid_detector(   # not `hybrid`: that name is the module this calls
    path: str = Query(..., description="Path to capture file"),
    t0: float = Query(..., description="Start of requested time window (seconds)"),
    t1: float = Query(..., description="End of requested time window (seconds)"),
    use_amplitude: bool = Query(False, description="Also count bursts on the raw amplitude frame-diff channel"),
    hold_s: float = Query(hybrid.HOLD_SECONDS, ge=0, le=600, description="Seconds presence is held after the last evidence"),
    burst_s: float = Query(hybrid.BURST_SECONDS, ge=1, le=60, description="Consecutive seconds above the motion threshold that make a burst"),
    motion_rel: float = Query(hybrid.MOTION_REL, ge=1, le=100, description="Ratio-motion threshold as a multiple of the range's own floor"),
    motion_abs: float = Query(hybrid.MOTION_ABS, ge=0, le=10, description="Ratio-motion threshold never below this |dr|/|r|"),
    amp_rel: float = Query(hybrid.AMP_REL, ge=1, le=100, description="Amplitude-motion threshold as a multiple of its floor"),
    amp_abs: float = Query(hybrid.AMP_ABS, ge=0, le=60, description="Amplitude-motion threshold never below this many dB"),
    floor_pct: float = Query(hybrid.FLOOR_PERCENTILE, ge=0, le=100, description="Percentile of the per-second level taken as the range's quiet floor"),
    breath_min_peak: float = Query(hybrid.BREATH_MIN_PEAK, ge=-1, le=1, description="Normalised FarSense peak a window needs to count as breathing"),
    breath_persist_s: float = Query(hybrid.BREATH_PERSIST_SECONDS, ge=1, le=120, description="Seconds of consecutive qualifying windows that must agree on the rate"),
    breath_rate_tol: float = Query(hybrid.BREATH_RATE_TOL, ge=0, le=60, description="How far the rates in that run may differ, rpm"),
    sparse_fraction: float = Query(hybrid.SPARSE_FRACTION, ge=0, le=1, description="Sparse breathing: a second counts as breathing when at least this fraction of the windows within sparse_window of it clear breath_min_peak, rate not required. 0 = off"),
    sparse_window: float = Query(hybrid.SPARSE_WINDOW_SECONDS, ge=2, le=600, description="Span of the sparse-breathing window, seconds"),
    breath_window: float = Query(hybrid.BREATH_WINDOW_SECONDS, gt=0, le=120, description="FarSense window in seconds"),
    breath_highpass: float = Query(hybrid.BREATH_HIGHPASS_HZ, ge=0, le=5, description="High-pass before the FarSense sweep, Hz"),
    rpm_lo: float = Query(farsense.RATE_BAND_RPM[0], gt=0, le=120, description="Slowest breathing rate the FarSense search considers"),
    rpm_hi: float = Query(farsense.RATE_BAND_RPM[1], gt=0, le=120, description="Fastest breathing rate the FarSense search considers"),
    n_theta: int = Query(farsense.N_THETA, ge=2, le=720, description="FarSense projection angles swept"),
    fft_size: int = Query(farsense.FFT_SIZE, ge=64, le=65536, description="FarSense BNR spectrum size"),
    keep_fraction: float = Query(farsense.BNR_KEEP_FRACTION, ge=0, le=1, description="Subcarriers with BNR below this fraction of the best are excluded"),
    savgol_seconds: float = Query(farsense.SAVGOL_SECONDS, ge=0, le=5, description="Savitzky-Golay window in seconds; 0 disables it"),
    savgol_order: int = Query(farsense.SAVGOL_ORDER, ge=1, le=7, description="Savitzky-Golay polynomial order"),
    motion_frac_hi: float | None = Query(None, gt=0, le=5, description="FarSense stationary gate: windows whose median fractional change is above this report no peak. Omitted: off (the hybrid's burst rule decides)"),
    positive_only: bool = Query(True, description="Take the first POSITIVE local maximum of the autocorrelation as the breath; off reproduces the paper's literal first peak"),
    max_gap_fraction: float = Query(hybrid.MAX_GAP_FRACTION, gt=0, le=1, description="A second or window more than this fraction interpolated across dropouts reports nothing"),
    motion_floor: float | None = Query(None, ge=0, le=10, description="An explicit quiet |dr|/|r| level in place of the range's own 20th percentile"),
    lead_hold: bool = Query(True, description="Breathing also holds presence hold_s before it; a gap whose holds meet is present throughout"),
    bridge_bursts: str = Query("off", description="'run': the whole stretch between two bursts is present when a breathing run lies between them; 'any': when any single window's peak clears breath_min_peak there; 'off': neither"),
    margin_s: float = Query(truthmod.DEFAULT_MARGIN_S, ge=0, le=60, description="Empty camera frames within this many seconds of a transition are not scored"),
    mimo: str | None = Query(None, description="MIMO filter: 'all' or 'NxM'"),
    source_mac: str | None = Query(None, description="Source MAC filter"),
    interpolate: bool = Query(True, description="Fill structural subcarrier nulls before transforming"),
) -> dict:
    """The calibration-free motion/breathing detector, one verdict per second.

    See ``backend.hybrid``. Scored against the camera when the capture has a
    sidecar, through ``backend.truth`` with the same margin the other
    scorers use, and the confusion matrix travels with the series.
    """
    p = resolve_capture_path(path)
    try:
        mimo_filter = parse_mimo_filter(mimo)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if rpm_lo >= rpm_hi:
        raise HTTPException(status_code=400, detail="rpm_lo must be below rpm_hi")
    if bridge_bursts not in ("off", "run", "any"):
        raise HTTPException(status_code=400, detail="bridge_bursts must be 'off', 'run' or 'any'")

    try:
        result = hybrid.compute_hybrid(
            p, t0, t1,
            mimo=mimo_filter,
            source_mac=parse_mac_filter(source_mac),
            interpolate=interpolate,
            use_amplitude=use_amplitude,
            hold_seconds=hold_s,
            burst_seconds=burst_s,
            motion_rel=motion_rel,
            motion_abs=motion_abs,
            amp_rel=amp_rel,
            amp_abs=amp_abs,
            floor_percentile=floor_pct,
            breath_min_peak=breath_min_peak,
            breath_persist_seconds=breath_persist_s,
            breath_rate_tol=breath_rate_tol,
            sparse_fraction=sparse_fraction,
            sparse_window_seconds=sparse_window,
            breath_window_seconds=breath_window,
            breath_highpass_hz=breath_highpass,
            max_gap_fraction=max_gap_fraction,
            band_rpm=(rpm_lo, rpm_hi),
            n_theta=n_theta,
            fft_size=fft_size,
            keep_fraction=keep_fraction,
            savgol_seconds=savgol_seconds,
            savgol_order=savgol_order,
            motion_frac_hi=motion_frac_hi,
            positive_only=positive_only,
            motion_floor=motion_floor,
            lead_hold=lead_hold,
            bridge_bursts=bridge_bursts,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    truth_out = None
    confusion_out = None
    cam = _camera_truth(p)
    if cam is not None and cam.size:
        cells, excluded = truthmod.cell_truth(
            result["time_s"], cam[:, 0], cam[:, 1] > 0.5, 0.5, margin_s
        )
        c = truthmod.confusion(cells, result["present"], excluded)
        scored = np.isfinite(cells)
        c["base_rate"] = float(np.mean(cells[scored] > 0.5)) if scored.any() else None
        c["margin_s"] = float(margin_s)
        confusion_out = c
        truth_out = {
            "time_s": [float(v) for v in cam[:, 0]],
            "present": [bool(v > 0.5) for v in cam[:, 1]],
        }

    def _nan(v: float) -> float | None:
        return float(v) if np.isfinite(v) else None

    return {
        "time_s": [float(v) for v in result["time_s"]],
        "present": [bool(v) for v in result["present"]],
        "state": result["state"],
        "unknown": [bool(v) for v in result["unknown"]],
        "motion_ratio": _nullable(result["motion_ratio"]),
        "motion_amp": _nullable(result["motion_amp"]),
        "burst": [bool(v) for v in result["burst"]],
        "breathing": [bool(v) for v in result["breathing"]],
        "breath_peak": _nullable(result["breath_peak"]),
        "breath_rpm": _nullable(result["breath_rpm"]),
        "ratio_floor": _nan(result["ratio_floor"]),
        "ratio_threshold": _nan(result["ratio_threshold"]),
        "amp_floor": _nan(result["amp_floor"]),
        "amp_threshold": _nan(result["amp_threshold"]),
        "breath_note": result["breath_note"],
        "fs_hz": result["fs_hz"],
        "params": result["params"],
        "frames_used": result["frames_used"],
        "frames_without_ratio": result["frames_without_ratio"],
        "t_min": result["t_min"],
        "t_max": result["t_max"],
        "floor_scope": "explicit" if motion_floor is not None else "own",
        "truth": truth_out,
        "truth_excluded": _truth_exclusion(p),
        "confusion": confusion_out,
    }


@app.get("/api/hybrid2")
def hybrid2_detector(   # not `hybrid2`: that name is the module this calls
    path: str = Query(..., description="Path to capture file"),
    t0: float = Query(..., description="Start of requested time window (seconds)"),
    t1: float = Query(..., description="End of requested time window (seconds)"),
    lag_s: float = Query(0.0, ge=0, le=10, description="Difference frames this far apart instead of adjacent ones. 0 keeps the adjacent pair. Measured within a capture against its own empty seconds, small movement goes from 19% of its seconds detected at one frame to 88% at 2 s, while a still occupant stays near chance -- the lag, not the statistic, is what makes small motion visible"),
    gate_gain: bool = Query(False, description="Blank frame pairs that cross a reported receiver gain state"),
    hold_s: float = Query(hybrid.HOLD_SECONDS, ge=0, le=600, description="Seconds presence is held after the last evidence"),
    burst_s: float = Query(hybrid.BURST_SECONDS, ge=1, le=60, description="Consecutive seconds above the motion threshold that make a burst"),
    motion_rel: float = Query(hybrid2.MOTION_REL, ge=1, le=100, description="Motion threshold as a multiple of the range's own floor"),
    motion_abs: float = Query(hybrid2.MOTION_ABS, ge=0, le=10, description="Motion threshold never below this step level. Half of hybrid 1's, because this metric is exactly half of |dr|/|r|"),
    floor_pct: float = Query(hybrid.FLOOR_PERCENTILE, ge=0, le=100, description="Percentile of the per-second level taken as the range's quiet floor"),
    motion_floor: float | None = Query(None, ge=0, le=10, description="An explicit quiet level in place of the range's own percentile. A range occupied throughout has no quiet stretch -- its own percentile IS the occupant"),
    breath_min_peak: float = Query(hybrid.BREATH_MIN_PEAK, ge=-1, le=1, description="Normalised FarSense peak a window needs to count as breathing"),
    breath_persist_s: float = Query(hybrid.BREATH_PERSIST_SECONDS, ge=1, le=120, description="Seconds of consecutive qualifying windows that must agree on the rate"),
    breath_rate_tol: float = Query(hybrid.BREATH_RATE_TOL, ge=0, le=30, description="Rate tolerance within a breathing run, rpm"),
    breath_window: float = Query(hybrid.BREATH_WINDOW_SECONDS, gt=0, le=120, description="FarSense window in seconds"),
    breath_highpass: float = Query(hybrid.BREATH_HIGHPASS_HZ, ge=0, le=5, description="High-pass before the FarSense sweep, Hz"),
    rpm_lo: float = Query(farsense.RATE_BAND_RPM[0], gt=0, le=120, description="Slowest breathing rate the FarSense search considers"),
    rpm_hi: float = Query(farsense.RATE_BAND_RPM[1], gt=0, le=120, description="Fastest breathing rate the FarSense search considers"),
    lead_hold: bool = Query(True, description="Breathing also holds presence hold_s before it"),
    max_gap_fraction: float = Query(hybrid.MAX_GAP_FRACTION, gt=0, le=1, description="A second or window more than this fraction interpolated across dropouts reports nothing"),
    range_window: float = Query(hybrid2.RANGE_SERIES_WINDOW_SECONDS, ge=5, le=600, description="The range rule applied every second to this many trailing seconds (the live-system view of the fixed-threshold rule)"),
    margin_s: float = Query(truthmod.DEFAULT_MARGIN_S, ge=0, le=60, description="Empty camera frames within this many seconds of a transition are not scored"),
    mimo: str | None = Query(None, description="MIMO filter: 'all' or 'NxM'. Left alone the frame step resolves to the dominant peer at 2x1, full width"),
    source_mac: str | None = Query(None, description="Source MAC filter"),
    interpolate: bool = Query(True, description="Fill structural subcarrier nulls before transforming"),
) -> dict:
    """The composite detector: the complex frame step for motion, FarSense for breath.

    See ``backend.hybrid2``. Same shape as ``/api/hybrid`` -- motion opens
    presence, breathing keeps it open, a hold carries it across gaps -- with
    the motion channel replaced by ``framediff``'s ratio-complex step on a
    uniform frame set. The breathing half is hybrid 1's, unchanged, so a
    difference between the two tabs is never the breath.
    """
    p = resolve_capture_path(path)
    try:
        mimo_filter = parse_mimo_filter(mimo)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if rpm_lo >= rpm_hi:
        raise HTTPException(status_code=400, detail="rpm_lo must be below rpm_hi")

    try:
        result = hybrid2.compute_hybrid2(
            p, t0, t1,
            mimo=mimo_filter,
            source_mac=parse_mac_filter(source_mac),
            interpolate=interpolate,
            gate_gain=gate_gain,
            range_window_seconds=range_window,
            lag_seconds=lag_s,
            hold_seconds=hold_s,
            burst_seconds=burst_s,
            motion_rel=motion_rel,
            motion_abs=motion_abs,
            floor_percentile=floor_pct,
            motion_floor=motion_floor,
            breath_min_peak=breath_min_peak,
            breath_persist_seconds=breath_persist_s,
            breath_rate_tol=breath_rate_tol,
            breath_window_seconds=breath_window,
            breath_highpass_hz=breath_highpass,
            band_rpm=(rpm_lo, rpm_hi),
            max_gap_fraction=max_gap_fraction,
            lead_hold=lead_hold,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    truth_out = None
    confusion_out = None
    range_confusion_out = None
    cam = _camera_truth(p)
    if cam is not None and cam.size:
        cells, excluded = truthmod.cell_truth(
            result["time_s"], cam[:, 0], cam[:, 1] > 0.5, 0.5, margin_s
        )
        c = truthmod.confusion(cells, result["present"], excluded)
        scored = np.isfinite(cells)
        c["base_rate"] = float(np.mean(cells[scored] > 0.5)) if scored.any() else None
        c["margin_s"] = float(margin_s)
        confusion_out = c
        rc = truthmod.confusion(cells, result["range_series"]["present"], excluded)
        rc["base_rate"] = c["base_rate"]; rc["margin_s"] = float(margin_s)
        range_confusion_out = rc
        truth_out = {
            "time_s": [float(v) for v in cam[:, 0]],
            "present": [bool(v > 0.5) for v in cam[:, 1]],
        }

    def _nan(v: float) -> float | None:
        return float(v) if np.isfinite(v) else None

    return {
        "time_s": [float(v) for v in result["time_s"]],
        "present": [bool(v) for v in result["present"]],
        "state": result["state"],
        "unknown": [bool(v) for v in result["unknown"]],
        "motion": _nullable(result["motion_ratio"]),
        "motion_reference": _nullable(result["motion_reference"]),
        "range_verdict": {
            **result["range_verdict"],
            "motion_p90": None if not np.isfinite(result["range_verdict"]["motion_p90"]) else float(result["range_verdict"]["motion_p90"]),
        },
        "range_series": {
            "present": [bool(v) for v in result["range_series"]["present"]],
            "state": list(result["range_series"]["state"]),
            "window_seconds": float(result["range_series"]["window_seconds"]),
        },
        "range_confusion": range_confusion_out,
        "burst": [bool(v) for v in result["burst"]],
        "breathing": [bool(v) for v in result["breathing"]],
        "breath_peak": _nullable(result["breath_peak"]),
        "breath_rpm": _nullable(result["breath_rpm"]),
        "floor": _nan(result["ratio_floor"]),
        "threshold": _nan(result["ratio_threshold"]),
        "floor_scope": "explicit" if motion_floor is not None else "own",
        "signal": result["signal"],
        "selection_note": result["selection_note"],
        "lag_seconds": result["lag_seconds"],
        "lag_frames": result["lag_frames"],
        "gain_gated": result["gain_gated"],
        "n_gain_crossed": result["n_gain_crossed"],
        "breath_note": result["breath_note"],
        "fs_hz": result["fs_hz"],
        "params": result["params"],
        "frames_used": result["frames_used"],
        "frames_dropped": result["frames_dropped"],
        "t_min": result["t_min"],
        "t_max": result["t_max"],
        "truth": truth_out,
        "truth_excluded": _truth_exclusion(p),
        "confusion": confusion_out,
    }


@app.get("/api/classifier")
def classifier_features(
    path: str = Query(..., description="Path to capture file"),
    t0: float = Query(..., description="Start of requested time window (seconds)"),
    t1: float = Query(..., description="End of requested time window (seconds)"),
    unit_s: float = Query(classifier.UNIT_SECONDS, ge=5, le=600, description="Unit length the range is divided into, seconds. A one-minute capture is one unit; a longer range is cut into equal units nearest this length"),
    acf_frames: int = Query(classifier.ACF_WINDOW_FRAMES, ge=8, le=4000, description="Frames per autocorrelation window (WiDetect's T). 84 is ~2 s at 42 Hz; fixed in frames because the null distribution is a function of the sample count"),
    lag_s: float = Query(classifier.STEP_LAG_SECONDS, ge=0, le=10, description="Lag of the frame step, seconds. 2 is what the range rule reads"),
    mimo: str | None = Query(None, description="MIMO filter: 'all' or 'NxM'. Left alone the uniform set resolves to the dominant peer at 2x1, full width"),
    source_mac: str | None = Query(None, description="Source MAC filter"),
    interpolate: bool = Query(True, description="Fill structural subcarrier nulls before transforming"),
) -> dict:
    """The one-minute classifier's feature bank, per unit of the range.

    See ``backend.classifier`` and ``docs/one_minute_classifier.md``. One
    scalar per feature per unit, the per-window and per-second series behind
    them, the camera's occupancy fraction per unit, and the bank's own
    description of each feature so the tab can draw a column it has never
    seen.
    """
    p = resolve_capture_path(path)
    try:
        mimo_filter = parse_mimo_filter(mimo)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        out = classifier.compute_features(
            p, t0, t1, unit_seconds=unit_s, acf_frames=acf_frames, lag_seconds=lag_s,
            mimo=mimo_filter, source_mac=parse_mac_filter(source_mac), interpolate=interpolate,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    cam = _camera_truth(p)
    truth_out = None
    if cam is not None and cam.size:
        truth_out = {
            "time_s": [float(v) for v in cam[:, 0]],
            "present": [bool(v > 0.5) for v in cam[:, 1]],
        }

    def _num(v: object) -> float | int | None:
        if v is None:
            return None
        if isinstance(v, (int, np.integer)):
            return int(v)
        return float(v) if np.isfinite(v) else None  # type: ignore[arg-type]

    units = []
    for u in out["units"]:
        row = {k: _num(v) for k, v in u.items()}
        occ, n_cam = None, 0
        if cam is not None and cam.size:
            m = (cam[:, 0] >= u["t0"]) & (cam[:, 0] <= u["t1"])
            n_cam = int(m.sum())
            occ = float(np.mean(cam[m, 1] > 0.5)) if n_cam else None
        row["camera_occupancy"] = occ
        row["camera_frames"] = n_cam
        units.append(row)

    return {
        "acf": {
            "time_s": [float(v) for v in out["acf"]["time_s"]],
            "amp": _nullable(out["acf"]["amp"]),
            "phase": _nullable(out["acf"]["phase"]),
            "window_frames": out["acf"]["window_frames"],
            "window_seconds": _num(out["acf"]["window_seconds"]),
            "null_mean": out["acf"]["null_mean"],
        },
        "step": {
            "time_s": [float(v) for v in out["step"]["time_s"]],
            "level": _nullable(out["step"]["level"]),
            "lag_seconds": out["step"]["lag_seconds"],
            "lag_frames": out["step"]["lag_frames"],
        },
        "units": units,
        "unit_seconds": out["unit_seconds"],
        "fs_hz": _num(out["fs_hz"]),
        "n_subcarriers": out["n_subcarriers"],
        "frames_used": out["frames_used"],
        "frames_dropped": out["frames_dropped"],
        "selection_note": out["selection_note"],
        "source_mac": out["source_mac"],
        "mimo": out["mimo"],
        "features": out["features"],
        "decision": classifier.DECISION,
        "steps": classifier.STEPS,
        "truth": truth_out,
        "truth_excluded": _truth_exclusion(p),
    }


@app.get("/api/af8")
def af8_classifier(
    path: str = Query(..., description="Path to capture file"),
    window: int = Query(0, ge=0, description="Which 60 s window: a capture under 90 s has one, [0, 61) s; a longer one is cut into [60w, 60(w+1)) s"),
) -> dict:
    """The AF8 classifier on one window, with every feature and the series behind it.

    See ``backend.af8_explain``. The verdict is ``backend.af8_env1``'s (AF8's ten
    features plus X_gate_dc, trained on env1 + env2, SNR-augmented);
    the camera, where a capture has one, is reported beside it, never used.
    """
    p = resolve_capture_path(path)
    try:
        out = af8_explain.explain(p, window)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    camera = None
    cam = _camera_truth(p)
    if cam is not None and cam.size:
        t0, t1 = out["window_s"]
        inside = (cam[:, 0] >= t0) & (cam[:, 0] < t1)
        camera = {
            "time": [float(v) for v in cam[inside, 0]],
            "present": [bool(v > 0.5) for v in cam[inside, 1]],
            "fraction": float(np.mean(cam[inside, 1] > 0.5)) if inside.any() else None,
        }
    out["camera"] = camera
    return out


@app.get("/api/ml/heads")
def ml_heads_endpoint(
    path: str = Query(..., description="Path to capture file"),
    window: int = Query(0, ge=0, description="Which 60 s window, as /api/af8 cuts the capture"),
) -> dict:
    """The human-presence and anomaly-presence models (11F + aux + Liu, + bs for human; LR and one hidden layer each) on one window.

    See ``backend.ml_heads``. With the capture's labels where it has them -- human from the GT table,
    else the operator's presence; anomaly from whether the recorded condition names a fan, vacuum
    or robot (both capture-level) -- and the models' leave-one-environment-out accuracy.
    """
    p = resolve_capture_path(path)
    try:
        out = ml_heads.evaluate(p, window)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    t0, t1 = out["window_s"]
    truth = _item_truth(p, t0, t1)
    labels = {f["key"]: {"label": f.get("label"), "test": f.get("test"), "description": f.get("description")}
              for f in classifier.FEATURES if f.get("key") in ml_heads.FEATURES}
    labels = {**ml_heads.LABEL_FALLBACK, **labels}
    heads = {
        h: {
            k: {
                "p": _json_num(m["p"]),
                "label": int(m["label"]),
                "logit": _json_num(m["logit"]),
                "z": [_json_num(v) for v in m["z"]],
                "effect": [_json_num(v) for v in m["effect"]],
            }
            for k, m in out[h].items()
        }
        for h in ml_heads.HEADS
    }
    return {
        "file": p.name,
        "window": out["window"],
        "windows": out["windows"],
        "window_s": out["window_s"],
        "features": out["features"],
        "value": [_json_num(v) for v in out["value"]],
        "imputed": [bool(v) for v in out["imputed"]],
        "labels": labels,
        "heads": heads,
        "threshold": ml_heads.THRESHOLD,
        "truth": {
            "human": truth.get("gt"),
            "human_source": truth.get("gt_source"),
            "condition": truth.get("condition"),
            "anomaly": ml_heads.anomaly_truth(truth.get("condition")),
            "camera": truth.get("camera"),
        },
        "trained_on": ml_heads.TRAINED_ON,
        "fitted": ml_heads.FITTED,
        "loeo": ml_heads.LOEO,
    }


def _room_json(room: dict | None) -> dict | None:
    return None if room is None else {k: str(v) for k, v in room.items()}


@app.get("/api/ml/calib41")
def ml_calib41_endpoint(
    path: str = Query(..., description="Path to capture file"),
    window: int = Query(0, ge=0, description="Which 60 s window, as /api/af8 cuts the capture"),
) -> dict:
    """The 41F hidden layer on the empty-room-calibrated columns, judged by the model that never saw the capture's room.

    See ``backend.calib41``. ``room`` is null (and ``verdict`` too) when the capture's room is unknown: there is
    no empty reference to calibrate against.
    """
    p = resolve_capture_path(path)
    try:
        out = calib41.evaluate(p, window)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    t0, t1 = out["window_s"]
    truth = _item_truth(p, t0, t1)
    labels = {f["key"]: {"label": f.get("label"), "test": f.get("test"), "description": f.get("description")}
              for f in classifier.FEATURES if f.get("key") in calib41.FEATURES}
    labels = {**ml_heads.LABEL_FALLBACK, **labels}
    arr = lambda k: [_json_num(v) for v in out[k]] if k in out else None
    return {
        "file": p.name,
        "window": out["window"],
        "windows": out["windows"],
        "window_s": out["window_s"],
        "features": out["features"],
        "labels": labels,
        "value": arr("value"),
        "logged": [bool(v) for v in out["logged"]] if "logged" in out else None,
        "centre": arr("centre"),
        "calibrated": arr("calibrated"),
        "imputed": [bool(v) for v in out["imputed"]] if "imputed" in out else None,
        "z": arr("z"),
        "effect": arr("effect"),
        "verdict": None if out["verdict"] is None else {"p": _json_num(out["verdict"]["p"]), "label": int(out["verdict"]["label"])},
        "room": _room_json(out["room"]),
        "trained_on": out.get("trained_on"),
        "threshold": calib41.THRESHOLD,
        "accuracy": calib41.ACCURACY,
        "truth": {"human": truth.get("gt"), "human_source": truth.get("gt_source"),
                  "condition": truth.get("condition"), "camera": truth.get("camera")},
    }


@app.get("/api/tfm")
def tfm_endpoint(
    path: str = Query(..., description="Path to capture file"),
    window: int = Query(0, ge=0, description="Which 60 s window, as /api/af8 cuts the capture"),
) -> dict:
    """The Transformer tab: 17 per-second channels (raw and calibrated) and the verdict of the model that never saw
    the capture's room. See ``backend.tfm_model``."""
    p = resolve_capture_path(path)
    try:
        out = tfm_model.evaluate(p, window)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    t0, t1 = out["window_s"]
    truth = _item_truth(p, t0, t1)
    grid = lambda a: None if a is None else [[_json_num(v) for v in row] for row in np.asarray(a, dtype=float)]
    v = out["verdict"]
    return {
        "file": p.name,
        "window": out["window"],
        "windows": out["windows"],
        "window_s": out["window_s"],
        "channels": out["channels"],
        "calibrated_channels": out["calibrated_channels"],
        "log_channels": out["log_channels"],
        "raw": grid(out["raw"]),
        "calibrated": grid(out["calibrated"]),
        "swing_period_s": _json_num(out["swing_period_s"]),
        "room": _room_json(out["room"]),
        "trained_on": out.get("trained_on"),
        "verdict": None if v is None else {"p": _json_num(v["p"]), "label": int(v["label"]), "p_seeds": [_json_num(x) for x in v["p_seeds"]]},
        "threshold": tfm_model.THRESHOLD,
        "accuracy": tfm_model.META["accuracy"],
        "truth": {"human": truth.get("gt"), "human_source": truth.get("gt_source"),
                  "condition": truth.get("condition"), "camera": truth.get("camera")},
    }


@app.get("/api/tfm-phys")
def tfm_phys_endpoint(
    path: str = Query(..., description="Path to capture file"),
    window: int = Query(0, ge=0, description="Which 60 s window, as /api/af8 cuts the capture"),
) -> dict:
    """The Physics tab: the physics channels (raw and calibrated) and the verdicts of seq13pw, seq15pwu and the
    17-channel base, all calibrated with the room's five install empty minutes and judged by the model that never saw
    the capture's room; plus the full-dataset check and the board timing. See ``backend.tfm_phys``."""
    from . import tfm_phys

    p = resolve_capture_path(path)
    try:
        out = tfm_phys.evaluate(p, window)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    t0, t1 = out["window_s"]
    truth = _item_truth(p, t0, t1)
    grid = lambda a: None if a is None else [[_json_num(v) for v in row] for row in np.asarray(a, dtype=float)]
    models = {m: {k: tfm_phys.META["models"][m][k] for k in ("variant", "channels", "log_channels", "calibrated_channels")}
              for m in tfm_phys.MODELS}
    verdicts = {m: {"p": _json_num(v["p"]), "label": int(v["label"]), "p_seeds": [_json_num(x) for x in v["p_seeds"]],
                    "trained_on": v["trained_on"]} for m, v in out["models"].items()}
    return {
        "file": p.name,
        "window": out["window"],
        "windows": out["windows"],
        "window_s": out["window_s"],
        "channels": out["channels"],
        "models": models,
        "raw": grid(out["raw"]),
        "calibrated": grid(out["calibrated"]),
        "swing_period_s": _json_num(out["swing_period_s"]),
        "swing_a": _json_num(out["swing_a"]),
        "swing_ab": _json_num(out["swing_ab"]),
        "w": _json_num(out["w"]),
        "room": _room_json(out["room"]),
        "reference_minute": bool(out["reference_minute"]),
        # the window's CSI rate; the final model was trained on windows of at least tfm_phys.MIN_RATE_HZ only
        "rate_hz": _json_num(out["rate_hz"]),
        "rate_ok": bool(out["rate_ok"]),
        "min_rate_hz": tfm_phys.MIN_RATE_HZ,
        "verdicts": verdicts,
        "threshold": tfm_phys.THRESHOLD,
        # the final model of seq13pw (one net, seed 0, whole-window training + SWA); None when TFM_PHYS_MODELS=legacy
        "final_model": None if tfm_phys.LEGACY else {k: tfm_phys.DECK[k] for k in ("model", "seed", "training", "verdict")},
        "timings": {k: _json_num(v) for k, v in out["timings"].items()},
        "results": tfm_phys.RESULTS,
        "truth": {"human": truth.get("gt"), "human_source": truth.get("gt_source"),
                  "condition": truth.get("condition"), "camera": truth.get("camera")},
    }


@app.get("/api/motion-signal")
def motion_signal(
    path: str = Query(..., description="Path to capture file"),
    t0: float = Query(..., description="Start of requested time window (seconds)"),
    t1: float = Query(..., description="End of requested time window (seconds)"),
    variance_window_s: float = Query(motionsig.VARIANCE_WINDOW_SECONDS, gt=0, le=120, description="Window the variance is taken over, seconds. Peaks near 4: variance is a spread, not a rhythm, and a longer window averages bursts into calm"),
    lag1_window_s: float = Query(motionsig.LAG1_WINDOW_SECONDS, gt=0, le=120, description="Window lag-1 is taken over, seconds. Rises monotonically to at least 15: a 2 s window resolves only 0.5 Hz and cannot see a slow occupant at all"),
    hop_s: float = Query(motionsig.HOP_SECONDS, gt=0, le=30, description="Step between windows in seconds; the experiment fixed 0.5"),
    highpass_hz: float = Query(motionsig.HIGHPASS_HZ, ge=0.01, le=5, description="High-pass before the variance, Hz; lag-1 is taken before it either way. Must stay below the variance window's first non-DC bin (1/window)"),
    max_gap_fraction: float = Query(motionsig.MAX_GAP_FRACTION, gt=0, le=1, description="A window more than this fraction interpolated across dropouts reports nothing"),
    margin_s: float = Query(truthmod.DEFAULT_MARGIN_S, ge=0, le=60, description="Empty camera frames within this many seconds of a transition are not scored"),
    mimo: str | None = Query(None, description="MIMO filter: 'all' or 'NxM'"),
    source_mac: str | None = Query(None, description="Source MAC filter"),
    interpolate: bool = Query(True, description="Fill structural subcarrier nulls before transforming"),
) -> dict:
    """The adopted amplitude-motion signal: RATIO, variance and lag-1, per window.

    See ``backend.motionsig``. The logistic weights are fixed constants fitted
    once over the marked corpus, not re-fitted here, and both normalisations
    are returned side by side because the gap between them is what a
    deployment pays.
    """
    p = resolve_capture_path(path)
    try:
        mimo_filter = parse_mimo_filter(mimo)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        result = motionsig.compute_motion_signal(
            p, t0, t1,
            mimo=mimo_filter,
            source_mac=parse_mac_filter(source_mac),
            interpolate=interpolate,
            variance_window_seconds=variance_window_s,
            lag1_window_seconds=lag1_window_s,
            hop_seconds=hop_s,
            highpass_hz=highpass_hz,
            max_gap_fraction=max_gap_fraction,
            margin_s=margin_s,
            camera=_camera_truth(p),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    modes = {}
    for name, entry in result["modes"].items():
        modes[name] = {
            "variance": _nullable(entry["z"]["variance"]),
            "lag1": _nullable(entry["z"]["lag1"]),
            "score": _nullable(entry["score"]),
            "present": [bool(v) for v in entry["present"]],
            "threshold": entry["threshold"],
            "reference": entry["reference"],
            "coefficients": entry["coefficients"],
            "note": entry["note"],
            "confusion": entry.get("confusion"),
        }

    truth_out = None
    if result["truth"] is not None:
        truth_out = {
            "time_s": [float(v) for v in result["truth"]["time_s"]],
            "present": [bool(v) for v in result["truth"]["present"]],
        }

    return {
        "time_s": [float(v) for v in result["time_s"]],
        "variance_raw": _nullable(result["raw"]["variance"]),
        "lag1_raw": _nullable(result["raw"]["lag1"]),
        "gap_fraction": _nullable(result["gap_fraction"]),
        "modes": modes,
        "fs_hz": result["fs"],
        "streams": result["streams"],
        "n_samples": result["n_samples"],
        "windows": result["windows"],
        "sources": result["sources"],
        "window_seconds": result["window_seconds"],
        "hop_seconds": result["hop_seconds"],
        "highpass_hz": result["highpass_hz"],
        "frames_used": result["frames_used"],
        "frames_without_ratio": result["frames_without_ratio"],
        "in_corpus": result["in_corpus"],
        "margin_s": result["margin_s"],
        "truth": truth_out,
        "truth_excluded": _truth_exclusion(p),
    }


@app.get("/api/frame-diff")
def frame_diff(
    path: str = Query(..., description="Path to capture file"),
    t0: float = Query(..., description="Start of requested time window (seconds)"),
    t1: float = Query(..., description="End of requested time window (seconds)"),
    signal: str = Query(framediff.DEFAULT_SIGNAL, description="Which series to difference: 'amplitude' (raw |H| of tpi slot 0, what the board reads), 'ratio_amp' (|H_tx1/H_tx0| in dB, AGC-immune), or 'ratio_complex' (the ratio kept complex, which alone sees a body rotating it at constant magnitude)"),
    gate_gain: bool = Query(False, description="Blank the frame pairs that cross a reported gain state, the way a pair spanning a dropout is blanked. Costs 12-52% of the steps and halves the tail; does not change the empty/occupied separation or the 15.5x spread of the empty level across captures. Off by default"),
    max_points: int = Query(framediff.DEFAULT_MAX_POINTS, ge=16, le=20000, description="Columns returned; the per-step series is reduced to this many with a median and its envelope, never averaged"),
    mimo: str | None = Query(None, description="MIMO filter: 'all' or 'NxM'"),
    source_mac: str | None = Query(None, description="Source MAC filter"),
    interpolate: bool = Query(True, description="Fill structural subcarrier nulls before differencing"),
) -> dict:
    """The frame-to-frame amplitude step on a bounded -1..1 axis.

    See ``backend.framediff``. This is the raw per-subcarrier dB difference the
    board's detector reads, expressed as ``(a_t - a_(t-1))/(a_t + a_(t-1))`` --
    which is ``tanh(dB * ln10 / 40)`` exactly, so it is the same measurement on
    an axis that needs no per-room constant. No threshold is drawn or counted:
    measured, the board's 26 dB sits above every step this fold produces.

    One transmitter, one MIMO mode, one bandwidth: left alone the filters
    resolve to the capture's dominant peer and 2x1 at full width, because a
    step between two frames of different shape is bookkeeping rather than
    motion (measured: those pairs read 9-18x the same-width level). What was
    used comes back as ``source_mac``/``mimo``/``selection_note``.

    No AGC table and no reference, matching ``hybrid.amplitude_diff``. Unlike
    that per-second median, this is per frame and the receiver's gain control
    reaches it intact -- 84-100 % of the loudest 1 % of steps are gain
    crossings. ``n_gain_crossed`` always reports how many there were, and
    ``gate_gain`` blanks them; the AGC *correction* is not offered because it
    was measured to make this signal's tail worse. See ``backend.framediff``
    and ``docs/frame_step.md``.
    """
    p = resolve_capture_path(path)
    try:
        mimo_filter = parse_mimo_filter(mimo)
        mac_filter = parse_mac_filter(source_mac)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        result = framediff.compute_frame_diff(
            p, t0, t1,
            mimo=mimo_filter,
            source_mac=mac_filter,
            interpolate=interpolate,
            signal=signal,
            gate_gain=gate_gain,
            max_points=max_points,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "time_s": [float(v) for v in result["time_s"]],
        "signed": _nullable(result["signed"]),
        "signed_lo": _nullable(result["signed_lo"]),
        "signed_hi": _nullable(result["signed_hi"]),
        "magnitude": _nullable(result["magnitude"]),
        "magnitude_hi": _nullable(result["magnitude_hi"]),
        "common": _nullable(result["common"]),
        "common_hi": _nullable(result["common_hi"]),
        "count": [int(v) for v in result["count"]],
        "bin_seconds": result["bin_seconds"],
        "decimated": bool(result["decimated"]),
        "frames_used": result["frames_used"],
        "frames_dropped": result["frames_dropped"],
        "frames_dropped_narrow": result["frames_dropped_narrow"],
        "source_mac": result["source_mac"],
        "mimo": result["mimo"],
        "selection_note": result["selection_note"],
        "signal": result["signal"],
        "n_subcarriers": result["n_subcarriers"],
        "capture_t_min": result["t_min"],
        "capture_t_max": result["t_max"],
        "summary": result["summary"],
    }


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


class _Found(NamedTuple):
    """A capture found by :func:`_scan_captures`, with what the walk already knows."""

    path: Path                  # spelled under the root the walk started from
    stat: os.stat_result
    dir_fd: int                 # the capture's directory; valid only until the walk resumes
    siblings: Mapping[str, os.DirEntry | None]  # every name in that directory


def _scan_captures(root: Path, depth: int, seen: set[Path]) -> Iterator[_Found]:
    """Yield capture files under *root*, descending into subdirectories.

    Hand-rolled rather than ``rglob`` because ``rglob`` does not descend into
    symlinked directories on Python 3.12, and a symlinked directory is exactly
    how a large capture archive gets attached to ``captures/``.

    *seen* holds the real paths of directories already visited, so a symlink
    cycle terminates instead of recursing forever. Unreadable directories are
    skipped rather than failing the whole listing.

    Everything is done relative to an open directory rather than by full path.
    On lg the captures sit on a 9p mount of the Windows drive, reached through
    two symlinks, where a lookup by path costs ~1.3 ms; one ``is_dir`` on every
    camera frame beside every capture made the listing take 9 s. ``scandir``
    reads the file types off the directory listing itself, and a stat or open
    against the directory's descriptor skips the path walk.
    """
    try:
        fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    except OSError:
        return
    yield from _scan_dir(fd, root, root.resolve(), depth, seen)


def _scan_dir(fd: int, path: Path, real: Path, depth: int,
              seen: set[Path]) -> Iterator[_Found]:
    """:func:`_scan_captures` below one open directory; closes *fd*."""
    try:
        if depth < 0:
            return
        try:
            entries = sorted(os.scandir(fd), key=lambda e: e.name)
        except OSError:
            return
        siblings = {e.name: e for e in entries}
        # A capture's own artifacts sit beside it in folders named after it
        # (``<stem>_cv_annotated`` holds the camera frames). They never hold a
        # capture, and on lg there are over a thousand of them: opening and
        # listing each one was half of the 3.9 s the listing took.
        stems = [PurePath(n).stem + "_" for n in siblings
                 if PurePath(n).suffix in CAPTURE_SUFFIXES]
        # Every stat the listing will need -- the captures' and their JSON
        # sidecars' -- issued together. Each is a ~0.4 ms round trip on the 9p
        # mount and they were the whole remaining cost done one by one; a
        # DirEntry keeps its stat, so the later calls below are free.
        wanted = [e for e in entries
                  if PurePath(e.name).suffix in CAPTURE_SUFFIXES + (".json",)]
        if len(wanted) > 8:
            list(_STAT_POOL.map(_stat_quietly, wanted))
        for entry in entries:
            try:
                is_dir = entry.is_dir()  # follows symlinks; False if broken
                is_link = entry.is_symlink()
            except OSError:
                continue
            if is_dir:
                if not is_link and any(entry.name.startswith(s) for s in stems):
                    continue
                # A plain subdirectory's real path is its parent's plus its
                # name; only a symlink needs resolving.
                sub_real = (real / entry.name).resolve() if is_link else real / entry.name
                if sub_real in seen:
                    continue
                seen.add(sub_real)
                try:
                    sub = os.open(entry.name, os.O_RDONLY | os.O_DIRECTORY, dir_fd=fd)
                except OSError:
                    continue
                yield from _scan_dir(sub, path / entry.name, sub_real, depth - 1, seen)
            elif PurePath(entry.name).suffix in CAPTURE_SUFFIXES:
                try:
                    if not entry.is_file():
                        continue
                    st = entry.stat()
                except OSError:
                    continue  # vanished or dangling between listing and stat
                yield _Found(path / entry.name, st, fd, siblings)
    finally:
        os.close(fd)


_STAT_POOL = ThreadPoolExecutor(max_workers=16, thread_name_prefix="capture-stat")


def _stat_quietly(entry: os.DirEntry) -> None:
    try:
        entry.stat()
    except OSError:
        pass


def _walk_captures(root: Path, depth: int, seen: set[Path]) -> Iterator[Path]:
    """The paths :func:`_scan_captures` finds, for callers that need no more."""
    for found in _scan_captures(root, depth, seen):
        yield found.path


def _sidecar_json(found: _Found, suffix: str) -> dict | None:
    """The capture's ``<stem><suffix>`` JSON object, or None if absent or unreadable.

    Presence is read off the directory listing the walk already made and the
    file is opened through the walk's descriptor, so neither costs a path
    lookup.

    Parsed sidecars are kept in memory keyed by their size and mtime: a stat
    costs a third of an open + read + close on lg's 9p mount, and sidecars
    rarely change, so a repeat listing re-reads only the ones that did.
    """
    name = f"{found.path.stem}{suffix}"
    if name not in found.siblings:
        return None
    entry = found.siblings[name]
    try:
        st = entry.stat() if entry is not None else os.stat(name, dir_fd=found.dir_fd)
    except OSError:
        return None
    key = (str(found.path.parent / name), st.st_size, st.st_mtime_ns)
    hit = _SIDECAR_CACHE.get(key[0])
    if hit is not None and hit[0] == key:
        return hit[1]
    try:
        fd = os.open(name, os.O_RDONLY, dir_fd=found.dir_fd)
        with os.fdopen(fd, "rb") as fh:
            obj = json.loads(fh.read())
    except (OSError, ValueError):
        return None
    obj = obj if isinstance(obj, dict) else None
    _SIDECAR_CACHE[key[0]] = (key, obj)
    return obj


# path -> ((path, size, mtime_ns), parsed sidecar); see _sidecar_json.
_SIDECAR_CACHE: dict[str, tuple[tuple[str, int, int], dict | None]] = {}


GT_TABLES_CSV = Path(__file__).resolve().parent.parent / "data" / "gt_tables.csv"

# The user's condition names in the GT tables, as a viewer reads them.
_GT_WORDS = {
    "empty": "empty room", "small move": "small move", "large move": "large move",
    "still": "still (breathing)", "standing/walking": "standing / walking",
    "static fan": "static fan only", "rot fan": "rotating fan only",
    "vacuum": "robot vacuum only",
}
_GT_THINGS = {"static fan": "static fan", "rot fan": "rotating fan", "vacuum": "robot vacuum"}
_GT_PEOPLE = {"still": "still (breathing)", "small": "small move"}


def _gt_words(cond: str) -> str:
    """'rot fan + small' -> 'small move + rotating fan': the person first."""
    if " + " in cond:
        thing, person = cond.split(" + ", 1)
        return f"{_GT_PEOPLE.get(person, person)} + {_GT_THINGS.get(thing, thing)}"
    return _GT_WORDS.get(cond, cond)


_GT_TABLE: tuple[int, dict[str, dict]] | None = None


def _gt_table() -> dict[str, dict]:
    """stem -> its row of data/gt_tables.csv, re-read when the file changes."""
    global _GT_TABLE
    try:
        mtime = GT_TABLES_CSV.stat().st_mtime_ns
    except OSError:
        return {}
    if _GT_TABLE is None or _GT_TABLE[0] != mtime:
        with GT_TABLES_CSV.open(newline="") as fh:
            _GT_TABLE = (mtime, {r["stem"]: r for r in csv.DictReader(fh)})
    return _GT_TABLE[1]


def _recorded(stem: str, meta_scenario: object) -> dict:
    """What the capture was taken of, in a few words, and who says so.

    The user's GT tables first (data/gt_tables.csv, sessions by start time);
    otherwise the scenario the operator typed when capturing. Never the
    camera's guess -- that has its own badge.
    """
    row = _gt_table().get(stem)
    if row:
        return {"recorded": _gt_words(row["cond"]),
                "recorded_source": f"GT table {row['env']}, session {row['session']}"}
    if isinstance(meta_scenario, str) and meta_scenario.strip():
        return {"recorded": meta_scenario.strip(),
                "recorded_source": "operator, at capture time"}
    return {}


def _capture_conditions(found: _Found) -> dict:
    """room/configuration/scenario for a capture, as far as they are recorded.

    ``scenario`` falls back to what the camera saw, so the unattended runs sort
    into empty/partial/occupied instead of piling up as unknown. Absent rather
    than null when nothing is known, so a client can tell "not recorded" from
    a recorded blank.
    """
    out: dict = {}
    meta = _sidecar_json(found, "_meta.json") or {}
    for key in ("room", "configuration", "scenario", "subject",
                "activity", "facing", "distance_m"):
        if meta.get(key) not in (None, ""):
            out[key] = meta[key]
    out.update(_recorded(found.path.stem, meta.get("scenario")))
    # Binary ground truth for pickers: the user's GT table first, else the
    # operator's presence below. Absent when neither says.
    row = _gt_table().get(found.path.stem)
    if row and str(row.get("y")) in ("0", "1"):
        out["gt"] = "person" if str(row["y"]) == "1" else "empty"
        out["gt_source"] = f"GT table {row.get('env', '')}".strip()
    elif meta.get("presence") in ("occupied", "empty"):
        out["gt"] = "person" if meta["presence"] == "occupied" else "empty"
        out["gt_source"] = str(meta.get("presence_source") or "operator")
    # The operator's own ground truth from the capture bar (sessions without a
    # webcam): "occupied" / "empty", never guessed, with where it came from.
    if meta.get("presence") in ("occupied", "empty"):
        out["presence"] = meta["presence"]
        if meta.get("presence_source"):
            out["presence_source"] = str(meta["presence_source"])
    cv = _sidecar_json(found, "_cv.json") or {}
    try:
        frac = cv["summary"]["fraction_occupied"]
    except (KeyError, TypeError):
        frac = None
    if frac is not None:
        # What the camera saw, whenever it was there -- shown beside the
        # operator's label so the two can be read against each other.
        out["camera_occupancy"] = float(frac)
    if "scenario" not in out and frac is not None:
        out["scenario"] = ("empty" if frac == 0.0
                           else "occupied" if frac > 0.5 else "partial")
        out["occupancy"] = float(frac)
    return out


@app.get("/api/captures")
def list_captures() -> list[dict]:
    """List capture files under the captures/ directory, recursively.

    Returns filename, path, size_bytes, and mtime for each capture, sorted by
    mtime descending (newest first). Missing dir → empty list.

    ``filename`` is the path relative to ``captures/``, so a nested capture
    reads ``2026-08/capture.dat`` and stays distinguishable from a same-named
    file in another subdirectory. A top-level capture is still a bare name.
    ``path`` remains absolute and is what the client sends back.

    ``.dat`` is FeitCSI, ``.bin`` is MediaTek. The extension only decides
    what to *list*; which parser runs is decided by sniffing the bytes in
    ``tiles.get_index``, so a misnamed file still reads correctly.
    """
    root = CAPTURES_DIR
    if not root.is_dir():
        return []

    files: list[dict] = []
    for found in _scan_captures(root, MAX_CAPTURE_DEPTH, {root.resolve()}):
        files.append({
            "filename": found.path.relative_to(root).as_posix(),
            "path": str(found.path),
            "size_bytes": found.stat.st_size,
            "mtime": found.stat.st_mtime,
            # The conditions a capture was recorded under, for grouping the
            # picker. Read from the sidecar rather than from a directory
            # layout: scripts/build_dataset_tree.py can arrange the same
            # captures by any axes, and a capture belongs to several groupings
            # at once. Filing them on disk instead would also put a second copy
            # of every capture inside captures/, where the walk above would
            # list it twice and the reference pooling would pick it twice.
            **_capture_conditions(found),
        })

    files.sort(key=lambda f: f["mtime"], reverse=True)
    return files


@app.on_event("startup")
def _warm_capture_listing() -> None:
    """Read every sidecar once in the background, so the first page load after
    a restart gets the cached listing (0.4 s) instead of the cold one (2.5 s)."""
    _STAT_POOL.submit(list_captures)


class CaptureStart(BaseModel):
    """What the Capture tab sends: how long, how many, how long to wait first."""

    duration_s: int = 60
    delay_s: int = 10
    count: int = 1
    gap_s: int = 0
    room: str | None = None
    scenario: str | None = None
    note: str | None = None
    upload: bool = True
    label: bool = True
    # operator's ground truth for sessions without a webcam: "occupied" | "empty" | None
    presence: str | None = None


@app.get("/api/capture/status")
def capture_status() -> dict:
    """State of the capture job the web started, the script's log tail, and the preflight checks.

    ``state`` is idle / countdown / starting / waking / running / finishing / between / stopping. ``runs`` lists
    every capture of the current job with its stamp and outcome; ``log`` is the tail of ``mtk_capture.log`` plus
    the lines this server added (prefixed ``web:``). ``preflight`` says whether the board answers a ping, whether
    the webcam is held by another process, whether the collection host is reachable, and how much disk is free.
    """
    if capture_control.PROXY_URL:
        return _capture_forward("GET", "/api/capture/status")
    return capture_control.manager().status()


def _capture_forward(method: str, path: str, body: dict | None = None, timeout: float = 8.0) -> dict:
    """Proxy mode: this server is not the capture laptop; hand the request to the one that is."""
    try:
        code, data = capture_control.proxy(method, path, body, timeout=timeout)
    except capture_control.ProxyUnavailable as exc:
        raise HTTPException(503, str(exc))
    if code >= 400:
        raise HTTPException(code, data.get("detail", data) if isinstance(data, dict) else data)
    return data


@app.post("/api/capture/start")
def capture_start(body: CaptureStart) -> dict:
    """Start one capture (``count`` 1) or a batch, after a ``delay_s`` countdown.

    Runs ``scripts/capture_mtk_hourly.sh --duration <duration_s>`` once per capture, back to back with ``gap_s``
    between. 400 when a value is out of range, 409 when a job is already running here or a capture is running
    elsewhere (cron, a shell) -- the script's lock file says so.
    """
    if capture_control.PROXY_URL:
        return _capture_forward("POST", "/api/capture/start", body.model_dump())
    m = capture_control.manager()
    try:
        m.start(**body.model_dump())
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))
    return m.status()


@app.post("/api/capture/stop")
def capture_stop() -> dict:
    """Stop the current capture and the rest of the job.

    Kills the whole local process group of the run, disarms the board (the stream there outlives its ssh), and
    removes the partial ``.bin`` locally and from the collection host's ``live/``. Returns the status afterwards.
    """
    if capture_control.PROXY_URL:
        return _capture_forward("POST", "/api/capture/stop", timeout=70.0)
    m = capture_control.manager()
    m.stop()
    return m.status()


@app.post("/api/capture/sync")
def capture_sync() -> dict:
    """Push captures recorded while lg was unreachable (scripts/sync_captures.sh) and label them; runs in the background.

    The capture script uploads as it goes and only warns when lg is away, so an offline session leaves files on the
    laptop that lg never lists. 409 when a sync is already running. Proxied like the other capture calls.
    """
    if capture_control.PROXY_URL:
        return _capture_forward("POST", "/api/capture/sync")
    m = capture_control.manager()
    if not m.start_sync():
        raise HTTPException(409, "a sync is already running, or no collection host is configured")
    return m.status()


# ---------------------------------------------------------------------- realtime
@app.on_event("startup")
def _start_realtime() -> None:
    """The Realtime tab's channel runs all the time on the server that reaches the board (``REALTIME_AUTOSTART=0``
    turns that off). A proxy-mode server has no board: it forwards the tab's calls like the capture calls."""
    if not capture_control.PROXY_URL and os.environ.get("REALTIME_AUTOSTART", "1") != "0":
        realtime.monitor().start()


@app.on_event("shutdown")
def _stop_realtime() -> None:
    if not capture_control.PROXY_URL and realtime._monitor is not None:
        realtime._monitor.stop()


@app.get("/api/realtime/status")
def realtime_status(since: float = 0.0, window_s: float = Query(900.0, ge=10.0, le=realtime.KEEP_S),
                    psince: float = 0.0) -> dict:
    """The real-time movement channel: its state, the self ratio every 0.25 s since ``since`` (epoch s; at most the
    last ``window_s``), frames per second, the threshold and the alarms; and the 13F / 15F judgments every 5 s since
    ``psince`` (``presence``). See ``backend/realtime.py``, ``backend/realtime_presence.py``."""
    if capture_control.PROXY_URL:
        return _capture_forward("GET", f"/api/realtime/status?since={since}&window_s={window_s}&psince={psince}")
    return realtime.monitor().status(since=since, window_s=window_s, psince=psince)


@app.post("/api/realtime/install")
def realtime_install() -> dict:
    """Take a new install reference for the 13F / 15F judgments from the next five complete minutes (room empty)."""
    if capture_control.PROXY_URL:
        return _capture_forward("POST", "/api/realtime/install")
    m = realtime.monitor()
    m.presence.start_install()
    return m.status(window_s=10.0)


@app.post("/api/realtime/install/cancel")
def realtime_install_cancel() -> dict:
    """Stop collecting a new install reference (the one in force, if any, stays)."""
    if capture_control.PROXY_URL:
        return _capture_forward("POST", "/api/realtime/install/cancel")
    m = realtime.monitor()
    m.presence.cancel_install()
    return m.status(window_s=10.0)


@app.post("/api/realtime/start")
def realtime_start() -> dict:
    """Start the channel (it starts with the server; this undoes a stop)."""
    if capture_control.PROXY_URL:
        return _capture_forward("POST", "/api/realtime/start")
    m = realtime.monitor()
    m.start()
    return m.status(window_s=10.0)


@app.post("/api/realtime/stop")
def realtime_stop() -> dict:
    """Stop the channel and end its stream on the board (frees the board, stops the stimulus)."""
    if capture_control.PROXY_URL:
        return _capture_forward("POST", "/api/realtime/stop", timeout=30.0)
    m = realtime.monitor()
    m.stop()
    return m.status(window_s=10.0)


class RealtimeThreshold(BaseModel):
    threshold: float


@app.post("/api/realtime/threshold")
def realtime_threshold(body: RealtimeThreshold) -> dict:
    """Set the alarm threshold on the self ratio (2.14 by default: 43 Hz, measured 2026-11-02)."""
    if capture_control.PROXY_URL:
        return _capture_forward("POST", "/api/realtime/threshold", body.model_dump())
    m = realtime.monitor()
    try:
        m.set_threshold(body.threshold)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return m.status(window_s=10.0)


def _json_num(v: object) -> float | int | None:
    """A unit field as JSON: ints stay ints, non-finite floats become null."""
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        return int(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    try:
        f = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def _item_truth(p: Path, t0: float, t1: float) -> dict:
    """Ground truth for one compare item, with where each part comes from.

    ``gt`` ("person" / "empty"): the user's GT table (data/gt_tables.csv)
    first, else the operator's presence in the ``_meta.json`` sidecar; absent
    when neither says. ``condition``: what the capture was taken of (the GT
    table's words, else the scenario typed at capture). ``camera``: the
    camera's occupied fraction inside [t0, t1] when the frames are there, else
    the capture's own summary (``camera_scope`` says which).
    """
    out: dict = {}
    row = _gt_table().get(p.stem)
    try:
        meta = json.loads(p.with_name(f"{p.stem}_meta.json").read_text())
    except (OSError, ValueError):
        meta = {}
    if not isinstance(meta, dict):
        meta = {}
    if row and str(row.get("y")) in ("0", "1"):
        out["gt"] = "person" if str(row["y"]) == "1" else "empty"
        out["gt_source"] = f"GT table {row.get('env', '')}".strip()
    elif meta.get("presence") in ("occupied", "empty"):
        out["gt"] = "person" if meta["presence"] == "occupied" else "empty"
        out["gt_source"] = str(meta.get("presence_source") or "operator")
    rec = _recorded(p.stem, meta.get("scenario"))
    if rec:
        out["condition"] = rec["recorded"]
        out["condition_source"] = rec["recorded_source"]
    room = meta.get("room") or (row.get("env") if row else None)
    if room:
        out["room"] = str(room)
    try:
        cam = _camera_truth(p)
    except (OSError, ValueError):
        cam = None
    if cam is not None and cam.size:
        m = (cam[:, 0] >= t0) & (cam[:, 0] <= t1)
        if m.any():
            out["camera"] = float(np.mean(cam[m, 1] > 0.5))
            out["camera_scope"] = "range"
    if "camera" not in out:
        try:
            cv = json.loads(p.with_name(f"{p.stem}_cv.json").read_text())
            frac = cv["summary"]["fraction_occupied"]
            if frac is not None:
                out["camera"] = float(frac)
                out["camera_scope"] = "capture"
        except (OSError, ValueError, KeyError, TypeError):
            pass
    return out


@app.get("/api/classifier/features")
def classifier_feature_list() -> dict:
    """The bank's columns -- key, label, test, status, description, role,
    what each separates -- without computing anything, for the compare
    table's column picker."""
    return {"features": classifier.FEATURES}


@app.get("/api/classifier/item")
def classifier_item(
    path: str = Query(..., description="Capture file"),
    t0: float | None = Query(None, description="Start of the range, capture clock; default the first frame"),
    t1: float | None = Query(None, description="End of the range, capture clock; default the last frame"),
    acf_frames: int = Query(classifier.ACF_WINDOW_FRAMES, ge=8, le=4000, description="Frames per autocorrelation window"),
    lag_s: float = Query(classifier.STEP_LAG_SECONDS, ge=0, le=10, description="Lag of the frame step, seconds"),
    mimo: str | None = Query(None, description="MIMO filter: 'all' or 'NxM'"),
    source_mac: str | None = Query(None, description="Source MAC filter"),
    interpolate: bool = Query(True, description="Fill structural subcarrier nulls before transforming"),
) -> dict:
    """Every column of the bank for one range (default: the whole capture) as
    one unit, with its ground truth -- one row of the classifier tab's
    compare table. Cached; at most ``classifier.ITEM_MAX_SECONDS`` long."""
    p = resolve_capture_path(path)
    try:
        mimo_filter = parse_mimo_filter(mimo)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        res = classifier.item_values(
            p, t0, t1, acf_frames=acf_frames, lag_seconds=lag_s, mimo=mimo_filter,
            source_mac=parse_mac_filter(source_mac), interpolate=interpolate,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "path": str(p),
        "t0": res["t0"],
        "t1": res["t1"],
        "fs_hz": _json_num(res["fs_hz"]),
        "values": {k: _json_num(v) for k, v in res["values"].items()},
        **_item_truth(p, res["t0"], res["t1"]),
    }


@app.get("/api/capture_conditions")
def capture_conditions(path: str = Query(..., description="Capture file (absolute, or as /api/captures lists it)")) -> dict:
    """The recorded conditions of one capture, read fresh from its sidecars.

    The same fields ``/api/captures`` carries per capture (room, scenario, presence, camera_occupancy, ...), but for
    one file and read now: the listing is fetched once per page load, so a sidecar written when a capture ended --
    the operator's presence label, the camera verdict -- would otherwise show as absent until the next reload.
    """
    p = resolve_capture_path(path)
    if not p.is_file():
        raise HTTPException(404, f"File not found: {path}")
    fd = os.open(str(p.parent), os.O_RDONLY)
    try:
        found = _Found(path=p, stat=p.stat(), dir_fd=fd, siblings=dict.fromkeys(os.listdir(p.parent)))
        return _capture_conditions(found)
    finally:
        os.close(fd)


class _HashedStatic(StaticFiles):
    """Static files with cache headers that match how Vite names them.

    Everything under ``assets/`` is content-hashed, so a changed file is a
    changed URL and the old one can be cached forever. ``index.html`` is the
    one file whose URL never changes while its contents do -- it is what names
    the current bundle hash. Served without a Cache-Control, browsers apply
    heuristic caching to it and keep loading a stale bundle after a deploy,
    which shows up as a feature simply missing from the UI. Revalidate it.
    """

    def file_response(self, *args, **kwargs) -> Response:
        resp = super().file_response(*args, **kwargs)
        path = args[0] if args else kwargs.get("full_path", "")
        if "/assets/" in str(path).replace("\\", "/"):
            resp.headers["cache-control"] = "public, max-age=31536000, immutable"
        else:
            resp.headers["cache-control"] = "no-cache"
        return resp


# Serve built frontend (production). In dev, Vite runs separately on :5173.
_dist = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if _dist.is_dir():
    app.mount("/", _HashedStatic(directory=str(_dist), html=True), name="frontend")
