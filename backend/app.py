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

from . import capture_control, realtime, truth as truthmod
from .stream import get_stream
from .tiles import (
    DOPPLER_METRICS,
    TILE_METRICS,
    compute_doppler,
    compute_tile,
    get_index,
    reset_tile_caches,
)
from .index import parse_mac_filter, parse_mimo_filter

DEFAULT_PATH = "captures/capture.dat"
DEFAULT_WINDOW = 200

CAPTURES_DIR = Path(__file__).resolve().parent.parent / "captures"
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


def _camera_truth(capture: Path) -> np.ndarray | None:
    """(time_s, present) per camera frame, relative to the capture's start.

    ``None`` when there is no sidecar, no frames, or the sidecar carries a
    top-level ``exclude_from_eval`` -- set when the user has judged the capture
    contaminated (people outside the room, a mislabelled stretch): it keeps its
    frames for viewing but yields no truth.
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


@app.get("/api/labels")
def labels(
    path: str = Query(..., description="Path to the capture"),
) -> dict:
    """Ground-truth labels recorded alongside a capture, if any.

    Two sidecars, written by the capture run (``backend/capture_control.py``)
    and the CV pass that follows it (``scripts/label_frames.sh``), sit next to
    the capture and share its stamp:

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


def _room_json(room: dict | None) -> dict | None:
    return None if room is None else {k: str(v) for k, v in room.items()}


@app.get("/api/tfm-phys")
def tfm_phys_endpoint(
    path: str = Query(..., description="Path to capture file"),
    window: int = Query(0, ge=0, description="Which 60 s window: a capture under 90 s has one, [0, 61) s; a longer one is cut into [60w, 60(w+1)) s"),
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
            # list it twice.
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
