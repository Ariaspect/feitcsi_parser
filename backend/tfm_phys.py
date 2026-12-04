"""The final model (the final deck, 2026-11-30): ``seq13pw``, 13 per-second channels on a 61-s window, judged by ONE
Transformer net (seed 0, fixed before training) trained on the whole 61-s window with stochastic weight averaging -- the
equal mean of the weights after epochs 13 to 25 -- and judged the same way: one forward over the 61-token window,
person if P > 0.5. Training left out the windows whose CSI rate, (frames - 1) / span, is under 30 Hz (two 18.4 Hz
captures), so no window under ``MIN_RATE_HZ`` is judged (``rate_ok``). The Physics tab (``evaluate``), the Realtime tab
(``backend.realtime_presence``) and the board (``backend.stream_run``) judge with it.

The channels, per second on the window:

* ``s025 s2``   median step of the CSI ratio at 0.25 / 2 s.
* ``lgrow``     log(s5 / s025): a sub-wavelength slow displacement (breathing, posture) grows from 0.25 s to 5 s;
  blades, a moving vacuum and noise are flat. Scale-free, not calibrated.
* ``g15_res``   2 s step of the direct-path-gated signal (g15's) after its two strongest 1 s high-passed directions
  are projected out: a compact scatterer (blades, a vacuum) moves only those few patterns.
* ``u_g15v``    the same with ``swing_a`` x its swing-phase average removed too (the swing-locked reflection change).
* ``sT``        step at one swing period T: a fan alone comes back after one swing.
* ``swing_ab``  the share of the breathing-band change (1 s minus 6 s moving average) locked to the swing phase,
  above the chance share of independent cycles, clipped to [0, 1]; one value per window, not calibrated.
* ``pk_w``, ``bs_w``  FarSense peak / breathing prominence after w = max(swing_a, swing_ab) x the swing-phase average
  is subtracted: only as much swing as is seen comes out, so with no fan (w = 0) they equal pk / bs_all.
* ``rpm``, ``bs_f``  FarSense breathing rate / the strongest breathing line's frequency.
* ``plf_res``, ``plf_g``  phase-locked fraction of the 0.25 s motion energy at the swing period (``tfm_series._plf``).

``swing_a`` is ``swing_ab`` on the slow band (6 s moving average). T is ``af8.swing_period``. ``series`` is the
reference arithmetic (the 30-s model's training extraction runs it); ``backend.tfm_phys_fast`` computes the same values
faster and is what the tabs and the board run.

Calibration: log on the step channels, then on the calibrated channels minus the median of the fold's five reference
minutes, divided by their MAD x 1.4826 shrunk halfway (geometrically) toward the training rooms' (pool):

* folds env1, env2, env3, env3-1 (the environment rows): the net trained on the other rooms; the judged room's
  reference is its label-free low-P5 pick -- the 5 of its minutes with the lowest P, picked without labels -- and a
  picked minute is judged with the other four;
* fold scnC (scenarios, Realtime, board): the env1 + env2 net with the room's 5 install empty minutes.

Then the fold's training-row standardisation, missing -> 0, and each channel's availability in the raw series appended
(2C x 61); the network is ``backend.tfm_model.forward``. Weights, standardisation and reference minutes: ``tfm_deck.npz``
/ ``tfm_deck.json``, exported by experiments/final_window_swa_20261130/lg/scripts/export_final_model.py.
``tfm_phys.json`` holds what the training scripts read from the backend (cy_v2_eval.py, export_final_model.py,
export_final30_model.py and the 30-s scripts of experiments/final_deck_20261128): the model's channel lists, the rooms'
install empty minutes (``ref_keys``) and ``phys_channels``, the row order of the 30-s training caches (the 13 channels,
then pk_u and bs_u of an earlier model). numpy only (runs on the board).
"""

from __future__ import annotations

import json
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from backend import af8, af8_env1 as E, breath_components as BC, mtk, tfm_series as TS
from backend.tfm_model import forward as _forward, room_for

N = TS.N
_HERE = Path(__file__).resolve().parent
META: dict[str, Any] = json.loads((_HERE / "tfm_phys.json").read_text())
DECK: dict[str, Any] = json.loads((_HERE / "tfm_deck.json").read_text())
MODEL: str = DECK["model"]                              # seq13pw
PHYS_CHANNELS: list[str] = list(META["models"][MODEL]["channels"])
THRESHOLD = float(DECK["verdict"]["threshold"])
MIN_RATE_HZ = float(DECK["verdict"]["min_rate_hz"])
# Calibration (``calibrate``; ``stream_phys`` the same): the log channels are clipped at LOG_FLOOR before the log; a
# channel's spread is its MAD x MAD_SD (its SD where that is under SPREAD_MIN, then 1), shrunk SHRINK of the way
# (geometrically) toward the training rooms' pool.
LOG_FLOOR = 1e-6
MAD_SD = 1.4826           # MAD x this estimates a normal's SD
SPREAD_MIN = 1e-9
SHRINK = 0.5
_PARAMS = ("inp_w", "inp_b", "pos", "cls", "in_w", "in_b", "out_w", "out_b", "l1_w", "l1_b", "l2_w", "l2_b",
           "n1_g", "n1_b", "n2_g", "n2_b", "h_w", "h_b")
_D = np.load(_HERE / "tfm_deck.npz")
# model -> fold -> the fold's nets (one) / its standardisation and pool; fold -> (reference stems, logged (5, C, 61))
NETS = {MODEL: {f: [{k: _D[f"{MODEL}_{f}_{k}"].astype(float) for k in _PARAMS}] for f in DECK["folds"]}}
FOLD = {MODEL: {f: {k: _D[f"{MODEL}_{f}_{k}"].astype(float) for k in ("mu", "sd", "pool")} for f in DECK["folds"]}}
_REF: dict[str, tuple[list[str], np.ndarray]] = {
    f: (list(info["ref_keys"]), _D[f"{MODEL}_{f}_ref"].astype(float)) for f, info in DECK["folds"].items()}
_STATS: dict[tuple[str, str | None], tuple[np.ndarray, np.ndarray]] = {}


def _stats(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median and MAD (x MAD_SD) per channel over every second of every reference minute; SD, then 1, where 0."""
    K = v.shape[1]
    med = np.array([np.nanmedian(v[:, c]) for c in range(K)])
    mad = np.array([np.nanmedian(np.abs(v[:, c] - med[c])) * MAD_SD for c in range(K)])
    sd = np.array([np.nanstd(v[:, c]) for c in range(K)])
    return med, np.where(mad > SPREAD_MIN, mad, np.where(sd > SPREAD_MIN, sd, 1.0))


def _ref_stats(fold: str, stem: str | None) -> tuple[np.ndarray, np.ndarray]:
    """Median / MAD of the fold's reference minutes; a reference minute itself is judged with the other four."""
    keys, ref = _REF[fold]
    k = (fold, stem if stem in keys else None)
    if k not in _STATS:                                # computed once: nanmedian is slow on the board's numpy
        _STATS[k] = _stats(ref if k[1] is None else np.delete(ref, keys.index(stem), axis=0))
    return _STATS[k]


def rate_ok(rate_hz: float | None) -> bool:
    """Whether a window's CSI rate, (frames - 1) / span of its uniform frames, is one the final model was trained on."""
    return rate_hz is not None and bool(np.isfinite(rate_hz)) and rate_hz >= MIN_RATE_HZ


# ----------------------------------------------------------------------------------------------- series
def _fast_subspace(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean-removed grid, its two strongest 1 s high-passed directions and the mean (af8_env1's fan subspace)."""
    xz = np.nan_to_num(x)
    mu = xz.mean(0)
    z = xz - mu
    k = max(1, int(round(E.HIGHPASS * fs)))
    hp = z - np.apply_along_axis(lambda c: np.convolve(c, np.ones(k) / k, "same"), 0, z)
    V = np.linalg.eigh(hp.conj().T @ hp / len(hp))[1][:, -E.FAN_DIRECTIONS:]
    return z, V, mu


def sync_average(x: np.ndarray, T: int) -> np.ndarray:
    """Per sample: x's average over the window's swing cycles at the same phase (n mod T). T is 10-30 s, so every
    phase has 2-6 cycles in a 61 s window."""
    ph = np.arange(len(x)) % T
    xs = np.where(np.isfinite(x), x, 0)
    cnt = np.bincount(ph, minlength=T).astype(float)
    avg = np.stack([np.bincount(ph, xs[:, j].real, T) + 1j * np.bincount(ph, xs[:, j].imag, T) for j in range(x.shape[1])], 1) / cnt[:, None]
    return avg[ph]


def swing_alpha(x: np.ndarray, T: int, fs: float, band: bool = False) -> float:
    """How much of the slow (< ~0.17 Hz) change repeats every T, above the chance share of independent cycles: 0 with
    no swing, -> 1 when the slow change is the swing. band=True: the same in the breathing band (1 s moving average
    minus the 6 s one)."""
    k = max(1, int(round(6.0 * fs)))
    xz = np.nan_to_num(x)
    ma = lambda w: np.apply_along_axis(lambda c: np.convolve(c, np.ones(w) / w, "same"), 0, xz)
    lp = (ma(max(1, int(round(1.0 * fs)))) - ma(k) if band else ma(k))[k // 2: len(xz) - k // 2]
    lp = lp - lp.mean(0)
    n = len(lp)
    if n < 2 * T:
        return 0.0
    ph = (np.arange(n) + k // 2) % T
    cnt = np.bincount(ph, minlength=T).astype(float)
    avg = np.stack([np.bincount(ph, lp[:, j].real, T) + 1j * np.bincount(ph, lp[:, j].imag, T) for j in range(lp.shape[1])], 1) / cnt[:, None]
    tot = float((np.abs(lp) ** 2).sum())
    if tot <= 0:
        return 0.0
    r = float((np.abs(avg[ph]) ** 2).sum()) / tot
    c = float(np.mean(1.0 / cnt[ph]))
    return float(np.clip((r - c) / (1 - c), 0.0, 1.0))


def _bs_lines(gf: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """bs_all and bs_f: the strongest breathing prominence of the subcarrier-pattern components (``breath_components``,
    PCA on every ``tfm_series.BS_STRIDE``-th subcarrier) on 20 s windows every ``tfm_series.BS_HOP`` s, and its
    frequency."""
    gf = gf[:, np.isfinite(gf).all(axis=0)]
    W = int(round(BC.WINDOW_SECONDS * fs)); st = int(round(TS.BS_HOP * fs)); n = len(gf)
    a, f = np.full(N, np.nan), np.full(N, np.nan)
    if n < W or gf.shape[1] < BC.N_COMPONENTS:
        return a, f
    g8 = gf[:, ::TS.BS_STRIDE]
    for s0 in range(0, n - W + 1, st):
        x = g8[s0:s0 + W]
        Xc = np.c_[x.real - x.real.mean(axis=0), x.imag - x.imag.mean(axis=0)]
        _, V = np.linalg.eigh(Xc.T @ Xc)
        comps = Xc @ V[:, ::-1][:, :BC.N_COMPONENTS]
        pr = [BC.prominence(comps[:, j], fs) for j in range(BC.N_COMPONENTS)]
        v = np.array([p[0] for p in pr]); c = int(round((s0 + W / 2) / fs))
        if c >= N:
            continue
        a[c] = v.max()
        f[c] = pr[int(np.argmax(v))][1]
    return a, f


def series(path: str | Path, t0: float, t1: float, index: mtk.MTKIndex | None = None,
           channels: list[str] | None = None, timings: dict[str, float] | None = None) -> dict[str, Any]:
    """{"S": channel -> (61,) raw series, "T": swing period (s), "swing_a", "swing_ab", "w", "rate_hz"} of [t0, t1) s from the
    capture's first frame, for ``channels`` (default: all 13). ``timings`` collects seconds per stage."""
    want = set(PHYS_CHANNELS if channels is None else channels)
    tm = timings if timings is not None else {}
    clock = [time.perf_counter()]

    def lap(name: str) -> None:
        now = time.perf_counter(); tm[name] = tm.get(name, 0.0) + now - clock[0]; clock[0] = now

    path = Path(path)
    idx = index if index is not None else mtk.MTKIndex(path)
    H, tt, live, nb = E.load_chains(path, idx, t0, t1)
    r = H[:, 1] / H[:, 0]
    g, fab, fs = af8.resample(r[:, ::af8.STRIDE], tt)
    lap("decode")
    S: dict[str, np.ndarray] = {}
    for nm, lag in (("s025", 0.25), ("s2", 2.0), ("s5", 5.0)):
        L = max(1, int(round(lag * fs))); S[nm] = TS.per_sec(af8._step(g, L), L, fs)
    with np.errstate(divide="ignore", invalid="ignore"):
        S["lgrow"] = np.where((S["s5"] > 0) & (S["s025"] > 0), np.log(S["s5"] / S["s025"]), np.nan)
    T = af8.swing_period(g, fs)
    S["sT"] = TS.per_sec(af8._step(g, T), T, fs)
    lap("steps + swing period")
    z, V, mu = _fast_subspace(g, fs)
    res = z - (z @ V) @ V.conj().T + mu
    S["plf_res"] = TS._plf(res, T, fs)
    S["plf_g"] = TS._plf(g, T, fs)
    lap("plf")
    a = swing_alpha(g, T, fs)
    ab = swing_alpha(g, T, fs, band=True)
    w = max(a, ab)
    S["swing_ab"] = np.full(N, ab)
    lap("swing share")
    pk, S["rpm"] = TS._fs_windows(g, fab, fs, 0)
    if "pk_w" in want:
        S["pk_w"] = pk if w == 0 else TS._fs_windows(g - w * sync_average(g, T), fab, fs, 0)[0]
    lap("FarSense")
    if want & {"g15_res", "u_g15v"}:
        rg = E.direct_path_gated(H, live, nb) / H[:, 0]
        gg, _, _ = af8.resample(rg[:, ::af8.STRIDE], tt)
        L2 = int(round(af8.P90_LAG * fs))
        zg, Vg, mug = _fast_subspace(gg, fs)
        resg = zg - (zg @ Vg) @ Vg.conj().T + mug
        S["g15_res"] = TS.per_sec(TS._step_n(resg, resg, L2), L2, fs)
        S["u_g15v"] = TS.per_sec(TS._step_n(resg - a * sync_average(resg, T), resg, L2), L2, fs)
    lap("reflection (g15_res, u_g15v)")
    gf, _, fsf = af8.resample(r, tt)
    bs_all, S["bs_f"] = _bs_lines(gf, fsf)
    if "bs_w" in want:
        S["bs_w"] = bs_all if w == 0 else _bs_lines(gf - w * sync_average(gf, T), fsf)[0]
    lap("breathing lines (bs)")
    span = float(tt[-1] - tt[0]) if len(tt) > 1 else 0.0
    return {"S": S, "T": T / fs, "swing_a": a, "swing_ab": ab, "w": w,
            "rate_hz": (len(tt) - 1) / span if span > 0 else float("nan")}


def matrix(S: dict[str, np.ndarray], model: str = MODEL) -> np.ndarray:
    """The model's (C, 61) raw input, its channels in training order."""
    return np.array([S[c] for c in META["models"][model]["channels"]], dtype=float)


# ----------------------------------------------------------------------------------------------- model
def is_reference(stem: str, room: dict[str, Any]) -> bool:
    """Whether ``stem`` is one of the minutes the room's fold is calibrated with (judged without itself if so)."""
    return stem in _REF[room["fold"]][0]


def calibrate(X: np.ndarray, model: str, room: dict[str, Any], stem: str | None = None) -> np.ndarray:
    """Log on the step channels, then (x - reference median) / (reference MAD shrunk halfway to the fold's pool).
    ``stem``: the capture judged, so that a reference minute is judged with the other four."""
    med, mad = _ref_stats(room["fold"], stem)
    return standardise(log_channels(X, model), model, room["fold"], med, mad)


def log_channels(X: np.ndarray, model: str) -> np.ndarray:
    """A float copy of a raw (C, T) input with the model's log channels logged (clipped at LOG_FLOOR first)."""
    m = META["models"][model]
    x = X.astype(float).copy()
    lg = [m["channels"].index(c) for c in m["log_channels"]]
    with np.errstate(invalid="ignore"):
        x[lg] = np.log(np.clip(x[lg], LOG_FLOOR, None))
    return x


def standardise(x: np.ndarray, model: str, fold: str, med: np.ndarray, mad: np.ndarray) -> np.ndarray:
    """``log_channels``' x with its calibrated channels set to (x - med) / (mad shrunk SHRINK of the way, geometrically,
    toward the fold's pool), in place."""
    m = META["models"][model]
    cal = [m["channels"].index(c) for c in m["calibrated_channels"]]
    pool = FOLD[model][fold]["pool"]
    sd = np.exp((1 - SHRINK) * np.log(mad) + SHRINK * np.log(pool))
    x[cal] = (x[cal] - med[cal, None]) / sd[cal, None]
    return x


def predict(Z: np.ndarray, avail: np.ndarray, model: str, fold: str) -> dict[str, Any]:
    """P of the calibrated (C, T) input; ``avail`` = finite in the raw series. One forward of the fold's net over the
    whole window (the mean over the fold's nets, of which there is one)."""
    f = FOLD[model][fold]
    v = (Z - f["mu"][:, None]) / f["sd"][:, None]
    inp = np.concatenate([np.where(np.isfinite(v), v, 0.0), avail.astype(float)], 0).astype(np.float32).astype(float)
    ps = 1 / (1 + np.exp(-np.array([_forward(P, inp) for P in NETS[model][fold]])))
    p = float(ps.mean())
    return {"p": p, "label": int(p > THRESHOLD)}


def judge(X: np.ndarray, model: str, room: dict[str, Any], stem: str | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """The calibrated input and ``predict``'s verdict of a raw (C, 61) input in ``room`` (``tfm_model.room_for``)."""
    Z = calibrate(X, model, room, stem)
    return Z, predict(Z, np.isfinite(X), model, room["fold"])


def windows_for(duration_s: float) -> list[tuple[float, float]]:
    """The windows a capture is judged in, in seconds from its first frame: [0, 61) s under 90 s, else [60w, 60w + 61)
    s, one a minute -- whole 61-s windows, as the streaming judgment and the deck's Day 1 rows have them."""
    if duration_s < 90.0:
        return [(0.0, af8.WINDOW_SECONDS)]
    return [(60.0 * w, 60.0 * w + af8.WINDOW_SECONDS) for w in range(int(duration_s // 60))]


@lru_cache(maxsize=64)
def _cached(path: str, mtime: float, window: int) -> dict[str, Any]:
    from backend import tfm_phys_fast
    from backend.tiles import get_index

    p = Path(path)
    times = np.asarray(get_index(p).times, dtype=float)
    if times.size < 2:
        raise ValueError("fewer than 2 frames in the capture")
    wins = windows_for(float(times[-1] - times[0]))
    if not 0 <= window < len(wins):
        raise ValueError(f"window {window} out of range: this capture has {len(wins)}")
    t0, t1 = wins[window]
    tm: dict[str, float] = {}
    a = time.perf_counter()
    idx = mtk.MTKIndex(p)
    tm["index"] = time.perf_counter() - a
    s = tfm_phys_fast.series(p, t0, t1, idx, timings=tm)
    room = room_for(p.stem)
    rate = s.get("rate_hz")
    X = matrix(s["S"])
    out: dict[str, Any] = {"window": int(window), "windows": [[float(u), float(v)] for u, v in wins],
                           "window_s": [float(t0), float(t1)], "channels": PHYS_CHANNELS,
                           "rate_hz": None if rate is None else float(rate), "rate_ok": rate_ok(rate),
                           "raw": X, "swing_period_s": float(s["T"]), "swing_a": s["swing_a"], "swing_ab": s["swing_ab"],
                           "w": s["w"], "room": room, "reference": None, "reference_minute": False,
                           "calibrated": None, "verdict": None}
    if room is not None:
        out["reference"] = {"kind": DECK["folds"][room["fold"]]["kind"], "minutes": _REF[room["fold"]][0]}
        out["reference_minute"] = is_reference(p.stem, room)
        a = time.perf_counter()
        Z, v = judge(X, MODEL, room, p.stem)
        tm["calibrate + forward"] = time.perf_counter() - a
        out["calibrated"] = Z
        out["verdict"] = {**v, "trained_on": DECK["folds"][room["fold"]]["trained_on"]}
    out["timings"] = tm
    return out


def evaluate(path: str | Path, window: int = 0) -> dict[str, Any]:
    """The final model on one window of a capture (``windows_for``): the raw and calibrated channels, the room, its
    reference and the verdict. Raises ``ValueError``."""
    p = Path(path)
    return _cached(str(p), p.stat().st_mtime, int(window))
