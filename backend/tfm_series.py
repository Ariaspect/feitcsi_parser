"""Per-second series pieces of the final model's channels (``backend.tfm_phys``), with the lightweight options the board
needs: ``per_sec`` (a sample series to one value per second of the ``N``-second window), ``_step_n`` (the median step of
one grid against another's magnitude), ``_fs_windows`` (the FarSense breathing peak / rate on 10 s windows every
``FS_HOP`` s, each window held for ``FS_HOP`` s), ``_plf`` (the phase-locked fraction: how much of the 0.25 s motion
energy repeats at the same phase of the swing, n +- T and n +- 2T, energy-weighted -- a fan's bursts come back at the
same head angle, a person's motion does not); ``BS_HOP`` / ``BS_STRIDE``: the breathing lines every 4 s on every 8th
subcarrier. NaN where a channel has no value in a second. The training scripts set ``N``, ``FS_HOP`` and ``BS_HOP`` for
the 30-s model's windows. ``CH`` names the 17 channels of the earlier input these pieces were written for (the 30-s
training's experiments/final_deck_20261128/lg/scripts/cy_short_extract.py reads it). numpy only.
"""

from __future__ import annotations


import numpy as np

from backend import af8, farsense

N = int(af8.WINDOW_SECONDS)    # one value per second of the window
CH: tuple[str, ...] = ("s025", "s2", "s5", "pk", "rpm", "pk_diff", "pk_res", "drift", "ret", "g15",
                       "bs_all", "bs_r1", "bs_r2", "bs_tap", "bs_f", "plf_res", "plf_g")
# FarSense on the pk / rpm channels (``_fs_windows``; ``tfm_phys_fast.farsense_pk`` reads the same): a FS_WINDOW-s
# window every FS_HOP s, its value placed at the window's centre and held FS_HOP s; no motion gate, no peak floor.
FS_WINDOW = 10.0      # seconds
FS_HOP = 2.0          # FarSense window every 2 s, held 2 s
FS_BAND = (10.0, 30.0)     # breathing band, breaths per minute
FS_SAVGOL = (1.0, 3)       # Savitzky-Golay smoothing: seconds, order
FS_THETA = 200             # projection angles
FS_FFT = 8192              # padded DFT size
FS_KEEP = 0.65             # subcarriers kept: BNR above this fraction of the best
FS_MAX_GAP = 0.5           # a window more than this fraction interpolated across a dropout reports nothing
FS_MOTION_HI = 1e9         # the fractional-motion gate, off
FS_MIN_PEAK = -1.0         # the autocorrelation peak floor, off
BS_HOP = 4.0          # breathing-line window every 4 s
BS_STRIDE = 8         # breathing-line PCA on every 8th subcarrier


def per_sec(v: np.ndarray, t0: float, fs: float) -> np.ndarray:
    """The mean of the finite samples in each second of the window (``N`` values, NaN where none); sample i of ``v``
    is at (i + t0) / fs s."""
    sec = ((np.arange(len(v)) + t0) / fs).astype(int)
    ok = np.isfinite(v) & (sec < N) & (sec >= 0)
    s = np.bincount(sec[ok], v[ok], N)
    c = np.bincount(sec[ok], minlength=N)
    out = np.full(N, np.nan)
    out[c > 0] = s[c > 0] / c[c > 0]
    return out


def _step_n(num: np.ndarray, den: np.ndarray, L: int) -> np.ndarray:
    """``af8._step`` of ``num`` with the magnitudes of ``den`` in the denominator."""
    return np.nanmedian(np.abs(num[L:] - num[:-L]) / (np.abs(den[L:]) + np.abs(den[:-L])), axis=1)


def fs_hold(n: int) -> tuple[int, int]:
    """n FarSense windows FS_HOP s apart, each held FS_HOP one-second columns: the hold h and the held length (the last
    window's value is held one column, the window's centre second)."""
    h = round(FS_HOP)
    return h, h * n - (h - 1)


def _fs_windows(g: np.ndarray, fab: np.ndarray, fs: float, t_off: float) -> tuple[np.ndarray, np.ndarray]:
    prep = farsense.prepare(g, fs, fabricated=fab, window_seconds=FS_WINDOW, hop_seconds=FS_HOP, band_rpm=FS_BAND,
                            savgol_seconds=FS_SAVGOL[0], savgol_order=FS_SAVGOL[1], highpass_hz=0.0)
    z = farsense._run(prep, dict(n_theta=FS_THETA, fft_size=FS_FFT, keep_fraction=FS_KEEP, motion_frac_hi=FS_MOTION_HI,
                                 max_gap_fraction=FS_MAX_GAP, min_peak=FS_MIN_PEAK, positive_only=True), None)
    n = len(z["time_s"])
    h, m = fs_hold(n)
    unknown = np.repeat(np.asarray(z["unknown"]), h)[:m]
    acf = np.repeat(np.asarray(z["acf_peak_norm"]), h)[:m]
    rpm = np.repeat(np.asarray(z["rpm"], float), h)[:m]
    pk = np.where(unknown, np.nan, acf).astype(float)
    c = (t_off + np.arange(len(pk)) + FS_WINDOW / 2).astype(int)
    a, b = np.full(N, np.nan), np.full(N, np.nan)
    ok = c < N
    a[c[ok]] = pk[ok]
    b[c[ok]] = rpm[ok]
    return a, b


def _plf(x: np.ndarray, T: int, fs: float) -> np.ndarray:
    L = max(1, int(round(0.25 * fs)))
    e = af8._step(x, L)
    k = max(1, int(round(0.5 * fs)))
    e = np.convolve(np.nan_to_num(e), np.ones(k) / k, "same")
    n = len(e); num = np.zeros(n); den = np.zeros(n)
    for j in (-2, -1, 1, 2):
        s = j * T
        i = np.arange(max(0, -s), min(n, n - s))
        if len(i) == 0:
            continue
        a, b = e[i], e[i + s]; w = a + b
        num[i] += w * (1 - np.abs(a - b) / (w + 1e-12)); den[i] += w
    sec = ((np.arange(n) + L) / fs).astype(int); ok = (den > 0) & (sec < N)
    ps = np.bincount(sec[ok], num[ok], N); pd_ = np.bincount(sec[ok], den[ok], N)
    out = np.full(N, np.nan)
    out[pd_ > 0] = ps[pd_ > 0] / pd_[pd_ > 0]
    return out
