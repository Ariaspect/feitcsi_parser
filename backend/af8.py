"""The CSI-ratio grid and step primitives the final model's channels are built from (they began as the AF8 classifier's
pipeline, 2026-10-07, and keep its settings):

* ``resample``: the ratio ``r = H1 / H0`` of the AP's two transmit chains (``af8_env1.load_chains``; every ``STRIDE``-th
  of the subcarriers live in more than ``LIVE_FRACTION`` of frames) linearly interpolated onto an evenly spaced grid,
  with the mask of samples invented across a dropout;
* ``_step``: the per-sample step ``|r_t - r_{t-L}| / (|r_t| + |r_{t-L}|)``, median over subcarriers (the ``s025``,
  ``s2``, ``sT``, ``g15_res`` channels at L = 0.25 s, 2 s, the swing period, ``P90_LAG``);
* ``revisit_curve`` / ``swing_period``: the step's time median D(tau) at the lags ``REVISIT_LAGS`` on the grid thinned
  to ``REVISIT_HZ``; a rotating fan's head returns to the same angle every swing, so D dips at its period T, refined to
  one sample within ``PERIOD_REFINE`` (the ``sT``, ``plf_*``, ``swing_*``, ``u_g15v``, ``pk_w``, ``bs_w`` channels read T);
* ``WINDOW_SECONDS``: a one-minute capture is one window, [0, 61) s from its first frame; ``HOP_SECONDS``: streaming
  judges the last window every 5 s.

numpy only (runs on the board).
"""

from __future__ import annotations


import numpy as np

from backend import doppler      # puts unevenly timed frames onto an evenly spaced time grid



# --------------------------------------------------------------------------- #
#  Settings (must match what the model was trained with)                      #
# --------------------------------------------------------------------------- #

LIVE_FRACTION = 0.9       # a subcarrier must carry both chains in > 90 % of frames
STRIDE = 8                # every 8th live subcarrier: 31 of 245
P90_LAG = 2.0             # seconds; the lag of the motion P90
REVISIT_LAGS = tuple(float(t) for t in range(10, 31))   # seconds; the revisit lags, 1 s apart
REVISIT_HZ = 10.0         # the revisit curve reads the grid thinned to about this rate
PERIOD_REFINE = 1.0       # seconds; the swing period is refined within +-this of the revisit lag
# A one-minute capture is one window, [0, 61) s from its first frame.
WINDOW_SECONDS = 61.0
# Streaming (the board, the Realtime tab, the deck's Day 1 and scenario rows) judges the last window every 5 s.
HOP_SECONDS = 5.0


def resample(r: np.ndarray, tt: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """``sp_light.resample``: the uniform complex grid, its invented-sample mask, and fs.

    Frames arrive at uneven times. The channels compare samples a fixed
    number of seconds apart, and FarSense needs a steady sample rate, so the
    ratio is linearly interpolated onto evenly spaced times.

    Returns ``(grid, fabricated, fs)``: the ``(n_samples, n_subcarriers)``
    complex grid; a boolean mask marking samples that fall inside a real gap
    in the data (interpolated across a dropout, not measured); and the grid's
    sample rate in Hz.
    """
    # Sample rate = 1 / (median time between frames).
    _, fs = doppler.uniform_grid(tt)

    # Evenly spaced times from the first frame to the last.
    n = int(np.floor((tt[-1] - tt[0]) * fs)) + 1
    gt = tt[0] + np.arange(n) / fs

    # A pause longer than this between two frames is a dropout, not jitter.
    gl = doppler.gap_limit_for(tt)

    # Interpolate the real and imaginary parts separately. Interpolating the
    # phase directly would break where it wraps around at +/- pi.
    re, fab = doppler.resample_uniform(tt, r.real, gt, gl)
    im, _ = doppler.resample_uniform(tt, r.imag, gt, gl)
    return re + 1j * im, fab, fs


def _step(g: np.ndarray, L: int) -> np.ndarray:
    """Per-sample step at a lag of *L* samples, median over subcarriers.

    For each sample t and subcarrier, how much the ratio changed since sample
    t - L, as a fraction between 0 (identical) and 1 (opposite)::

        |r_t - r_{t-L}| / (|r_t| + |r_{t-L}|)

    It counts a change in magnitude and a change in phase alike. The median
    across subcarriers then gives one number per sample -- a median, so a few
    subcarriers sitting in a fading dip cannot inflate it.
    """
    d = np.abs(g[L:] - g[:-L]) / (np.abs(g[L:]) + np.abs(g[:-L]))
    return np.nanmedian(d, axis=1)


def revisit_curve(g: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """``D(tau)`` at ``REVISIT_LAGS`` on the grid thinned to ~``REVISIT_HZ``; and those lags.

    Lags of 10 s and more need no sub-second detail, so every
    ``round(fs / 10)``-th sample is kept (~10 Hz): a quarter of the work, and
    the lag still lands within 0.1 s. Lags the window is too short for are
    left out.
    """
    sub = max(1, int(round(fs / REVISIT_HZ)))
    h = g[::sub]
    f2 = fs / sub
    taus, D = [], []
    for tau in REVISIT_LAGS:
        L = int(round(tau * f2))
        if L >= len(h):
            break
        taus.append(tau)
        D.append(float(np.nanmedian(_step(h, L))))
    return np.array(taus), np.array(D)


def swing_period(g: np.ndarray, fs: float) -> int:
    """The lag, in samples, at which the channel comes closest to where it was.

    The revisit lag -- where D falls furthest below its running maximum on the
    1 s, ~10 Hz curve (``revisit_curve``) -- refined
    to one sample on the full grid: the lag within +-``PERIOD_REFINE`` s of it
    with the smallest median step. A whole sample, so ``r(t) - r(t - T)``
    needs no interpolation.
    """
    taus, D = revisit_curve(g, fs)
    peak = np.maximum.accumulate(D)
    t0 = float(taus[int(np.nanargmax((peak - D) / peak))])
    lo = max(1, int((t0 - PERIOD_REFINE) * fs))
    hi = min(len(g) - 1, int((t0 + PERIOD_REFINE) * fs))
    best = None
    for L in range(lo, hi + 1):
        v = float(np.nanmedian(_step(g, L)))
        if best is None or v < best[0]:
            best = (v, L)
    return best[1]
