"""Breathing lines of the subcarrier-pattern components: ``prominence``, the ln prominence and frequency of the strongest
line in the breathing band (``BAND_HZ``, 9-36 rpm) of one series -- linear detrend, Hann window, periodogram
zero-padded to ``RESOLUTION_HZ``, the peak power over the median power of ``REFERENCE_HZ`` outside +-``GUARD_HZ`` of the
peak. The final model's ``bs_w`` / ``bs_f`` channels take it on each of the top ``N_COMPONENTS`` principal components of
the ratio's [Re, Im] across subcarriers, per ``WINDOW_SECONDS`` window (``tfm_phys._bs_lines``,
``tfm_phys_fast.bs_lines``). A fan, a ceiling fan or a robot takes the leading components; a person's breathing sits on
another spatial pattern as a narrow line. ``KEYS`` are the nine per-capture breathing columns of the earlier 50-input
heads, which the training input builder (experiments/final_window_swa_20261130/lg/inputs/scripts/fit_ml_heads.py)
still names. numpy only.
"""

from __future__ import annotations


import numpy as np

WINDOW_SECONDS = 20.0
N_COMPONENTS = 8
BAND_HZ = (0.15, 0.6)            # 9-36 rpm
REFERENCE_HZ = (0.05, 2.0)
GUARD_HZ = 0.05
RESOLUTION_HZ = 0.01

KEYS = ("bs_all_p50", "bs_all_p90", "bs_r1_p50", "bs_r1_p90", "bs_r2_p50", "bs_r2_p90",
        "bs_tap_p50", "bs_tap_p90", "bs_rate_iqr")


def prominence(y: np.ndarray, fs: float) -> tuple[float, float]:
    """``(ln prominence, frequency in Hz)`` of the strongest line in the breathing band of one series."""
    y = np.asarray(y, dtype=float)
    t = np.arange(len(y))
    y = (y - np.polyval(np.polyfit(t, y, 1), t)) * np.hanning(len(y))
    n = max(len(y), int(np.ceil(fs / RESOLUTION_HZ)))
    ps = np.abs(np.fft.rfft(y, n)) ** 2
    f = np.fft.rfftfreq(n, 1.0 / fs)
    band = (f >= BAND_HZ[0]) & (f <= BAND_HZ[1])
    i = np.flatnonzero(band)[np.argmax(ps[band])]
    ref = (f >= REFERENCE_HZ[0]) & (f <= REFERENCE_HZ[1]) & (np.abs(f - f[i]) > GUARD_HZ)
    return float(np.log(ps[i] / (np.median(ps[ref]) + 1e-30))), float(f[i])
