"""Small operations on the complex CSI ratio: ``complex_ratio`` (rebuild it from the dB magnitude and phase planes the
decode path stores), ``live_subcarriers`` (the subcarriers that carry a ratio at all), ``fractional_motion`` (the
dimensionless per-sample change, |dr| / |r| averaged over subcarriers) and ``autocorr_columns`` (per-subcarrier
autocorrelation through the FFT, the arithmetic of the BFI_Raspberry breathing score). The FarSense breathing sweep
(``backend.farsense``), the final model's fast FarSense (``backend.tfm_phys_fast``) and the Doppler tiles use them.
"""

from __future__ import annotations


import numpy as np


def complex_ratio(amplitude_db: np.ndarray, phase_rad: np.ndarray) -> np.ndarray:
    """Rebuild the complex CSI ratio from its dB magnitude and its phase.

    The decode path stores the ratio split into two real planes because that
    is what a heatmap draws. Every operation below is complex, so it is put
    back together here. ``10 ** (dB / 20)`` inverts ``20*log10(|r|)``; the
    power-domain ``10 ** (dB / 10)`` is the wrong inverse and would square the
    magnitude ratio between the chains.
    """
    amplitude_db = np.asarray(amplitude_db, dtype=float)
    phase_rad = np.asarray(phase_rad, dtype=float)
    if amplitude_db.shape != phase_rad.shape:
        raise ValueError(
            f"amplitude {amplitude_db.shape} and phase {phase_rad.shape} must match"
        )
    return 10 ** (amplitude_db / 20.0) * np.exp(1j * phase_rad)


def live_subcarriers(ratio: np.ndarray) -> np.ndarray:
    """Boolean mask of subcarriers that carry a ratio anywhere in the range.

    A capture always holds some that never do -- the DC bin, the guard band, a
    pilot the decoder dropped; 11 of 256 on a MediaTek capture, measured in
    ``backend.doppler``. They are not a dropout in time, they are structurally
    absent, and they have to be removed rather than filled: a dead subcarrier
    that reaches the averages as a zero dilutes every one of them, and one that
    reaches them as a NaN destroys them outright.
    """
    ratio = np.asarray(ratio)
    if ratio.ndim != 2:
        raise ValueError(f"ratio must be 2-D (n_samples, n_sc), got {ratio.shape}")
    return np.isfinite(ratio).any(axis=0)


def fractional_motion(ratio: np.ndarray) -> np.ndarray:
    """Per-sample fractional change of the ratio, averaged over subcarriers.

    ``|dr| / |r|`` rather than ``|dr|``: the ratio's absolute scale is set by
    how the two chains happen to be gained, which varies by capture and by
    hardware, and a threshold expressed in those units would have to be
    re-tuned for every file. The fractional form is dimensionless, so the same
    number means the same amount of channel disturbance everywhere.

    The average across subcarriers ignores NaN. It has to: a plain ``mean``
    returns NaN for a frame if a *single* subcarrier is missing, and since the
    structural nulls are missing in every frame, the whole trace goes NaN --
    which a downstream ``nan_to_num`` then renders as a perfectly flat zero.
    Measured on captures/20260821_170002.bin, that is exactly what happened:
    motion read 0.0000 at every percentile, the most confident possible claim
    that the room is perfectly still, from 11 dead bins out of 256.

    Returns a length ``n - 1`` array; index *i* is the change between samples
    *i* and *i + 1*. A sample pair with nothing finite anywhere yields NaN --
    genuinely unmeasurable, and left for the caller to blank rather than
    rounded down to "no motion".
    """
    ratio = np.asarray(ratio)
    if ratio.ndim != 2:
        raise ValueError(f"ratio must be 2-D (n_samples, n_sc), got {ratio.shape}")
    if ratio.shape[0] < 2:
        return np.zeros(0, dtype=float)

    mag = np.abs(ratio)
    # Midpoint magnitude, so a step is measured against the average of where
    # it started and where it landed rather than against either end.
    denom = 0.5 * (mag[1:] + mag[:-1]) + 1e-9
    step = np.abs(np.diff(ratio, axis=0)) / denom
    step[~np.isfinite(step)] = np.nan
    alive = np.isfinite(step).any(axis=1)

    frac = np.full(step.shape[0], np.nan, dtype=float)
    if alive.any():
        frac[alive] = np.nanmean(step[alive], axis=1)
    return frac


def autocorr_columns(x: np.ndarray) -> np.ndarray:
    """Per-column autocorrelation, normalised to 1.0 at lag 0, lags 0..n-1.

    Computed through the FFT because the direct sum is O(n^2) per subcarrier
    per window and this runs over hundreds of windows.

    For complex input the real part is returned. A breathing perturbation is
    collinear -- it moves the ratio along one fixed complex direction *d* as a
    real waveform *s(t)*, so ``x = d * s(t)`` and the autocorrelation is
    ``|d|^2`` times the real autocorrelation of *s*. The periodicity signature
    is therefore carried entirely by the real part, and taking it loses
    nothing while avoiding any choice of projection.
    """
    x = np.asarray(x)
    win = x.shape[0]
    n2 = 1
    while n2 < 2 * win:
        n2 <<= 1

    if np.iscomplexobj(x):
        spectrum = np.fft.fft(x, n=n2, axis=0)
        ac = np.fft.ifft(spectrum * np.conj(spectrum), n=n2, axis=0)[:win, :].real
    else:
        spectrum = np.fft.rfft(x, n=n2, axis=0)
        ac = np.fft.irfft(spectrum * np.conj(spectrum), n=n2, axis=0)[:win, :]

    denom = ac[0:1, :].copy()
    denom[denom <= 0] = 1.0
    return ac / denom
