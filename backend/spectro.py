"""Signed Doppler on the complex CSI ratio: ``stft_complex``, the two-sided power spectrogram averaged over subcarriers
that the Live view's complex Doppler panel draws (``backend.tiles.compute_doppler``), and ``coherent_gain`` to scale
it to a tone's own amplitude.

``backend.doppler.stft_average`` takes real input and returns a one-sided spectrum, so approaching and receding motion
land on the same row. The sign is meaningful here because the signal is a *ratio*: both chains share an oscillator,
so the carrier frequency offset that would otherwise smear and bias the whole axis divides out, and what is left is
geometry. Respiration shows as symmetric sidebands around the static term (chest displacement of a few millimetres
against a 5.75 cm wavelength), body motion as a one-sided shift.
"""

from __future__ import annotations


import numpy as np


# Blackman-Harris. The first sidelobe is -92 dB against a Hann window's -31 and
# a rectangular window's -13, and a respiration sideband sits 30-40 dB under
# the static peak -- with anything shallower the leak from DC covers it.
TAPERS = ("blackmanharris", "hann", "rect")


DEFAULT_MAX_GAP_FRACTION = 0.5


def _taper(name: str, win: int) -> np.ndarray:
    if name not in TAPERS:
        raise ValueError(f"taper must be one of {TAPERS}, got {name!r}")
    if name == "rect":
        return np.ones(win)
    if name == "hann":
        return np.hanning(win)
    # Blackman-Harris, 4-term, written out rather than imported so the
    # coefficients are visible next to the sidelobe claim above.
    n = np.arange(win)
    a = (0.35875, 0.48829, 0.14128, 0.01168)
    return (
        a[0]
        - a[1] * np.cos(2 * np.pi * n / (win - 1))
        + a[2] * np.cos(4 * np.pi * n / (win - 1))
        - a[3] * np.cos(6 * np.pi * n / (win - 1))
    )


def coherent_gain(name: str, win: int) -> float:
    """Sum of the taper's samples -- what a unit tone's bin magnitude comes to.

    An unnormalised FFT bin scales with the window length, so the same motion
    reads 3x larger in a 30 s window than in a 10 s one. Measured on a unit
    tone: peak 213.5 at win=600 against 71.3 at win=200, exactly the ratio of
    the windows. Dividing by this returns the tone's own amplitude instead,
    which is what makes a colour scale mean the same thing at every zoom --
    the same tone then reads 0.99 at every window from 100 samples up.

    A real series wants half of this, because a real cosine of amplitude A
    splits its energy between +f and -f and each side carries A/2.
    """
    return float(_taper(name, win).sum())


def stft_complex(
    sig: np.ndarray,
    fs: float,
    win: int,
    hop: int,
    *,
    taper: str = "blackmanharris",
    zero_pad: int = 0,
    fabricated: np.ndarray | None = None,
    max_gap_fraction: float = DEFAULT_MAX_GAP_FRACTION,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two-sided power spectrogram, averaged over subcarriers.

    Returns ``(spectrogram, freqs, times)`` with *freqs* ascending from
    ``-fs/2`` to ``+fs/2`` and *spectrogram* shaped ``(n_freqs, n_windows)``.

    Averaged in **power**, not amplitude, and after the transform rather than
    before it. Incoherent averaging is what buys SNR across the array without
    needing the per-subcarrier phase to agree -- which it does not, since each
    subcarrier sees the target through its own geometry. It also sidesteps the
    sign-alignment problem entirely: power has no sign to align.

    The per-window mean is removed first. The static path is enormous compared
    to anything moving, and its leakage through the taper is the thing that
    buries respiration sidebands.
    """
    sig = np.asarray(sig)
    if sig.ndim != 2:
        raise ValueError(f"sig must be 2-D (n_samples, n_sc), got {sig.shape}")
    if win < 2 or hop < 1:
        raise ValueError(f"need win >= 2 and hop >= 1, got {win} and {hop}")
    n_samples, n_sc = sig.shape
    if n_samples < win:
        raise ValueError(f"{n_samples} samples is shorter than the {win}-sample window")

    n_out = (n_samples - win) // hop + 1
    starts = np.arange(n_out) * hop
    offsets = np.arange(win)
    window = _taper(taper, win)[None, :]
    nfft = win + int(zero_pad)
    nfft += nfft % 2

    blank = np.zeros(n_out, dtype=bool)
    if fabricated is not None:
        fab = np.asarray(fabricated, dtype=bool)
        if fab.shape != (n_samples,):
            raise ValueError(
                f"fabricated must be 1-D of length {n_samples}, got {fab.shape}"
            )
        blank = fab[starts[:, None] + offsets].mean(axis=1) > max_gap_fraction

    acc = np.zeros((nfft, n_out), dtype=float)
    contributing = 0
    for col in range(n_sc):
        series = sig[:, col]
        if not np.isfinite(series).any():
            continue
        seg = series[starts[:, None] + offsets]
        seg = seg - seg.mean(axis=1, keepdims=True)
        acc += (np.abs(np.fft.fft(seg * window, n=nfft, axis=1)) ** 2).T
        contributing += 1

    freqs = np.fft.fftfreq(nfft, d=1.0 / fs)
    order = np.argsort(freqs)
    freqs = freqs[order]
    if contributing == 0:
        return np.full((nfft, n_out), np.nan), freqs, (starts + win / 2.0) / fs

    spec = acc[order] / contributing
    spec[:, blank] = np.nan
    return spec, freqs, (starts + win / 2.0) / fs
