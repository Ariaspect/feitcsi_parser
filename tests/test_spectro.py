"""Tests for backend.spectro -- the signed Doppler spectrogram of the complex CSI ratio."""

from __future__ import annotations

import numpy as np
import pytest

from backend.spectro import coherent_gain, stft_complex

FS = 18.116
# Window and hop at this rate: about 1 s for motion, about 30 s (0.033 Hz bins) for breathing.
MOTION_WIN, MOTION_HOP = 18, 2
BREATH_WIN, BREATH_HOP = 543, 36


def _tone(hz: float, seconds: float = 120.0, n_sc: int = 6, amp: float = 1.0,
          fs: float = FS) -> np.ndarray:
    t = np.arange(int(seconds * fs)) / fs
    return amp * np.exp(2j * np.pi * hz * t)[:, None] * np.ones((1, n_sc))


# --------------------------------------------------------------------------- #
#  Signed spectrogram                                                         #
# --------------------------------------------------------------------------- #


def test_positive_and_negative_doppler_land_on_opposite_sides() -> None:
    """The whole point of keeping the ratio complex.

    A real-valued input has a conjugate-symmetric spectrum, so approaching and
    receding motion are indistinguishable. The CSI ratio cancels CFO, which is
    what makes the sign meaningful rather than an artefact of the oscillator.
    """
    for hz in (2.0, -2.0):
        spec, freqs, _ = stft_complex(_tone(hz), FS, MOTION_WIN, MOTION_HOP)
        peak = freqs[np.argmax(np.nanmean(spec, axis=1))]
        assert np.sign(peak) == np.sign(hz), hz
        assert abs(abs(peak) - 2.0) < 1.0


def test_the_taper_reaches_a_sideband_a_rectangular_window_buries() -> None:
    """Why Blackman-Harris and not a plain window.

    A respiration sideband sits 30-40 dB under the static peak. A rectangular
    window's first sidelobe is -13 dB, so the leak from DC covers it outright.
    """
    t = np.arange(int(200 * FS)) / FS
    sig = (1.0 + 0.02 * np.exp(2j * np.pi * 0.25 * t))[:, None]

    bh, freqs, _ = stft_complex(sig, FS, BREATH_WIN, BREATH_HOP)
    rect, _, _ = stft_complex(sig, FS, BREATH_WIN, BREATH_HOP, taper="rect")

    def contrast(spec: np.ndarray) -> float:
        mean = np.nanmean(spec, axis=1)
        target = np.argmin(np.abs(freqs - 0.25))
        floor = np.median(mean[np.abs(freqs - 0.25) > 0.1])
        return float(mean[target] / floor)

    assert contrast(bh) > contrast(rect)


def test_a_bridged_dropout_blanks_its_column() -> None:
    sig = _tone(1.0, seconds=60.0)
    fabricated = np.zeros(sig.shape[0], dtype=bool)
    fabricated[500:900] = True

    spec, _, times = stft_complex(sig, FS, MOTION_WIN, MOTION_HOP, fabricated=fabricated)

    blank = np.isnan(spec).all(axis=0)
    assert blank.any()
    assert not blank[0]


# --------------------------------------------------------------------------- #
#  Coherent gain                                                              #
# --------------------------------------------------------------------------- #


def test_coherent_gain_takes_the_window_length_out_of_a_tone() -> None:
    """The normalisation a fixed Doppler colour range rests on.

    An unnormalised bin scales with the window; divided by the taper's
    coherent gain it reports the tone's own amplitude instead.
    """
    fs = 20.0
    t = np.arange(8000) / fs
    sig = np.exp(2j * np.pi * 0.4 * t)[:, None] * np.ones((1, 8))
    seen = []
    for win in (600, 400, 200, 100):
        spec, _, _ = stft_complex(sig, fs, win, win // 2, zero_pad=512)
        seen.append(float(np.sqrt(spec).max()) / coherent_gain("blackmanharris", win))
    assert all(abs(v - 1.0) < 0.02 for v in seen), seen
    # Without it the same tone spans a factor of six across those windows.
    raw = []
    for win in (600, 100):
        spec, _, _ = stft_complex(sig, fs, win, win // 2, zero_pad=512)
        raw.append(float(np.sqrt(spec).max()))
    assert raw[0] / raw[1] > 5.0


def test_coherent_gain_rejects_an_unknown_taper() -> None:
    with pytest.raises(ValueError, match="taper must be one of"):
        coherent_gain("gaussian", 64)
