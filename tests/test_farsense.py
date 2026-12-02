"""Tests for backend.farsense -- the FarSense blind copy's projection, autocorrelation and first peak, which the final
model's breathing channels (pk_w, rpm) are computed with."""

from __future__ import annotations

import numpy as np
import pytest

from backend import farsense as fz

FS = 19.61          # the link's 2x1 frame rate on the September captures
N_SC = 32


def _chest(
    rpm: float,
    *,
    seconds: float = 120.0,
    depth: float = 0.03,
    noise: float = 0.03,
    fs: float = FS,
    n_sc: int = N_SC,
    blind: bool = False,
    seed: int = 0,
) -> np.ndarray:
    """A static ratio of 1 plus one chest, seen along a random axis per subcarrier.

    ``blind`` puts the chest purely along the imaginary axis of a real static
    term, where the magnitude sees only the second-order term -- the paper's
    "blind spot" for amplitude-only sensing.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * fs)) / fs
    wave = np.sin(2 * np.pi * rpm / 60.0 * t)[:, None]
    axis = (
        1j * np.ones(n_sc)
        if blind
        else np.exp(1j * rng.uniform(0, 2 * np.pi, n_sc))
    )
    sig = 1.0 + depth * wave * axis[None, :]
    return sig + noise * (
        rng.standard_normal((t.size, n_sc)) + 1j * rng.standard_normal((t.size, n_sc))
    )


# --------------------------------------------------------------------------- #
#  Projection with maximal periodicity (Sec. 5.2)                              #
# --------------------------------------------------------------------------- #


def test_bnr_of_a_pure_tone_is_n_over_fft_size() -> None:
    """The one-sided convention that reproduces Fig. 16's 0.13 weights."""
    win = 240
    t = np.arange(win) / FS
    tone = (0.0 + 1j * np.sin(2 * np.pi * 0.25 * t))[:, None]
    ext = fz.extract_patterns(tone, FS)
    assert ext["bnr"][0] == pytest.approx(win / fz.FFT_SIZE, rel=0.05)


def test_the_best_axis_is_the_axis_the_chest_moves_along() -> None:
    """A chest along the imaginary axis is found near theta = pi/2, with a
    pattern that IS the chest -- and the magnitude alone sees nothing.

    Near, not at: BNR is scale-free, so every projection of a clean arc
    scores the same and only the noise decides between neighbouring angles.
    What must hold is that the pattern is the breath and |r| is not.
    """
    sig = _chest(15.0, blind=True, noise=0.005, seconds=12.0)
    ext = fz.extract_patterns(sig, FS)
    t = np.arange(sig.shape[0]) / FS
    wave = np.sin(2 * np.pi * 0.25 * t)

    theta = ext["theta"] % np.pi
    assert np.all(np.abs(theta - np.pi / 2) < np.pi / 8)
    for k in range(sig.shape[1]):
        assert abs(np.corrcoef(ext["pattern"][:, k], wave)[0, 1]) > 0.95
    magnitude = np.abs(sig[:, 0])
    assert abs(np.corrcoef(magnitude, wave)[0, 1]) < 0.3, "the magnitude really is blind here"


def test_periodicity_beats_variance_when_choosing_the_axis() -> None:
    """Sec. 5.2.2: a max-variance rule picks the drift, BNR picks the chest.

    The real axis carries a large slow drift (all its energy below the band)
    and the imaginary axis a small breath. Variance points at the drift; BNR
    points at the breath.
    """
    win = 240
    t = np.arange(win) / FS
    drift = 0.5 * (t / t[-1] - 0.5)                 # linear, out of band
    breath = 0.02 * np.sin(2 * np.pi * 0.3 * t)
    sig = (drift + 1j * breath)[:, None]
    ext = fz.extract_patterns(sig, FS)

    theta = ext["theta"][0] % np.pi
    assert abs(theta - np.pi / 2) < np.pi / 25
    # ...and the axis of maximal variance really is the other one.
    x, y = sig.real[:, 0], sig.imag[:, 0]
    assert np.var(x) > 10 * np.var(y)


def test_dead_subcarriers_score_zero_and_stay_nan() -> None:
    sig = _chest(15.0, seconds=12.0)
    sig[:, 3] = np.nan
    ext = fz.extract_patterns(sig, FS)
    assert ext["bnr"][3] == 0.0
    assert np.isnan(ext["pattern"][:, 3]).all()
    assert np.isfinite(ext["pattern"][:, 0]).all()


# --------------------------------------------------------------------------- #
#  Rate by autocorrelation (Sec. 6.4)                                          #
# --------------------------------------------------------------------------- #


def test_subcarriers_below_seven_tenths_of_the_best_are_excluded() -> None:
    pattern = np.random.default_rng(1).standard_normal((240, 5))
    bnr = np.array([0.10, 0.08, 0.06, 0.01, 0.0])
    _, selected = fz.combine_autocorrelations(pattern, bnr)
    assert selected.tolist() == [True, True, False, False, False]


def test_the_combined_autocorrelation_is_the_weighted_sum_of_eq_11() -> None:
    rng = np.random.default_rng(2)
    pattern = rng.standard_normal((240, 3))
    bnr = np.array([0.10, 0.09, 0.08])
    r_msc, selected = fz.combine_autocorrelations(pattern, bnr)
    assert selected.all()
    assert r_msc[0] == pytest.approx(bnr.sum())


def test_first_peak_is_the_first_local_maximum_in_band_not_the_largest() -> None:
    """Two peaks in band: the paper reads the first one."""
    lags = np.arange(240)
    r = 0.4 * np.cos(2 * np.pi * lags / 50) + 0.6 * np.cos(2 * np.pi * lags / 100)
    pk = fz.first_peak(r, FS)
    # Lag 50 is the first local maximum (23.5 rpm at 19.61 Hz); lag 100 is higher.
    assert pk["lag"] == 50
    assert r[100] > r[50]


def test_no_peak_in_band_reports_no_rate() -> None:
    r = np.exp(-np.arange(240) / 30.0)           # monotone: nothing periodic
    pk = fz.first_peak(r, FS)
    assert np.isnan(pk["lag"]) and np.isnan(pk["lag_refined"])


def test_the_refined_lag_undoes_the_biased_estimator_lean() -> None:
    """Eq. 10's taper leans every peak towards lag zero. The refinement
    divides the taper back out before fitting, so the read lands on the
    true period rather than a few samples short of it."""
    n = 1200
    period = 400.3
    k = np.arange(n)
    r = (1.0 - k / n) * np.cos(2 * np.pi * k / period)
    pk = fz.first_peak(r, 100.0)
    assert pk["lag"] < period - 3                       # the raw peak leans short
    assert pk["lag_refined"] == pytest.approx(period, abs=0.1)


def test_positive_only_skips_a_negative_wiggle_on_the_rising_slope() -> None:
    """A trough at the half period with a small bump on the way back up: the
    literal first local maximum is that bump (negative); the first positive
    one is the period."""
    lags = np.arange(240)
    r = np.cos(2 * np.pi * lags / 80)                 # 14.7 rpm at 19.61 Hz
    r[45] += 0.05                                     # a wiggle at lag 45, where r < 0
    literal = fz.first_peak(r, FS)
    positive = fz.first_peak(r, FS, positive_only=True)
    assert literal["lag"] == 45 and literal["height"] < 0
    assert positive["lag"] == 80 and positive["height"] > 0.9
