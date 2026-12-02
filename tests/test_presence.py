"""Tests for backend.presence: the complex-ratio operations the FarSense sweep, the final model's fast series and the
Doppler tiles share."""

from __future__ import annotations

import numpy as np
import pytest

from backend.presence import autocorr_columns, complex_ratio, fractional_motion

FS = 10.0
BREATH_HZ = 0.25          # 15 rpm, mid-band
DURATION_S = 120.0


def _synthetic_ratio(
    breath_hz: float | None,
    *,
    noise: float = 0.002,
    depth: float = 0.02,
    n_sc: int = 8,
    duration_s: float = DURATION_S,
    fs: float = FS,
    seed: int = 0,
) -> np.ndarray:
    """A complex CSI ratio with an optional chest modulation.

    Each subcarrier gets its own static term and its own fixed complex
    direction for the perturbation, which is what a real chest produces: one
    physical motion seen through different multipath geometry per subcarrier.
    Collinear per subcarrier, incoherent across them until the modulation is
    switched on.
    """
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * fs))
    t = np.arange(n) / fs

    static = 1.0 + 0.2 * rng.standard_normal(n_sc) + 0.2j * rng.standard_normal(n_sc)
    direction = np.exp(1j * rng.uniform(0, 2 * np.pi, n_sc))

    ratio = np.tile(static, (n, 1))
    if breath_hz is not None:
        ratio = ratio + depth * np.sin(2 * np.pi * breath_hz * t)[:, None] * direction
    ratio = ratio + noise * (
        rng.standard_normal((n, n_sc)) + 1j * rng.standard_normal((n, n_sc))
    )
    return ratio


# --------------------------------------------------------------------------- #
#  Channel construction                                                       #
# --------------------------------------------------------------------------- #


def test_complex_ratio_inverts_the_amplitude_convention() -> None:
    """dB here is 20*log10, so the inverse is 10^(dB/20), not 10^(dB/10).

    Getting this wrong squares the magnitude ratio between the chains, which
    still looks plausible on a plot and quietly rescales every threshold.
    """
    magnitude = np.array([[0.5, 2.0]])
    phase = np.array([[0.3, -1.2]])
    out = complex_ratio(20 * np.log10(magnitude), phase)

    assert np.allclose(np.abs(out), magnitude)
    assert np.allclose(np.angle(out), phase)


def test_fractional_motion_is_scale_free() -> None:
    """The point of dividing by |r|: gain changes must not read as motion.

    A capture whose chains happen to be gained differently would otherwise
    need its own motion threshold.
    """
    ratio = _synthetic_ratio(BREATH_HZ)
    assert np.allclose(fractional_motion(ratio), fractional_motion(ratio * 37.0))


def test_dead_subcarriers_do_not_flatten_the_motion_trace() -> None:
    """The failure this caught on a real capture, pinned.

    Every capture carries subcarriers that never hold a ratio -- DC, guard
    band, dropped pilots; 11 of 256 on MediaTek. A plain mean across
    subcarriers returns NaN for a frame if even one is missing, so the whole
    trace goes NaN and a downstream nan_to_num renders it as a flat zero.
    Measured on captures/20260821_170002.bin that read 0.0000 at every
    percentile: the most confident possible claim that nothing is moving,
    from 11 dead bins.
    """
    ratio = _synthetic_ratio(BREATH_HZ)
    reference = fractional_motion(ratio)

    ratio[:, 3] = np.nan                      # a structural null
    with_null = fractional_motion(ratio)

    assert np.isfinite(with_null).all(), "a dead subcarrier must not blank the trace"
    assert with_null.max() > 0.0, "and must not flatten it to zero"
    assert np.allclose(with_null, reference, rtol=0.5)


# --------------------------------------------------------------------------- #
#  Autocorrelation                                                            #
# --------------------------------------------------------------------------- #


def test_autocorrelation_is_normalised_and_finds_the_period() -> None:
    n = 1024
    t = np.arange(n) / FS
    sig = np.sin(2 * np.pi * BREATH_HZ * t)[:, None]

    ac = autocorr_columns(sig)

    assert ac[0, 0] == pytest.approx(1.0)
    period_lag = int(round(FS / BREATH_HZ))
    # Search a neighbourhood, not the global max: lag 0 is always the maximum.
    near = ac[period_lag - 3 : period_lag + 4, 0]
    assert int(np.argmax(near)) == 3
    assert near[3] > 0.8


def test_complex_autocorrelation_keeps_the_signature() -> None:
    """A collinear perturbation's periodicity survives taking the real part."""
    n = 1024
    t = np.arange(n) / FS
    direction = np.exp(1j * 1.1)
    sig = (np.sin(2 * np.pi * BREATH_HZ * t) * direction)[:, None]

    ac = autocorr_columns(sig)
    period_lag = int(round(FS / BREATH_HZ))

    assert ac[0, 0] == pytest.approx(1.0)
    assert ac[period_lag, 0] > 0.8
