"""Tests for backend.af8 -- the ratio-grid primitives the final model's channels read: the revisit curve D(tau) and the
swing period T."""

from __future__ import annotations

import numpy as np

from backend import af8


def test_the_revisit_finds_a_periodic_return_and_not_a_drift() -> None:
    """A channel that comes back every 20 s dips; one that only drifts away does not."""
    fs, n = 40.0, 2400                                        # 60 s
    t = np.arange(n) / fs
    rng = np.random.default_rng(0)
    base = 1.0 + 0.05 * rng.standard_normal((1, 31))
    swing = np.exp(1j * 3.0 * np.sin(2 * np.pi * t / 20.0))[:, None]       # head swings, period 20 s
    walk = np.exp(1j * np.cumsum(rng.standard_normal((n, 31)), axis=0) * 0.05)   # paths never retraced

    def drop(g: np.ndarray) -> float:
        """How far D(tau) falls back below its running maximum (what ``swing_period`` picks its lag by)."""
        _, D = af8.revisit_curve(g, fs)
        peak = np.maximum.accumulate(D)
        return float(np.max((peak - D) / peak))

    assert drop(base + 0.5 * swing * base) > 0.5
    assert drop(base + 0.5 * walk * base) < 0.2
    lags, D = af8.revisit_curve(base + 0.5 * swing * base, fs)
    assert lags[int(np.argmin(D))] == 20.0


def test_the_swing_period_is_found_to_the_sample() -> None:
    fs, n = 40.0, 2400
    t = np.arange(n) / fs
    rng = np.random.default_rng(1)
    base = 1.0 + 0.05 * rng.standard_normal((1, 31))
    swing = 0.5 * base * np.exp(1j * 3.0 * np.sin(2 * np.pi * t / 20.0))[:, None]
    assert af8.swing_period(base + swing, fs) == 800                          # 20 s, to the sample
