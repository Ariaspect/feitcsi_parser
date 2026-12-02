"""Tests for backend.phase — unwrapping the CSI-ratio phase along time."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from backend.batch import decode_frames
from backend.index import FrameIndex
from backend.phase import unwrap_time

CAPTURE = Path(__file__).resolve().parent.parent / "captures" / "capture.dat"


# ----------------------------------------------------------------------- #
#  Time-axis unwrapping                                                   #
# ----------------------------------------------------------------------- #


def test_time_unwrap_recovers_a_continuous_ramp():
    """A channel turning steadily must come back as a straight line."""
    t = np.arange(60) * 0.1
    true_phase = np.linspace(0, 24, 60)  # spans ~4 turns, wraps repeatedly
    wrapped = np.angle(np.exp(1j * true_phase))[:, None] * np.ones((1, 8))

    out = unwrap_time(wrapped, t)
    # Anchored at the segment start, so compare against the ramp less its own
    # first value.
    assert np.allclose(out[:, 0], true_phase - true_phase[0], atol=1e-4)


def test_time_unwrap_restarts_after_a_gap():
    """Nothing may carry across a dropout."""
    t = np.arange(60) * 0.1
    t[30:] += 100.0  # a 100 s hole
    true_phase = np.linspace(0, 24, 60)
    wrapped = np.angle(np.exp(1j * true_phase))[:, None] * np.ones((1, 4))

    out = unwrap_time(wrapped, t)
    assert np.allclose(out[0], 0.0, atol=1e-6), "first segment anchored at 0"
    assert np.allclose(out[30], 0.0, atol=1e-6), "second segment re-anchored at 0"
    assert out[29, 0] > 10.0, "first segment still accumulated before the gap"


def test_time_unwrap_is_per_subcarrier():
    """Each subcarrier accumulates independently."""
    t = np.arange(40) * 0.1
    ramps = np.outer(np.linspace(0, 12, 40), np.array([1.0, -1.0, 0.5]))
    wrapped = np.angle(np.exp(1j * ramps))

    out = unwrap_time(wrapped, t)
    assert out[-1, 0] > 10 and out[-1, 1] < -10 and 4 < out[-1, 2] < 8


def test_time_unwrap_leaves_the_wrapped_range():
    """Accumulated phase is not an angle any more."""
    t = np.arange(50) * 0.1
    wrapped = np.angle(np.exp(1j * np.linspace(0, 30, 50)))[:, None]
    out = unwrap_time(wrapped, t)
    assert out.max() > np.pi


def test_time_unwrap_preserves_nan_and_does_not_poison():
    """One missing frame must not NaN every frame after it."""
    t = np.arange(40) * 0.1
    wrapped = np.angle(np.exp(1j * np.linspace(0, 12, 40)))[:, None] * np.ones((1, 3))
    wrapped[15, 1] = np.nan

    out = unwrap_time(wrapped, t)
    assert np.isnan(out[15, 1])
    assert np.isfinite(out[16:, 1]).all()


def test_time_unwrap_handles_empty_and_single_frame():
    assert unwrap_time(np.empty((0, 8)), np.empty(0)).shape == (0, 8)
    out = unwrap_time(np.zeros((1, 8)), np.zeros(1))
    assert out.shape == (1, 8) and np.allclose(out, 0.0)


@pytest.mark.skipif(not CAPTURE.is_file(), reason="captures/capture.dat not present")
def test_time_unwrap_on_corrected_ratio_stays_continuous():
    """On real frames the unwrapped trace must have no 2*pi cliffs."""
    from backend.ratio import correct_ratio_phase

    idx = FrameIndex(CAPTURE)
    macs = np.array(idx.source_macs)
    mac = max(set(macs.tolist()), key=lambda m: (macs == m).sum())
    sel = np.flatnonzero((macs == mac) & (idx.num_rx_arr >= 2))
    if len(sel) < 100:
        pytest.skip("not enough 2-rx frames from one transmitter")

    _, _, _, rp = decode_frames(CAPTURE, idx, sel)
    out = unwrap_time(correct_ratio_phase(rp), idx.times[sel])

    steps = np.abs(np.diff(out, axis=0))
    finite = steps[np.isfinite(steps)]
    # Within a segment nothing may jump by a full turn.
    assert np.percentile(finite, 99.9) < 2 * np.pi
