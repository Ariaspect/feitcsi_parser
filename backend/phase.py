"""Phase along time: ``unwrap_time``, the Live view's time-unwrapped CSI-ratio phase panel and the real-valued Doppler
input (``backend.tiles``).

The decoded metrics from ``backend.batch`` / ``backend.mtk`` come out of ``np.angle``, so every value is wrapped into
(-pi, pi]. Unwrapping along the frame axis turns each subcarrier's sawtooth into the continuous phase accumulated over
time -- meaningful only on the CSI ratio, whose per-packet offset the two chains share and the division cancels. It must
run on a full ``(n_frames, num_subcarriers)`` block before tile column aggregation, never after: aggregation drops
frames, and a phase sequence with holes in it cannot be unwrapped.
"""

from __future__ import annotations

import numpy as np

__all__ = ["unwrap_time"]

# A gap longer than this multiple of the median inter-frame interval ends a
# segment. Unwrapping accumulates, so a single misjudged step shifts every
# later frame by 2*pi permanently; segmenting keeps such an error inside one
# stretch instead of letting it run to the end of the capture. On the hourly
# captures (median interval ~100 ms) this puts the threshold near 1 s, which
# only the genuine dropouts exceed.
TIME_GAP_FACTOR = 10.0


def unwrap_time(phase: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Unwrap along the *frame* axis, restarting at each capture gap.

    *phase* is ``(n_frames, num_subcarriers)`` wrapped phase in capture order;
    *times* holds the matching frame timestamps in seconds. Returns float32 of
    the same shape.

    This is the view that shows motion: each subcarrier's trace becomes the
    continuous phase accumulated over time rather than a sawtooth folded into
    (-pi, pi]. It is only meaningful on input whose per-packet offset has
    already been cancelled — the CSI ratio, and only after swap/rotation
    correction. On raw phase, where consecutive frames differ by ~1.6 rad at
    random, the result is noise dressed up as a trajectory.

    Two properties follow from unwrapping being cumulative:

    * **Segments restart.** A gap wider than ``TIME_GAP_FACTOR`` times the
      median interval breaks the sequence. Nothing carries across a dropout,
      because the phase may have turned any number of times while nothing was
      being received, and guessing would be fabrication.
    * **Each segment is anchored at its own start**, with its first frame
      subtracted, so the value plotted is phase change *since the segment
      began*. Segments are therefore not comparable with one another in
      absolute terms — only the motion within one means anything. Leaving the
      arbitrary wrapped value of each segment's first frame in place would
      add a meaningless step between segments.
    """
    n = len(phase)
    if n == 0:
        return np.asarray(phase, dtype=np.float32).copy()

    out = np.asarray(phase, dtype=np.float64).copy()
    bad = ~np.isfinite(out)
    times = np.asarray(times, dtype=np.float64)

    dt = np.diff(times)
    positive = dt[dt > 0]
    if positive.size:
        limit = TIME_GAP_FACTOR * float(np.median(positive))
        breaks = np.flatnonzero(dt > limit) + 1
    else:
        breaks = np.empty(0, dtype=np.int64)

    bounds = np.concatenate([[0], breaks, [n]]).astype(np.int64)

    for s, e in zip(bounds[:-1], bounds[1:]):
        if e - s < 1:
            continue
        seg = out[s:e]
        seg_bad = bad[s:e]

        if seg_bad.any():
            # Bridge holes down each subcarrier's column so one missing frame
            # cannot poison every frame after it.
            idx = np.arange(e - s)
            for c in np.flatnonzero(seg_bad.any(axis=0)):
                good = ~seg_bad[:, c]
                if not good.any():
                    continue
                seg[:, c] = np.interp(idx, idx[good], seg[good, c])

        seg = np.unwrap(seg, axis=0)
        seg -= seg[0]
        out[s:e] = seg

    out[bad] = np.nan
    return out.astype(np.float32)
