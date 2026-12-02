"""The uniform frame set every model input is computed on: one transmitter (the capture's dominant peer), one MIMO
mode (``STRICT_MIMO``, both of the AP's transmit chains, when the capture has it) and one bandwidth
(``_uniform_selection``). The final model's series (``tfm_phys_fast.load_grid``), the 11-feature primitives
(``af8_env1.load_chains``) and the E2E model (``e2e_np``) read captures through it; the streaming ring
(``stream_phys.FrameRing``) applies the same rule per window.
"""

from __future__ import annotations

from typing import Any

import numpy as np


# The frame set this metric is defined on, when the caller names none.
#
# A step is only a step between two frames of the SAME SHAPE. Measured over
# three captures, 0.6-0.9 % of consecutive pairs change bandwidth, and those
# pairs read a median |d| of 0.220-0.385 against 0.012-0.044 for the 80 MHz
# ones -- 9-18x, on 57 live subcarriers instead of 245, because a narrow frame
# is centred and NaN-padded into the wide row so only the middle bins overlap.
# On 20260916_143259 EVERY such pair exceeds the entire same-width series'
# maximum. That is a bigger per-step artifact than the AGC, and unlike the AGC
# it is pure bookkeeping: those pairs are two different bandwidths, not two
# moments in one room.
#
# ``(num_rx, num_tx)`` as ``index.filter_mask`` reads them, which on a MediaTek
# capture means "both tpi slots present" -- the UI writes it "2x1". Measured on
# four captures, every (2, 1) frame is full width, while 43-51 frames per
# capture are full width at (1, 1), so the mode is the load-bearing filter and
# the width check below is the belt to its braces.
STRICT_MIMO = (2, 1)


# --------------------------------------------------------------------------- #
#  Over a capture                                                             #
# --------------------------------------------------------------------------- #


def _uniform_selection(
    index, mimo: tuple[int, int] | None, source_mac: str | None
) -> dict[str, Any]:
    """One transmitter, one MIMO mode, one bandwidth -- and say which.

    The MAC defaults to the capture's dominant peer, the same choice
    ``tiles.get_gain_table`` makes and for the same reason: a frame from
    another sender differs from its neighbours by the channel to that sender.
    The mode defaults to ``STRICT_MIMO`` when the capture has it and to its
    most common mode when it does not, so a capture recorded some other way
    still yields a uniform set rather than an empty one.
    """
    mac = source_mac or (index.dominant_peer() if hasattr(index, "dominant_peer") else None)
    note_parts = []

    mode = mimo
    if mode is None:
        base = index.filter_mask(source_mac=mac)
        if index.filter_mask(mimo=STRICT_MIMO, source_mac=mac).any():
            mode = STRICT_MIMO
        else:
            rx = np.asarray(getattr(index, "num_rx_arr", np.zeros(0)))
            tx = np.asarray(getattr(index, "num_tx_arr", np.zeros(0)))
            if rx.size and tx.size and base.any():
                pairs, counts = np.unique(
                    np.stack([rx[base], tx[base]], axis=1), axis=0, return_counts=True
                )
                mode = tuple(int(v) for v in pairs[counts.argmax()])
                note_parts.append(f"no {STRICT_MIMO[0]}x{STRICT_MIMO[1]} frames")
    mask = index.filter_mask(mimo=mode, source_mac=mac)

    # Width, as a guard rather than as the filter: every STRICT_MIMO frame
    # measured so far is full width, but a link that dropped to 20 MHz while
    # keeping both slots would sail through the mode test.
    bins = getattr(index, "_bins", None)
    narrow = np.zeros(mask.shape, dtype=bool)
    if bins is not None:
        bins = np.asarray(bins)
        if bins.shape == mask.shape:
            narrow = mask & (bins != index.num_subcarriers)
            mask = mask & ~narrow
            if narrow.any():
                note_parts.append(f"{int(narrow.sum())} narrow frames dropped")

    mode_label = "any" if mode is None else f"{mode[0]}x{mode[1]}"
    note = f"{mac or 'any MAC'}, {mode_label}, full width"
    if note_parts:
        note += " (" + "; ".join(note_parts) + ")"
    return {"mask": mask, "narrow": narrow, "source_mac": mac,
            "mimo": None if mode is None else [int(mode[0]), int(mode[1])],
            "note": note}
