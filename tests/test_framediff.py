"""Tests for backend.framediff -- the uniform frame set every model input is computed on: one transmitter, one MIMO
mode, one bandwidth."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from backend import framediff
from backend.tiles import get_index
from tests.test_mtk import band, group_records, write


def _mixed_capture(tmp_path: Path) -> Path:
    """One room, three frame shapes, as a real capture has.

    100 s at 20 Hz of the wanted set -- the dominant MAC at both tpi slots --
    with every 20th frame carrying only one slot. A step between those two
    shapes is a different measurement, not a quieter room.
    """
    tpi0 = band(seed=1)
    tpi1 = band(seed=2)
    rng = np.random.default_rng(5)
    blob = []
    for g in range(2000):
        mod = 1.0 + 0.01 * rng.standard_normal()
        cells = {(0, 0): tpi0 * mod}
        if g % 20:                     # every 20th frame has no second slot
            cells[(1, 0)] = tpi1
        blob.append(group_records(g, cells, ts=1000 + 50 * g))
    return write(tmp_path, b"".join(blob), "mixed.bin")


def test_the_frame_set_is_made_uniform(tmp_path: Path) -> None:
    """One transmitter, one MIMO mode, one width -- and it says which."""
    index = get_index(_mixed_capture(tmp_path))
    out = framediff._uniform_selection(index, None, None)

    assert out["mimo"] == list(framediff.STRICT_MIMO)
    assert out["source_mac"] == index.dominant_peer()
    assert int((~out["mask"]).sum()) == 100       # every 20th of 2000
    assert int(out["mask"].sum()) == 1900
    assert "2x1" in out["note"]


def test_an_explicit_filter_is_honoured_over_the_default(tmp_path: Path) -> None:
    """The reader asking for one mode outranks the module's own choice."""
    out = framediff._uniform_selection(get_index(_mixed_capture(tmp_path)), (1, 1), None)
    assert out["mimo"] == [1, 1]
    assert int(out["mask"].sum()) == 100          # only the single-slot frames


def test_a_capture_without_the_strict_mode_still_yields_a_uniform_set(tmp_path: Path) -> None:
    """Falls back to the capture's most common mode rather than to nothing.

    A capture recorded some other way must not come back empty just because it
    never used the mode this module prefers.
    """
    tpi0 = band(seed=3)
    blob = [group_records(g, {(0, 0): tpi0}, ts=1000 + 50 * g) for g in range(400)]
    out = framediff._uniform_selection(get_index(write(tmp_path, b"".join(blob), "onlyone.bin")), None, None)
    assert out["mimo"] == [1, 1]
    assert int(out["mask"].sum()) == 400
    assert "no 2x1 frames" in out["note"]
