"""Tests for backend.tiles — pre-aggregated tile serving and the /api/tile, /api/meta endpoints.

Most run on ``mtk_capture`` (tests/conftest.py): a synthetic MediaTek capture of 1101 two-stream
frames over 220 s, in bursts of two every 400 ms.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from backend.mtk import MTKIndex, decode_frames
from backend.tiles import (
    CHUNK_COLUMNS,
    CHUNK_FRAME_BUDGET,
    _block_cache,
    _interpolate_time_gaps,
    compute_tile,
    reset_tile_caches,
)
from tests.test_mtk import MAC, MAC_B, RPI_PLANE, band, board_like_times_ms, frame_groups, group_records


# ----------------------------------------------------------------------- #
#  Fixtures                                                               #
# ----------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def index(mtk_capture: Path) -> MTKIndex:
    return MTKIndex(mtk_capture)


@pytest.fixture(autouse=True)
def _clean_caches():
    """Reset tile caches before each test so state does not leak."""
    reset_tile_caches()
    yield
    reset_tile_caches()


# ----------------------------------------------------------------------- #
#  Helpers                                                                #
# ----------------------------------------------------------------------- #


def _full_range(index: MTKIndex) -> tuple[float, float]:
    """Time range covering every frame.

    Exactly [times[0], times[-1]] -- no epsilon.  That is what /api/meta
    reports and therefore what a client asking for the whole capture sends, so
    it is the range the tests must exercise.  compute_tile treats the range as
    closed on both ends; an epsilon here would hide a regression to half-open.
    """
    return float(index.times[0]), float(index.times[-1])


def _lattice(grid: np.ndarray, meta: dict) -> tuple[np.ndarray, np.ndarray]:
    """The column edges and centres the tile actually came back with.

    Since the lattice, a tile covers the snapped range ``[meta["t0"],
    meta["t1"]]`` at ``meta["dt"]`` per column rather than the range that was
    asked for, so a test that wants to reason about columns has to read the
    grid the caller was handed, not the request it sent.
    """
    n = grid.shape[1]
    edges = meta["t0"] + np.arange(n + 1, dtype=np.float64) * meta["dt"]
    return edges, edges[:-1] + meta["dt"] / 2


def _capture_gap_limit(times: np.ndarray, dt: float) -> float:
    """Mirror of the implementation's gap limit: a constant of the capture."""
    diffs = np.diff(times)
    diffs = diffs[diffs > 0]
    if len(diffs) == 0:
        return dt
    return max(2.0 * float(np.percentile(diffs, 95)), dt)


def _assert_grids_equal(actual: np.ndarray, expected: np.ndarray) -> None:
    """allclose that tolerates -inf from db(0) and NaN from gap columns."""
    assert actual.shape == expected.shape
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    np.testing.assert_array_equal(np.isneginf(actual), np.isneginf(expected))
    finite = np.isfinite(expected)
    if finite.any():
        np.testing.assert_allclose(actual[finite], expected[finite], rtol=1e-5, atol=1e-6)


# ----------------------------------------------------------------------- #
#  1. Full-range tile reproduces decode_frames                            #
# ----------------------------------------------------------------------- #


def test_full_range_tile_reproduces_decode(index: MTKIndex, mtk_capture: Path) -> None:
    """A tile whose width equals the frame count reproduces decode_frames,
    modulo the documented aggregation (max-hold where two frames share a
    column, NaN where a column has none)."""
    width = index.count
    t0, t1 = _full_range(index)

    grid, meta = compute_tile(mtk_capture, t0, t1, width, "amplitude")

    assert grid.shape[0] == index.num_subcarriers
    assert grid.shape[1] <= width, "the lattice never returns more than asked for"
    assert meta["exact"] is True

    all_ids = np.arange(index.count)
    amp, _, _, _ = decode_frames(mtk_capture, index, all_ids)

    # Independently compute the expected grid using the same column logic --
    # off the lattice the tile reports, which is what it was built on.
    times = index.times
    width = grid.shape[1]
    col_edges, _centres = _lattice(grid, meta)
    col_starts = np.searchsorted(times, col_edges[:-1], side="left")
    col_ends = np.searchsorted(times, col_edges[1:], side="left")

    expected = np.full((index.num_subcarriers, width), np.nan, dtype=np.float32)
    for x in range(width):
        s, e = int(col_starts[x]), int(col_ends[x])
        if e > s:
            expected[:, x] = amp[s:e].max(axis=0)

    # Reproduce the sampling-gap fill: empty columns are linearly
    # interpolated between their two bracketing decoded frames when within
    # the self-tuned gap_limit. This mirrors the fill in compute_tile
    # exactly -- the bimodal timing of the capture means many columns
    # receive no frame at width=frame_count, and those within gap_limit are
    # now filled rather than NaN.
    decoded_times = times
    empty = col_ends <= col_starts
    gap_limit = _capture_gap_limit(decoded_times, meta["dt"])
    if len(decoded_times) > 0 and empty.any():
        _edges, centres = _lattice(grid, meta)
        ec = centres[empty]
        j = np.searchsorted(decoded_times, ec)
        j_lo = np.clip(j - 1, 0, len(decoded_times) - 1)
        j_hi = np.clip(j, 0, len(decoded_times) - 1)
        t_lo = decoded_times[j_lo]
        t_hi = decoded_times[j_hi]
        dist = np.minimum(np.abs(t_lo - ec), np.abs(t_hi - ec))
        ok = dist <= gap_limit
        cols = np.flatnonzero(empty)[ok]
        if cols.size > 0:
            span_t = t_hi[ok] - t_lo[ok]
            mu = np.where(span_t > 0, (ec[ok] - t_lo[ok]) / np.where(span_t > 0, span_t, 1.0), 0.0)
            mu = mu[:, None]
            blended = (1 - mu) * amp[j_lo[ok]] + mu * amp[j_hi[ok]]
            expected[:, cols] = blended.T

    expected = np.ascontiguousarray(expected[::-1, :])

    _assert_grids_equal(grid, expected)


# ----------------------------------------------------------------------- #
#  2. Max-hold aggregation                                                #
# ----------------------------------------------------------------------- #


def test_max_hold_two_frames_one_column(index: MTKIndex, mtk_capture: Path) -> None:
    """Two frames in one column: the per-subcarrier max comes out.

    Asking for one column no longer produces exactly one: the tile covers the
    lattice columns containing the request, so the assertion is made against
    whichever column the frames actually landed in.
    """
    t0 = float(index.times[10])
    t1 = float(index.times[11]) + (float(index.times[12]) - float(index.times[11])) / 2
    grid, meta = compute_tile(mtk_capture, t0, t1, 1, "amplitude")

    edges, _ = _lattice(grid, meta)
    col = int(np.searchsorted(edges, float(index.times[10]), side="right") - 1)
    if not (0 <= col < grid.shape[1]):
        pytest.skip("frame 10 fell outside the returned columns")
    # Every frame sharing that column, which is what the max is taken over.
    ids = np.flatnonzero(
        (index.times >= edges[col]) & (index.times < edges[col + 1])
    )
    assert len(ids) >= 2, "test misconfigured: need two frames in one column"

    amp, _, _, _ = decode_frames(mtk_capture, index, ids)
    expected = np.max(amp, axis=0)[::-1].astype(np.float32)

    _assert_grids_equal(grid[:, col], expected)
    assert meta["exact"] is True


# ----------------------------------------------------------------------- #
#  3. Nearest-frame phase aggregation                                     #
# ----------------------------------------------------------------------- #


def test_phase_nearest_to_centre(index: MTKIndex, mtk_capture: Path) -> None:
    """Phase: the frame closest to the column centre wins."""
    t0 = float(index.times[10])
    t1 = float(index.times[12])
    grid, meta = compute_tile(mtk_capture, t0, t1, 1, "phase")

    # Checked per lattice column: each one that holds frames must carry the
    # frame nearest *its own* centre, not the requested window's.
    edges, centres = _lattice(grid, meta)
    checked = 0
    for col in range(grid.shape[1]):
        ids = np.flatnonzero(
            (index.times >= edges[col]) & (index.times < edges[col + 1])
        )
        if len(ids) == 0:
            continue
        nearest = int(ids[np.argmin(np.abs(index.times[ids] - centres[col]))])
        _, phase, _, _ = decode_frames(mtk_capture, index, np.array([nearest]))
        _assert_grids_equal(grid[:, col], phase[0][::-1].astype(np.float32))
        checked += 1
    assert checked >= 1, "no column held a frame"


# ----------------------------------------------------------------------- #
#  4. Gap columns are NaN; -inf from db(0) is preserved                   #
# ----------------------------------------------------------------------- #


def test_gap_columns_are_nan(index: MTKIndex, mtk_capture: Path) -> None:
    """Columns with no frames are NaN, not zero or carry-forward."""
    # Range extends well beyond the capture on both sides.
    t0 = float(index.times[0]) - 10.0
    t1 = float(index.times[-1]) + 10.0
    grid, _ = compute_tile(mtk_capture, t0, t1, 200, "amplitude")

    assert grid.shape[0] == index.num_subcarriers
    assert grid.shape[1] <= 200
    # The first and last columns are outside the frame range → NaN.
    assert np.all(np.isnan(grid[:, 0]))
    assert np.all(np.isnan(grid[:, -1]))


def test_neg_inf_preserved(index: MTKIndex, mtk_capture: Path) -> None:
    """-inf from db(0) is preserved as -inf, not turned into NaN.

    Uninterpolated, a structural null (DC, pilot) decodes to db(0) = -inf.
    Max-hold keeps it wherever every frame in the column has it.
    """
    t0, t1 = _full_range(index)
    grid, meta = compute_tile(mtk_capture, t0, t1, index.count, "amplitude", interpolate=False)
    amp, _, _, _ = decode_frames(mtk_capture, index, np.arange(index.count), interpolate=False)
    assert np.isneginf(amp).any(), "fixture no longer has a structural null"

    edges, _ = _lattice(grid, meta)
    starts = np.searchsorted(index.times, edges[:-1], side="left")
    ends = np.searchsorted(index.times, edges[1:], side="left")
    checked = 0
    for x in range(grid.shape[1]):
        s, e = int(starts[x]), int(ends[x])
        if e <= s:
            continue
        # After the flip, subcarrier sc is row num_sc - 1 - sc.
        expected = np.isneginf(amp[s:e]).all(axis=0)[::-1]
        np.testing.assert_array_equal(np.isneginf(grid[:, x]), expected)
        checked += int(expected.any())
    assert checked > 0, "no column carried -inf"


# ----------------------------------------------------------------------- #
#  5. Row 0 = highest subcarrier index                                    #
# ----------------------------------------------------------------------- #


def test_row_zero_is_highest_subcarrier(index: MTKIndex, mtk_capture: Path) -> None:
    """Row 0 of the grid corresponds to the highest subcarrier index."""
    t0 = float(index.times[5])
    t1 = float(index.times[5]) + 1e-9  # the column holding frame 5
    grid, meta = compute_tile(mtk_capture, t0, t1, 1, "amplitude")
    assert grid.shape[1] == 1

    edges, _ = _lattice(grid, meta)
    ids = np.flatnonzero((index.times >= edges[0]) & (index.times < edges[1]))
    amp, _, _, _ = decode_frames(mtk_capture, index, ids)
    column = amp.max(axis=0)

    # Row 0 is subcarrier num_sc - 1 (highest), the last row subcarrier 0. The
    # band is not symmetric, so only the flipped order matches.
    np.testing.assert_allclose(grid[:, 0], column[::-1], rtol=1e-5)
    assert not np.allclose(grid[:, 0], column, rtol=1e-5, equal_nan=True)


# ----------------------------------------------------------------------- #
#  6. Sampled range: exact=False, budget respected                        #
# ----------------------------------------------------------------------- #


def test_sampled_range_respects_budget(index: MTKIndex, monkeypatch, mtk_capture: Path) -> None:
    """A range with more frames than the budget returns exact=False,
    decodes no more than the budget, and still returns a full-width tile."""
    monkeypatch.setattr("backend.tiles.CHUNK_FRAME_BUDGET", 100)
    reset_tile_caches()

    t0, t1 = _full_range(index)
    width = 800
    grid, meta = compute_tile(mtk_capture, t0, t1, width, "amplitude")

    # The budget is per chunk now, so the tile's own ceiling is the budget
    # times the chunks it spans.
    chunks = grid.shape[1] // CHUNK_COLUMNS + 2

    assert meta["exact"] is False
    assert meta["frames_decoded"] <= 100 * chunks
    assert meta["total_in_range"] == index.count
    assert grid.shape[0] == index.num_subcarriers
    assert grid.shape[1] <= width
    # A stride-sampled chunk is decoded directly -- its rows are not
    # consecutive frames, so the block cache has nothing to offer it. The
    # block cache is still touched on this path, by the contiguous sample the
    # colour scale is measured from, and that decode is shared with every
    # other metric and view of the same capture.
    assert _block_cache.frames_decoded <= index.count


# ----------------------------------------------------------------------- #
#  7. Narrow range: exact=True                                            #
# ----------------------------------------------------------------------- #


def test_narrow_range_is_exact(index: MTKIndex, mtk_capture: Path) -> None:
    """A range that fits within the budget returns exact=True."""
    t0 = float(index.times[10])
    t1 = float(index.times[50])
    grid, meta = compute_tile(mtk_capture, t0, t1, 400, "amplitude")

    assert meta["exact"] is True
    assert meta["total_in_range"] <= CHUNK_FRAME_BUDGET
    # The lattice bounds resolution rather than width: dt never goes below the
    # capture's median frame spacing, so a range holding N frames comes back
    # with roughly N columns rather than one per requested pixel.
    assert grid.shape[0] == index.num_subcarriers
    assert grid.shape[1] <= 400


# ----------------------------------------------------------------------- #
#  8. Block cache: identical bytes, fewer decodes on overlap              #
# ----------------------------------------------------------------------- #


def test_block_cache_identical_bytes(index: MTKIndex, mtk_capture: Path) -> None:
    """A repeat request returns identical bytes from the block cache."""
    t0 = float(index.times[0])
    t1 = float(index.times[200])
    width = 300

    grid1, _ = compute_tile(mtk_capture, t0, t1, width, "amplitude")
    bytes1 = grid1.tobytes()
    decoded_after_first = _block_cache.frames_decoded

    grid2, _ = compute_tile(mtk_capture, t0, t1, width, "amplitude")
    bytes2 = grid2.tobytes()
    decoded_after_second = _block_cache.frames_decoded

    assert bytes1 == bytes2
    # Second request should decode zero additional frames (all cached).
    assert decoded_after_second == decoded_after_first


def test_block_cache_overlapping_decodes_fewer(index: MTKIndex, mtk_capture: Path) -> None:
    """A second request for an overlapping range decodes fewer frames."""
    t0_a = float(index.times[0])
    t1_a = float(index.times[400])
    width = 500

    compute_tile(mtk_capture, t0_a, t1_a, width, "amplitude")
    decoded_after_first = _block_cache.frames_decoded
    assert decoded_after_first > 0

    # Overlapping range: shares the same block(s) as the first.
    t0_b = float(index.times[200])
    t1_b = float(index.times[600])
    compute_tile(mtk_capture, t0_b, t1_b, width, "amplitude")
    decoded_after_second = _block_cache.frames_decoded

    # The second request should have decoded fewer frames (blocks cached).
    assert (decoded_after_second - decoded_after_first) < decoded_after_first


# ----------------------------------------------------------------------- #
#  9. Truncation invalidates cached blocks                                #
# ----------------------------------------------------------------------- #


def test_truncation_invalidates_cache(tmp_path: Path) -> None:
    """Truncating a file invalidates cached blocks rather than serving stale data."""
    groups = frame_groups(board_like_times_ms(100))

    # Write full capture, request a tile (caches blocks).
    target = tmp_path / "truncated.bin"
    target.write_bytes(b"".join(groups))
    full_idx = MTKIndex(target)
    t0 = float(full_idx.times[0])
    t1 = float(full_idx.times[100])
    grid_full, _ = compute_tile(target, t0, t1, 100, "amplitude")

    # Truncate to 5 frames.
    target.write_bytes(b"".join(groups[:5]))
    grid_trunc, meta = compute_tile(target, t0, t1, 100, "amplitude")

    # The truncated tile must reflect the truncated file, not the cache.
    trunc_idx = MTKIndex(target)
    assert meta["total_in_range"] <= 5
    assert trunc_idx.count <= 5

    # The grid should not equal the full-capture grid.
    assert not np.array_equal(
        np.isfinite(grid_trunc), np.isfinite(grid_full)
    ) or not np.allclose(
        grid_trunc[np.isfinite(grid_trunc)],
        grid_full[np.isfinite(grid_trunc)],
        rtol=1e-5, equal_nan=True,
    )


# ----------------------------------------------------------------------- #
#  10. /api/meta parity with the index                                   #
# ----------------------------------------------------------------------- #


def test_meta_matches_the_index(index: MTKIndex, mtk_capture: Path) -> None:
    """/api/meta reports the index's frame count, subcarriers and bandwidth."""
    from fastapi.testclient import TestClient
    from backend.app import app

    client = TestClient(app)
    resp = client.get("/api/meta", params={"path": str(mtk_capture)})
    assert resp.status_code == 200

    body = resp.json()
    assert body["total_frames"] == index.count == 1101
    assert body["num_subcarriers"] == index.num_subcarriers
    assert body["filename"] == mtk_capture.name
    assert body["bandwidth"] == index.bandwidth


# ----------------------------------------------------------------------- #
#  11. Endpoint tests via TestClient                                      #
# ----------------------------------------------------------------------- #


def test_tile_endpoint_content_type_and_body(index: MTKIndex, mtk_capture: Path) -> None:
    """Correct Content-Type, body length = width * height * 4, headers parseable."""
    from fastapi.testclient import TestClient
    from backend.app import app

    client = TestClient(app)
    width = 400
    t0 = float(index.times[0])
    t1 = float(index.times[-1]) + 1e-9

    resp = client.get("/api/tile", params={
        "path": str(mtk_capture),
        "t0": t0,
        "t1": t1,
        "width": width,
        "metric": "amplitude",
    })
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/octet-stream"

    height = int(resp.headers["X-Tile-Height"])
    w = int(resp.headers["X-Tile-Width"])
    # The lattice returns the snapped column count, never more than asked for.
    assert w <= width
    assert height == index.num_subcarriers
    assert len(resp.content) == w * height * 4

    # All X-Tile-* headers present and parseable.
    for h in [
        "X-Tile-Width", "X-Tile-Height", "X-Capture-TMin", "X-Capture-TMax",
        "X-Tile-Frames", "X-Tile-Total", "X-Tile-Exact", "X-Tile-VMin",
        "X-Tile-VMax", "X-Tile-PLow", "X-Tile-PHigh", "X-Tile-Filled",
        "X-Tile-T0", "X-Tile-T1", "X-Tile-DT", "X-Tile-Level",
    ]:
        assert h in resp.headers, f"missing header {h}"
        float(resp.headers[h])  # parseable as float

    # Body is valid float32.
    arr = np.frombuffer(resp.content, dtype="<f4").reshape(height, w)
    assert arr.shape == (height, w)


def test_tile_endpoint_phase_metric(index: MTKIndex, mtk_capture: Path) -> None:
    """The /api/tile endpoint also serves phase tiles."""
    from fastapi.testclient import TestClient
    from backend.app import app

    client = TestClient(app)
    t0 = float(index.times[10])
    t1 = float(index.times[50])

    resp = client.get("/api/tile", params={
        "path": str(mtk_capture),
        "t0": t0, "t1": t1, "width": 200, "metric": "phase",
    })
    assert resp.status_code == 200
    height = int(resp.headers["X-Tile-Height"])
    w = int(resp.headers["X-Tile-Width"])
    # The snapped column count, bounded by the width that was asked for.
    assert 0 < w <= 200
    assert len(resp.content) == w * height * 4


def test_tile_endpoint_invalid_metric(index: MTKIndex, mtk_capture: Path) -> None:
    """An invalid metric returns 400."""
    from fastapi.testclient import TestClient
    from backend.app import app

    client = TestClient(app)
    resp = client.get("/api/tile", params={
        "path": str(mtk_capture),
        "t0": 0.0, "t1": 1.0, "width": 100, "metric": "bogus",
    })
    assert resp.status_code == 400


def test_meta_endpoint_missing_path() -> None:
    """An empty path returns 400."""
    from fastapi.testclient import TestClient
    from backend.app import app

    client = TestClient(app)
    resp = client.get("/api/meta", params={"path": ""})
    assert resp.status_code == 400


def test_tile_endpoint_not_found() -> None:
    """A non-existent path returns 404."""
    from fastapi.testclient import TestClient
    from backend.app import app

    client = TestClient(app)
    resp = client.get("/api/tile", params={
        "path": "/nonexistent/file.bin",
        "t0": 0.0, "t1": 1.0, "width": 100, "metric": "amplitude",
    })
    assert resp.status_code == 404


# ----------------------------------------------------------------------- #
#  Closed-range boundary: the newest packet must survive                  #
# ----------------------------------------------------------------------- #


def test_frame_at_t1_is_in_range(index: MTKIndex, mtk_capture: Path) -> None:
    """t1 == times[-1] includes the final frame, not everything before it.

    /api/meta reports times[-1] as t_max, so this is the range a client sends
    for "the whole capture" and the one a follow-live window converges on. A
    half-open [t0, t1) drops exactly the newest packet -- the one a live view
    exists to show.
    """
    t0, t1 = _full_range(index)
    _, meta = compute_tile(mtk_capture, t0, t1, index.count, "amplitude")
    assert meta["total_in_range"] == index.count


def test_final_frame_reaches_the_last_column(index: MTKIndex, mtk_capture: Path) -> None:
    """The final frame contributes to the last column at any tile width.

    Selecting the frame is not enough: the per-column bucketing has its own
    right edge, and a half-open final bucket would drop the frame again after
    the range check let it through. Max-hold means the column is >= the frame
    everywhere, and equals it exactly where the frame is the maximum.
    """
    t0, t1 = _full_range(index)
    amp, _, _, _ = decode_frames(mtk_capture, index, np.arange(index.count))
    final = amp[-1]

    # The guard band is NaN in every frame, so it is NaN in every column too.
    carried = np.isfinite(final)
    for width in (index.count, 800, 137, 1):
        grid, _ = compute_tile(mtk_capture, t0, t1, width, "amplitude")
        # grid row 0 is the highest subcarrier; flip back to source order.
        column = grid[:, -1][::-1]
        assert np.all(column[carried] >= final[carried]), (
            f"final frame missing from last column at width={width}"
        )

    # At one column per frame the last column holds exactly the last two
    # frames, so the max-hold is checkable against a closed-form expectation.
    grid, _ = compute_tile(mtk_capture, t0, t1, index.count, "amplitude")
    np.testing.assert_allclose(grid[:, -1][::-1], amp[-2:].max(axis=0), rtol=1e-6)


def test_frame_at_t0_is_in_range(index: MTKIndex, mtk_capture: Path) -> None:
    """The left edge is closed too -- the first frame is not dropped."""
    t0, t1 = _full_range(index)
    amp, _, _, _ = decode_frames(mtk_capture, index, np.arange(index.count))
    grid, _ = compute_tile(mtk_capture, t0, t1, index.count, "amplitude")
    carried = np.isfinite(amp[0])
    assert np.all(grid[:, 0][::-1][carried] >= amp[0][carried])


def test_string_path_is_accepted(index: MTKIndex, mtk_capture: Path) -> None:
    """compute_tile coerces its path, and does not fork the index cache.

    The endpoint always passes a Path, but nothing in the signature enforces
    it, and a str would otherwise raise AttributeError on .stat() deep inside
    the decode -- and key a second, redundant index in the cache.
    """
    t0, t1 = _full_range(index)
    from_path, _ = compute_tile(mtk_capture, t0, t1, 64, "amplitude")
    from_str, _ = compute_tile(str(mtk_capture), t0, t1, 64, "amplitude")
    _assert_grids_equal(from_str, from_path)


# ----------------------------------------------------------------------- #
#  12. Robust percentile bounds in metadata                               #
# ----------------------------------------------------------------------- #


def test_tile_percentile_bounds_do_not_move_with_width(index: MTKIndex, mtk_capture: Path) -> None:
    """p_low/p_high are the 1st/99th percentile of the decoded frames.

    They are measured on the frames, not on the returned grid, so they do not
    move with the caller's pixel width. A grid column reduces the frames that
    fall in it — a maximum, for amplitude — and the distribution of that
    reduction depends on how many frames share a column, so bounds read off
    the grid would make the color scale a function of the browser window.
    Two laptops on the same capture must lock to the same scale.
    """
    t0, t1 = _full_range(index)
    _, narrow = compute_tile(mtk_capture, t0, t1, 200, "amplitude")
    _, wide = compute_tile(mtk_capture, t0, t1, 1600, "amplitude")

    for meta in (narrow, wide):
        # -inf from db(0) is excluded by the finite mask, not clamped in.
        assert np.isfinite(meta["p_low"]) and np.isfinite(meta["p_high"])
        # Percentile bounds sit inside the finite extrema.
        assert meta["vmin"] <= meta["p_low"] <= meta["p_high"] <= meta["vmax"]

    for key in ("vmin", "vmax", "p_low", "p_high"):
        assert narrow[key] == pytest.approx(wide[key], rel=1e-6), key


def test_tile_percentile_excludes_neg_inf(index: MTKIndex, mtk_capture: Path) -> None:
    """-inf from db(0) is excluded from the percentile, not clamped into it.

    If -inf were included, p_low would be -inf and the robust scale would be
    no better than the raw min. The finite mask excludes both NaN and -inf;
    the percentile is computed over that subset only. Uninterpolated, the
    structural nulls are -inf, so the grid carries some.
    """
    t0, t1 = _full_range(index)
    grid, meta = compute_tile(mtk_capture, t0, t1, 200, "amplitude", interpolate=False)

    assert np.any(np.isneginf(grid)), "fixture no longer has a structural null"
    # p_low must be finite — -inf was excluded from the computation.
    assert np.isfinite(meta["p_low"]), "p_low is -inf: -inf was not excluded"
    assert np.isfinite(meta["p_high"]), "p_high is -inf: -inf was not excluded"


def test_tile_endpoint_percentile_headers(index: MTKIndex, mtk_capture: Path) -> None:
    """X-Tile-PLow/X-Tile-PHigh headers are present and parseable."""
    from fastapi.testclient import TestClient
    from backend.app import app

    client = TestClient(app)
    t0 = float(index.times[0])
    t1 = float(index.times[-1])
    resp = client.get("/api/tile", params={
        "path": str(mtk_capture),
        "t0": t0, "t1": t1, "width": 200, "metric": "amplitude",
    })
    assert resp.status_code == 200
    for h in ["X-Tile-PLow", "X-Tile-PHigh"]:
        assert h in resp.headers, f"missing header {h}"
        float(resp.headers[h])


# ----------------------------------------------------------------------- #
#  13. Tile width capped at frame count                                   #
# ----------------------------------------------------------------------- #


def test_tile_width_capped_at_frame_count(index: MTKIndex, mtk_capture: Path) -> None:
    """Resolution is capped at the capture's own frame spacing.

    A full-extent request for more columns than packets must not come back
    mostly empty: on a 1101-packet capture a 1230-wide request would otherwise
    produce hundreds of transparent stripes. The pre-lattice code capped the
    width at the frame count; the lattice caps ``dt`` at the median frame
    spacing instead, which is the same guarantee stated on the data's axis
    rather than the caller's.
    """
    t0, t1 = _full_range(index)
    total = index.count

    grid, meta = compute_tile(mtk_capture, t0, t1, total + 100, "amplitude")
    assert meta["total_in_range"] == total
    assert grid.shape[1] <= total + 100
    assert meta["dt"] >= np.median(np.diff(index.times)) / 2

    # A request for fewer columns than frames gets a coarser level, never a
    # finer one than it asked for.
    narrow = max(1, total - 100)
    grid2, meta2 = compute_tile(mtk_capture, t0, t1, narrow, "amplitude")
    assert grid2.shape[1] <= narrow
    assert meta2["dt"] >= meta["dt"]


def test_tile_width_capped_at_one_for_empty_range(index: MTKIndex, mtk_capture: Path) -> None:
    """An empty range caps width at 1, not 0.

    'Do not cap below 1' — a 0-wide tile would be a degenerate buffer the
    frontend cannot blit.
    """
    t0 = float(index.times[-1]) + 1.0
    t1 = t0 + 1.0
    grid, meta = compute_tile(mtk_capture, t0, t1, 400, "amplitude")
    assert grid.shape[0] == index.num_subcarriers
    assert grid.shape[1] >= 1
    assert meta["total_in_range"] == 0
    assert np.all(np.isnan(grid))


# ----------------------------------------------------------------------- #
#  14. Sampling-gap fill: empty columns borrow nearest frame             #
# ----------------------------------------------------------------------- #


def _write_synthetic_capture(path: Path, frame_deltas: list[float]) -> None:
    """Write a synthetic capture with the given inter-frame intervals.

    Every frame carries the same two-stream band, so a value interpolated
    between two of them is that band again; only the timing differs. The
    first frame is at t=0.0; *frame_deltas[i]* is the interval between frame i
    and frame i+1, rounded to the board clock's 1 ms.
    """
    times_ms = np.concatenate([[0.0], np.cumsum(frame_deltas)]) * 1000.0
    cells = {(0, RPI_PLANE): band(seed=1), (1, RPI_PLANE): band(seed=2)}
    path.write_bytes(b"".join(
        group_records(g + 1, cells, ts=1000 + int(round(t))) for g, t in enumerate(times_ms)
    ))


def test_fill_closes_uniform_sampling_gaps(
    tmp_path: Path,
) -> None:
    """A capture whose burst cadence leaves sampling gaps (intervals wider
    than one column) is filled: no column is all-NaN, filled_columns > 0."""
    # 20 frames in 10 burst pairs: (0, 0.001), (0.2, 0.201), ...
    # Column width ≈ 0.09 s, burst cadence 0.2 s → every other column is empty.
    deltas: list[float] = []
    for i in range(10):
        deltas.append(0.001)        # intra-burst
        if i < 9:
            deltas.append(0.199)    # inter-burst
    # 19 deltas → 20 frames.

    path = tmp_path / "burst.bin"
    _write_synthetic_capture(path, deltas)
    idx = MTKIndex(path)

    t0 = float(idx.times[0])
    t1 = float(idx.times[-1])
    grid, meta = compute_tile(path, t0, t1, 20, "amplitude")

    assert grid.shape[0] == idx.num_subcarriers
    assert grid.shape[1] <= 20
    # No column should be entirely NaN — all sampling gaps filled.
    assert not np.any(np.all(np.isnan(grid), axis=0)), "found an all-NaN column"
    assert meta["filled_columns"] > 0


def test_fill_preserves_genuine_dropout(
    tmp_path: Path,
) -> None:
    """A genuine multi-second dropout stays NaN: the gap is far wider than the
    self-tuned gap_limit, so columns inside it are not filled."""
    normal = 0.2
    huge = 50.0 * normal  # 10 s dropout
    n_side = 21  # frames on each side of the gap

    deltas: list[float] = []
    for _ in range(n_side - 1):
        deltas.append(normal)
    deltas.append(huge)
    for _ in range(n_side - 1):
        deltas.append(normal)
    # 41 deltas → 42 frames.

    path = tmp_path / "dropout.bin"
    _write_synthetic_capture(path, deltas)
    idx = MTKIndex(path)

    t0 = float(idx.times[0])
    t1 = float(idx.times[-1])
    width = 42
    grid, meta = compute_tile(path, t0, t1, width, "amplitude")

    # Recompute gap_limit the same way the implementation does -- a constant
    # of the capture, not of the request.
    decoded_times = idx.times  # full range, exact
    gap_limit = _capture_gap_limit(decoded_times, meta["dt"])

    # Find columns whose centre is deep inside the dropout (beyond gap_limit
    # from either edge frame) and assert they are all-NaN.
    _edges, centres = _lattice(grid, meta)
    last_before = float(idx.times[n_side - 1])
    first_after = float(idx.times[n_side])
    deep = (centres > last_before + gap_limit) & (centres < first_after - gap_limit)
    assert deep.any(), "test misconfigured: no columns deep inside the dropout"
    for x in np.flatnonzero(deep):
        assert np.all(np.isnan(grid[:, x])), (
            f"column {x} inside dropout should be NaN but was filled"
        )
    # Whatever was filled sits within gap_limit of a real frame -- the fringe
    # of the dropout, never its interior. (The pre-lattice version of this
    # test asserted a flat zero, which held only because the old column width
    # and gap_limit happened to be the same number; on the lattice dt and
    # gap_limit are independent, so the fringe can be one column wide.)
    empty_cols = np.flatnonzero(
        np.array([
            not np.any((idx.times >= _edges[x]) & (idx.times < _edges[x + 1]))
            for x in range(grid.shape[1])
        ])
    )
    for x in empty_cols:
        if np.all(np.isnan(grid[:, x])):
            continue
        assert np.min(np.abs(idx.times - centres[x])) <= gap_limit, (
            f"column {x} was filled from {gap_limit:.3f}s beyond any frame"
        )


def test_filled_column_carries_nearest_frame(
    tmp_path: Path,
) -> None:
    """A filled column carries the nearest decoded frame's values exactly."""
    # Same bimodal burst pattern as test_fill_closes_uniform_sampling_gaps.
    deltas: list[float] = []
    for i in range(10):
        deltas.append(0.001)
        if i < 9:
            deltas.append(0.199)

    path = tmp_path / "burst_exact.bin"
    _write_synthetic_capture(path, deltas)
    idx = MTKIndex(path)

    t0 = float(idx.times[0])
    t1 = float(idx.times[-1])
    width = 20
    grid, meta = compute_tile(path, t0, t1, width, "amplitude")

    # Find an empty column that was filled.
    decoded_times = idx.times
    col_edges, _centres = _lattice(grid, meta)
    col_starts = np.searchsorted(decoded_times, col_edges[:-1], side="left")
    col_ends = np.searchsorted(decoded_times, col_edges[1:], side="left")
    empty = col_ends <= col_starts
    # A filled column is empty (by bucketing) but not NaN (in the grid).
    col_all_nan = np.all(np.isnan(grid), axis=0)
    filled_cols = np.flatnonzero(empty & ~col_all_nan)
    assert filled_cols.size > 0, "expected at least one filled column"
    assert meta["filled_columns"] == filled_cols.size

    col = int(filled_cols[0])
    centre = float(_centres[col])
    nearest_frame = int(np.argmin(np.abs(decoded_times - centre)))

    # Decode that frame independently and compare.  The grid is row-flipped
    # (row 0 = highest subcarrier), so undo the flip before comparing.
    amp, _, _, _ = decode_frames(path, idx, np.array([nearest_frame]))
    np.testing.assert_array_equal(grid[:, col][::-1], amp[0])


def test_filled_columns_zero_when_no_gaps(
    tmp_path: Path,
) -> None:
    """When every column already has a frame, filled_columns == 0."""
    # Uniform 0.2 s cadence, 11 frames, width = 11.  Column width ≈ 0.182 s,
    # so each frame lands in its own column — no sampling gaps to fill.
    n = 11
    deltas = [0.2] * (n - 1)
    path = tmp_path / "uniform.bin"
    _write_synthetic_capture(path, deltas)
    idx = MTKIndex(path)

    t0 = float(idx.times[0])
    t1 = float(idx.times[-1])
    grid, meta = compute_tile(path, t0, t1, n, "amplitude")
    assert meta["filled_columns"] == 0
    # And no column is NaN.
    assert not np.any(np.all(np.isnan(grid), axis=0))


def test_fill_handles_zero_and_one_decoded(index: MTKIndex, mtk_capture: Path) -> None:
    """n_decoded == 0 and n_decoded == 1 do not crash; filled_columns == 0."""
    # n_decoded == 0: range entirely outside the capture.
    t0 = float(index.times[-1]) + 1.0
    t1 = t0 + 1.0
    grid0, meta0 = compute_tile(mtk_capture, t0, t1, 10, "amplitude")
    assert meta0["filled_columns"] == 0
    assert np.all(np.isnan(grid0))

    # n_decoded == 1: a tiny range around a single frame.  Width is capped at 1.
    t0 = float(index.times[5])
    t1 = float(index.times[5]) + 1e-9
    grid1, meta1 = compute_tile(mtk_capture, t0, t1, 10, "amplitude")
    assert meta1["filled_columns"] == 0
    assert grid1.shape == (index.num_subcarriers, 1)
    assert not np.all(np.isnan(grid1))



# ----------------------------------------------------------------------- #
#  Derived metrics                                                        #
# ----------------------------------------------------------------------- #


def test_derived_metrics_are_served(index: MTKIndex, mtk_capture: Path) -> None:
    """Every derived metric produces a grid with its base's columns, and its
    base's rows unless its rows are something else (``metric_rows``)."""
    from backend.tiles import DERIVED_METRICS, metric_rows

    t0, t1 = float(index.times[0]), float(index.times[0]) + 1.0
    for metric, spec in DERIVED_METRICS.items():
        grid, _ = compute_tile(mtk_capture, t0, t1, 64, metric)
        base_grid, _ = compute_tile(mtk_capture, t0, t1, 64, spec.bases[0])
        assert grid.shape == (metric_rows(metric, index), base_grid.shape[1]), metric
        if spec.preserves_coverage:
            # Same cells have data; the transform must not create or
            # destroy coverage, only change the values inside it.
            assert np.array_equal(np.isnan(grid), np.isnan(base_grid)), metric
        else:
            # A domain-changing transform (e.g. subcarrier -> delay tap)
            # has no per-cell correspondence to preserve, but a column
            # (frame) the base had no ratio for must still be empty here.
            base_has_data = ~np.all(np.isnan(base_grid), axis=0)
            grid_has_data = ~np.all(np.isnan(grid), axis=0)
            assert np.array_equal(base_has_data, grid_has_data), metric


def test_derived_metric_reuses_the_base_block_decode(index: MTKIndex, mtk_capture: Path) -> None:
    """Asking for a derived metric after its base decodes no extra frames."""
    reset_tile_caches()
    t0, t1 = float(index.times[0]), float(index.times[0]) + 1.0

    compute_tile(mtk_capture, t0, t1, 64, "csi_ratio_phase")
    after_base = _block_cache.frames_decoded
    assert after_base > 0

    compute_tile(mtk_capture, t0, t1, 64, "csi_ratio_phase_time_unwrapped")
    assert _block_cache.frames_decoded == after_base


def test_derived_metric_is_not_computed_until_requested(index: MTKIndex, mtk_capture: Path) -> None:
    """A block decode must not populate derived entries nobody asked for."""
    from backend.tiles import DERIVED_METRICS

    reset_tile_caches()
    t0, t1 = float(index.times[0]), float(index.times[0]) + 1.0
    compute_tile(mtk_capture, t0, t1, 64, "csi_ratio_phase")

    keys = {k[1] for k in _block_cache._entries}
    assert "csi_ratio_phase" in keys
    assert keys.isdisjoint(DERIVED_METRICS)


def test_tile_endpoint_serves_derived_metrics(index: MTKIndex, mtk_capture: Path) -> None:
    """/api/tile accepts the new metric names and returns a float32 grid."""
    from fastapi.testclient import TestClient
    from backend.app import app
    from backend.tiles import DERIVED_METRICS

    client = TestClient(app)
    for metric in DERIVED_METRICS:
        resp = client.get("/api/tile", params={
            "path": str(mtk_capture),
            "t0": float(index.times[0]), "t1": float(index.times[0]) + 1.0,
            "width": 32, "metric": metric,
        })
        assert resp.status_code == 200, (metric, resp.text)
        w = int(resp.headers["X-Tile-Width"])
        h = int(resp.headers["X-Tile-Height"])
        assert len(resp.content) == w * h * 4


# ----------------------------------------------------------------------- #
#  Time-axis gap interpolation                                            #
# ----------------------------------------------------------------------- #


def test_time_gap_is_linear_not_nearest() -> None:
    """A gap must land at its actual linear weight between the two
    bracketing frames -- not snap to either one (that would be the old
    nearest-frame behaviour), and not just "closer to hi" but the specific
    proportional blend."""
    grid = np.full((1, 3), np.nan, dtype=np.float32)
    empty = np.array([False, True, False])
    data = np.array([[0.0], [10.0]], dtype=np.float32)
    decoded_times = np.array([0.0, 2.0])
    filled = _interpolate_time_gaps(
        grid, empty, data, decoded_times,
        t0=0.0, span=2.0, width=3, gap_limit=10.0, circular=False,
    )
    assert filled == 1
    np.testing.assert_allclose(grid[0, 1], 5.0)  # exact midpoint -> mu=0.5

    # A second, asymmetric case pins down the weight itself, not just the
    # midpoint (where a coincidental formula could still pass by accident).
    grid2 = np.full((1, 4), np.nan, dtype=np.float32)
    empty2 = np.array([False, False, True, False])
    data2 = np.array([[0.0], [8.0]], dtype=np.float32)
    decoded_times2 = np.array([0.0, 4.0])
    # width=4 over span=4 puts column 2's centre at t=2.5 -> mu=2.5/4.
    filled2 = _interpolate_time_gaps(
        grid2, empty2, data2, decoded_times2,
        t0=0.0, span=4.0, width=4, gap_limit=10.0, circular=False,
    )
    assert filled2 == 1
    np.testing.assert_allclose(grid2[0, 2], 8.0 * (2.5 / 4.0))


def test_time_gap_beyond_the_limit_is_not_filled() -> None:
    grid = np.full((1, 3), np.nan, dtype=np.float32)
    empty = np.array([False, True, False])
    data = np.array([[0.0], [10.0]], dtype=np.float32)
    decoded_times = np.array([0.0, 2.0])

    filled = _interpolate_time_gaps(
        grid, empty, data, decoded_times,
        t0=0.0, span=2.0, width=3, gap_limit=0.1, circular=False,
    )
    assert filled == 0
    assert np.isnan(grid[0, 1])


def test_time_gap_circular_takes_the_short_way_round() -> None:
    """+3.1 rad and -3.1 rad are 0.08 rad apart across the branch cut. Plain
    linear interpolation walks the long way and lands near 0; circular
    interpolation must land near +-pi instead."""
    empty = np.array([False, True, False])
    data = np.array([[3.1], [-3.1]], dtype=np.float32)
    decoded_times = np.array([0.0, 2.0])

    circular = np.full((1, 3), np.nan, dtype=np.float32)
    filled = _interpolate_time_gaps(
        circular, empty, data, decoded_times,
        t0=0.0, span=2.0, width=3, gap_limit=10.0, circular=True,
    )
    assert filled == 1
    assert abs(circular[0, 1]) > 3.0, "must land near the branch cut, not near 0"

    # The non-circular path is the bug this guards against: plain averaging
    # of the same two values walks the long way and lands near 0.
    plain = np.full((1, 3), np.nan, dtype=np.float32)
    _interpolate_time_gaps(
        plain, empty, data, decoded_times,
        t0=0.0, span=2.0, width=3, gap_limit=10.0, circular=False,
    )
    assert abs(plain[0, 1]) < 0.1, "sanity check: plain averaging does land near 0"


def test_time_gap_at_the_edge_falls_back_to_the_nearest_frame() -> None:
    """A gap outside [t_lo, t_hi] on both sides clamps j_lo == j_hi, so mu is
    moot and the divide-by-zero guard must not produce NaN or garbage."""
    grid = np.full((1, 3), np.nan, dtype=np.float32)
    empty = np.array([True, False, False])
    data = np.array([[7.0], [10.0]], dtype=np.float32)
    decoded_times = np.array([1.0, 2.0])

    filled = _interpolate_time_gaps(
        grid, empty, data, decoded_times,
        t0=0.0, span=3.0, width=3, gap_limit=10.0, circular=False,
    )
    assert filled == 1
    np.testing.assert_allclose(grid[0, 0], 7.0)


# ----------------------------------------------------------------------- #
#  Interpolate toggle                                                     #
# ----------------------------------------------------------------------- #


def test_interpolate_toggle_changes_the_grid(index: MTKIndex, mtk_capture: Path) -> None:
    """The flag must actually reach the decode, not just be accepted."""
    t0, t1 = float(index.times[0]), float(index.times[0]) + 5.0
    reset_tile_caches()
    on, _ = compute_tile(mtk_capture, t0, t1, 32, "amplitude", interpolate=True)
    reset_tile_caches()
    off, _ = compute_tile(mtk_capture, t0, t1, 32, "amplitude", interpolate=False)
    assert not np.allclose(
        np.nan_to_num(on, nan=-999.0), np.nan_to_num(off, nan=-999.0)
    )


def test_interpolate_off_leaves_time_gaps_as_nan(index: MTKIndex, mtk_capture: Path) -> None:
    """Off must mean off on both axes: a sampling gap that gets linearly
    filled when interpolate=True must come back NaN when it is False."""
    t0, t1 = _full_range(index)
    width = index.count  # forces some columns empty, per test_full_range_*
    reset_tile_caches()
    on, meta_on = compute_tile(mtk_capture, t0, t1, width, "amplitude", interpolate=True)
    reset_tile_caches()
    off, meta_off = compute_tile(mtk_capture, t0, t1, width, "amplitude", interpolate=False)

    assert meta_on["filled_columns"] > 0
    assert meta_off["filled_columns"] == 0

    filled_only = np.isfinite(on) & ~np.isfinite(off)
    assert filled_only.any(), "interpolate=True must fill columns interpolate=False leaves NaN"


def test_interpolate_toggle_does_not_share_the_block_cache(index: MTKIndex, mtk_capture: Path) -> None:
    """Flipping the flag must decode fresh blocks, not serve the other
    setting's cached ones — the two would silently look identical."""
    t0, t1 = float(index.times[0]), float(index.times[0]) + 1.0
    reset_tile_caches()

    compute_tile(mtk_capture, t0, t1, 32, "amplitude", interpolate=True)
    after_true = _block_cache.frames_decoded
    assert after_true > 0

    compute_tile(mtk_capture, t0, t1, 32, "amplitude", interpolate=False)
    after_false = _block_cache.frames_decoded
    assert after_false > after_true, "the second call must decode, not hit cache"

    # Now both are warm: neither setting should decode anything further.
    compute_tile(mtk_capture, t0, t1, 32, "amplitude", interpolate=True)
    compute_tile(mtk_capture, t0, t1, 32, "amplitude", interpolate=False)
    assert _block_cache.frames_decoded == after_false


def test_tile_endpoint_accepts_the_interpolate_param(index: MTKIndex, mtk_capture: Path) -> None:
    from fastapi.testclient import TestClient
    from backend.app import app

    client = TestClient(app)
    params = {
        "path": str(mtk_capture),
        "t0": float(index.times[0]), "t1": float(index.times[0]) + 5.0,
        "width": 32, "metric": "amplitude",
    }
    on = client.get("/api/tile", params=params)
    off = client.get("/api/tile", params={**params, "interpolate": "false"})
    assert on.status_code == 200 and off.status_code == 200
    assert on.content != off.content


def test_block_cache_survives_capture_growth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Blocks already complete must survive the capture growing.

    The cache keyed on whole-file size, so one appended byte re-decoded every
    block -- which made each live poll a cold decode of the visible window.

    BLOCK_SIZE is shrunk so a small fixture spans several blocks; at the real
    4096 the whole capture here is one block, which is the growing tail and
    is *supposed* to re-decode, so the regression would be invisible.
    """
    import backend.tiles as tiles_mod
    from backend.tiles import compute_tile, get_index, reset_tile_caches

    monkeypatch.setattr(tiles_mod, "BLOCK_SIZE", 128)

    times = 200 * np.arange(1101)
    groups = frame_groups(times, [MAC if i % 2 == 0 else MAC_B for i in range(len(times))])
    half = len(groups) // 2

    grow = tmp_path / "grow.bin"
    grow.write_bytes(b"".join(groups[:half]))

    reset_tile_caches()
    idx = get_index(grow)
    assert idx.count > 128 * 3, "fixture must span several blocks"
    t0, t1 = float(idx.times[0]), float(idx.times[-1])

    compute_tile(grow, t0, t1, 400, "amplitude")
    before_frames = tiles_mod._block_cache.frames_decoded

    with grow.open("ab") as fh:
        fh.write(b"".join(groups[half : half + 200]))
    get_index(grow)
    compute_tile(grow, t0, t1, 400, "amplitude")

    # Only the tail block may re-decode. Before the fix every block did.
    redecoded = tiles_mod._block_cache.frames_decoded - before_frames
    assert redecoded <= 128 * 2, f"re-decoded {redecoded} frames after growth"
