"""Tests for MIMO and source-MAC filtering across index, tile, and API."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from backend.app import app
from backend.mtk import MTKIndex, parse_mimo_filter
from backend.tiles import compute_tile, reset_tile_caches
from tests.test_mtk import MAC, MAC_B, frame_groups

# Frame times of ``mixed_file`` in ms: two bursts of three, far apart, so a tile of a few columns
# has an empty one between them for the gap fill.
MIXED_TIMES_MS = [0, 10, 20, 400, 410, 420]
MIXED_MACS = [MAC, MAC_B, MAC, MAC_B, MAC, MAC]


@pytest.fixture
def mixed_file(tmp_path: Path) -> Path:
    """Six frames from two senders, frame 2 single-stream (1x1) and the rest 2x1."""
    groups = frame_groups(MIXED_TIMES_MS, MIXED_MACS)
    groups[2] = frame_groups([MIXED_TIMES_MS[2]], [MIXED_MACS[2]], two_stream=False)[0]
    target = tmp_path / "mixed_filter.bin"
    target.write_bytes(b"".join(groups))
    return target


# ----------------------------------------------------------------------- #
#  parse_mimo_filter                                                      #
# ----------------------------------------------------------------------- #


def test_parse_mimo_filter_all_variants() -> None:
    assert parse_mimo_filter(None) is None
    assert parse_mimo_filter("") is None
    assert parse_mimo_filter("all") is None
    assert parse_mimo_filter("2x1") == (2, 1)
    assert parse_mimo_filter("2x2") == (2, 2)
    assert parse_mimo_filter("4x4") == (4, 4)


@pytest.mark.parametrize("bad", ["2", "2x", "x2", "abc", "2x1x3", "2.5x1"])
def test_parse_mimo_filter_rejects_invalid(bad: str) -> None:
    with pytest.raises(ValueError):
        parse_mimo_filter(bad)


# ----------------------------------------------------------------------- #
#  MTKIndex.source_macs + filter_mask                                     #
# ----------------------------------------------------------------------- #


def test_source_macs_are_read_per_frame(mixed_file: Path) -> None:
    assert MTKIndex(mixed_file).source_macs == MIXED_MACS


def test_filter_mask_mimo(mixed_file: Path) -> None:
    idx = MTKIndex(mixed_file)
    mask_2x1 = idx.filter_mask(mimo=(2, 1))
    mask_1x1 = idx.filter_mask(mimo=(1, 1))
    mask_all = idx.filter_mask()

    assert mask_2x1.sum() == 5  # frames 0,1,3,4,5
    assert mask_1x1.sum() == 1  # frame 2
    assert mask_all.sum() == 6
    assert (mask_2x1 & mask_1x1).sum() == 0  # disjoint
    assert (mask_2x1 | mask_1x1).all()  # cover all


def test_filter_mask_source_mac(mixed_file: Path) -> None:
    idx = MTKIndex(mixed_file)
    macs = list(dict.fromkeys(idx.source_macs))
    assert len(macs) >= 2

    for mac in macs:
        mask = idx.filter_mask(source_mac=mac)
        for i in range(idx.count):
            if mask[i]:
                assert idx.source_macs[i] == mac


def test_filter_mask_combined(mixed_file: Path) -> None:
    """MIMO + MAC filters compose with AND."""
    idx = MTKIndex(mixed_file)
    macs = list(dict.fromkeys(idx.source_macs))
    mac = macs[0]

    mac_mask = idx.filter_mask(source_mac=mac)
    combined = idx.filter_mask(mimo=(2, 1), source_mac=mac)
    # combined is subset of mac_mask
    assert (combined & ~mac_mask).sum() == 0
    # combined only has 2x1 frames
    for i in range(idx.count):
        if combined[i]:
            assert idx.num_rx_arr[i] == 2


# ----------------------------------------------------------------------- #
#  /api/filters endpoint                                                  #
# ----------------------------------------------------------------------- #


def test_filters_endpoint(mixed_file: Path) -> None:
    client = TestClient(app)
    r = client.get("/api/filters", params={"path": str(mixed_file)})
    assert r.status_code == 200
    body = r.json()
    assert body["mimo_modes"] == ["1x1", "2x1"]
    assert len(body["source_macs"]) >= 2
    assert body["dominant_mac"] == MAC          # 4 of the 6 frames
    # MACs look like MACs
    for mac in body["source_macs"]:
        assert len(mac.split(":")) == 6


# ----------------------------------------------------------------------- #
#  /api/meta with filters                                                 #
# ----------------------------------------------------------------------- #


def test_meta_unfiltered_total(mixed_file: Path) -> None:
    client = TestClient(app)
    r = client.get("/api/meta", params={"path": str(mixed_file)})
    assert r.status_code == 200
    assert r.json()["total_frames"] == 6


def test_meta_mimo_filter_reduces_count(mixed_file: Path) -> None:
    client = TestClient(app)
    r = client.get("/api/meta", params={"path": str(mixed_file), "mimo": "1x1"})
    assert r.status_code == 200
    body = r.json()
    assert body["total_frames"] == 1


def test_meta_mac_filter_reduces_count(mixed_file: Path) -> None:
    client = TestClient(app)
    idx = MTKIndex(mixed_file)
    macs = list(dict.fromkeys(idx.source_macs))
    mac = macs[0]
    expected = sum(1 for m in idx.source_macs if m == mac)

    r = client.get("/api/meta", params={"path": str(mixed_file), "source_mac": mac})
    assert r.status_code == 200
    assert r.json()["total_frames"] == expected


def test_meta_invalid_mimo_returns_400(mixed_file: Path) -> None:
    client = TestClient(app)
    r = client.get("/api/meta", params={"path": str(mixed_file), "mimo": "garbage"})
    assert r.status_code == 400


# ----------------------------------------------------------------------- #
#  compute_tile with filters                                              #
# ----------------------------------------------------------------------- #


def test_tile_filtered_leaves_holes(mixed_file: Path) -> None:
    """A 1x1-only filter excludes 2x1 frames; their columns stay NaN."""
    reset_tile_caches()
    idx = MTKIndex(mixed_file)
    t0 = float(idx.times[0])
    t1 = float(idx.times[-1])

    grid, meta = compute_tile(mixed_file, t0, t1, 200, "amplitude", mimo=(1, 1))
    assert meta["frames_decoded"] == 1
    assert meta["filled_columns"] == 0  # nothing here is a sampling gap
    # Most columns should be NaN (only the one with the 1x1 frame is finite).
    finite_cols = np.isfinite(grid).any(axis=0).sum()
    assert finite_cols <= 1


def test_filtered_tile_fills_gaps_but_not_filter_holes(tmp_path: Path) -> None:
    """A filter narrows which columns the time-gap fill may touch, and no
    longer switches the fill off.

    A column the filter emptied — frames were there, none passed — stays NaN:
    an intentional omission, not a sampling gap. A column holding no frames at
    all is a sampling gap and gets filled like any other. The capture here
    interleaves two senders 50 ms apart and drops both for 250 ms every
    second, so filtering to one produces both kinds at once.
    """
    times, macs = [], []
    for k in range(200):
        if k % 10 in (5, 6):
            continue
        times += [100 * k, 100 * k + 50]
        macs += [MAC, MAC_B]
    path = tmp_path / "two_senders.bin"
    path.write_bytes(b"".join(frame_groups(times, macs)))

    reset_tile_caches()
    idx = MTKIndex(path)
    t0, t1 = float(idx.times[0]), float(idx.times[-1])
    width = 500

    grid, meta = compute_tile(path, t0, t1, width, "amplitude", source_mac=MAC)

    times = np.asarray(idx.times)
    kept = times[np.array([m == MAC for m in idx.source_macs])]
    # Columns are lattice columns, so the edges come from the tile rather than
    # from the window that was requested.
    edges = meta["t0"] + np.arange(grid.shape[1] + 1) * meta["dt"]
    any_frame = np.histogram(times, edges)[0] > 0
    any_kept = np.histogram(kept, edges)[0] > 0
    finite = np.isfinite(grid).any(axis=0)

    filter_emptied = any_frame & ~any_kept
    assert filter_emptied.any(), "fixture no longer produces filter holes"
    assert not finite[filter_emptied].any(), "filter omission was painted over"
    assert (~any_frame).any(), "fixture no longer produces sampling gaps"
    assert meta["filled_columns"] > 0, "filter still suppresses the gap fill"


def test_tile_unfiltered_needs_no_fill_where_every_column_has_frames(mtk_capture: Path) -> None:
    """Without a filter, a column holding a frame is never counted as filled.

    ``mtk_capture`` (1101 frames over 220 s) at width=200: every column covers
    several frames, so no column is empty and nothing needs filling.
    """
    reset_tile_caches()
    idx = MTKIndex(mtk_capture)
    t0 = float(idx.times[0])
    t1 = float(idx.times[-1])

    grid, meta = compute_tile(mtk_capture, t0, t1, 200, "amplitude")
    assert meta["frames_decoded"] == idx.count == 1101
    assert np.isfinite(grid).any(axis=0).all()
    assert meta["filled_columns"] == 0


def test_tile_unfiltered_fills_gaps_on_sparse_capture(mixed_file: Path) -> None:
    """A sparse capture exercises the gap fill path.

    ``mixed_file``'s two bursts are far apart relative to the column width, so
    the columns between them receive no frame and must borrow from neighbours.
    """
    reset_tile_caches()
    idx = MTKIndex(mixed_file)
    t0 = float(idx.times[0])
    t1 = float(idx.times[-1])

    # 6 frames over a handful of lattice columns: at least one column is a
    # sampling gap.
    grid, meta = compute_tile(mixed_file, t0, t1, 5, "amplitude")
    assert meta["frames_decoded"] == 6
    assert meta["filled_columns"] > 0
    # Unfiltered, every column either holds a frame or borrows from its
    # neighbours -- none is left blank.
    finite_cols = int(np.isfinite(grid).any(axis=0).sum())
    assert finite_cols == grid.shape[1]


def test_tile_mac_filter(mixed_file: Path) -> None:
    """MAC filter narrows decoded frames to that MAC's frames."""
    reset_tile_caches()
    idx = MTKIndex(mixed_file)
    macs = list(dict.fromkeys(idx.source_macs))
    mac = macs[0]
    expected = sum(1 for m in idx.source_macs if m == mac)

    t0 = float(idx.times[0])
    t1 = float(idx.times[-1])
    _, meta = compute_tile(mixed_file, t0, t1, 200, "amplitude", source_mac=mac)
    # Tile is sampled to 8192 max but file is tiny, so all matching frames
    # get decoded.
    assert meta["frames_decoded"] == expected


# ----------------------------------------------------------------------- #
#  /api/tile with filters                                                 #
# ----------------------------------------------------------------------- #


def test_tile_endpoint_mimo_filter(mixed_file: Path) -> None:
    client = TestClient(app)
    idx = MTKIndex(mixed_file)
    t0 = float(idx.times[0])
    t1 = float(idx.times[-1])

    r = client.get("/api/tile", params={
        "path": str(mixed_file),
        "t0": t0, "t1": t1, "width": 200, "metric": "amplitude", "mimo": "1x1",
    })
    assert r.status_code == 200
    frames = int(r.headers["X-Tile-Frames"])
    assert frames == 1


def test_tile_endpoint_mac_filter(mixed_file: Path) -> None:
    client = TestClient(app)
    idx = MTKIndex(mixed_file)
    macs = list(dict.fromkeys(idx.source_macs))
    mac = macs[0]
    expected = sum(1 for m in idx.source_macs if m == mac)

    t0 = float(idx.times[0])
    t1 = float(idx.times[-1])
    r = client.get("/api/tile", params={
        "path": str(mixed_file),
        "t0": t0, "t1": t1, "width": 200, "metric": "amplitude",
        "source_mac": mac,
    })
    assert r.status_code == 200
    assert int(r.headers["X-Tile-Frames"]) == expected


# ----------------------------------------------------------------------- #
#  /api/captures endpoint                                                #
# ----------------------------------------------------------------------- #


def test_captures_endpoint_lists_capture_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """GET /api/captures returns the .bin (MediaTek) files under captures/, mtime desc.

    Anything else beside them is not a capture and is not listed.
    """
    import os

    import backend.app as app_mod
    root = tmp_path / "captures"
    root.mkdir()
    for i, name in enumerate(("old.bin", "new.bin", "notes.txt", "capture.dat")):
        (root / name).write_bytes(b"\x01" * 16)
        os.utime(root / name, (1_000_000 + i, 1_000_000 + i))
    monkeypatch.setattr(app_mod, "CAPTURES_DIR", root)

    r = TestClient(app).get("/api/captures")
    assert r.status_code == 200
    caps = r.json()

    assert [c["filename"] for c in caps] == ["new.bin", "old.bin"]
    for c in caps:
        assert c["size_bytes"] > 0
        assert "path" in c
        assert "mtime" in c

    mtimes = [c["mtime"] for c in caps]
    assert mtimes == sorted(mtimes, reverse=True)


def test_captures_endpoint_missing_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing captures dir returns empty list, not an error."""
    import backend.app as app_mod
    monkeypatch.setattr(app_mod, "CAPTURES_DIR", tmp_path / "nonexistent")
    client = TestClient(app)
    r = client.get("/api/captures")
    assert r.status_code == 200
    assert r.json() == []


# ----------------------------------------------------------------------- #
#  Nested captures: subdirectories, symlinked dirs, cycles                #
# ----------------------------------------------------------------------- #


@pytest.fixture
def nested_captures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A captures/ tree with a subdirectory, and CAPTURES_DIR pointed at it."""
    import backend.app as app_mod
    root = tmp_path / "captures"
    (root / "2026-08" / "day1").mkdir(parents=True)
    (root / "top.bin").write_bytes(b"\x01" * 16)
    (root / "2026-08" / "mid.bin").write_bytes(b"\x02" * 16)
    (root / "2026-08" / "day1" / "deep.bin").write_bytes(b"\x03" * 16)
    monkeypatch.setattr(app_mod, "CAPTURES_DIR", root)
    return root


def test_captures_endpoint_recurses_into_subdirectories(nested_captures: Path) -> None:
    """Nested captures are listed, named relative to captures/.

    A bare name would collide across subdirectories; the relative path is what
    makes two files of the same name distinguishable in the dropdown.
    """
    caps = TestClient(app).get("/api/captures").json()
    names = {c["filename"] for c in caps}
    assert names == {"top.bin", "2026-08/mid.bin", "2026-08/day1/deep.bin"}

    # path stays absolute -- it is what the client sends back to /api/tile.
    for c in caps:
        assert Path(c["path"]).is_absolute()
        assert c["size_bytes"] == 16


def test_captures_endpoint_descends_symlinked_directory(nested_captures: Path,
                                                        tmp_path: Path) -> None:
    """A symlinked directory is walked.

    Path.rglob does not descend symlinked directories on 3.12, and a symlinked
    directory is how a large archive gets attached to captures/ -- so this is
    the case the hand-rolled walk exists for.
    """
    archive = tmp_path / "archive" / "inner"
    archive.mkdir(parents=True)
    (archive / "mounted.bin").write_bytes(b"\x04" * 16)
    (nested_captures / "link").symlink_to(tmp_path / "archive")

    names = {c["filename"] for c in TestClient(app).get("/api/captures").json()}
    assert "link/inner/mounted.bin" in names


def test_captures_endpoint_survives_symlink_cycle(nested_captures: Path) -> None:
    """A directory symlink pointing at an ancestor terminates the walk."""
    (nested_captures / "2026-08" / "loop").symlink_to(nested_captures)

    caps = TestClient(app).get("/api/captures").json()
    names = {c["filename"] for c in caps}
    assert "top.bin" in names
    # Every entry appears exactly once despite the cycle.
    assert len(names) == len(caps)


def test_captures_endpoint_skips_broken_symlink(nested_captures: Path) -> None:
    """A dangling link is dropped from the listing rather than erroring."""
    (nested_captures / "dangling.bin").symlink_to(nested_captures / "gone.bin")

    names = {c["filename"] for c in TestClient(app).get("/api/captures").json()}
    assert "dangling.bin" not in names


def test_captures_endpoint_honours_depth_cap(nested_captures: Path,
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """Files below MAX_CAPTURE_DEPTH are not listed."""
    import backend.app as app_mod
    monkeypatch.setattr(app_mod, "MAX_CAPTURE_DEPTH", 0)

    names = {c["filename"] for c in TestClient(app).get("/api/captures").json()}
    assert names == {"top.bin"}


def test_resolve_accepts_captures_relative_nested_path(nested_captures: Path) -> None:
    """'subdir/file.bin' resolves against captures/, as /api/captures names it."""
    from backend.app import resolve_capture_path
    resolved = resolve_capture_path("2026-08/day1/deep.bin")
    assert resolved == (nested_captures / "2026-08" / "day1" / "deep.bin").resolve()


def test_resolve_still_accepts_absolute_path(nested_captures: Path) -> None:
    """The absolute path /api/captures reports keeps working unchanged."""
    from backend.app import resolve_capture_path
    target = nested_captures / "2026-08" / "mid.bin"
    assert resolve_capture_path(str(target)) == target.resolve()


def test_resolve_rejects_missing_nested_path(nested_captures: Path) -> None:
    """A nested path that exists in neither location is a 404."""
    from backend.app import resolve_capture_path
    with pytest.raises(HTTPException) as exc:
        resolve_capture_path("2026-08/nope.bin")
    assert exc.value.status_code == 404


# ----------------------------------------------------------------------- #
#  'all' means no filter, symmetrically for both filters                  #
# ----------------------------------------------------------------------- #


def test_parse_mac_filter_treats_all_as_no_filter() -> None:
    """'all' must mean 'every sender', not a literal address to match."""
    from backend.mtk import parse_mac_filter

    assert parse_mac_filter("all") is None
    assert parse_mac_filter(None) is None
    assert parse_mac_filter("") is None
    assert parse_mac_filter("   ") is None
    assert parse_mac_filter("d8:3a:dd:29:22:f5") == "d8:3a:dd:29:22:f5"


def test_endpoints_treat_source_mac_all_like_mimo_all(mixed_file: Path) -> None:
    """source_mac=all returns the whole capture, matching mimo=all.

    Regression: 'all' used to be matched as a literal MAC, so a direct API
    call asking for every sender got zero frames back. The frontend strips
    'all' before building the query and so never saw it.
    """
    from fastapi.testclient import TestClient
    from backend.app import app

    client = TestClient(app)
    unfiltered = client.get("/api/meta", params={"path": str(mixed_file)})
    all_macs = client.get("/api/meta", params={"path": str(mixed_file), "source_mac": "all"})
    all_mimo = client.get("/api/meta", params={"path": str(mixed_file), "mimo": "all"})

    assert unfiltered.status_code == 200
    assert all_macs.json()["total_frames"] == unfiltered.json()["total_frames"]
    assert all_mimo.json()["total_frames"] == unfiltered.json()["total_frames"]
    assert all_macs.json()["total_frames"] > 0


def test_tile_endpoint_source_mac_all_is_unfiltered(mixed_file: Path) -> None:
    """The same symmetry on /api/tile: 'all' must not empty the grid."""
    from fastapi.testclient import TestClient
    from backend.app import app

    client = TestClient(app)
    params = {"path": str(mixed_file), "t0": 0.0, "t1": 1e9, "width": 16, "metric": "amplitude"}
    plain = client.get("/api/tile", params=params)
    with_all = client.get("/api/tile", params={**params, "source_mac": "all"})

    assert plain.status_code == with_all.status_code == 200
    assert with_all.headers["X-Tile-Width"] == plain.headers["X-Tile-Width"]
    assert with_all.content == plain.content


# ----------------------------------------------------------------------- #
#  resolve_capture_path confinement                                       #
# ----------------------------------------------------------------------- #


def test_resolve_rejects_relative_traversal(nested_captures: Path) -> None:
    """A '..' component is refused, not normalised away."""
    from backend.app import resolve_capture_path
    with pytest.raises(HTTPException) as exc:
        resolve_capture_path("../../../etc/passwd")
    assert exc.value.status_code == 404


def test_resolve_rejects_absolute_path_outside_roots(nested_captures: Path) -> None:
    """An absolute path outside every root is refused before any file access."""
    from backend.app import resolve_capture_path
    with pytest.raises(HTTPException) as exc:
        resolve_capture_path("/etc/hostname")
    assert exc.value.status_code == 404


def test_api_refuses_path_outside_roots() -> None:
    """The refusal reaches the wire, not just the helper."""
    client = TestClient(app)
    for bad in ["/etc/hostname", "../pyproject.toml"]:
        assert client.get("/api/meta", params={"path": bad}).status_code == 404


def test_resolve_accepts_legacy_captures_prefix(nested_captures: Path) -> None:
    """'captures/x.bin' still works -- the README spells it so."""
    from backend.app import resolve_capture_path
    assert resolve_capture_path("captures/top.bin") == (nested_captures / "top.bin").resolve()


def test_resolve_follows_symlink_pointing_outside_root(nested_captures: Path,
                                                       tmp_path: Path) -> None:
    """A symlink placed inside a root is followed wherever it points.

    Creating it needs filesystem access to the server, so it is an operator's
    deliberate act -- unlike a path an HTTP caller supplies.
    """
    from backend.app import resolve_capture_path
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    target = outside / "mounted.bin"
    target.write_bytes(b"\x05" * 16)
    (nested_captures / "linked.bin").symlink_to(target)

    assert resolve_capture_path("linked.bin") == target.resolve()


def test_capture_roots_reads_env_var(monkeypatch: pytest.MonkeyPatch,
                                     tmp_path: Path) -> None:
    """Extra roots come from CSI_CAPTURE_ROOTS, os.pathsep-separated."""
    import os

    from backend.app import CAPTURES_DIR, ROOTS_ENV_VAR, capture_roots
    monkeypatch.setenv(ROOTS_ENV_VAR, f"{tmp_path}{os.pathsep}{tmp_path / 'two'}")
    roots = capture_roots()
    assert roots[0] == CAPTURES_DIR
    assert tmp_path in roots and (tmp_path / "two") in roots


def test_extra_root_is_readable(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A file under an extra root resolves; one above it still does not."""
    from backend.app import ROOTS_ENV_VAR, resolve_capture_path
    mount = tmp_path / "mount"
    mount.mkdir()
    (mount / "m.bin").write_bytes(b"\x06" * 16)
    (tmp_path / "sibling.bin").write_bytes(b"\x07" * 16)
    monkeypatch.setenv(ROOTS_ENV_VAR, str(mount))

    assert resolve_capture_path(str(mount / "m.bin")) == (mount / "m.bin").resolve()
    with pytest.raises(HTTPException):
        resolve_capture_path(str(tmp_path / "sibling.bin"))
