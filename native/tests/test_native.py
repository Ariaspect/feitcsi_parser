"""Tests of the native judge against the Python backend (pytest; repo root: .venv/bin/python -m pytest native/tests).

* the capture index (mtk.MTKIndex + framediff's uniform set) field by field, on real captures and on captures broken on
  purpose: a truncated tail, a corrupted record, a group never closed, a size class whose layout changes (mtk.py's
  record-by-record fallback), a group with no rpi-plane-0 record, an empty file;
* P and the raw channels of a few windows (native/tests/diff_test.py runs the full set);
* errors where the Python raises, and the C++ unit tests (build/unit_tests).
Needs `make` (and `make test` for the unit tests) in native/; the tests on captures skip without them."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from backend import framediff, mtk, tfm_phys as TP, tfm_phys_fast as TF  # noqa: E402
from tests.captures import capture  # noqa: E402

BIN = ROOT / "native" / "build" / "csi_judge"
UNIT = ROOT / "native" / "build" / "unit_tests"
STEMS = ["20261022_040441", "20261013_030844", "20261009_112535"]
pytestmark = pytest.mark.skipif(not BIN.exists(), reason="native/build/csi_judge not built (make -C native)")


def py_index(path: Path) -> tuple[int, list]:
    idx = mtk.MTKIndex(path)
    if idx.count == 0:
        return 0, []
    uni = np.asarray(framediff._uniform_selection(idx, None, None)["mask"], bool)
    rows = []
    for i in range(idx.count):
        rows.append([int(idx._stamps[i]), int(idx._bins[i]), int(idx.num_rx_arr[i]), int(idx._real_off[i, 0]),
                     int(idx._imag_off[i, 0]), int(idx._real_off[i, 1]), int(idx._imag_off[i, 1]),
                     idx.source_macs[i].replace(":", ""), int(uni[i])])
    return idx.count, rows


def c_index(path: Path) -> tuple[int, list]:
    out = subprocess.run([str(BIN), "--index", str(path)], capture_output=True, text=True)
    if out.returncode != 0:
        return 0, []
    lines = out.stdout.splitlines()
    head = json.loads(lines[0])
    return head["frames"], [json.loads(x) for x in lines[1:]]


def assert_same_index(path: Path) -> int:
    n_py, rows_py = py_index(path)
    n_c, rows_c = c_index(path)
    assert n_c == n_py
    for i, (a, b) in enumerate(zip(rows_py, rows_c)):
        assert a == b, f"frame {i}: python {a} native {b}"
    return n_py


# ----------------------------------------------------------------------------------------------- synthetic captures
def records(buf: bytes) -> list[tuple[int, int]]:
    out, pos = [], 0
    while pos + 3 <= len(buf) and buf[pos] == 0xAC:
        size = 3 + int.from_bytes(buf[pos + 1:pos + 3], "little")
        if pos + size > len(buf):
            break
        out.append((pos, size))
        pos += size
    return out


def tlvs(rec: bytes) -> list[tuple[int, bytes]]:
    out, i = [], 3
    while i + 3 <= len(rec):
        t, n = rec[i], int.from_bytes(rec[i + 1:i + 3], "little")
        out.append((t, rec[i + 3:i + 3 + n]))
        i += 3 + n
    return out


def build(items: list[tuple[int, bytes]]) -> bytes:
    body = b"".join(bytes([t]) + len(v).to_bytes(2, "little") + v for t, v in items)
    return bytes([0xAC]) + len(body).to_bytes(2, "little") + body


@pytest.fixture(scope="module")
def head() -> bytes:
    p = capture(STEMS[0])
    if not p.exists():
        pytest.skip("capture not available")
    buf = p.read_bytes()
    recs = records(buf)
    return buf[:recs[400][0]]                          # ~100 frames


def test_index_real_captures() -> None:
    for s in STEMS:
        p = capture(s)
        if p.exists():
            assert assert_same_index(p) > 1000


def test_index_truncated_tail(tmp_path: Path, head: bytes) -> None:
    p = tmp_path / "trunc.bin"
    p.write_bytes(head[:-37])
    assert assert_same_index(p) > 50


def test_index_corrupt_record(tmp_path: Path, head: bytes) -> None:
    recs = records(head)
    b = bytearray(head)
    b[recs[200][0]] = 0x00                             # not MAGIC: the scan stops there
    p = tmp_path / "corrupt.bin"
    p.write_bytes(bytes(b))
    assert 0 < assert_same_index(p) < 60


def test_index_unclosed_group(tmp_path: Path, head: bytes) -> None:
    recs = records(head)
    parts = [head[o:o + n] for o, n in recs]
    closing = [i for i, r in enumerate(parts) if int.from_bytes(dict(tlvs(r))[18], "little") & 0x8000]
    del parts[closing[10]]                             # group 11 never closes: dropped
    p = tmp_path / "unclosed.bin"
    p.write_bytes(b"".join(parts))
    assert assert_same_index(p) == len(closing) - 1


def test_index_layout_change_falls_back(tmp_path: Path, head: bytes) -> None:
    recs = records(head)
    parts = [head[o:o + n] for o, n in recs]
    items = tlvs(parts[50])
    items[1], items[2] = items[2], items[1]           # same size, tags in another order: _build_fast gives up
    parts[50] = build(items)
    p = tmp_path / "layout.bin"
    p.write_bytes(b"".join(parts))
    out = subprocess.run([str(BIN), "--index", str(p)], capture_output=True, text=True, check=True).stdout
    assert json.loads(out.splitlines()[0])["vectorised"] is False
    assert assert_same_index(p) > 50


def test_index_group_without_plane0(tmp_path: Path, head: bytes) -> None:
    recs = records(head)
    parts = [head[o:o + n] for o, n in recs]
    seqs = [int.from_bytes(dict(tlvs(r))[18], "little") >> 16 for r in parts]
    g = seqs[100]
    for i, r in enumerate(parts):
        if seqs[i] == g:
            parts[i] = build([(t, (b"\x01" if t == 16 else v)) for t, v in tlvs(r)])   # rpi -> 1
    p = tmp_path / "plane1.bin"
    p.write_bytes(b"".join(parts))
    assert assert_same_index(p) > 50


def test_index_empty_and_tiny(tmp_path: Path) -> None:
    for name, data in (("empty.bin", b""), ("tiny.bin", b"\xac\x00")):
        p = tmp_path / name
        p.write_bytes(data)
        assert c_index(p)[0] == py_index(p)[0] == 0


# ----------------------------------------------------------------------------------------------- the judgment
def test_windows_match_python() -> None:
    for s, fold in zip(STEMS, ["env3", "env1", "env2"]):
        p = capture(s)
        if not p.exists():
            continue
        r = json.loads(subprocess.run([str(BIN), "--fold", fold, "--raw", str(p)], capture_output=True, text=True,
                                      check=True).stdout)
        sp = TF.series(p, 0.0, 61.0, channels=TP.PHYS_CHANNELS)
        X = TP.matrix(sp["S"])
        _, v = TP.judge(X, TP.MODEL, {"fold": fold}, s)
        Xc = np.array([[np.nan if x is None else x for x in row] for row in r["raw"]])
        assert np.array_equal(np.isnan(Xc), np.isnan(X))
        assert np.nanmax(np.abs(Xc - X) / np.maximum(np.nanmax(np.abs(X), axis=1, keepdims=True), 1e-300)) < 1e-9
        assert abs(r["p"] - v["p"]) < 1e-9 and r["label"] == v["label"]
        assert abs(r["T_s"] - sp["T"]) < 1e-12 and abs(r["rate_hz"] - sp["rate_hz"]) < 1e-12


def test_window_outside_capture_is_an_error() -> None:
    p = capture(STEMS[0])
    if not p.exists():
        pytest.skip("capture not available")
    with pytest.raises(ValueError, match="fewer than 2 frames"):
        TF.series(p, 1e6, 1e6 + 61.0)
    r = json.loads(subprocess.run([str(BIN), "--t0", "1000000", str(p)], capture_output=True, text=True,
                                  check=True).stdout)
    assert "fewer than 2 frames" in r["error"]


def test_unknown_fold_and_missing_file() -> None:
    assert subprocess.run([str(BIN), "--fold", "nope", "x.bin"], capture_output=True).returncode == 2
    assert subprocess.run([str(BIN), "/nonexistent.bin"], capture_output=True).returncode == 1


@pytest.mark.skipif(not UNIT.exists(), reason="build/unit_tests not built (make -C native test)")
def test_unit() -> None:
    out = subprocess.run([str(UNIT)], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout


def test_install_reference_matches_stream_phys() -> None:
    """--ref: the room's own install minutes (stream_phys.Reference + stream_phys.judge, the board's calibration)."""
    from backend import stream_phys as SP
    refs = [capture(s) for s in ("20261023_111259", "20261023_111405", "20261023_111510")]
    target = capture(STEMS[0])
    if not all(p.exists() for p in refs + [target]):
        pytest.skip("captures not available")
    minutes = [TP.matrix(TF.series(p, 0.0, 61.0, channels=TP.PHYS_CHANNELS)["S"]) for p in refs]
    ref = SP.Reference(TP.MODEL, minutes)
    v = SP.judge(TP.matrix(TF.series(target, 0.0, 61.0, channels=TP.PHYS_CHANNELS)["S"]), ref, "scnC")
    r = json.loads(subprocess.run([str(BIN), "--fold", "scnC", "--ref", ",".join(map(str, refs)), str(target)],
                                  capture_output=True, text=True, check=True).stdout)
    assert abs(r["p"] - v["p"]) < 1e-9 and r["label"] == v["label"]
