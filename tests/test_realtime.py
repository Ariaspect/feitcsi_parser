"""backend.realtime: reading a growing MTK file, cutting the stream into segments, the capture lock, following a
running capture, and the status API -- all on synthetic MTK streams, no board."""

from __future__ import annotations

import errno
import fcntl
import os
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import realtime, realtime_presence
from backend.mtk import MAGIC, MTKIndex
from backend.realtime import FrameReader, RealtimeMonitor, SegmentWriter, flock_held
from tests.test_mtk import band, group_records

FS = 43.0
STATUS_KEYS = {"enabled", "state", "detail", "source", "source_file", "board", "now", "started_at", "ping_interval_s",
               "sampling_rate_hz", "frames", "presence", "log"}


def mtk_stream(seconds: float, *, start: float = 0.0, seed: int = 0, t0_ms: int = 5_000_000) -> bytes:
    """Frames at 43 Hz from one AP at both transmit chains (2x1, full width): chain 1 = chain 0 x 0.6 + noise."""
    rng = np.random.default_rng(seed)
    h0 = band(seed=1)
    out = []
    i0 = int(round(start * FS))
    for i in range(i0, i0 + int(round(seconds * FS))):
        t = i / FS
        noise = rng.normal(0, 25, h0.size) + 1j * rng.normal(0, 25, h0.size)
        h1 = np.where(h0 != 0, np.round(h0 * 0.6 + noise), 0)
        out.append(group_records(i + 1, {(0, 0): h0, (1, 0): h1}, ts=t0_ms + int(round(1000 * t))))
    return b"".join(out)


# ---------------------------------------------------------------------- reading
def test_a_growing_file_is_read_once_frame_by_frame(tmp_path: Path) -> None:
    blob = mtk_stream(4.0)
    path = tmp_path / "grow.bin"
    path.write_bytes(blob[: len(blob) // 2 + 17])   # mid-record
    rd = FrameReader(path)
    t1, n1 = rd.read()
    with path.open("ab") as fh:
        fh.write(blob[len(blob) // 2 + 17:])
    t2, n2 = rd.read()
    assert rd.read()[1] == 0
    whole_t, whole_n = FrameReader(tmp_path / "grow.bin").read()
    assert n1 + n2 == whole_n == whole_t.size == int(4 * FS)
    np.testing.assert_array_equal(np.concatenate([t1, t2]), whole_t)


def test_frames_from_another_sender_are_left_out(tmp_path: Path) -> None:
    ours = mtk_stream(6.0)
    other = group_records(9000, {(0, 0): band(seed=5), (1, 0): band(seed=6)}, ts=5_000_000, mac="aa:bb:cc:dd:ee:ff")
    path = tmp_path / "mixed.bin"
    path.write_bytes(other + ours)
    t, n = FrameReader(path).read()
    assert n == t.size + 1


class _Chunks:
    """A pipe that hands out the bytes in uneven pieces."""

    def __init__(self, blob: bytes, seed: int = 0) -> None:
        self.blob, self.pos, self.rng = blob, 0, np.random.default_rng(seed)

    def read1(self, n: int) -> bytes:
        k = int(self.rng.integers(1, 3000))
        out = self.blob[self.pos:self.pos + min(n, k)]
        self.pos += len(out)
        return out


def test_segments_are_cut_between_records_and_lose_nothing(tmp_path: Path) -> None:
    blob = mtk_stream(8.0)
    w = SegmentWriter(_Chunks(blob), tmp_path / "seg", segment_bytes=60_000).start()
    w.join(timeout=10)
    assert len(w.segments) > 3 and set(w.segments) == w.closed and not w.desynced
    data = [p.read_bytes() for p in w.segments]
    assert b"".join(data) == blob
    assert all(d[0] == MAGIC for d in data)
    frames = sum(MTKIndex(p).count for p in w.segments)
    assert frames >= int(8 * FS) - (len(w.segments) - 1)   # at most the group straddling each cut


class _FullDisk:
    """A segment file on a full disk."""

    def write(self, data: bytes) -> int:
        raise OSError(errno.ENOSPC, "No space left on device")

    def close(self) -> None:
        pass


class _Ended:
    """An ssh process that has exited."""

    def poll(self) -> int:
        return 0


def test_a_full_disk_stops_the_stream_with_an_error_not_silently(tmp_path: Path) -> None:
    w = SegmentWriter(_Chunks(mtk_stream(2.0)), tmp_path / "rt" / "stream_1")
    w.dir.mkdir(parents=True)
    w._new_segment()
    w._fh = _FullDisk()
    w._thread.start()
    w.join(timeout=5)
    assert w.error is not None and "No space left" in w.error
    m = RealtimeMonitor(board=None, capture_dir=tmp_path, local_lock=str(tmp_path / "lock"), rt_dir=tmp_path / "rt")
    m._proc, m._writer, m._stream_dir = _Ended(), w, w.dir
    m._drain_stream()
    s = m.status()
    assert s["state"] == "error" and "No space left" in s["detail"] and m._proc is None
    assert m._next_try > 0 and not w.dir.exists()


# ---------------------------------------------------------------------- the capture lock
def test_a_held_lock_is_seen_without_taking_it(tmp_path: Path) -> None:
    lock = tmp_path / "mtk-capture.lock"
    lock.touch()
    assert not flock_held(lock)
    fd = os.open(lock, os.O_WRONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        assert flock_held(lock)
    finally:
        os.close(fd)
    assert not flock_held(lock)
    assert not flock_held(tmp_path / "missing.lock")


def test_the_monitor_reads_a_running_capture_and_lets_go_when_it_ends(tmp_path: Path) -> None:
    caps = tmp_path / "captures"
    caps.mkdir()
    lock = tmp_path / "mtk-capture.lock"
    lock.touch()
    cap = caps / "20261109_120000.bin"
    cap.write_bytes(mtk_stream(3.0))
    m = RealtimeMonitor(board=None, capture_dir=caps, local_lock=str(lock), rt_dir=tmp_path / "rt")
    m.presence = realtime_presence.PresenceJudge(ref_path=tmp_path / "ref.npz")
    fd = os.open(lock, os.O_WRONLY)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        m._tick()                                   # attaches near the file's end
        attached = m.frames
        assert 0 < attached < int(3 * FS)
        with cap.open("ab") as fh:
            fh.write(mtk_stream(9.0, start=3.0))
        m._tick()
        s = m.status(window_s=3600)
        assert set(s) == STATUS_KEYS
        assert s["source"] == "capture" and s["source_file"] == cap.name and s["state"] == "capture"
        assert s["frames"] - attached == int(9 * FS)                  # every new frame, once
        assert m.presence.ring.last_stamp() == int(MTKIndex(cap)._stamps[-1])   # and on to the presence ring
    finally:
        os.close(fd)
    m._tick()                                       # the capture let go: a batch's next capture may follow at once
    s = m.status()
    assert s["source"] is None and s["state"] == "waiting" and "just ended" in s["detail"]
    m._free_since -= realtime.CAPTURE_SETTLE_S     # none did; no wired path here, so it waits for one
    m._tick()
    assert m.status()["state"] == "waiting" and "no wired path configured" in m.status()["detail"]


def test_a_capture_that_is_not_growing_here_is_reported(tmp_path: Path) -> None:
    lock = tmp_path / "mtk-capture.lock"
    lock.touch()
    m = RealtimeMonitor(board=None, capture_dir=tmp_path, local_lock=str(lock), rt_dir=tmp_path / "rt")
    fd = os.open(lock, os.O_WRONLY)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        m._tick()
    finally:
        os.close(fd)
    assert m.state == "capture" and "WiFi" in m.detail


# ---------------------------------------------------------------------- API
def test_the_api_reports_the_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.app import app

    m = RealtimeMonitor(board=None, capture_dir=tmp_path, local_lock=str(tmp_path / "l.lock"), rt_dir=tmp_path / "rt")
    m.presence = realtime_presence.PresenceJudge(ref_path=tmp_path / "ref.npz")
    monkeypatch.setattr(realtime, "_monitor", m)
    s = TestClient(app).get("/api/realtime/status", params={"window_s": 600, "psince": 0}).json()
    assert set(s) == STATUS_KEYS
    assert s["enabled"] is False and s["state"] == "stopped" and s["source"] is None and s["frames"] == 0
    assert s["ping_interval_s"] == 0.02 and s["sampling_rate_hz"] is None
    assert s["presence"]["model"] == realtime_presence.MODEL and s["presence"]["rows"] == []
