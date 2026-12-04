"""The Realtime tab's stream: the board's CSI all the time, judged every 5 s by the final model
(``backend.realtime_presence``: 13F on the last minute).

Where the CSI comes from:

* **its own stream** -- ``ssh root@<BOARD> /var/csi/csi_stream.sh`` (the script ``capture_mtk_hourly.sh`` deploys),
  over the LAN cable only (``BOARD`` and ``WIRED_IFACE`` in rig.env; streaming over the measured WiFi would feed the
  transfer back into the CSI),
  the stimulus of a capture (``capture_control.PING_INTERVAL``), written to rotating segment files under ``RT_DIR``
  and read back incrementally with ``MTKIndex.extend``. Segments are deleted once read: nothing is kept.
* **a capture's file** -- the board's stream takes one reader (``/var/csi/capture.lock``). When a capture starts on
  this laptop (its script holds ``LOCAL_LOCK``, from the web, cron or a shell) the own stream is stopped at once --
  the script spends several ssh round trips before it reaches the board's lock -- and the capture's growing ``.bin``
  is read instead, so the judgments go on. When the capture's lock is released the own stream starts again.

The board's frame clock counts from boot, so judgments are placed on the wall clock by the arrival time of the frames
(the smallest arrival lag seen, i.e. network and read delay folded in). The status also gives the sampling rate: the
frames per second of the set the model reads (the dominant AP, 2x1, full width).
"""

from __future__ import annotations

import collections
import os
import re
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import capture_control, mtk, realtime_presence, rig

RATE_KEEP_S = 60.0                  # per-second frame counts kept for the sampling rate
POLL_S = 0.2
SEGMENT_BYTES = 16 * 1024 * 1024    # ~90 s of stream at ~180 kB/s
# One ssh stream lasts this long, then the next one starts (a gap of a few seconds an hour). Odd on purpose: no
# capture asks for it (the capture tab caps at 3300 s), so a board process with this argument is one of ours.
# REALTIME_STREAM_SECONDS lengthens it for a recording that must not have that gap (keep it odd and above 3300).
STREAM_SECONDS = int(os.environ.get("REALTIME_STREAM_SECONDS", "3601"))
BOARD_SCRIPT = "/var/csi/csi_stream.sh"
RT_DIR = Path(os.environ.get("REALTIME_DIR", "/tmp/csi-realtime"))
RESTART_BACKOFF_S = 10.0
UNCONFIGURED_RETRY_S = 60.0         # with no wired path in rig.env, look again this often
MAC_FIX_FRAMES = 200                # the dominant AP is fixed once this many frames have been seen
CAPTURE_FRESH_S = 10.0              # a capture file modified this recently is the one being written
# The own stream resumes only once no capture has held the lock for this long: a batch launches its next capture
# within a fraction of a second of the last (gap 0), and grabbing the board in between would only be undone at once.
CAPTURE_SETTLE_S = 5.0
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new", "-o", "LogLevel=ERROR"]
_CAPTURE_NAME = re.compile(r"^\d{8}_\d{6}\.bin$")


class FrameReader:
    """Frames appended to one growing MTK file since the last call.

    ``read`` counts the frames of the set the model reads (``framediff._uniform_selection``): the dominant AP, 2x1
    (both of its transmit chains), full width; the AP is fixed after ``MAC_FIX_FRAMES`` frames and can be handed on
    from the previous segment of the same stream. ``last_ids`` is every frame the last ``read`` took, for the
    presence ring, which picks its own uniform set per window.
    """

    def __init__(self, path: str | Path, mac: str | None = None) -> None:
        self.path = Path(path)
        self.index: mtk.MTKIndex | None = None
        self.done = 0
        self.mac = mac
        self._mac_fixed = mac is not None
        self.records_seen = 0
        self.last_ids = np.zeros(0, dtype=np.int64)   # every frame the last read() took, any MIMO mode / AP

    def skip_to_tail(self, seconds: float) -> None:
        """Start reading near the end of what is already in the file (attaching to a capture mid-way)."""
        if not self._open():
            return
        idx = self.index
        assert idx is not None
        if idx.count:
            last = idx._stamps[-1] / 1e3
            self.done = int(np.searchsorted(idx._stamps / 1e3, last - seconds, side="left"))

    def _open(self) -> bool:
        try:
            if self.index is None:
                if not self.path.exists() or self.path.stat().st_size < mtk.PREFIX_BYTES:
                    return False
                self.index = mtk.MTKIndex(self.path)
            else:
                self.index.extend()
        except (OSError, ValueError, IndexError):
            return False
        return True

    def read(self) -> tuple[np.ndarray, int]:
        """``(times s of the new uniform-set frames, frames read)`` -- the board's clock; empty when nothing is new."""
        empty = (np.zeros(0), 0)
        if not self._open():
            return empty
        idx = self.index
        assert idx is not None
        n = idx.count
        if n <= self.done:
            return empty
        ids = np.arange(self.done, n)
        self.done = n
        self.last_ids = ids
        if not self._mac_fixed:
            counts = collections.Counter(idx.source_macs)
            self.mac = counts.most_common(1)[0][0] if counts else None
            self._mac_fixed = n >= MAC_FIX_FRAMES
        macs = np.asarray(idx.source_macs, dtype=object)[ids]
        keep = ((idx.num_rx_arr[ids] == 2) & (idx.num_tx_arr[ids] == 1) & (macs == self.mac)
                & (idx._bins[ids] == idx.num_subcarriers))
        return idx._stamps[ids[keep]] / 1e3, int(ids.size)


# ---------------------------------------------------------------------- helpers
def flock_held(path: str | Path) -> bool:
    """Whether any process holds a flock on ``path``, read from /proc/locks -- without taking it.

    Taking the lock to test it (``capture_control._lock_busy``) is harmless every ten seconds; five times a second
    it would, now and then, make the capture script's own ``flock -n`` fail and SKIP a capture.
    """
    try:
        st = os.stat(path)
    except OSError:
        return False
    key = f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"
    try:
        with open("/proc/locks") as fh:
            for line in fh:
                parts = line.split()
                if "FLOCK" in parts and "->" not in parts and key in parts:
                    return True
    except OSError:
        return False
    return False


def wired(board: str, iface: str) -> tuple[bool, str]:
    """Whether the board is reached over the cable (``iface``) now -- the own stream runs only then (as captures do)."""
    dev = capture_control.route_dev(board)
    if dev == iface:
        return True, f"cable ({dev})"
    return False, f"no cable: the board is routed via {dev or 'nothing'}, not {iface}"


class SegmentWriter:
    """Copies the ssh stream into segment files, cutting at record boundaries (``magic | length u16 LE | body``)."""

    def __init__(self, stream, directory: Path, segment_bytes: int = SEGMENT_BYTES) -> None:
        self.stream = stream
        self.dir = Path(directory)
        self.segment_bytes = int(segment_bytes)
        self.segments: list[Path] = []
        self.closed: set[Path] = set()
        self.bytes = 0
        self.desynced = False
        self.error: str | None = None   # why the copy stopped before the stream ended (a full disk); None otherwise
        self._lock = threading.Lock()
        self._fh = None
        self._remain = 0          # body bytes left in the current record
        self._carry = b""         # a prefix split across reads
        self._thread = threading.Thread(target=self._run, name="realtime-writer", daemon=True)

    def start(self) -> "SegmentWriter":
        """Open the first segment and start copying the stream."""
        self.dir.mkdir(parents=True, exist_ok=True)
        self._new_segment()
        self._thread.start()
        return self

    def join(self, timeout: float) -> None:
        """Wait up to ``timeout`` s for the copy to end (the stream closed)."""
        self._thread.join(timeout)

    def _new_segment(self) -> None:
        with self._lock:
            if self._fh is not None:
                self._fh.close()
                self.closed.add(self.segments[-1])
            path = self.dir / f"seg_{len(self.segments):05d}.bin"
            self._fh = open(path, "wb", buffering=0)
            self.segments.append(path)
            self._written = 0

    def _boundaries(self, chunk: bytes) -> list[int]:
        """Offsets in ``chunk`` where a record starts."""
        out = []
        data = self._carry + chunk
        base = -len(self._carry)
        pos = 0
        if self._remain:
            take = min(self._remain, len(data))
            self._remain -= take
            pos = take
        while pos < len(data) and not self._remain:
            if len(data) - pos < mtk.PREFIX_BYTES:
                break
            if data[pos] != mtk.MAGIC:
                self.desynced = True
                pos = len(data)
                break
            length = data[pos + 1] | (data[pos + 2] << 8)
            out.append(base + pos)
            body = len(data) - pos - mtk.PREFIX_BYTES
            if body >= length:
                pos += mtk.PREFIX_BYTES + length
            else:
                self._remain = length - body
                pos = len(data)
        self._carry = data[pos:] if (pos < len(data) and not self._remain and not self.desynced) else b""
        return [b for b in out if b >= 0]

    def _run(self) -> None:
        # an unbuffered pipe (bufsize=0) has read, which returns what is there; a buffered one has read1 for that
        read = self.stream.read1 if hasattr(self.stream, "read1") else self.stream.read
        try:
            while True:
                chunk = read(65536)
                if not chunk:
                    break
                cut = None
                if self._written >= self.segment_bytes and not self.desynced:
                    starts = self._boundaries(chunk)
                    cut = starts[0] if starts else None
                elif not self.desynced:
                    self._boundaries(chunk)
                if cut is not None:
                    if cut:
                        self._fh.write(chunk[:cut])
                    self._new_segment()
                    chunk = chunk[cut:]
                self._fh.write(chunk)
                self._written += len(chunk)
                self.bytes += len(chunk)
        except (OSError, ValueError) as exc:
            self.error = f"{type(exc).__name__}: {exc}"
        finally:
            with self._lock:
                if self._fh is not None:
                    self._fh.close()
                    self._fh = None
                if self.segments:
                    self.closed.add(self.segments[-1])


# ---------------------------------------------------------------------- monitor
class RealtimeMonitor:
    """Keeps the stream running and feeds its frames to the presence judgments (``presence``)."""

    def __init__(self, board: str | None = None, wired_iface: str | None = None, capture_dir: str | Path | None = None,
                 local_lock: str = capture_control.LOCAL_LOCK, rt_dir: str | Path = RT_DIR,
                 ping_interval: float = capture_control.PING_INTERVAL) -> None:
        self.board = board or None              # the board's eth0 address on the cable
        self.wired_iface = wired_iface or None  # this laptop's interface on that cable
        self.capture_dir = Path(capture_dir or capture_control.DEFAULT_CAPTURE_DIR)
        self.local_lock = local_lock
        self.rt_dir = Path(rt_dir)
        self.ping_interval = float(ping_interval)
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.enabled = False
        self.state = "stopped"          # stopped | waiting | starting | streaming | capture | error
        self.detail = ""
        self.source: str | None = None  # "stream" | "capture"
        self.source_file: str | None = None
        self.rates: collections.deque = collections.deque()    # (wall t of the second, frames in it)
        self.log: collections.deque = collections.deque(maxlen=80)
        self.started_at: float | None = None
        self.frames = 0
        self._offset: float | None = None
        self._rate_sec: int | None = None
        self._rate_n = 0
        self._proc: subprocess.Popen | None = None
        self._writer: SegmentWriter | None = None
        self._board_pid: int | None = None
        self._board_busy = False        # the board said its lock is held
        self._stream_dir: Path | None = None
        self._reader: FrameReader | None = None
        self._seg_i = 0
        self._next_try = 0.0
        self._free_since: float | None = 0.0   # since when no capture has held LOCAL_LOCK (0: not since we started)
        self.presence = realtime_presence.PresenceJudge()   # 13F every 5 s on the same frames

    # ------------------------------------------------------------------ public
    def start(self) -> None:
        """Start the stream and the presence judgments (it starts with the server; this undoes a stop)."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                self.enabled = True
                return
            self._stop.clear()
            self.enabled = True
            self.started_at = time.time()
            self._next_try = 0.0
            self.state, self.detail = "starting", ""
            self._note("monitor started")
            self.presence.start()
            self._thread = threading.Thread(target=self._run, name="realtime-monitor", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        """Stop the stream (ending it on the board) and the judgments."""
        with self._lock:
            thread = self._thread
            self.enabled = False
            self._stop.set()
        if thread is not None:
            thread.join(timeout=20)
        self.presence.stop()

    def status(self, window_s: float = 900.0, psince: float = 0.0) -> dict[str, Any]:
        """The stream's state and the judgments since ``psince`` (epoch s; at most the last ``window_s``)."""
        presence = self.presence.status(psince, window_s)
        with self._lock:
            now = time.time()
            recent = [n for (t, n) in self.rates if t > now - 6.0]
            return {
                "enabled": self.enabled,
                "state": self.state,
                "detail": self.detail,
                "source": self.source,
                "source_file": self.source_file,
                "board": self.board,
                "now": now,
                "started_at": self.started_at,
                "ping_interval_s": self.ping_interval,
                "sampling_rate_hz": float(np.mean(recent)) if recent else None,
                "frames": self.frames,
                "presence": presence,
                "log": list(self.log)[-30:],
            }

    # ------------------------------------------------------------------ loop
    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                try:
                    self._tick()
                except Exception as exc:  # the loop must not die silently
                    with self._lock:
                        self.state, self.detail = "error", f"{type(exc).__name__}: {exc}"
                        self._note(self.detail)
                    self._stop.wait(1.0)
                self._stop.wait(POLL_S)
        finally:
            self._stop_stream("monitor stopped")
            with self._lock:
                self.state, self.detail, self.source, self.source_file = "stopped", "", None, None

    def _tick(self) -> None:
        if flock_held(self.local_lock):
            self._free_since = None
            if self._proc is not None:
                self._stop_stream("a capture started; the board's stream is handed to it")
            self._follow_capture()
            return
        now = time.time()
        if self._free_since is None:
            self._free_since = now
        if self.source == "capture":
            with self._lock:
                self._note("capture finished; own stream again once no capture follows it")
                self.source, self.source_file = None, None
            self._reader = None
        if self._proc is None and now - self._free_since < CAPTURE_SETTLE_S:
            with self._lock:
                self.state, self.detail = "waiting", "a capture just ended; the own stream resumes unless another follows"
            return
        if self._proc is not None and self._proc.poll() is not None:
            self._drain_stream()
            if self._proc is not None:
                rc = self._proc.poll()
                self._stop_stream(f"stream ended (rc={rc})")
                self._next_try = time.time() + RESTART_BACKOFF_S
        if self._proc is None:
            if time.time() < self._next_try:
                return
            if not self.board or not self.wired_iface:
                with self._lock:
                    self.state, self.detail = "waiting", ("no wired path configured (BOARD and WIRED_IFACE in rig.env): "
                                                          "the stream runs over the LAN cable only")
                self._next_try = time.time() + UNCONFIGURED_RETRY_S
                return
            ok, why = wired(self.board, self.wired_iface)
            if not ok:
                with self._lock:
                    self.state, self.detail = "waiting", why
                self._next_try = time.time() + RESTART_BACKOFF_S
                return
            self._start_stream()
            return
        self._drain_stream()

    # ------------------------------------------------------------------ own stream
    def _start_stream(self) -> None:
        self._stream_dir = self.rt_dir / f"stream_{int(time.time() * 1000)}"
        cmd = ["ssh", *SSH_OPTS, "-o", "ConnectTimeout=5", "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=3",
               f"root@{self.board}",
               f"echo RT_PID $$ >&2; exec {BOARD_SCRIPT} {STREAM_SECONDS} {self.ping_interval:g}"]
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                start_new_session=True, bufsize=0)
        self._proc = proc
        self._board_pid = None
        self._writer = SegmentWriter(proc.stdout, self._stream_dir).start()
        self._seg_i = 0
        self._reader = None
        threading.Thread(target=self._read_stderr, args=(proc,), name="realtime-stderr", daemon=True).start()
        with self._lock:
            self.state, self.detail = "starting", f"ssh root@{self.board} {BOARD_SCRIPT} (stimulus every {self.ping_interval:g} s)"
            self.source, self.source_file = "stream", None
            self._note(f"own stream started (pid {proc.pid})")

    def _read_stderr(self, proc: subprocess.Popen) -> None:
        for raw in iter(proc.stderr.readline, b""):
            line = raw.decode("utf-8", "replace").strip()
            if not line:
                continue
            if line.startswith("RT_PID "):
                try:
                    self._board_pid = int(line.split()[1])
                except (IndexError, ValueError):
                    pass
                continue
            with self._lock:
                self._note(line)
                if "FATAL" in line:
                    self.state, self.detail = "error", line
                if "another capture already running" in line:
                    self._board_busy = True

    def _drain_stream(self) -> None:
        w = self._writer
        if w is None:
            return
        if w.desynced:
            # never seen: the driver hands out whole records. Without the framing no segment can be cut, so start over.
            self._stop_stream("the stream lost its record framing; restarting it")
            self._next_try = time.time() + 1.0
            return
        if w.error is not None:
            # the copy stopped (most likely the disk under rt_dir is full): no frame would reach the judgments again
            why = f"writing the stream to {self.rt_dir} failed ({w.error})"
            self._stop_stream(why + f"; trying again in {RESTART_BACKOFF_S:g} s")
            self._next_try = time.time() + RESTART_BACKOFF_S
            with self._lock:
                self.state, self.detail = "error", why
            return
        while True:
            with w._lock:
                if self._seg_i >= len(w.segments):
                    return
                path = w.segments[self._seg_i]
                closed = path in w.closed
            if self._reader is None or self._reader.path != path:
                self._reader = FrameReader(path, mac=self._reader.mac if self._reader else None)
            got = self._consume(self._reader)
            if got or not closed:
                if not closed:
                    return
                continue
            # a closed segment read to its end: drop it, go on to the next
            try:
                path.unlink()
            except OSError:
                pass
            self._seg_i += 1

    def _board(self, command: str, timeout: float = 10.0) -> str:
        try:
            res = subprocess.run(["ssh", *SSH_OPTS, "-o", "ConnectTimeout=5", f"root@{self.board}", command],
                                 capture_output=True, text=True, timeout=timeout)
            return (res.stdout.strip() or res.stderr.strip() or f"rc={res.returncode}").replace("\n", " ")
        except (subprocess.TimeoutExpired, OSError) as exc:
            return f"ssh failed: {exc}"

    def _end_board_run(self, pid: int | None) -> str:
        """End our run on the board -- the script and every process under it -- while it is still one tree.

        Killing the local ssh is not enough (measured 2026-11-09): BusyBox ``timeout`` leaves a watcher child per
        command, and those, with ping, keep ``/var/csi/capture.lock`` open for up to an hour after the script is
        gone -- the next capture would fail with "another capture already running". So this runs *before* the local
        ssh is killed, while the run's processes still hang under its PID: disarm (the lock is still ours, so the
        driver is ours to disarm), then TERM and KILL the whole tree. Our runs are also found by their odd duration
        (the bracket keeps the pattern from matching this very command line).
        """
        cmd = (f"IW={capture_control.BOARD_IW}; P='{pid or ''}'; "
               "tree() { for c in $(pgrep -P \"$1\"); do tree \"$c\"; echo \"$c\"; done; }; "
               "{ [ -n \"$P\" ] && kill -0 \"$P\" 2>/dev/null; } "
               f"|| P=$(pgrep -f '[c]si_stream.sh {STREAM_SECONDS} ' | head -1); "
               "if [ -n \"$P\" ]; then $IW wlan0 driver 'set_csi 0' >/dev/null 2>&1; all=\"$(tree $P) $P\"; "
               "kill $all 2>/dev/null; sleep 0.3; kill -9 $all 2>/dev/null; fi; "
               f"i=0; while [ -n \"$(fuser {capture_control.BOARD_LOCK} 2>/dev/null)\" ] && [ $i -lt 20 ]; do "
               "sleep 0.1; i=$((i+1)); done; "
               f"echo \"run $P ended; lock now held by: [$(fuser {capture_control.BOARD_LOCK} 2>/dev/null | tr -s ' ')]\"")
        return self._board(cmd)

    def _clear_stale_lock(self) -> str:
        """The board refused our stream because its lock is held, and no capture runs here (``LOCAL_LOCK`` is free):
        every capture starts on this laptop and holds that lock first, so the holders are leftovers of a run that
        died (ours before a server restart, or a capture killed outright). Disarm, then end them."""
        lock = capture_control.BOARD_LOCK
        cmd = (f"pids=$(fuser {lock} 2>/dev/null); if [ -n \"$pids\" ]; then "
               f"{capture_control.BOARD_IW} wlan0 driver 'set_csi 0' >/dev/null 2>&1; kill $pids 2>/dev/null; sleep 0.5; "
               f"kill -9 $pids 2>/dev/null; fi; echo \"was held by: $pids; now: $(fuser {lock} 2>/dev/null || true)\"")
        return self._board(cmd)

    def _stop_stream(self, reason: str) -> None:
        proc = self._proc
        if proc is None:
            return
        # Just started: wait for the board to say which PID the run has (its first stderr line), so it can be ended.
        deadline = time.time() + 3.0
        while self._board_pid is None and proc.poll() is None and time.time() < deadline:
            time.sleep(0.05)
        pid = self._board_pid
        if self.board and proc.poll() is None:
            out = self._end_board_run(pid)          # outside the lock: status() must not wait on ssh
            with self._lock:
                self._note("board: " + out)
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
        elif self.board and self._board_busy:
            if not flock_held(self.local_lock):
                out = self._clear_stale_lock()
                with self._lock:
                    self._note("board lock held with no capture running here; cleared it -- " + out)
            self._board_busy = False
        if self._writer is not None:
            self._writer.join(timeout=2)
        if self._stream_dir is not None:
            for p in self._stream_dir.glob("seg_*.bin"):
                try:
                    p.unlink()
                except OSError:
                    pass
            try:
                self._stream_dir.rmdir()
            except OSError:
                pass
        with self._lock:
            self._note(reason)
        self._proc, self._writer, self._board_pid, self._stream_dir = None, None, None, None
        if self.source == "stream":
            self._reader = None

    # ------------------------------------------------------------------ capture's file
    def _follow_capture(self) -> None:
        newest, mtime = None, 0.0
        try:
            for p in self.capture_dir.iterdir():
                if _CAPTURE_NAME.match(p.name):
                    m = p.stat().st_mtime
                    if m > mtime:
                        newest, mtime = p, m
        except OSError:
            pass
        fresh = newest is not None and time.time() - mtime < CAPTURE_FRESH_S
        if not fresh:
            with self._lock:
                self.source, self.state = "capture", "capture"
                self.detail = ("a capture is running, but no capture file is growing here (still waking the board, "
                               "or recording over WiFi on the board) -- no frames until it is")
            return
        if self._reader is None or self._reader.path != newest:
            self._reader = FrameReader(newest, mac=self._reader.mac if self._reader else None)
            self._reader.skip_to_tail(2.0)
            with self._lock:
                self.source, self.source_file = "capture", newest.name
                self._note(f"following the capture's file {newest.name}")
        self._consume(self._reader)
        with self._lock:
            self.state, self.detail = "capture", f"reading the running capture's file {newest.name}"

    # ------------------------------------------------------------------ frames -> values
    def _consume(self, reader: FrameReader) -> int:
        """Read the reader's new frames into the presence ring and count the sampling rate; returns frames read."""
        t, n = reader.read()
        if n == 0:
            return 0
        now = time.time()
        if t.size:
            lag = now - t[-1]
            if self._offset is None or lag < self._offset or lag > self._offset + 5.0:
                self._offset = lag
        off = self._offset if self._offset is not None else now - (t[-1] if t.size else 0.0)
        if reader.index is not None:
            try:
                self.presence.feed(reader.path, reader.index, reader.last_ids, off)
            except Exception as exc:  # the stream goes on whatever the presence ring does
                with self._lock:
                    self._note(f"presence ring: {type(exc).__name__}: {exc}")
        with self._lock:
            self.frames += int(t.size)
            # frames of the uniform set per wall-clock second; a second closes when a later one starts
            secs, counts = np.unique(np.floor(t + off).astype(np.int64), return_counts=True)
            for sec, cnt in zip(secs.tolist(), counts.tolist()):
                if self._rate_sec is None:
                    self._rate_sec, self._rate_n = sec, cnt
                elif sec > self._rate_sec:
                    self.rates.append((float(self._rate_sec), self._rate_n))
                    for gap in range(self._rate_sec + 1, min(sec, self._rate_sec + 30)):
                        self.rates.append((float(gap), 0))
                    self._rate_sec, self._rate_n = sec, cnt
                else:
                    self._rate_n += cnt
            if self.source == "stream" and self.state != "streaming" and t.size:
                self.state, self.detail = "streaming", f"own stream from {self.board}, stimulus every {self.ping_interval:g} s"
            while self.rates and self.rates[0][0] < now - RATE_KEEP_S:
                self.rates.popleft()
        return n

    def _note(self, text: str) -> None:
        self.log.append(f"{time.strftime('%H:%M:%S')}  {text}")


# ---------------------------------------------------------------------- singleton
_monitor: RealtimeMonitor | None = None
_monitor_lock = threading.Lock()


def monitor() -> RealtimeMonitor:
    """The process-wide monitor, configured like the capture manager (``BOARD``, ``WIRED_IFACE`` and ``CAPTURE_DIR``
    from ``backend.rig``, ``CAPTURE_LOCK``) plus ``REALTIME_DIR``."""
    global _monitor
    with _monitor_lock:
        if _monitor is None:
            env = os.environ
            _monitor = RealtimeMonitor(board=rig.get("BOARD"), wired_iface=rig.get("WIRED_IFACE"),
                                       capture_dir=rig.get("CAPTURE_DIR"),
                                       local_lock=env.get("CAPTURE_LOCK", capture_control.LOCAL_LOCK))
        return _monitor
