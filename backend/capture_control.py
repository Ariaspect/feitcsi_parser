"""Start, stop and batch the one-minute captures from the web, so the operator at the laptop needs no shell.

The capture itself is ``scripts/capture_mtk_hourly.sh``, unchanged: it wakes and arms the board over the cable and the
serial console -- or, with no cable and this laptop on the board's AP, reaches it over WiFi and has it record on the
board, fetched after the capture -- streams the CSI into ``captures/<stamp>.bin`` and grabs webcam frames beside it.
The rig (board address, wired interface, AP, webcam) is ``backend.rig``'s: ``rig.env`` or the environment, the same
values the script reads. This module only *runs* that script and reads its log:

* one job at a time -- ``count`` captures of ``duration_s`` each, a ``delay_s`` countdown before the first (the
  operator has to leave the room) and ``gap_s`` between them;
* each run in its own process group, so one signal stops every local process of a run at once (wrapper, webcam
  grabber, ssh) -- the lesson of 2026-09-17, when killing the wrapper alone left three running;
* after a stop, the board is cleaned explicitly: the stream there outlives its ssh, so the PIDs holding
  ``/var/csi/capture.lock`` are killed and the driver disarmed, and the partial ``.bin`` is removed;
* ``RETAIN_DAYS=0`` for web-started runs: the files in ``captures/`` are the only copy, and nothing is pruned.

The captures stay in ``captures/`` (``CAPTURE_DIR``), where the web lists them. Everything the UI shows comes from the
script's own log (``captures/mtk_capture.log``: START / WAKE / LINK / DONE / FAIL / SKIP / ABORT / LABEL lines).
"""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import signal
import socket
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from . import rig

REPO = rig.REPO
DEFAULT_SCRIPT = REPO / "scripts" / "capture_mtk_hourly.sh"
DEFAULT_CAPTURE_DIR = REPO / "captures"       # the script's own default, and the directory the web lists
LOCAL_LOCK = "/tmp/mtk-capture.lock"          # the script's flock; busy = a capture is running, ours or not
FRAME_TMP = "/tmp/csi-frames"
BOARD_WIFI_CACHE = ".board_wlan0"             # in the capture dir: "<ip> <mac>" of the board's wlan0, kept by wired runs
# The rig keys handed to the script as this server read them (empty = off), so both act on the same values.
RIG_KEYS = ("BOARD", "WIRED_IFACE", "WIFI_SSID", "BOARD_WIFI", "WEBCAM_DEV")
BOARD_LOCK = "/var/csi/capture.lock"
BOARD_IW = "/var/iwtools/iw-priv"

LIMITS = {"duration_s": (10, 3300), "delay_s": (0, 3600), "count": (1, 200), "gap_s": (0, 3600)}
# Stimulus ping interval on the board, FIXED since 2026-10-12. The board-side stream script's own default is 0.05 s
# (~19 Hz of CSI); capture_mtk_hourly.sh passes 0.02 s (~42 Hz, 40-44 Hz), the rate of every capture in the
# dataset, and the final model was trained at that rate (it judges no window under 30 Hz). Not exposed on purpose.
PING_INTERVAL = 0.02
TEXT_MAX = 200
LOG_TAIL = 80
POLL_S = 0.5
STOP_GRACE_S = 5.0
# A run may legitimately outlive its duration by a lot: serial wake (~165 s), six ssh attempts, the fetch of a WiFi
# capture, labelling. Past this it is declared hung and killed.
RUN_OVERHEAD_S = 900.0
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new", "-o", "LogLevel=ERROR"]
HOST = socket.gethostname()


@dataclass
class Job:
    duration_s: int
    delay_s: int
    count: int
    gap_s: int
    room: str | None
    scenario: str | None
    note: str | None
    label: bool                     # person detections for the frames after each capture (scripts/label_frames.sh)
    presence: str | None            # operator's ground truth: "occupied" | "empty" | None (not stated)
    created_at: float


@dataclass
class Run:
    index: int
    started_at: float
    pid: int | None = None
    stamp: str | None = None
    capture_started_at: float | None = None     # when the script logged START
    ended_at: float | None = None
    rc: int | None = None
    outcome: str = "running"                   # running | done | failed | skipped | aborted | cancelled | hung
    summary: str = ""
    sidecar: str | None = None
    link: str | None = None                    # "wired" | "wifi", from the script's LINK line
    board: str | None = None                   # the address the script reached the board at
    spool: str | None = None                   # WiFi only: the file the board records into


@dataclass
class Preflight:
    checked_at: float | None = None
    board_reachable: bool | None = None
    link: str | None = None                    # "wired" | "wifi" | "none": what a capture started now would use
    link_detail: str | None = None             # why, for the tooltip
    board_address: str | None = None
    webcam_busy: bool | None = None
    webcam_holder: str | None = None
    disk_free_mb: int | None = None
    capture_lock_busy: bool | None = None
    checking: bool = False


def _clean_text(value: str | None, name: str) -> str | None:
    if value is None:
        return None
    value = " ".join(str(value).split())
    if not value:
        return None
    if len(value) > TEXT_MAX:
        raise ValueError(f"{name} is longer than {TEXT_MAX} characters")
    return value


class CaptureManager:
    """One capture job at a time; everything observable through :meth:`status`."""

    def __init__(self, script: Path | str = DEFAULT_SCRIPT, capture_dir: Path | str | None = None,
                 board: str | None = None, wired_iface: str | None = None, wifi_ssid: str | None = None,
                 board_wifi: str | None = None, webcam_dev: str | None = None,
                 local_lock: str = LOCAL_LOCK, frame_tmp: str = FRAME_TMP) -> None:
        self.script = Path(script)
        self.capture_dir = Path(capture_dir or DEFAULT_CAPTURE_DIR)
        self.board = board or None              # the board's eth0 address on the cable
        self.wired_iface = wired_iface or None  # this laptop's interface on that cable
        self.wifi_ssid = wifi_ssid or None      # the board's AP
        self.board_wifi = board_wifi or None    # the board's wlan0 address (else the wired runs' record)
        self.webcam_dev = webcam_dev or None
        self.local_lock = local_lock
        self.frame_tmp = Path(frame_tmp)
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen | None = None
        self._log_offset = 0
        self.state = "idle"            # idle | countdown | starting | waking | running | finishing | between | stopping
        self.job: Job | None = None
        self.runs: list[Run] = []
        self.current: Run | None = None
        self.countdown_until: float | None = None
        self.error: str | None = None
        self.log: list[str] = []
        self.preflight = Preflight()
        self._preflight_thread: threading.Thread | None = None

    # ------------------------------------------------------------------ public
    def start(self, *, duration_s: int = 60, delay_s: int = 10, count: int = 1, gap_s: int = 0,
              room: str | None = None, scenario: str | None = None, note: str | None = None,
              label: bool = False, presence: str | None = None) -> None:
        values = {"duration_s": int(duration_s), "delay_s": int(delay_s), "count": int(count), "gap_s": int(gap_s)}
        for key, (lo, hi) in LIMITS.items():
            if not lo <= values[key] <= hi:
                raise ValueError(f"{key} must be between {lo} and {hi}, got {values[key]}")
        presence = _clean_text(presence, "presence")
        if presence not in (None, "occupied", "empty"):
            raise ValueError(f"presence must be 'occupied', 'empty' or unset, got {presence!r}")
        job = Job(**values, room=_clean_text(room, "room"), scenario=_clean_text(scenario, "scenario"),
                  note=_clean_text(note, "note"), label=bool(label), presence=presence,
                  created_at=time.time())
        if not self.script.is_file():
            raise RuntimeError(f"capture script not found: {self.script}")
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError("a capture job is already running; stop it first")
            if self._lock_busy():
                raise RuntimeError("a capture is already running outside this page (cron or a shell); wait for it or stop it there")
            self._stop.clear()
            self.job = job
            self.runs = []
            self.current = None
            self.error = None
            self.log = []
            self.state = "countdown" if job.delay_s > 0 else "starting"
            # Published here, not only by the worker: a status read in the few
            # milliseconds before the thread runs must already show the countdown.
            self.countdown_until = time.time() + job.delay_s if job.delay_s > 0 else None
            self._note(f"job: {job.count} x {job.duration_s} s, delay {job.delay_s} s, gap {job.gap_s} s, "
                       f"stimulus every {PING_INTERVAL:g} s"
                       + (f", GT {job.presence}" if job.presence else "")
                       + (f", scenario '{job.scenario}'" if job.scenario else "")
                       + (", labelling frames" if job.label else ""))
            self._thread = threading.Thread(target=self._worker, args=(job,), name="capture-job", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        """Stop the running capture and the rest of the job; returns when the worker has cleaned up."""
        with self._lock:
            thread = self._thread
            if thread is None or not thread.is_alive():
                return
            self._note("stop requested")
            self._stop.set()
            if self.state in ("countdown", "between"):
                self.state = "stopping"
        thread.join(timeout=STOP_GRACE_S + 40.0)

    def status(self) -> dict[str, Any]:
        self._refresh_preflight()
        with self._lock:
            now = time.time()
            cur = self.current
            current = None
            if cur is not None:
                base = cur.capture_started_at or cur.started_at
                current = {**asdict(cur), "elapsed_s": round(now - base, 1),
                           "duration_s": self.job.duration_s if self.job else None}
            remaining = max(0.0, self.countdown_until - now) if self.countdown_until else None
            return {
                "state": self.state,
                "busy": self._thread is not None and self._thread.is_alive(),
                "job": asdict(self.job) if self.job else None,
                "runs": [asdict(r) for r in self.runs],
                "current": current,
                "countdown_remaining_s": None if remaining is None else round(remaining, 1),
                "error": self.error,
                "preflight": asdict(self.preflight),
                "log": self.log[-LOG_TAIL:],
                "script": str(self.script),
                "capture_dir": str(self.capture_dir),
                "board": self.board,
                "wired_iface": self.wired_iface,
                "wifi_ssid": self.wifi_ssid,
                "webcam_dev": self.webcam_dev,
                "limits": LIMITS,
                "ping_interval": PING_INTERVAL,
                "host": HOST,
            }

    # ------------------------------------------------------------------ worker
    def _worker(self, job: Job) -> None:
        try:
            for i in range(job.count):
                if self._stop.is_set():
                    break
                wait = job.delay_s if i == 0 else job.gap_s
                if wait > 0 and not self._countdown(wait, "countdown" if i == 0 else "between"):
                    break
                if self._stop.is_set():
                    break
                run = self._launch(job, i)
                self._follow(run, job)
                if self._stop.is_set():
                    break
                if run.outcome != "done":
                    with self._lock:
                        self.error = run.summary or f"capture {i + 1} ended with rc={run.rc}"
                    break
        except Exception as exc:  # the worker must never die silently
            with self._lock:
                self.error = f"capture worker failed: {exc!r}"
                self._note(self.error)
        finally:
            with self._lock:
                if self._stop.is_set() and self.error is None:
                    self._note("job stopped")
                self.state = "idle"
                self.current = None
                self._proc = None
                self.countdown_until = None
                self._thread = None

    def _countdown(self, seconds: float, state: str) -> bool:
        deadline = time.time() + seconds
        with self._lock:
            self.state = state
            self.countdown_until = deadline
        while time.time() < deadline:
            if self._stop.is_set():
                with self._lock:
                    self.countdown_until = None
                return False
            time.sleep(min(0.2, max(0.0, deadline - time.time())))
        with self._lock:
            self.countdown_until = None
        return True

    def _launch(self, job: Job, index: int) -> Run:
        env = os.environ.copy()
        env.update({
            "CAPTURE_DIR": str(self.capture_dir),
            "CAPTURE_LOCK": self.local_lock,
            "CV": "1" if job.label else "0",
            "RETAIN_DAYS": "0",
            "PING_INTERVAL": f"{PING_INTERVAL:g}",
        })
        rig_values = (self.board, self.wired_iface, self.wifi_ssid, self.board_wifi, self.webcam_dev)
        env.update({key: value or "" for key, value in zip(RIG_KEYS, rig_values)})
        self.capture_dir.mkdir(parents=True, exist_ok=True)
        log_path = self._script_log()
        self._log_offset = log_path.stat().st_size if log_path.exists() else 0
        stderr_path = self.capture_dir / "web_capture.stderr"
        stderr = open(stderr_path, "ab")
        try:
            proc = subprocess.Popen(
                [str(self.script), "--duration", str(job.duration_s)],
                cwd=str(self.script.parent.parent), env=env,
                stdin=subprocess.DEVNULL, stdout=stderr, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        finally:
            stderr.close()
        run = Run(index=index, started_at=time.time(), pid=proc.pid)
        with self._lock:
            self._proc = proc
            self.current = run
            self.runs.append(run)
            self.state = "starting"
            self._note(f"capture {index + 1}/{job.count}: launched {self.script.name} --duration {job.duration_s} (pid {proc.pid})")
        return run

    def _follow(self, run: Run, job: Job) -> None:
        proc = self._proc
        assert proc is not None
        hard_deadline = run.started_at + job.duration_s + RUN_OVERHEAD_S
        while True:
            self._read_script_log(run)
            rc = proc.poll()
            if rc is not None:
                self._read_script_log(run)
                self._finish(run, rc, job)
                return
            if self._stop.is_set():
                self._terminate(run, proc, "cancelled")
                return
            if time.time() > hard_deadline:
                with self._lock:
                    self._note(f"capture {run.index + 1} exceeded {job.duration_s + RUN_OVERHEAD_S:.0f} s, killing it")
                self._terminate(run, proc, "hung")
                return
            time.sleep(POLL_S)

    def _finish(self, run: Run, rc: int, job: Job) -> None:
        with self._lock:
            run.rc = rc
            run.ended_at = time.time()
            if run.outcome == "running":
                head = run.summary.split()[0] if run.summary else ""
                if head == "DONE" and rc == 0:
                    run.outcome = "done"
                elif head == "SKIP":
                    run.outcome = "skipped"
                elif head == "ABORT":
                    run.outcome = "aborted"
                else:
                    run.outcome = "failed" if (rc != 0 or not run.stamp) else "done"
                if not run.summary:
                    run.summary = f"script exited rc={rc} without a DONE line" if run.outcome != "done" else ""
            self.state = "finishing"
            self._note(f"capture {run.index + 1}: {run.outcome}" + (f" -- {run.summary}" if run.summary else ""))
        if run.outcome == "done" and run.stamp and (job.room or job.scenario or job.note or job.presence):
            self._write_sidecar(run, job)

    # ------------------------------------------------------------------ stop path
    def _terminate(self, run: Run, proc: subprocess.Popen, outcome: str) -> None:
        with self._lock:
            self.state = "stopping"
        try:
            pgid = os.getpgid(proc.pid)
        except ProcessLookupError:
            pgid = None
        if pgid is not None:
            try:
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        deadline = time.time() + STOP_GRACE_S
        while proc.poll() is None and time.time() < deadline:
            time.sleep(0.1)
        if proc.poll() is None and pgid is not None:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=5)
        self._read_script_log(run)
        with self._lock:
            run.rc = proc.returncode
            run.ended_at = time.time()
            run.outcome = outcome
            self._note(f"capture {run.index + 1}: local processes stopped (pgid {pgid})")
        self._cleanup_after_stop(run)

    def _cleanup_after_stop(self, run: Run) -> None:
        """What a local kill does not do: disarm the board, drop the partial files."""
        board = run.board or self.board
        if board:
            cmd = (f"pids=$(fuser {BOARD_LOCK} 2>/dev/null); [ -n \"$pids\" ] && kill $pids 2>/dev/null; "
                   f"pkill -x ping 2>/dev/null; {BOARD_IW} wlan0 driver 'set_csi 0' >/dev/null 2>&1; sleep 1; "
                   + (f"rm -f '{run.spool}'; " if run.spool else "")
                   + f"left=$(fuser {BOARD_LOCK} 2>/dev/null); [ -z \"$left\" ] && echo clean || echo \"still held: $left\"")
            out = self._ssh(f"root@{board}", cmd, timeout=25)
            with self._lock:
                self._note(f"board cleanup: {out}")
        if run.stamp:
            partial = self.capture_dir / f"{run.stamp}.bin"
            removed = []
            if partial.exists():
                partial.unlink()
                removed.append(partial.name)
            frames = self.frame_tmp / run.stamp
            if frames.is_dir():
                shutil.rmtree(frames, ignore_errors=True)
                removed.append(f"{frames.name}/ frames")
            archive = self.capture_dir / f"{run.stamp}_frames.tar"
            if archive.exists():
                archive.unlink()
                removed.append(archive.name)
            with self._lock:
                self._note("partial capture removed: " + (", ".join(removed) if removed else "nothing to remove"))

    def _ssh(self, host: str, command: str, timeout: float) -> str:
        try:
            res = subprocess.run(["ssh", *SSH_OPTS, "-o", f"ConnectTimeout={int(min(10, timeout))}", host, command],
                                 capture_output=True, text=True, timeout=timeout)
            text = (res.stdout.strip() or res.stderr.strip() or f"rc={res.returncode}")
            return text.splitlines()[-1] if text else f"rc={res.returncode}"
        except subprocess.TimeoutExpired:
            return "timed out"
        except OSError as exc:
            return f"ssh failed: {exc}"

    # ------------------------------------------------------------------ log reading
    def _script_log(self) -> Path:
        return self.capture_dir / "mtk_capture.log"

    def _read_script_log(self, run: Run) -> None:
        path = self._script_log()
        if not path.exists():
            return
        with open(path, "rb") as fh:
            fh.seek(self._log_offset)
            chunk = fh.read()
        if not chunk:
            return
        self._log_offset += len(chunk)
        for raw in chunk.decode("utf-8", "replace").splitlines():
            line = raw.rstrip()
            if not line:
                continue
            with self._lock:
                self.log.append(line)
                if len(self.log) > 4 * LOG_TAIL:
                    del self.log[: len(self.log) - 2 * LOG_TAIL]
                # "YYYY-mm-dd HH:MM:SS  TAG ..." -- 19 characters of clock, two spaces, then the line proper.
                body = line[21:] if len(line) > 21 and line[19:21] == "  " else line
                tag = body.split()[0] if body.split() else ""
                if tag == "START":
                    parts = body.split()
                    if len(parts) > 1 and parts[1].endswith(".bin"):
                        run.stamp = parts[1][:-4]
                    run.capture_started_at = time.time()
                    self.state = "running"
                elif tag == "WAKE":
                    self.state = "waking"
                elif tag == "LINK":
                    # "LINK  wired board 192.0.2.10 via eth1" / "LINK  wifi board 192.0.2.23 via wlan0 (...)"
                    parts = body.split()
                    if len(parts) >= 4 and parts[1] in ("wired", "wifi") and parts[2] == "board":
                        run.link, run.board = parts[1], parts[3]
                elif tag == "SPOOL":
                    parts = body.split()
                    if len(parts) > 1:
                        run.spool = parts[1]
                elif tag in ("DONE", "FAIL", "SKIP", "ABORT"):
                    run.summary = body
                    if tag == "DONE":
                        self.state = "finishing"
                elif tag in ("FETCH", "ARCHIVE", "FRAMES") or tag.startswith("LABEL"):
                    self.state = "finishing"

    def _note(self, text: str) -> None:
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.log.append(f"{stamp}  web: {text}")

    # ------------------------------------------------------------------ sidecar
    def _write_sidecar(self, run: Run, job: Job) -> None:
        stamp = run.stamp
        assert stamp is not None
        try:
            local = datetime.strptime(stamp, "%Y%m%d_%H%M%S").astimezone()
            epoch = int(local.timestamp())
        except ValueError:
            epoch = None
        meta: dict[str, Any] = {"stamp": stamp, "capture_start_utc_epoch": epoch, "requested_duration_s": job.duration_s,
                                "stimulus_interval_s": PING_INTERVAL,
                                "scenario_source": "operator_reported_at_capture", "recorded_by": "web capture tab"}
        for key in ("room", "scenario", "note"):
            if getattr(job, key):
                meta[key] = getattr(job, key)
        if job.presence:
            # The operator's own answer to "was a person in the room", for sessions without a webcam
            # (offline, no camera): the ground truth the builder can use when no _cv.json exists.
            meta["presence"] = job.presence
            meta["presence_source"] = "operator_manual"
        path = self.capture_dir / f"{stamp}_meta.json"
        path.write_text(json.dumps(meta, indent=1, ensure_ascii=False))
        run.sidecar = path.name
        with self._lock:
            self._note(f"sidecar {path.name} written")

    # ------------------------------------------------------------------ preflight
    def _lock_busy(self) -> bool:
        try:
            fd = os.open(self.local_lock, os.O_WRONLY | os.O_CREAT, 0o666)
        except OSError:
            return False
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return True
        finally:
            os.close(fd)
        return False

    def _refresh_preflight(self, max_age_s: float = 10.0) -> None:
        with self._lock:
            p = self.preflight
            fresh = p.checked_at is not None and time.time() - p.checked_at < max_age_s
            if fresh or p.checking:
                return
            p.checking = True
            self._preflight_thread = threading.Thread(target=self._check_preflight, name="capture-preflight", daemon=True)
            self._preflight_thread.start()

    def _link(self) -> tuple[str, str, str | None]:
        """What the script would pick now: (link, why, board address) -- its transport rule, read the same way."""
        if self.board and self.wired_iface:
            dev = route_dev(self.board)
            if dev == self.wired_iface:
                return "wired", f"cable ({dev})", self.board
            no_cable = f"no cable ({self.board} routes via {dev or 'nothing'}, not {self.wired_iface})"
        elif self.wifi_ssid:
            no_cable = "no wired path configured"
        else:
            return "none", "no board configured (rig.env: BOARD + WIRED_IFACE for the cable, WIFI_SSID for WiFi)", None
        if not self.wifi_ssid:
            return "none", f"{no_cable}, and no WIFI_SSID for a WiFi capture", None
        addr = self.board_wifi
        if not addr:
            try:
                addr = (self.capture_dir / BOARD_WIFI_CACHE).read_text().split()[0]
            except (OSError, IndexError):
                return "none", (f"{no_cable}; the board's WiFi address is unknown (set BOARD_WIFI, or one wired "
                                "capture records it)"), None
        dev = route_dev(addr)
        ssid = wifi_ssid_of(dev) if dev else None
        if ssid != self.wifi_ssid:
            return "none", f"{no_cable}, and {dev or 'WiFi'} is on {ssid or 'no network'}, not {self.wifi_ssid}", None
        return "wifi", f"{self.wifi_ssid} ({dev}); recorded on the board, fetched after", addr

    def _check_preflight(self) -> None:
        link, why, addr = self._link()
        board = None
        if addr:
            try:
                board = subprocess.run(["ping", "-c", "1", "-W", "1", addr], capture_output=True, timeout=5).returncode == 0
            except (subprocess.TimeoutExpired, OSError):
                board = False
        elif link == "none":
            board = False
        busy = holder = None
        if self.webcam_dev and os.path.exists(self.webcam_dev):
            try:
                res = subprocess.run(["fuser", "-v", self.webcam_dev], capture_output=True, text=True, timeout=5)
                busy = res.returncode == 0
                if busy:
                    tail = (res.stderr or res.stdout).strip().splitlines()
                    holder = tail[-1].split()[-1] if tail else None
            except (subprocess.TimeoutExpired, OSError):
                busy = None
        try:
            free = int(shutil.disk_usage(self.capture_dir if self.capture_dir.exists() else self.capture_dir.parent).free // 1_000_000)
        except OSError:
            free = None
        with self._lock:
            self.preflight = Preflight(checked_at=time.time(), board_reachable=board, link=link, link_detail=why,
                                       board_address=addr, webcam_busy=busy, webcam_holder=holder,
                                       disk_free_mb=free, capture_lock_busy=self._lock_busy(), checking=False)


def route_dev(address: str) -> str | None:
    """The interface the kernel would send to ``address`` from (``ip route get``; nothing is sent)."""
    try:
        route = subprocess.run(["ip", "route", "get", address], capture_output=True, text=True, timeout=5).stdout.split()
    except (subprocess.TimeoutExpired, OSError):
        return None
    return route[route.index("dev") + 1] if "dev" in route[:-1] else None


def wifi_ssid_of(dev: str) -> str | None:
    """The SSID this host's ``dev`` is associated with (``iw dev DEV link``), or None."""
    try:
        out = subprocess.run(["iw", "dev", dev, "link"], capture_output=True, text=True, timeout=5).stdout
    except (subprocess.TimeoutExpired, OSError):
        return None
    return next((ln.split("SSID:", 1)[1].strip() for ln in out.splitlines() if "SSID:" in ln), None)


# ---------------------------------------------------------------------- singleton
_manager: CaptureManager | None = None
_manager_lock = threading.Lock()


def manager() -> CaptureManager:
    """The process-wide manager, configured on first use: the rig from ``backend.rig`` (``BOARD``, ``WIRED_IFACE``,
    ``WIFI_SSID``, ``BOARD_WIFI``, ``WEBCAM_DEV``; rig.env or the environment, unset = that part off), and from the
    environment ``CAPTURE_SCRIPT``, ``CAPTURE_DIR`` and ``CAPTURE_LOCK`` (the script's flock file)."""
    global _manager
    with _manager_lock:
        if _manager is None:
            env = os.environ
            _manager = CaptureManager(
                script=env.get("CAPTURE_SCRIPT", str(DEFAULT_SCRIPT)),
                capture_dir=rig.get("CAPTURE_DIR"),
                board=rig.get("BOARD"), wired_iface=rig.get("WIRED_IFACE"), wifi_ssid=rig.get("WIFI_SSID"),
                board_wifi=rig.get("BOARD_WIFI"), webcam_dev=rig.get("WEBCAM_DEV"),
                local_lock=env.get("CAPTURE_LOCK", LOCAL_LOCK),
            )
        return _manager


def reset_manager() -> None:
    """Forget the singleton (tests)."""
    global _manager
    with _manager_lock:
        _manager = None
