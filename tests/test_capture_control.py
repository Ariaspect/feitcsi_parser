"""backend.capture_control: start, batch and stop the capture script from the web, against a stand-in script.

The stand-in behaves like capture_mtk_hourly.sh as far as the manager can see: it takes ``--duration N``, writes
START / DONE (or SKIP / ABORT) lines with a timestamp prefix to ``$CAPTURE_DIR/mtk_capture.log``, creates the
``.bin``, and spawns a child that lingers -- the webcam grabber of the real run -- so the process-group kill is tested.
"""

from __future__ import annotations

import os
import stat
import subprocess
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import capture_control
from backend.capture_control import CaptureManager

FAKE = r'''#!/usr/bin/env bash
set -u
DUR=60
while [ $# -gt 0 ]; do case $1 in --duration) DUR=$2; shift 2;; *) shift;; esac; done
LOG=$CAPTURE_DIR/mtk_capture.log
log() { printf '%s  %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" >>"$LOG"; }
mkdir -p "$CAPTURE_DIR"
# runs of 10 s or less sleep FAKE_SLEEP instead (the tests that stop a run mid-way ask for 60 s)
SLEEP=$DUR; if [ "$DUR" -le 10 ] && [ -n "${FAKE_SLEEP:-}" ]; then SLEEP=$FAKE_SLEEP; fi
echo "retain=$RETAIN_DAYS cv=$CV ping=$PING_INTERVAL board=[$BOARD] iface=[$WIRED_IFACE] lock=$CAPTURE_LOCK" >"$CAPTURE_DIR/env.seen"
if [ "${FAKE_MODE:-ok}" = skip ]; then log "SKIP  previous capture still running"; exit 0; fi
if [ "${FAKE_MODE:-ok}" = abort ]; then log "ABORT board 192.0.2.1 unreachable and serial wake failed"; exit 1; fi
STAMP=$(date '+%Y%m%d_%H%M%S')
sleep 5000 &          # the lingering child a real run has (webcam grabber)
if [ "${FAKE_MODE:-ok}" = wifi ]; then
    log "LINK  wifi board 192.0.2.23 via wlan0 (recorded on the board, fetched after)"
    log "SPOOL /tmp/csi_spool_$STAMP.bin on the board"
fi
log "START $STAMP.bin  ${DUR}s via eth1  (99999MB free)"
: >"$CAPTURE_DIR/$STAMP.bin"
sleep "$SLEEP"
echo data >>"$CAPTURE_DIR/$STAMP.bin"
log "DONE  $STAMP.bin  4.0K  ${DUR}s  rc=0  10 frames, ${DUR}s span"
exit 0
'''


@pytest.fixture
def fake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # 10 s is the manager's floor; the stand-in only has to look like a run, not take as long as one
    monkeypatch.setenv("FAKE_SLEEP", "0.3")
    script = tmp_path / "scripts" / "capture_mtk_hourly.sh"
    script.parent.mkdir()
    script.write_text(FAKE)
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    capdir = tmp_path / "captures"
    capdir.mkdir()
    return script, capdir


def make_manager(script: Path, capdir: Path, tmp_path: Path) -> CaptureManager:
    return CaptureManager(script=script, capture_dir=capdir, local_lock=str(tmp_path / "lock"),
                          frame_tmp=str(tmp_path / "frames"))


def wait_until(pred, timeout=15.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.05)
    return False


def pgid_alive(pid: int) -> bool:
    try:
        os.killpg(pid, 0)
        return True
    except ProcessLookupError:
        return False


def test_single_capture_runs_to_done_and_reads_the_stamp(fake, tmp_path):
    script, capdir = fake
    m = make_manager(script, capdir, tmp_path)
    m.start(duration_s=10, delay_s=0, count=1)
    # the manager clamps nothing: 10 s is the floor, so the fake sleeps 10 s -- shorten through the script instead
    assert wait_until(lambda: m.status()["state"] in ("running", "finishing", "idle"))
    assert wait_until(lambda: not m.status()["busy"], timeout=25)
    s = m.status()
    assert s["state"] == "idle" and s["error"] is None
    assert len(s["runs"]) == 1
    run = s["runs"][0]
    assert run["outcome"] == "done" and run["rc"] == 0
    assert run["stamp"] and (capdir / f"{run['stamp']}.bin").read_text() == "data\n"
    assert run["summary"].startswith("DONE")
    assert (capdir / "env.seen").read_text().strip() == f"retain=0 cv=0 ping=0.02 board=[] iface=[] lock={tmp_path / 'lock'}"
    assert any("START" in line for line in s["log"]) and any("job: 1 x 10 s, delay 0 s, gap 0 s, stimulus every 0.02 s" in line for line in s["log"])


def test_countdown_then_capture_and_stop_kills_the_whole_group(fake, tmp_path):
    script, capdir = fake
    m = make_manager(script, capdir, tmp_path)
    m.start(duration_s=60, delay_s=2, count=1)
    s = m.status()
    assert s["state"] == "countdown" and 0 < s["countdown_remaining_s"] <= 2
    assert wait_until(lambda: m.status()["state"] == "running", timeout=10)
    pid = m.status()["current"]["pid"]
    stamp = m.status()["current"]["stamp"]
    assert pgid_alive(pid) and (capdir / f"{stamp}.bin").exists()
    m.stop()
    s = m.status()
    assert s["state"] == "idle" and not s["busy"]
    assert s["runs"][0]["outcome"] == "cancelled"
    assert not pgid_alive(pid), "the lingering child of the run must be gone with the process group"
    assert not (capdir / f"{stamp}.bin").exists(), "the partial capture is removed"
    assert any("stop requested" in line for line in s["log"]) and any("partial capture removed" in line for line in s["log"])


def test_a_wifi_run_is_cleaned_up_at_the_address_and_spool_it_used(fake, tmp_path, monkeypatch):
    """Over WiFi the board is not at the wired address, and the partial capture sits on the board as a spool file."""
    script, capdir = fake
    monkeypatch.setenv("FAKE_MODE", "wifi")
    m = make_manager(script, capdir, tmp_path)
    calls = []
    monkeypatch.setattr(m, "_ssh", lambda host, command, timeout: calls.append((host, command)) or "clean")
    m.start(duration_s=60, delay_s=0, count=1)
    assert wait_until(lambda: m.status()["state"] == "running", timeout=10)
    assert wait_until(lambda: m.status()["current"]["spool"] is not None, timeout=5)
    cur = m.status()["current"]
    assert (cur["link"], cur["board"]) == ("wifi", "192.0.2.23")
    m.stop()
    host, command = calls[0]
    assert host == "root@192.0.2.23"
    assert f"rm -f '/tmp/csi_spool_{cur['stamp']}.bin'" in command and "set_csi 0" in command


def test_the_link_follows_the_rig_the_route_and_the_ssid(tmp_path, monkeypatch):
    answers = {}

    def run(cmd, **kw):
        class R:
            stdout = answers[cmd[0]]
            returncode = 0
        return R()

    monkeypatch.setattr(capture_control.subprocess, "run", run)
    x = tmp_path / "x.sh"
    # nothing in rig.env: no link, and nothing is asked of the system
    link, why, addr = CaptureManager(script=x, capture_dir=tmp_path)._link()
    assert link == "none" and "rig.env" in why and addr is None
    m = CaptureManager(script=x, capture_dir=tmp_path, board="192.0.2.10", wired_iface="eth1", wifi_ssid="LabAP")
    answers.update(ip="192.0.2.10 dev eth1 src 192.0.2.1 uid 1000", iw="")
    assert m._link() == ("wired", "cable (eth1)", "192.0.2.10")
    # cable out: the board's WiFi address is not known yet
    answers.update(ip="192.0.2.10 via 198.51.100.1 dev wlan0 src 198.51.100.30", iw="Connected to x\n\tSSID: Campus\n")
    link, why, addr = m._link()
    assert link == "none" and "unknown" in why and addr is None
    # known (a wired run recorded it), but this laptop is on another network
    (tmp_path / ".board_wlan0").write_text("198.51.100.23 aa:bb:cc:dd:ee:ff\n")
    link, why, addr = m._link()
    assert link == "none" and "Campus" in why and "LabAP" in why
    answers.update(ip="198.51.100.23 dev wlan0 src 198.51.100.31", iw="Connected to x\n\tSSID: LabAP\n")
    assert m._link() == ("wifi", "LabAP (wlan0); recorded on the board, fetched after", "198.51.100.23")
    # no cable configured at all: WiFi only, at the address rig.env gives
    w = CaptureManager(script=x, capture_dir=tmp_path, wifi_ssid="LabAP", board_wifi="198.51.100.40")
    answers.update(ip="198.51.100.40 dev wlan0 src 198.51.100.31")
    assert w._link() == ("wifi", "LabAP (wlan0); recorded on the board, fetched after", "198.51.100.40")
    # a cable but no WIFI_SSID, and the cable is out
    c = CaptureManager(script=x, capture_dir=tmp_path, board="192.0.2.10", wired_iface="eth1")
    answers.update(ip="192.0.2.10 via 198.51.100.1 dev wlan0 src 198.51.100.30")
    link, why, addr = c._link()
    assert link == "none" and "WIFI_SSID" in why and addr is None


def test_the_rig_is_handed_to_the_script(fake, tmp_path):
    script, capdir = fake
    m = CaptureManager(script=script, capture_dir=capdir, board="192.0.2.10", wired_iface="eth1",
                       local_lock=str(tmp_path / "lock"), frame_tmp=str(tmp_path / "frames"))
    m.start(duration_s=10, delay_s=0, count=1, label=True)
    assert wait_until(lambda: not m.status()["busy"], timeout=25)
    assert (capdir / "env.seen").read_text().strip() == \
        f"retain=0 cv=1 ping=0.02 board=[192.0.2.10] iface=[eth1] lock={tmp_path / 'lock'}"
    s = m.status()
    assert (s["board"], s["wired_iface"], s["wifi_ssid"], s["webcam_dev"]) == ("192.0.2.10", "eth1", None, None)


RIG_KEYS = ("BOARD", "WIRED_IFACE", "WIFI_SSID", "WEBCAM_DEV", "CV_WEIGHTS", "TIO_SESSION")


def test_the_server_and_the_scripts_read_rig_env_alike(tmp_path, monkeypatch):
    """backend.rig and scripts/rig_env.sh: the same values from the same file, and the environment wins in both."""
    from backend import rig

    f = tmp_path / "rig.env"
    f.write_text("# the rig\nBOARD=192.0.2.10\n  WIRED_IFACE = eth1  \nWIFI_SSID=\"Lab AP\"\nWEBCAM_DEV=\n"
                 "CV_WEIGHTS='/w/yolo.pt'\nTIO_SESSION=fromfile\nnot a pair\n")
    for key in RIG_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("RIG_ENV", str(f))
    monkeypatch.setenv("TIO_SESSION", "fromenv")
    want = {"BOARD": "192.0.2.10", "WIRED_IFACE": "eth1", "WIFI_SSID": "Lab AP", "WEBCAM_DEV": None,
            "CV_WEIGHTS": "/w/yolo.pt", "TIO_SESSION": "fromenv"}
    assert {k: rig.get(k) for k in RIG_KEYS} == want
    loader = capture_control.REPO / "scripts" / "rig_env.sh"
    out = subprocess.run(["bash", "-c", '. "$1"; for k in ' + " ".join(RIG_KEYS) + '; do printf "%s=%s\\n" "$k" "${!k}"; done',
                          "_", str(loader)], capture_output=True, text=True, check=True).stdout
    assert dict(line.split("=", 1) for line in out.splitlines()) == {k: v or "" for k, v in want.items()}
    # no file: nothing configured
    monkeypatch.setenv("RIG_ENV", str(tmp_path / "missing.env"))
    assert rig.get("BOARD") is None


def test_stop_during_countdown_runs_nothing(fake, tmp_path):
    script, capdir = fake
    m = make_manager(script, capdir, tmp_path)
    m.start(duration_s=10, delay_s=30, count=3)
    m.stop()
    s = m.status()
    assert s["state"] == "idle" and s["runs"] == [] and not list(capdir.glob("*.bin"))


def test_batch_runs_count_captures_back_to_back(fake, tmp_path):
    script, capdir = fake
    m = make_manager(script, capdir, tmp_path)
    m.start(duration_s=10, delay_s=0, count=2, gap_s=1)
    assert wait_until(lambda: not m.status()["busy"], timeout=45)
    s = m.status()
    assert [r["outcome"] for r in s["runs"]] == ["done", "done"]
    assert len({r["stamp"] for r in s["runs"]}) == 2
    assert len(list(capdir.glob("*.bin"))) == 2


def test_a_skipped_or_aborted_run_stops_the_batch_with_the_scripts_reason(fake, tmp_path, monkeypatch):
    script, capdir = fake
    m = make_manager(script, capdir, tmp_path)
    monkeypatch.setenv("FAKE_MODE", "skip")
    m.start(duration_s=10, delay_s=0, count=3)
    assert wait_until(lambda: not m.status()["busy"], timeout=15)
    s = m.status()
    assert len(s["runs"]) == 1 and s["runs"][0]["outcome"] == "skipped"
    assert "previous capture still running" in s["error"]
    monkeypatch.setenv("FAKE_MODE", "abort")
    m.start(duration_s=10, delay_s=0, count=2)
    assert wait_until(lambda: not m.status()["busy"], timeout=15)
    s = m.status()
    assert s["runs"][0]["outcome"] == "aborted" and s["error"].startswith("ABORT")


def test_sidecar_is_written_when_the_operator_gave_a_scenario(fake, tmp_path):
    script, capdir = fake
    m = make_manager(script, capdir, tmp_path)
    m.start(duration_s=10, delay_s=0, count=1, room="env2", scenario="fan rotating", note="  AP height  ", label=False, presence="empty")
    assert wait_until(lambda: not m.status()["busy"], timeout=25)
    run = m.status()["runs"][0]
    side = capdir / f"{run['stamp']}_meta.json"
    assert run["sidecar"] == side.name and side.exists()
    import json
    meta = json.loads(side.read_text())
    assert meta["room"] == "env2" and meta["scenario"] == "fan rotating" and meta["note"] == "AP height"
    assert meta["scenario_source"] == "operator_reported_at_capture" and meta["requested_duration_s"] == 10
    assert meta["stimulus_interval_s"] == 0.02
    assert meta["presence"] == "empty" and meta["presence_source"] == "operator_manual"
    assert (capdir / "env.seen").read_text().strip().startswith("retain=0 cv=0 ping=0.02 ")


def test_validation_and_busy_rules(fake, tmp_path):
    script, capdir = fake
    m = make_manager(script, capdir, tmp_path)
    with pytest.raises(ValueError):
        m.start(duration_s=5)
    with pytest.raises(ValueError):
        m.start(count=0)
    with pytest.raises(ValueError):
        m.start(note="x" * 201)
    with pytest.raises(ValueError):
        m.start(presence="maybe")
    m.start(duration_s=10, delay_s=20, count=1)
    with pytest.raises(RuntimeError):
        m.start(duration_s=10, delay_s=0, count=1)
    m.stop()
    # the script's own lock held by someone else -> refuse
    import fcntl
    fd = os.open(str(tmp_path / "lock"), os.O_WRONLY | os.O_CREAT)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        with pytest.raises(RuntimeError):
            m.start(duration_s=10, delay_s=0)
        assert m.status()["preflight"] is not None
    finally:
        os.close(fd)


def test_api_round_trip(fake, tmp_path, monkeypatch):
    script, capdir = fake
    monkeypatch.setenv("CAPTURE_SCRIPT", str(script))
    monkeypatch.setenv("CAPTURE_DIR", str(capdir))
    monkeypatch.setenv("CAPTURE_LOCK", str(tmp_path / "lock"))   # not the real one: a capture may be running outside the tests
    capture_control.reset_manager()
    from backend.app import app
    client = TestClient(app)
    try:
        s = client.get("/api/capture/status").json()
        assert s["state"] == "idle" and s["busy"] is False and "limits" in s and s["ping_interval"] == 0.02
        assert s["board"] is None and s["capture_dir"] == str(capdir)        # tests run with RIG_ENV=/dev/null
        assert client.post("/api/capture/sync").status_code in (404, 405)    # no collection host any more
        bad = client.post("/api/capture/start", json={"duration_s": 1})
        assert bad.status_code == 400
        ok = client.post("/api/capture/start", json={"duration_s": 60, "delay_s": 30, "count": 2})
        assert ok.status_code == 200 and ok.json()["state"] == "countdown"
        again = client.post("/api/capture/start", json={"duration_s": 60})
        assert again.status_code == 409
        stopped = client.post("/api/capture/stop").json()
        assert stopped["state"] == "idle" and stopped["busy"] is False
    finally:
        capture_control.manager().stop()
        capture_control.reset_manager()
