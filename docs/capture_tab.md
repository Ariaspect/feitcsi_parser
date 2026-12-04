# Capture controls: collecting from the laptop at the board

The experiment runs from the laptop connected to the LG board: the LAN cable
for the data when there is one, the serial console for waking the board, WiFi
otherwise (README, "Connecting the board"; the addresses and interfaces come
from `rig.env`). The capture controls sit in the web app's toolbar, next to
the MIMO picker, always visible: three numbers (length, delay, count), two
buttons (Start, Stop), a status chip, three preflight dots, and a ▾ that
unfolds the details panel (scenario fields, per-capture results, the script's
log) under the header. They need neither a shell nor a network beyond the
board: the captures are saved on the laptop and the same web shows them.

## What a button does

| control | what happens |
|---|---|
| **Start** | after *Delay* seconds, *Count* runs of `scripts/capture_mtk_hourly.sh --duration <Len>` back to back, *Gap between captures* (details panel) seconds apart; the batch stops at the first failure. Count 1 is one capture |
| **Stop** | ends the current capture and the rest of the batch (see below) |
| Delay s | the countdown while the operator leaves the room; the chip counts it down |
| (stimulus) | not a control: fixed at one ping every **0.02 s (≈42 Hz of CSI)**, the dataset's rate (`capture_control.PING_INTERVAL`, also the script's own default) |
| GT: person / empty | the operator's own ground truth, for sessions without a webcam; written to the sidecar as `presence` with `presence_source: operator_manual`; both off = not stated |
| Room / Scenario / Note (details panel) | written to `<stamp>_meta.json` beside the capture; blank fields are not written |
| label frames (details panel) | runs the YOLO labelling on the laptop after each capture (`CV=1`, `scripts/label_frames.sh`; needs `CV_WEIGHTS` and a webcam); it adds seconds to a minute between captures. Off by default |

The capture itself is unchanged: `capture_mtk_hourly.sh` does what it does for
cron and for the shell. The web only runs it, with these differences:

* `PING_INTERVAL=0.02`, fixed (the script's own default too, so shell runs match);
* `RETAIN_DAYS=0`: no pruning. The files in `captures/` are the only copy (the
  script's own default is 0 as well);
* the rig as the server read it (`BOARD`, `WIRED_IFACE`, `WIFI_SSID`,
  `BOARD_WIFI`, `WEBCAM_DEV`) and its lock file (`CAPTURE_LOCK`), so the script
  and the page act on the same values;
* each run is its own process group, so **Stop** kills the wrapper, the webcam
  grabber and the ssh with one signal;
* after **Stop**, the board is cleaned explicitly (the PIDs holding
  `/var/csi/capture.lock` are killed and the driver disarmed), and the partial
  `.bin` and its frames are removed. A capture that already finished is kept.

The Realtime tab's stream holds the board between captures (cable only). It
gives the board up as soon as a capture takes `/tmp/mtk-capture.lock`, reads
the capture's growing `.bin` instead, and resumes 5 s after the last capture
(README, `GET /api/realtime/status`).

## Where the files go

`captures/` in the checkout (`CAPTURE_DIR` to move it): `<stamp>.bin`,
`<stamp>_frames.tar` (when a webcam is set), `<stamp>_cv.json` (when
labelled), `<stamp>_meta.json` (when a scenario or GT was given). The web lists
them as they appear; the server reports the directory it uses in the status.

## Cable or WiFi

The script picks the link itself (`TRANSPORT=auto`):

* **cable** -- `BOARD` and `WIRED_IFACE` are set and the route to `BOARD`
  leaves via `WIRED_IFACE`. The CSI streams to the laptop as it is recorded,
  and the web can follow it live.
* **WiFi** -- no cable (or none configured), `WIFI_SSID` is set and the laptop
  is on that AP. Streaming over that link would feed the transfer's TCP ACKs
  back into the capture as stimulus (most of the CSI ends up self-generated),
  so the board records into `/tmp/csi_spool_<stamp>.bin` on itself, only its
  diagnostics cross the link while it measures, and the file is fetched once
  the stream has closed and the driver is disarmed (`SPOOL` / `FETCH` lines in
  the log). No live view in this mode. The board needs room for the whole
  capture (it checks ~250 kB/s before arming).
* anything else -- `ABORT`, saying what is missing or which network the laptop
  is on.

The board's WiFi address is not fixed (DHCP). Set it as `BOARD_WIFI`, or let a
wired run record it in `captures/.board_wlan0` (`<ip> <mac>`); a WiFi run tries
that address, checks the MAC, and when it moved sweeps the laptop's subnet for
the MAC. A board that does not answer is woken over the serial console on
either path (`TIO_SESSION`).

## Status and preflight

The page polls `/api/capture/status` once a second; the details panel shows the
script's own log (`mtk_capture.log`) from the moment the job started. Three
checks run in the background and are shown as dots in the toolbar (green good,
red not, grey unknown) and as words in the details panel:

* **board** answers a ping on the link a capture would use (cable, or WiFi at
  the known address; the tooltip says which and why, or what `rig.env` lacks).
  A silent board is woken over the serial console by the script itself (about
  three minutes); the state shows *waking*.
* **webcam** `WEBCAM_DEV` is free. A busy camera (the live view) or none set
  means the capture records CSI without frames, which the log says.
* **capture lock** `/tmp/mtk-capture.lock` free. Held means a capture is
  running from cron or a shell; the server refuses to start a second one.

## Running the web app on the laptop

```
# once, in the checkout to serve (rig.env filled in, see README)
uv sync && npm --prefix frontend install && npm --prefix frontend run build
mkdir -p ~/.config/systemd/user
sed "s|@REPO@|$PWD|g" scripts/csi-web.service > ~/.config/systemd/user/csi-web.service
systemctl --user daemon-reload
systemctl --user enable --now csi-web && loginctl enable-linger $USER

# then
xdg-open http://localhost:8002
```

Without systemd: `HOST=127.0.0.1 PORT=8002 npm run serve` (or the uvicorn line in
the unit file) from the checkout. The server binds to localhost only; nothing
else should be able to start a capture. It reads `rig.env` when it starts, so
restart it after editing that file.

After pulling: `npm --prefix frontend run build && systemctl --user restart csi-web`.
A restart while a capture is running kills that capture's controller, not the
capture script, so wait for the job to finish first.

## API

```
GET  /api/capture/status
POST /api/capture/start   {"duration_s": 60, "delay_s": 10, "count": 10, "gap_s": 0,
                           "room": "env2", "scenario": "static sitting", "note": "...",
                           "label": false, "presence": "occupied"}
POST /api/capture/stop
```

`start` answers 400 for a value out of range (duration 10–3300 s, delay and gap
0–3600 s, count 1–200) and 409 when a job is already running or the capture
lock is held elsewhere; `presence` is `"occupied"`, `"empty"` or absent. The
status carries the rig in force (`board`, `wired_iface`, `wifi_ssid`,
`webcam_dev`; null = not configured). Server knobs besides `rig.env`:
`CAPTURE_SCRIPT`, `CAPTURE_DIR`, `CAPTURE_LOCK`, `RIG_ENV`.
