#!/usr/bin/env bash
#
# MediaTek CSI capture from the LG webOS board, streamed to this host.
#
# Cron modes, each pairing a capture length with the schedule it belongs to
# (calib, 5 min every half hour, is the fourth; see --help):
#
#   0 * * * *    /home/cyphy/feitcsi_parser/scripts/capture_mtk_hourly.sh --mode hourly
#   0,30 * * * * /home/cyphy/feitcsi_parser/scripts/capture_mtk_hourly.sh --mode 30min
#   */10 * * * * /home/cyphy/feitcsi_parser/scripts/capture_mtk_hourly.sh --mode 10min
#
# The web's capture controls (docs/capture_tab.md) run this script with
# --duration; the modes are for unattended runs from cron.
#
# Rather than writing those by hand, have the script emit the stanza:
#   scripts/capture_mtk_hourly.sh --mode 10min --show-cron | crontab -
#
# By hand, with a short run to check the plumbing:
#   scripts/capture_mtk_hourly.sh --duration 60
#
# Why stream rather than capture-then-fetch: /proc/net/wlan/csi_data is a
# blocking stream backed by a ring of only ~1024 records (~12.8 s at 20
# groups/s). With no reader attached the driver stops generating once that
# fills, so anything longer than ~13 s MUST have a reader running throughout.
#
# Why ssh and not the serial console: 55 minutes of CSI is ~275 MB at ~83 kB/s.
# A 115200-baud UART tops out near 11 kB/s, so serial is off by an order of
# magnitude before base64 overhead. Serial stays the recovery channel: the
# console runs in tio inside the shared tmux session "tio" (see "serial wake"
# below).

set -uo pipefail
PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export PATH

BOARD=${BOARD:-192.168.50.80}
CAPTURE_DIR=${CAPTURE_DIR:-/home/cyphy/feitcsi_parser/captures}

# ------------------------------------------------------------------- modes --
# A mode fixes the capture length and the cron schedule together, so the two
# cannot drift apart. That pairing is the whole point: a duration equal to or
# longer than its own cron interval would leave the previous run still holding
# the lock when the next fires, and the flock below would skip every second
# capture rather than overlap them. Each mode therefore stops short of its
# interval, leaving room for preflight (wake, wifi check, ssh) and for the
# post-run parse.
#
# The hard ceiling is elsewhere and no mode comes near it: tag 18 packs the
# group id into 16 bits, so it wraps after 65536 groups -- 59 minutes at the
# measured 18.5 groups/s. A capture past that contains two groups sharing an id.
MODE=${MODE:-hourly}
DURATION_FLAG=""
SHOW_CRON=0

usage() {
    cat <<'USAGE'
Usage: capture_mtk_hourly.sh [OPTIONS]

  -m, --mode MODE       hourly  55 min every hour      (0 * * * *)
                        30min   29.5 min every half hour (0,30 * * * *)
                        10min   9.5 min every ten min  (*/10 * * * *)
                        calib   5 min every half hour   (0,30 * * * *)
  -d, --duration SECS   override the mode's capture length
      --show-cron       print the crontab stanza for the mode and exit
  -h, --help            this message

Environment variables still work and sit between the two: an explicit
--duration beats DURATION=, which beats the mode's own default.
USAGE
}

while [ $# -gt 0 ]; do
    case $1 in
        -m|--mode)     MODE=${2:?--mode needs a value};     shift 2 ;;
        --mode=*)      MODE=${1#*=};                        shift ;;
        -d|--duration) DURATION_FLAG=${2:?--duration needs a value}; shift 2 ;;
        --duration=*)  DURATION_FLAG=${1#*=};               shift ;;
        --show-cron)   SHOW_CRON=1;                         shift ;;
        -h|--help)     usage; exit 0 ;;
        *) printf 'unknown option: %s\n\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
done

case $MODE in
    hourly) MODE_DURATION=3300; MODE_SCHEDULE='0 * * * *' ;;
    30min)  MODE_DURATION=1770; MODE_SCHEDULE='0,30 * * * *' ;;
    10min)  MODE_DURATION=570;  MODE_SCHEDULE='*/10 * * * *' ;;
    # calib does the opposite of the others: it deliberately does NOT fill its
    # interval. Its job is to leave candidate empty-room references lying around
    # for offline calibration, and the 25 free minutes after each are what make
    # room for manual experiments -- which take the same flock, so a long capture
    # here would push them out. Five minutes also matches the experiment length,
    # so a reference window and a test window are the same shape.
    calib)  MODE_DURATION=300;  MODE_SCHEDULE='0,30 * * * *' ;;
    *) printf 'unknown mode: %s (expected hourly, 30min, 10min or calib)\n' "$MODE" >&2; exit 2 ;;
esac

if [ -n "$DURATION_FLAG" ]; then
    DURATION=$DURATION_FLAG
else
    DURATION=${DURATION:-$MODE_DURATION}
fi

# Emitted before the lock and the capture dir are touched, so this stays a pure
# query that can be run while a capture is in progress.
if [ "$SHOW_CRON" = "1" ]; then
    printf '# %s mode: %ss capture on %s\n' "$MODE" "$DURATION" "$MODE_SCHEDULE"
    printf 'MAILTO=""\n'
    printf 'RETAIN_DAYS=%s\n' "${RETAIN_DAYS:-7}"
    printf '%s %s --mode %s\n' "$MODE_SCHEDULE" "$(readlink -f "$0")" "$MODE"
    exit 0
fi

# Stimulus. The board pings its own gateway over wlan0; CSI comes from received
# frames, so without downlink traffic there is nothing to measure. 50/s yields
# ~43-44 groups/s, the rate the dataset is collected at (0.05 gave ~19/s).
PING_INTERVAL=${PING_INTERVAL:-0.02}

# Measured per 10min segment: 43.5 MB of CSI at 4.8 MB/min, plus a 41 MB frame
# archive (JPEG barely compresses, so the archive is near the frames' raw size).
# That is ~12 GB/day, of which the webcam is very nearly half. Hourly mode lands
# in the same place -- the two modes spend almost the same fraction of the clock
# capturing, so retention costs the same either way. Seven days is ~85 GB
# against the 307 GB free here. Setting WEBCAM=0 halves it.
RETAIN_DAYS=${RETAIN_DAYS:-7}
MIN_FREE_MB=${MIN_FREE_MB:-3000}

# ------------------------------------------------------------------ remote --
# Each segment is pushed to the collection host as soon as it is complete.
# Measured 19.6 MB/s, so a 10min segment (~46 MB) plus its frame archive costs
# about 5 s -- small enough to do inline. Inline also matters for correctness:
# backgrounding it would put the upload's radio traffic on top of the next
# capture, and this laptop's wifi shares the band the board is measuring.
REMOTE=${REMOTE:-lg}
REMOTE_DIR=${REMOTE_DIR:-/home/lg_csi/lg_csi_captures}
UPLOAD=${UPLOAD:-1}
# POST_ASYNC=1 (default; 0 = the old inline order): once the capture and its
# frame archive are on disk, the upload and the labelling below go to a
# background child and this script exits, so the next capture of a batch
# starts ~30 s sooner. The radio concern above does not apply to it: the frame
# archive is ~4 MB, the .bin is a remote mv of the live copy (which already
# streams during every capture over wlo1, far from the board's channel), and
# labelling runs on lg's GPU. The child holds POST_LOCK shared;
# scripts/sync_captures.sh waits for it exclusively, so the catch-up sync never
# races a still-running upload.
POST_ASYNC=${POST_ASYNC:-1}
POST_LOCK=${POST_LOCK:-/tmp/mtk-post.lock}

# ------------------------------------------------------------------- live ---
# Stream the capture to the collection host while it is still being written, so
# a viewer on another machine can watch it grow instead of waiting out the
# segment. The batch upload below stays the authority; this is additive, and a
# failed live copy costs a live view rather than data.
#
# Safe on the radio: this goes over the laptop's uplink (wlo1, 5620 MHz), 320
# MHz clear of the 5240 MHz channel the board measures. REQUIRE_WIRED still
# governs the board->laptop hop, which is what must never ride the measured
# link.
LIVE=${LIVE:-1}
LIVE_DIR=${LIVE_DIR:-$REMOTE_DIR/live}

# ------------------------------------------------------------------ webcam --
# One JPEG per second for the length of the capture, to label human presence
# and movement against the CSI. Frames land on scratch, are archived when the
# segment ends, and only the archive is kept and uploaded -- 570 loose files
# per segment is a burden on the filesystem and a very slow scp.
WEBCAM=${WEBCAM:-1}
# Set by the experiment wrapper: a run whose whole purpose is labelled
# ground truth must not silently degrade into an unlabelled one.
WEBCAM_REQUIRED=${WEBCAM_REQUIRED:-0}
WEBCAM_DEV=${WEBCAM_DEV:-/dev/video2}
WEBCAM_W=${WEBCAM_W:-640}
WEBCAM_H=${WEBCAM_H:-480}
FRAME_TMP=${FRAME_TMP:-/tmp/csi-frames}

# Bounds on a camera that stops answering. WEBCAM_GRAB_TIMEOUT caps one grab
# inside the grabber; WEBCAM_GRACE caps how long this script will wait for the
# grabber itself once the CSI stream has closed.
WEBCAM_GRAB_TIMEOUT=${WEBCAM_GRAB_TIMEOUT:-5}
WEBCAM_GRACE=${WEBCAM_GRACE:-30}
export WEBCAM_DEV WEBCAM_W WEBCAM_H WEBCAM_GRAB_TIMEOUT

# The wired path is CSI-safe; streaming over WiFi is not (see the transport
# check in preflight). REQUIRE_WIRED=0 is the old override that streams over
# whatever link the route picks -- contaminated, kept for diagnostics only.
REQUIRE_WIRED=${REQUIRE_WIRED:-1}
WIRED_IFACE=${WIRED_IFACE:-enp1s0}

# How the board is reached. auto: the cable when the route to $BOARD leaves
# via $WIRED_IFACE; otherwise WiFi, when this laptop is on the board's own AP
# ($WIFI_SSID). Over WiFi the CSI is NOT streamed: the board records it to
# its own $BOARD_SPOOL_DIR and the file is fetched once the capture is over
# and the driver disarmed, so no transfer traffic rides the measured link
# while it is measured. No live view in that mode.
TRANSPORT=${TRANSPORT:-auto}            # auto | wired | wifi
# The board's wlan0 address. Unset: read from $BOARD_WIFI_CACHE, which every
# wired run refreshes ("<ip> <mac>"); when that address no longer answers as
# the same MAC, the laptop's subnet is swept for the MAC.
BOARD_WIFI=${BOARD_WIFI:-}
BOARD_WIFI_CACHE=${BOARD_WIFI_CACHE:-$CAPTURE_DIR/.board_wlan0}
BOARD_SPOOL_DIR=${BOARD_SPOOL_DIR:-/tmp}

# LogLevel=ERROR suppresses the client's post-quantum key-exchange warning,
# which this board's older sshd triggers on every single connection. Without
# it three lines of boilerplate land in the capture log per segment, which over
# a multi-day run buries the board diagnostics that share the same stderr.
# ERROR still lets real ssh failures through.
SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30
          -o ServerAliveCountMax=4 -o StrictHostKeyChecking=accept-new
          -o LogLevel=ERROR)

BOARD_DIR=/var/csi
BOARD_SCRIPT=$BOARD_DIR/csi_stream.sh

LOCK=/tmp/mtk-capture.lock
LOG=$CAPTURE_DIR/mtk_capture.log
VENV=${VENV:-/home/cyphy/feitcsi_parser/.venv/bin/python}

mkdir -p "$CAPTURE_DIR"

log() { printf '%s  %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" >>"$LOG"; }
die() { log "ABORT $*"; exit 1; }

# Serialize. -n bails rather than queueing: a run that overran must not have a
# second capture stacked behind it, since both would fight for the one stream.
exec 9>"$LOCK"
flock -n 9 || { log "SKIP  previous capture still running"; exit 0; }

# ---------------------------------------------------------------- retention --
if [ "$RETAIN_DAYS" -gt 0 ]; then
    pruned=$(find "$CAPTURE_DIR" -maxdepth 1 -type f \
                  \( -name '????????_??????.bin' \
                     -o -name '????????_??????_frames.tar' \
                     -o -name '????????_??????_frames.tar.zst' \) \
                  -mtime +"$RETAIN_DAYS" -print -delete 2>/dev/null | wc -l)
    [ "$pruned" -gt 0 ] && log "PRUNE $pruned file(s) older than ${RETAIN_DAYS}d"
fi

free_mb=$(df -Pm "$CAPTURE_DIR" | awk 'NR==2 {print $4}')
[ "${free_mb:-0}" -ge "$MIN_FREE_MB" ] \
    || die "only ${free_mb}MB free, need ${MIN_FREE_MB}MB"

# --------------------------------------------------------------- serial wake --
# The board sleeps on its own, and once asleep it answers neither ping nor ssh.
# The RS-232C control port is the only channel still live: "ka 01 01" is LG's
# power-on command (ka = power, 01 = set id, 01 = on).
#
# It goes through the shared tmux session rather than to /dev/ttyUSB0 directly,
# because tio holds the port open -- a second writer would interleave with it
# and neither side would parse cleanly.
TIO_SESSION=${TIO_SESSION:-tio}
WAKE_CMD=${WAKE_CMD:-ka 01 01}
SHELL_KEY=${SHELL_KEY:-s}
BOARD_CIDR=${BOARD_CIDR:-24}
BOOT_WAIT=${BOOT_WAIT:-75}
WAKE_WAIT=${WAKE_WAIT:-90}

# Waking is three steps, not one, and skipping any of them leaves the board
# reachable-looking but unusable:
#
#   1. "ka 01 01" -- LG's RS-232C power-on (ka = power, 01 = set id, 01 = on).
#   2. "s" -- after boot the console is in the TV's control mode, not a shell.
#   3. re-apply eth0's address -- it is set with "ip addr add" and so does NOT
#      survive the reboot. Without this the board boots to a 169.254 link-local
#      address only, and every ssh in this script fails with "no route to host".
#
# All of it goes through the shared tmux session rather than to /dev/ttyUSB0
# directly, because tio holds the port open and a second writer would
# interleave with it.
wake_board() {
    tmux has-session -t "$TIO_SESSION" 2>/dev/null \
        || { log "WAKE  no tmux session '$TIO_SESSION', cannot wake"; return 1; }

    # If tio is not the pane's foreground process the pane is a plain shell,
    # and every string below would be run as a local shell command instead of
    # being sent down the wire -- a silent no-op, the worst failure mode here.
    pane_cmd=$(tmux list-panes -t "$TIO_SESSION" -F '#{pane_current_command}' \
                   2>/dev/null | head -1)
    [ "$pane_cmd" = "tio" ] \
        || { log "WAKE  pane runs '$pane_cmd', not tio -- refusing to send"; return 1; }

    log "WAKE  power on via '$WAKE_CMD'"
    tmux send-keys -t "$TIO_SESSION" "$WAKE_CMD" Enter
    sleep "$BOOT_WAIT"

    log "WAKE  entering shell mode"
    tmux send-keys -t "$TIO_SESSION" "$SHELL_KEY" Enter
    sleep 5

    # Idempotent: "ip addr add" on an address already present just reports
    # "File exists", which is fine -- it means the board never actually slept.
    log "WAKE  re-applying $BOARD/$BOARD_CIDR to eth0"
    tmux send-keys -t "$TIO_SESSION" \
        "ip addr add $BOARD/$BOARD_CIDR dev eth0; ip link set eth0 up" Enter

    waited=0
    while [ "$waited" -lt "$WAKE_WAIT" ]; do
        sleep 5
        waited=$(( waited + 5 ))
        # Over the cable only: with no wired link the default route carries the
        # ping out of the WiFi uplink, and on 2026-10-15 some host upstream
        # answered for the board's address while the board was asleep.
        if ping -I "$WIRED_IFACE" -c1 -W2 "$BOARD" >/dev/null 2>&1; then
            log "WAKE  board answered after ${waited}s"
            return 0
        fi
    done
    log "WAKE  board still silent ${WAKE_WAIT}s after shell+ifconfig"
    return 1
}

# ------------------------------------------------------------------- wifi --
# The capture measures wlan0. If the board is up and ssh-reachable over the
# cable but wlan0 has dropped the AP, every segment still "succeeds" -- it just
# contains no CSI, and that is only visible later in the frame count. So the
# association is checked before committing to a run, not after.
WIFI_SSID=${WIFI_SSID:-ASUS_00_5G}
WIFI_PROFILE_ID=${WIFI_PROFILE_ID:-777}
WIFI_WAIT=${WIFI_WAIT:-120}
# Regulatory domain to assert on the board before scanning. After a reboot the
# radio sat on "country 00", which lists no 5 GHz channel at all, so the 5 GHz
# AP was never in a scan and no connect could reach it (2026-10-15).
WIFI_COUNTRY=${WIFI_COUNTRY:-KR}

# Association is read with iw/ip rather than the wifi service's own getstatus.
# luna-send delivers its reply asynchronously: it exits 0 before the response
# has been written, so a scripted read races it and comes back empty -- which
# is indistinguishable from "not associated" and would abort runs whose link
# was perfectly fine. The -w timeout flag does not close the race. Measured
# back to back on an idle, associated board: luna getstatus 0 for 5, iw/ip 5
# for 5.
wifi_up() {
    state=$(ssh "${SSH_OPTS[@]}" "root@$BOARD" \
        'iw dev wlan0 link 2>/dev/null | head -2; ip -4 addr show wlan0 2>/dev/null | grep inet' \
        2>>"$LOG")
    case $state in
        *"SSID: $WIFI_SSID"*) ;;
        *) return 1 ;;
    esac
    # Associated but addressless is not usable: the stimulus ping needs a
    # source address on wlan0, and DHCP can lag association by several seconds.
    case $state in
        *inet*) return 0 ;;
        *)      return 1 ;;
    esac
}

ensure_wifi() {
    wifi_up && return 0

    log "WIFI  wlan0 not on $WIFI_SSID, connecting to profileId $WIFI_PROFILE_ID"
    # Fire and forget. The reply cannot be read reliably (see above), so the
    # outcome is judged by polling the link rather than by parsing a response.
    # A fresh scan first, and the request repeated every 20 s: after a reboot
    # the board sat on ASUS_00_2.4G and one connect did nothing (2026-10-15),
    # as on 2026-10-01 ("Network not found" until findnetworks).
    waited=0
    while [ "$waited" -lt "$WIFI_WAIT" ]; do
        if [ $(( waited % 20 )) -eq 0 ]; then
            ssh "${SSH_OPTS[@]}" "root@$BOARD" \
                "luna-send -n 1 luna://com.webos.service.wifi/findnetworks '{}' >/dev/null 2>&1 & sleep 3;
                 luna-send -n 1 luna://com.webos.service.wifi/connect '{\"profileId\":$WIFI_PROFILE_ID}' >/dev/null 2>&1 &
                 sleep 1" \
                >/dev/null 2>>"$LOG"
            # Second route to the same AP, through connman, which is what the
            # luna service drives underneath: assert the regulatory domain,
            # scan, and connect the saved service for the SSID (its name
            # carries the SSID in hex; the stored passphrase comes with it).
            # On 2026-10-15 this is what moved the board from ASUS_00_2.4G to
            # the 5 GHz AP after the luna connect had done nothing.
            hex=$(printf '%s' "$WIFI_SSID" | od -An -tx1 | tr -d ' \n')
            ssh "${SSH_OPTS[@]}" "root@$BOARD" \
                "iw reg set $WIFI_COUNTRY >/dev/null 2>&1; connmanctl scan wifi >/dev/null 2>&1; sleep 4;
                 svc=\$(connmanctl services 2>/dev/null | grep -o 'wifi_[0-9a-f]*_${hex}_[a-z0-9_]*' | head -1);
                 [ -n \"\$svc\" ] && connmanctl connect \"\$svc\" >/dev/null 2>&1; true" \
                >/dev/null 2>>"$LOG"
        fi
        sleep 5
        waited=$(( waited + 5 ))
        if wifi_up; then log "WIFI  associated after ${waited}s"; return 0; fi
    done
    return 1
}

# ---------------------------------------------------------------- preflight --
# The transport check comes first deliberately. If the route to the board does
# not leave via the cable, a reply proves nothing -- some unrelated host
# upstream can answer for $BOARD, and a wake would be sent at a board that was
# never asleep. Establish the path is right, then trust what comes back on it.

# Which link carries the transfer decides whether the capture is valid, not
# just whether it is fast. CSI is computed from received frames, so exporting
# over the measured WiFi link feeds TCP ACKs back as fresh stimulus -- a loop
# whose gain exceeds 1, ending with most of the CSI self-generated. Over the
# cable the transfer is invisible: a 400 MB copy during a capture left the
# group rate at 19.2/s with zero missing groups, identical to an idle run.
route_dev() {
    ip route get "$1" 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="dev") {print $(i+1); exit}}'
}

# Is $1 the board? It answers ping and ssh, and (when a MAC is known) its
# wlan0 carries MAC $2 -- a stale DHCP lease must not send the capture to
# some other host on the AP.
board_is() {
    ping -c1 -W2 "$1" >/dev/null 2>&1 || return 1
    got=$(ssh "${SSH_OPTS[@]}" -o ConnectTimeout=5 "root@$1" \
              'cat /sys/class/net/wlan0/address' 2>/dev/null | tr -d '\r')
    [ -n "$got" ] || return 1
    [ -z "$2" ] || [ "$got" = "$2" ]
}

# The address on $2's subnet that answers as MAC $1: one ping to every host
# fills the neighbour table, then it is read back.
find_by_mac() {
    lap=$(ip -4 -o addr show dev "$2" | awk '{split($4,a,"/"); print a[1]; exit}')
    [ -n "$lap" ] || return 1
    for i in $(seq 1 254); do ping -c1 -W1 "${lap%.*}.$i" >/dev/null 2>&1 & done
    wait
    ip neigh show dev "$2" | awk -v m="$1" 'tolower($0) ~ m {print $1; exit}'
}

# The WiFi transport: this laptop must be on the board's AP, and the board's
# wlan0 address has to be found. Sets BOARD and iface, or returns 1 with the
# reason logged.
wifi_transport() {
    ssid=$(iw dev "$iface" link 2>/dev/null | sed -n 's/^[[:space:]]*SSID: //p' | head -1)
    if [ "$ssid" != "$WIFI_SSID" ]; then
        log "ABORT no cable to the board, and this laptop's '$iface' is on '${ssid:-no network}', not $WIFI_SSID -- plug the cable in or join $WIFI_SSID"
        return 1
    fi
    mac="" cand=$BOARD_WIFI
    if [ -r "$BOARD_WIFI_CACHE" ]; then
        read -r cached mac <"$BOARD_WIFI_CACHE"
        [ -n "$cand" ] || cand=$cached
    fi
    if [ -z "$cand" ] && [ -z "$mac" ]; then
        log "ABORT board's WiFi address unknown -- one wired capture records it in $BOARD_WIFI_CACHE, or set BOARD_WIFI"
        return 1
    fi
    if [ -n "$cand" ] && board_is "$cand" "$mac"; then
        BOARD=$cand
    elif [ -n "$mac" ] && found=$(find_by_mac "$mac" "$iface") && [ -n "$found" ] \
         && board_is "$found" "$mac"; then
        log "LINK  board's wlan0 moved: $cand -> $found ($mac)"
        BOARD=$found
        printf '%s %s\n' "$BOARD" "$mac" >"$BOARD_WIFI_CACHE"
    else
        log "ABORT board not reachable over WiFi (tried ${cand:-nothing}${mac:+, MAC $mac}) -- asleep, off $WIFI_SSID, or answering out of its unplugged eth0; plug the cable in"
        return 1
    fi
    iface=$(route_dev "$BOARD")
    return 0
}

iface=$(route_dev "$BOARD")
# A sleeping board drops its Ethernet link, so the route to it leaves by the
# WiFi uplink and a run would be refused (or sent over WiFi) before the wake
# ever ran -- the wake used to sit behind the transport check. When the cable
# port has no carrier and the serial console is there, wake first and look
# again (2026-10-15: every Start after the laptop's suspend aborted this way).
wired_carrier() { [ "$(cat /sys/class/net/$WIRED_IFACE/carrier 2>/dev/null)" = "1" ]; }
if [ "$TRANSPORT" = auto ] && [ "$iface" != "$WIRED_IFACE" ] && ! wired_carrier \
   && tmux has-session -t "$TIO_SESSION" 2>/dev/null; then
    log "LINK  no carrier on $WIRED_IFACE -- board asleep? trying the serial wake before choosing a transport"
    if wake_board; then
        sleep 3
        iface=$(route_dev "$BOARD")
    fi
fi
if [ "$TRANSPORT" = auto ]; then
    if [ "$iface" = "$WIRED_IFACE" ] || [ "$REQUIRE_WIRED" != "1" ]; then
        TRANSPORT=wired
    else
        TRANSPORT=wifi
    fi
fi
case $TRANSPORT in
    wired)
        if [ "$iface" != "$WIRED_IFACE" ]; then
            if [ "$REQUIRE_WIRED" = "1" ]; then
                die "transfer would use '$iface', not wired '$WIRED_IFACE' -- CSI would be self-generated (set REQUIRE_WIRED=0 to override)"
            fi
            log "WARN  transfer over '$iface', not wired '$WIRED_IFACE' -- CSI may be contaminated"
        fi
        if ! ping -c2 -W2 "$BOARD" >/dev/null 2>&1; then
            log "board $BOARD silent on $WIRED_IFACE, trying serial wake"
            wake_board || die "board $BOARD unreachable and serial wake failed"
        fi
        log "LINK  wired board $BOARD via $iface" ;;
    wifi)
        wifi_transport || exit 1
        # The live shipper would push the growing file to lg while the board
        # records, and over WiFi there is no growing file to push anyway.
        LIVE=0
        log "LINK  wifi board $BOARD via $iface (recorded on the board, fetched after)" ;;
    *)
        die "unknown TRANSPORT '$TRANSPORT' (expected auto, wired or wifi)" ;;
esac

# Reachable is not the same as ready: a board that has just woken answers ping
# from the kernel while sshd is still coming up.
ssh_ok=0
for attempt in 1 2 3 4 5 6; do
    if ssh "${SSH_OPTS[@]}" "root@$BOARD" true 2>>"$LOG"; then ssh_ok=1; break; fi
    log "ssh attempt $attempt failed, retrying in 10s"
    sleep 10
done
[ "$ssh_ok" = "1" ] || die "ssh to $BOARD failed after 6 attempts"

ensure_wifi || die "wlan0 not associated -- capture would contain no CSI"

# Remember where the board sits on WiFi, so a later run without the cable can
# find it. Never fatal: a missing record only costs a sweep.
if [ "$TRANSPORT" = wired ]; then
    w=$(ssh "${SSH_OPTS[@]}" "root@$BOARD" \
            'ip -4 -o addr show wlan0; cat /sys/class/net/wlan0/address' 2>/dev/null | tr -d '\r')
    w_ip=$(printf '%s\n' "$w" | awk '/inet /{split($4,a,"/"); print a[1]; exit}')
    w_mac=$(printf '%s\n' "$w" | awk '/^[0-9a-f][0-9a-f]:/{print; exit}')
    if [ -n "$w_ip" ] && [ -n "$w_mac" ]; then
        printf '%s %s\n' "$w_ip" "$w_mac" >"$BOARD_WIFI_CACHE"
    fi
fi

# ------------------------------------------------------------- power save --
# Held off on wlan0 for every capture, because a station in power save sleeps
# between beacons and re-runs its AGC convergence on each wake -- and a gain
# step is not free here. Each of the receiver's gain states has its own
# frequency response, so a step lands in the amplitude heatmap as a
# single-frame vertical stripe that is the radio rather than the room, worth
# up to 4.6 dB of shape error at a 4 dB step. backend/agc.py corrects it after
# the fact; not provoking it is better.
#
# Measured off already on 2026-09-16, so this is insurance rather than a fix,
# and it is NOT the explanation for the 7 dB of RSSI swing a static room still
# shows -- that one is still open and probably sits on the AP side. What it
# does buy is that the setting cannot come back silently: a reboot resets it,
# and so may the luna-send reconnect above, which would leave some captures in
# the corpus taken under one setting and some under another. That is worse
# than either setting consistently applied.
#
# Never fatal. A driver that does not support the call, or a board that
# refuses it, is a reason to note the capture's conditions -- not a reason to
# lose the capture.
# The board answers with CRLF. A bare carriage return inside a log line sends
# the cursor back to column 0 and overwrites the timestamp and tag that were
# already written, so the line lands in the log as a fragment -- which is how
# an unattended run loses the one message that would have explained it. It is
# stripped at the read rather than at each use.
_iw_power_save() {
    ssh "${SSH_OPTS[@]}" "root@$BOARD" \
        'iw dev wlan0 get power_save 2>/dev/null' 2>>"$LOG" | tr -d '\r'
}

ensure_no_power_save() {
    ps_state=$(_iw_power_save)
    case $ps_state in
        *"power save: off"*|*"Power save: off"*)
            log "PSAVE wlan0 power save already off"
            return 0 ;;
    esac
    log "PSAVE wlan0 reports '${ps_state:-unreadable}', turning power save off"
    ssh "${SSH_OPTS[@]}" "root@$BOARD" \
        'iw dev wlan0 set power_save off' >/dev/null 2>>"$LOG" || {
            log "PSAVE WARN could not set power save off -- capture continues"
            return 0
        }
    ps_state=$(_iw_power_save)
    case $ps_state in
        *"power save: off"*|*"Power save: off"*)
            log "PSAVE wlan0 power save now off" ;;
        *)
            log "PSAVE WARN wlan0 still reports '${ps_state:-unreadable}'" ;;
    esac
}
ensure_no_power_save

# ------------------------------------------------------- deploy board script --
# Kept in sync by checksum so a board reboot, or an edit here, self-heals.
read -r -d '' BOARD_SRC <<'BOARDEOF'
#!/bin/sh
# Stream MTK CSI to stdout for $1 seconds. Deployed by capture_mtk_hourly.sh.
#
# stdout is the binary capture and carries nothing else -- every diagnostic
# goes to stderr, which the host appends to its log.
SECS=${1:-3300}
IVAL=${2:-0.05}
# $4, when given, is a file on the board to record into instead of stdout --
# the WiFi transport, where nothing may stream over the measured link.
SPOOL=${4:-}
IW=/var/iwtools/iw-priv
LOCK=/var/csi/capture.lock
TOKEN=/var/csi/run_token

say() { printf '%s board: %s\n' "$(date '+%H:%M:%S')" "$*" >&2; }

PING_PID=""
WATCHDOG_PID=""
cleanup() {
    [ -n "$PING_PID" ]     && kill "$PING_PID" 2>/dev/null
    [ -n "$WATCHDOG_PID" ] && kill "$WATCHDOG_PID" 2>/dev/null
    pkill -x ping 2>/dev/null
    $IW wlan0 driver "set_csi 0" >/dev/null 2>&1
    say "disarmed"
}
# HUP matters: if the host's ssh dies the script is hung up on, and without
# this the driver would stay armed and the ping would run forever.
trap cleanup EXIT INT TERM HUP

exec 9>"$LOCK"
flock -n 9 || { say "FATAL another capture already running"; exit 3; }

[ -x "$IW" ] || { say "FATAL $IW missing"; exit 4; }

# Room for the whole capture before arming: ~180 kB/s at the 43 Hz stimulus,
# budgeted at 250 kB/s so a faster AP cannot fill the spool halfway.
if [ -n "$SPOOL" ]; then
    need=$(( SECS * 250 ))
    free=$(df -k "$(dirname "$SPOOL")" 2>/dev/null | awk 'NR==2 {print $4}')
    [ "${free:-0}" -ge "$need" ] \
        || { say "FATAL spool $(dirname "$SPOOL") has ${free:-?} kB free, need $need kB"; exit 7; }
    rm -f "$SPOOL"
fi

# Holding the lock proves no other capture is live, so anything still armed is
# debris from a run that was killed outright. Clearing it here rather than on
# the host side is what makes it safe: the host cannot tell "leftover" from
# "still running", and resetting the latter would quietly ruin it.
pkill -x ping 2>/dev/null
$IW wlan0 driver "set_csi 0" >/dev/null 2>&1

# The stimulus target must sit on wlan0: CSI is measured there, and only
# frames the board *receives* on that link produce records. The default route
# is not a safe source for it -- with the LAN cable plugged in, connman prefers
# ethernet and installs "default dev eth0 scope link", whose third field is an
# interface name rather than an address. So ask wlan0 directly, then fall back
# to the subnet's first host, which is where consumer APs live.
GW=${3:-}
[ -n "$GW" ] || GW=$(ip route show dev wlan0 2>/dev/null | awk '/^default .* via /{print $3; exit}')
[ -n "$GW" ] || GW=$(ip route 2>/dev/null | awk '/^default .* via .* dev wlan0/{print $3; exit}')
[ -n "$GW" ] || GW=$(ip -4 addr show wlan0 2>/dev/null \
                     | awk '/inet /{split($2,a,"/"); split(a[1],o,"."); print o[1]"."o[2]"."o[3]".1"; exit}')
case $GW in
    [0-9]*.[0-9]*.[0-9]*.[0-9]*) ;;
    *) say "FATAL no usable stimulus target on wlan0 (got '${GW:-none}')"; exit 5 ;;
esac

# Verify it answers before committing to a 55-minute run. A silent stimulus
# yields a nearly empty capture that only shows up an hour later.
if ! ping -I wlan0 -c 2 -W 2 "$GW" >/dev/null 2>&1; then
    say "FATAL stimulus target $GW does not answer on wlan0"
    exit 6
fi

say "AP $(iw dev wlan0 link 2>/dev/null \
        | awk '/SSID/{ssid=$2} /freq/{f=$2} /signal/{sig=$2} END{printf "%s %s MHz %s dBm", ssid, f, sig}')"
# "flood" is -f: ping sends as fast as replies come back, with no fixed
# period. Anything else is a period in seconds. Unquoted on purpose below --
# it has to split into two words for the -i form.
if [ "$IVAL" = "flood" ]; then
    PING_MODE="-f"
    say "stimulus $GW flooded, streaming ${SECS}s"
else
    PING_MODE="-i $IVAL"
    say "stimulus $GW every ${IVAL}s, streaming ${SECS}s"
fi
$IW wlan0 driver "set_csi 2 0 1"    >/dev/null 2>&1   # 5 GHz
$IW wlan0 driver "set_csi 2 3 0 34" >/dev/null 2>&1   # QoS data (32 = beacon)
$IW wlan0 driver "set_csi 2 5 2"    >/dev/null 2>&1   # VHT80
$IW wlan0 driver "set_csi 1"        >/dev/null 2>&1

# Both of the next two survive this script being SIGKILLed, which a trap
# cannot cover. If the host dies mid-capture the session is torn down without
# a signal we can catch, and a stimulus running forever plus an armed driver
# would burn airtime and corrupt the following hour's capture. timeout and the
# watchdog are separate processes, so they still fire once orphaned.
# Kept rather than discarded so the achieved stimulus rate can be reported.
# -q still prints the summary; it only suppresses the per-packet lines.
PING_OUT=/tmp/csi_ping_stats.$$
rm -f "$PING_OUT"
timeout $(( SECS + 30 )) ping -I wlan0 $PING_MODE -q "$GW" >"$PING_OUT" 2>&1 &
PING_PID=$!

# A watchdog outliving its own run must not disarm a later one. Surviving
# SIGKILL is the whole point of it, but a run killed outright leaves it
# ticking, and 45s later it would turn the driver off underneath whatever
# capture started meanwhile -- which is how a 120s capture came back holding
# 24s of data. The token says whose run it is; a stale watchdog sees someone
# else's and exits without touching anything.
RUN_TOKEN="$$-$(date +%s)"
echo "$RUN_TOKEN" > "$TOKEN"
setsid sh -c "sleep $(( SECS + 45 ));
    [ \"\$(cat $TOKEN 2>/dev/null)\" = '$RUN_TOKEN' ] || exit 0;
    pkill -x ping; $IW wlan0 driver 'set_csi 0'" \
    >/dev/null 2>&1 </dev/null 9>&- &
WATCHDOG_PID=$!

# The reader must start after arming and stay attached for the whole run.
if [ -n "$SPOOL" ]; then
    { timeout "$SECS" cat /proc/net/wlan/csi_data >"$SPOOL"; } 2>/dev/null
else
    { timeout "$SECS" cat /proc/net/wlan/csi_data; } 2>/dev/null
fi
rc=$?
# 143 (SIGTERM from timeout) is how a completed capture ends here; 124 is the
# coreutils spelling. Neither is a failure.
case $rc in
    143|124) say "stream closed normally (rc=$rc)" ;;
    *)       say "stream ended unexpectedly rc=$rc" ;;
esac

# INT makes ping print its summary and exit, which is the only way to learn how
# much stimulus actually went out -- the requested rate and the achieved one
# differ, and for flood there is no requested rate at all.
# INT makes ping print its summary and exit. Scoped to this run's own ping via
# the timeout wrapper's child, not pkill -x, which would also cut short a
# concurrent run's stimulus.
pkill -INT -P "$PING_PID" 2>/dev/null || kill -INT "$PING_PID" 2>/dev/null
# The summary is written only as ping exits, so it is not there immediately.
n=0
while [ "$n" -lt 15 ]; do
    grep -q 'packets transmitted' "$PING_OUT" 2>/dev/null && break
    sleep 0.2
    n=$(( n + 1 ))
done
if grep -q 'packets transmitted' "$PING_OUT" 2>/dev/null; then
    say "stimulus sent: $(sed -n '/packets transmitted/,$p' "$PING_OUT" | tr '\n' ' ')"
else
    # Saying so beats echoing ping's opening banner as though it were the
    # summary, which is what the unguarded sed did.
    say "stimulus stats unavailable"
fi
rm -f "$PING_OUT"
exit 0
BOARDEOF

want=$(printf '%s\n' "$BOARD_SRC" | md5sum | cut -d' ' -f1)
have=$(ssh "${SSH_OPTS[@]}" "root@$BOARD" "md5sum $BOARD_SCRIPT 2>/dev/null | cut -d' ' -f1" 2>/dev/null)
if [ "$want" != "$have" ]; then
    printf '%s\n' "$BOARD_SRC" \
        | ssh "${SSH_OPTS[@]}" "root@$BOARD" \
              "mkdir -p $BOARD_DIR && cat > $BOARD_SCRIPT && chmod +x $BOARD_SCRIPT" \
        2>>"$LOG" || die "could not deploy $BOARD_SCRIPT"
    log "DEPLOY $BOARD_SCRIPT updated ($want)"
fi

# ----------------------------------------------------------------- capture ---
# One stamp for both artefacts, so a segment's CSI and its frames share a name
# and sort together on the collection host.
STAMP=$(date '+%Y%m%d_%H%M%S')
OUT=$CAPTURE_DIR/$STAMP.bin
FRAMES=$FRAME_TMP/$STAMP
ARCHIVE=$CAPTURE_DIR/${STAMP}_frames.tar
LIVE_PATH=$LIVE_DIR/$STAMP.bin

log "START $(basename "$OUT")  ${DURATION}s via $iface  (${free_mb}MB free)"
start=$SECONDS

# Started before the stream rather than after, so the first frame covers the
# beginning of the CSI instead of trailing it by a second. Both are given the
# same DURATION and both are wall-clock paced, so they end together.
# Existence is not availability: webcam_stream.sh opens the same camera, and a
# v4l2 device already held by another process does not fail at open here -- it
# fails on every single grab, leaving "0 frames, N failures" in the log and a
# capture with no labels at all. For a labelled experiment that is worse than
# not starting, so a busy camera is fatal rather than a warning.
WEBCAM_PID=""
if [ "$WEBCAM" = "1" ]; then
    if [ ! -e "$WEBCAM_DEV" ]; then
        # Absent is not gentler than busy: both end in a capture with no
        # labels. On 20260915 the camera dropped off the USB bus mid-run
        # ("159 frames, 141 failures"), and once gone the node stays gone, so
        # the next labelled run would have started on a WARN and produced
        # 300s of unlabelled CSI. Same rule as busy, for the same reason.
        if [ "$WEBCAM_REQUIRED" = "1" ]; then
            log "ABORT $WEBCAM_DEV absent -- refusing to capture unlabelled"
            exit 1
        fi
        log "WARN  $WEBCAM_DEV absent, capturing CSI without frames"
    elif fuser "$WEBCAM_DEV" >/dev/null 2>&1; then
        holder=$(fuser -v "$WEBCAM_DEV" 2>&1 | tail -1 | awk '{print $NF}')
        if [ "$WEBCAM_REQUIRED" = "1" ]; then
            log "ABORT $WEBCAM_DEV is busy (held by ${holder:-unknown}) -- refusing to capture unlabelled"
            exit 1
        fi
        log "WARN  $WEBCAM_DEV busy (${holder:-unknown}), capturing CSI without frames"
    else
        "$(dirname "$0")/webcam_capture.sh" "$DURATION" "$FRAMES" >>"$LOG" 2>&1 &
        WEBCAM_PID=$!
    fi
fi

# Backgrounded so the live shipper has a PID to guard on -- it needs to know
# exactly when the writer stops, and `wait` returns the same status the
# foreground form did.
SPOOL=""
if [ "$TRANSPORT" = wifi ]; then
    # Only the board's diagnostics (stderr) cross the link while it measures.
    SPOOL=$BOARD_SPOOL_DIR/csi_spool_$STAMP.bin
    log "SPOOL $SPOOL on the board"
    ssh "${SSH_OPTS[@]}" "root@$BOARD" \
        "$BOARD_SCRIPT $DURATION $PING_INTERVAL '' $SPOOL" >/dev/null 2>>"$LOG" &
else
    ssh "${SSH_OPTS[@]}" "root@$BOARD" \
        "$BOARD_SCRIPT $DURATION $PING_INTERVAL" >"$OUT" 2>>"$LOG" &
fi
CAPTURE_PID=$!

SHIP_PID=""
if [ "$LIVE" = "1" ]; then
    LIVE_LOG=$LOG "$(dirname "$0")/csi_live_ship.sh" \
        "$OUT" "$LIVE_PATH" "$CAPTURE_PID" >>"$LOG" 2>&1 &
    SHIP_PID=$!
fi

wait "$CAPTURE_PID"
rc=$?
elapsed=$(( SECONDS - start ))

# Let the shipper flush the tail of the file before anything moves it.
live_ok=0
if [ -n "$SHIP_PID" ]; then
    wait "$SHIP_PID" 2>/dev/null && live_ok=1
    [ "$live_ok" = 1 ] || log "WARN  live ship did not complete, batch upload will cover it"
fi

# The grabber paces itself to the same DURATION, so this normally returns at
# once. It is a real wait rather than a kill because a half-written final JPEG
# would land in the archive as a corrupt file.
if [ -n "$WEBCAM_PID" ]; then
    # Bounded, not an open-ended wait. A UVC device that drops off the bus
    # leaves its /dev node behind, so the -e check above still passes and the
    # grab blocks on a device that will never answer. That used to hold the
    # segment open indefinitely: it never archived, never uploaded, and the
    # next cron fire was skipped on the lock. CSI is the primary signal and
    # must not be held hostage by the camera that only labels it.
    grace_end=$(( SECONDS + WEBCAM_GRACE ))
    while kill -0 "$WEBCAM_PID" 2>/dev/null && [ "$SECONDS" -lt "$grace_end" ]; do
        sleep 1
    done
    if kill -0 "$WEBCAM_PID" 2>/dev/null; then
        log "WARN  webcam grabber overran ${WEBCAM_GRACE}s past the capture, killing it"
        pkill -P "$WEBCAM_PID" 2>/dev/null
        kill -TERM "$WEBCAM_PID" 2>/dev/null
        sleep 2
        pkill -9 -P "$WEBCAM_PID" 2>/dev/null
        kill -9 "$WEBCAM_PID" 2>/dev/null
    fi
    wait "$WEBCAM_PID" 2>/dev/null

    # A grab killed mid-write leaves a truncated JPEG, and only the newest file
    # can be that one. Every valid JPEG ends with the EOI marker FFD9, so an
    # ending that is not FFD9 is a partial file rather than a dark frame.
    newest=$(ls -t "$FRAMES"/*.jpg 2>/dev/null | head -1)
    if [ -n "$newest" ] \
       && [ "$(tail -c2 "$newest" | od -An -tx1 | tr -d ' \n')" != "ffd9" ]; then
        log "WARN  dropped truncated final frame $(basename "$newest")"
        rm -f "$newest"
    fi

    frame_count=$(find "$FRAMES" -maxdepth 1 -name '*.jpg' 2>/dev/null | wc -l)
    log "FRAMES $frame_count jpg in $(basename "$FRAMES")"
fi

# Belt and braces: if ssh was killed the remote trap may not have fired, and a
# still-armed driver would poison the next hour's capture.
ssh "${SSH_OPTS[@]}" -o ConnectTimeout=5 "root@$BOARD" \
    '/var/iwtools/iw-priv wlan0 driver "set_csi 0" >/dev/null 2>&1; pkill -x ping 2>/dev/null; true' \
    >/dev/null 2>&1

# WiFi: the driver is off now, so the transfer can no longer feed the capture.
if [ -n "$SPOOL" ]; then
    fetch_start=$SECONDS
    if ssh "${SSH_OPTS[@]}" "root@$BOARD" "cat '$SPOOL'" >"$OUT" 2>>"$LOG"; then
        ssh "${SSH_OPTS[@]}" "root@$BOARD" "rm -f '$SPOOL'" >/dev/null 2>&1
        log "FETCH $(basename "$OUT")  $(du -h "$OUT" | cut -f1) in $(( SECONDS - fetch_start ))s over $iface"
    else
        log "WARN  fetching $SPOOL failed -- left on the board"
    fi
fi

# ---------------------------------------------------------------- validate ---
size=$(stat -c %s "$OUT" 2>/dev/null || echo 0)
human=$(du -h "$OUT" 2>/dev/null | cut -f1)

if [ "$size" -eq 0 ]; then
    rm -f "$OUT"
    # Frames whose CSI never arrived label nothing, and left behind they would
    # accumulate in scratch across every failed run until the disk filled.
    rm -rf "$FRAMES"
    # rc=3 is the board's own lock: a previous capture is still streaming, which
    # on the normal 55-in-60 schedule cannot happen, since a run always ends
    # before the next cron fires.
    if [ "$rc" -eq 3 ]; then
        log "SKIP  board still capturing from an earlier run"
        exit 0
    fi
    log "FAIL  $(basename "$OUT")  0 bytes after ${elapsed}s (rc=$rc)"
    exit 1
fi

# 0xAC is the record magic; a capture not starting with it is not a capture.
magic=$(head -c1 "$OUT" | od -An -tx1 | tr -d ' \n')
[ "$magic" = "ac" ] || log "WARN  $(basename "$OUT") starts with 0x$magic, expected 0xac"

frames=""
if [ -x "$VENV" ]; then
    frames=$("$VENV" - "$OUT" <<'PYEOF' 2>/dev/null
import sys
import numpy as np
sys.path.insert(0, "/home/cyphy/feitcsi_parser")
from backend.mtk import MTKIndex

i = MTKIndex(sys.argv[1])
if not i.count:
    print("0 frames")
    raise SystemExit
span = float(i.times[-1] - i.times[0])
gaps = int((np.diff(i.times) > 1.0).sum())
# num_rx is how many tpi slots a group filled. Two is the normal 2x2 grid; a
# capture of all-ones has no tx pair, so no ratio can be formed from it -- the
# whole ratio pipeline goes dark. That happened on 2026-08-21 by associating to
# the wrong AP, and cost a capture, so it is reported rather than left to be
# noticed later.
two = int((i.num_rx_arr >= 2).sum())
pct = 100.0 * two / i.count
out = (f"{i.count} frames, {span:.0f}s span, {i.count / span:.1f}/s, "
       f"{gaps} gaps>1s, {pct:.0f}% two-stream")
if pct < 50:
    out += "  <-- WARN no tx pair, ratio unavailable"
print(out)
PYEOF
)
fi

log "DONE  $(basename "$OUT")  ${human}  ${elapsed}s  rc=$rc  ${frames:-parse skipped}"

# ----------------------------------------------------------------- archive ---
# Plain tar, no compression. JPEG is already entropy-coded: measured 4.0% saved
# on a normal segment, which does not pay for the CPU. The archive exists to
# replace ~570 scp round trips with one, and that saving is unaffected.
#
# The exception is a dark or static scene, where near-uniform frames compressed
# 92.7%. If the camera is ever run blind for long stretches, revisit this.
if [ -d "$FRAMES" ]; then
    if tar -C "$FRAME_TMP" -cf "$ARCHIVE" "$STAMP" 2>>"$LOG"; then
        log "ARCHIVE $(basename "$ARCHIVE")  $(du -h "$ARCHIVE" | cut -f1)"
        # Only after the archive exists, so a failed tar leaves the frames on
        # disk to be recovered rather than deleting the sole copy.
        rm -rf "$FRAMES"
    else
        log "WARN  archiving $FRAMES failed, frames left in place"
    fi
fi

# ------------------------------------------------------------------ upload ---
# Date directory from the segment's own stamp, not from today's date: a segment
# that starts at 23:59 and is uploaded after midnight belongs with the day it
# recorded, not the day it finished.
# plog tags lines from the background child "POST" so the web, already
# following the next capture, does not read them as this one finishing.
plog() { if [ "$POST_ASYNC" = "1" ]; then log "POST  $*"; else log "$*"; fi; }

post_upload() {
    if [ "$UPLOAD" = "1" ]; then
        day=${STAMP%%_*}
        dest=$REMOTE_DIR/$day
        if ssh "${SSH_OPTS[@]}" "$REMOTE" "mkdir -p '$dest'" 2>>"$LOG"; then
            # The live copy is already the whole file. Promote it with a remote
            # mv rather than sending the same 45 MB a second time; fall through to
            # scp if it is short or missing.
            if [ "$live_ok" = 1 ]; then
                lsz=$(stat -c %s "$OUT" 2>/dev/null || echo 0)
                if ssh "${SSH_OPTS[@]}" "$REMOTE" \
                     "[ \"\$(stat -c %s '$LIVE_PATH' 2>/dev/null || echo 0)\" = '$lsz' ] \
                      && mv -f '$LIVE_PATH' '$dest/'" 2>>"$LOG"; then
                    plog "UPLOAD $(basename "$OUT") -> $REMOTE:$dest/ (promoted live copy)"
                    promoted=1
                else
                    plog "WARN  live copy incomplete, falling back to scp"
                    promoted=0
                fi
            else
                promoted=0
            fi

            for f in "$OUT" "$ARCHIVE"; do
                [ -f "$f" ] || continue
                [ "$f" = "$OUT" ] && [ "$promoted" = 1 ] && continue
                if scp -o BatchMode=yes -o LogLevel=ERROR -q "$f" "$REMOTE:$dest/" 2>>"$LOG"; then
                    plog "UPLOAD $(basename "$f") -> $REMOTE:$dest/"
                    # The capture is safely in $dest now, so a live copy left
                    # behind (short, or doubled by a dropped link) is only junk
                    # that the web listing shows as a second capture.
                    if [ "$f" = "$OUT" ] && [ "$LIVE" = "1" ]; then
                        ssh "${SSH_OPTS[@]}" "$REMOTE" "rm -f '$LIVE_PATH'" 2>>"$LOG" \
                            && plog "LIVE  removed the unpromoted live copy $LIVE_PATH"
                    fi
                else
                    # Left on disk deliberately. Retention prunes by age, so a
                    # failed upload survives days of retries rather than being
                    # lost at the end of this run.
                    plog "WARN  upload of $(basename "$f") failed, kept locally"
                fi
            done
        else
            plog "WARN  cannot mkdir $dest on $REMOTE, skipping upload"
        fi

        # Label the frames while the capture is still fresh. A capture whose labels
        # were never generated is one nobody can score later without going back to
        # find the frames, and by then the reason for caring has usually passed.
        #
        # Runs after the upload because it works on the archive that upload just
        # placed, and on the collection host because that is where the GPU is --
        # 55 fps there against a CPU crawl here, and labelling must never compete
        # with a capture for this laptop's radio or its camera.
        #
        # Never fatal. The frames are archived either way, and scripts/label_frames.sh
        # re-runs against them at any time.
        if [ "${CV:-1}" = "1" ] && [ -f "$ARCHIVE" ]; then
            if out=$("$(dirname "$0")/label_frames.sh" "$STAMP" 2>&1); then
                printf '%s\n' "$out" | while IFS= read -r line; do plog "LABEL$line"; done
            else
                plog "WARN  labelling skipped: $(printf '%s' "$out" | tail -1)"
            fi
        fi
    fi
}

if [ "$POST_ASYNC" = "1" ] && [ "$UPLOAD" = "1" ]; then
    exec 8>"$POST_LOCK"
    flock -s 8
    # 9>&-: the child must not keep the capture lock, or the next run SKIPs.
    ( exec 9>&-; post_upload ) </dev/null &
    log "POST  upload + labelling of $STAMP continue in the background (pid $!)"
else
    post_upload
fi

exit 0
