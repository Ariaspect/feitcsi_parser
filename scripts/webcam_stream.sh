#!/usr/bin/env bash
#
# Live webcam view with YOLO person boxes, served on this host's loopback.
#
#   scripts/webcam_stream.sh [SECONDS]        # default: run until interrupted
#   open http://127.0.0.1:8001/
#
# The camera's own MJPEG goes into scripts/mjpeg_detect_relay.py unchanged (no
# transcode); the relay draws the person boxes and serves the stream on
# 127.0.0.1 only, so nothing is exposed to the network. Needs WEBCAM_DEV and
# CV_WEIGHTS (rig.env or the environment), ffmpeg, and a free camera -- a
# capture taking frames holds it, and this refuses to fight for it.
set -uo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$HERE")
. "$HERE/rig_env.sh"

DUR=${1:-}
DEV=${WEBCAM_DEV:-}
W=${W:-1280}
H=${H:-720}
FPS=${FPS:-15}
PORT=${PORT:-8001}
PY=${PY:-$REPO/.venv/bin/python}
[ -x "$PY" ] || PY=$(command -v python3 || true)

[ -n "$DEV" ] || { echo "no WEBCAM_DEV set (rig.env)" >&2; exit 1; }
[ -e "$DEV" ] || { echo "no such camera: $DEV" >&2; exit 1; }
[ -n "${CV_WEIGHTS:-}" ] || { echo "no CV_WEIGHTS set (YOLO weights; rig.env)" >&2; exit 1; }

# fuser rather than a lock file: the capture pipeline grabs the same camera, and
# what matters is whether the device is actually held, not whether we think so.
if fuser "$DEV" >/dev/null 2>&1; then
    echo "$DEV is busy -- a capture is probably running. Refusing to fight for it." >&2
    exit 1
fi

TLIMIT=()
[ -n "$DUR" ] && TLIMIT=(-t "$DUR")

echo "streaming $W x $H @ ${FPS}fps from $DEV -> http://127.0.0.1:$PORT/"
ffmpeg -hide_banner -loglevel error \
    -f v4l2 -input_format mjpeg -video_size "${W}x${H}" -framerate "$FPS" \
    -i "$DEV" -an "${TLIMIT[@]}" -c:v copy -f mjpeg - \
| "$PY" "$HERE/mjpeg_detect_relay.py" --model "$CV_WEIGHTS" --port "$PORT"
