#!/usr/bin/env bash
#
# Label a capture's webcam frames with person detections.
#
#   scripts/label_frames.sh <capture.bin|stamp>
#   scripts/label_frames.sh 20260909_195450
#
# Produces <stamp>_cv.json beside the capture's frame archive in the capture
# directory, with scripts/cv_presence.py (YOLO, from the project's
# dependencies). The weights come from CV_WEIGHTS (rig.env or the
# environment); a GPU is used when torch sees one, else the CPU.
#
# Detections are stored as boxes WITH confidences and WITHOUT an ROI filter,
# deliberately. A frame-wide "occupied" boolean is wrong the moment a second
# person is in shot -- 20260903_195337 has a bystander at the desk for its
# whole length and scores 100% occupied frame-wide, 91.8% against a chair ROI
# -- and the fix is to score a region in analysis, where it can be changed,
# not to discard the evidence here.
set -uo pipefail

TARGET=${1:-}
[ -n "$TARGET" ] || { echo "usage: label_frames.sh <capture.bin|stamp>" >&2; exit 2; }

STAMP=$(basename "$TARGET"); STAMP=${STAMP%.bin}

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$HERE")
. "$HERE/rig_env.sh"
CAPTURE_DIR=${CAPTURE_DIR:-$REPO/captures}
CV_PY=${CV_PY:-$REPO/.venv/bin/python}
[ -x "$CV_PY" ] || CV_PY=$(command -v python3 || true)
SAMPLES=${CV_SAMPLES:-6}
[ -n "${CV_WEIGHTS:-}" ] || { echo "no CV_WEIGHTS set (YOLO weights; rig.env)" >&2; exit 1; }

# The archive format changed mid-dataset: 20260824 and part of 20260825 are
# .tar.zst, everything since is a plain .tar. Try both rather than reporting
# "no frames" for the compressed ones.
tar_path=""
for ext in tar tar.zst; do
    if [ -f "$CAPTURE_DIR/${STAMP}_frames.$ext" ]; then
        tar_path=$CAPTURE_DIR/${STAMP}_frames.$ext
        break
    fi
done
[ -n "$tar_path" ] || { echo "no frame archive for $STAMP in $CAPTURE_DIR" >&2; exit 1; }

# An existing sidecar is kept rather than regenerated: the pass is
# deterministic, and cv_presence.py refuses to overwrite without -f anyway.
# CV_FORCE=1 for a new model, a new confidence floor, or a changed ROI.
out=$CAPTURE_DIR/${STAMP}_cv.json
if [ "${CV_FORCE:-0}" = "1" ] || [ ! -f "$out" ]; then
    force=""
    [ "${CV_FORCE:-0}" = "1" ] && force="-f"
    if ! "$CV_PY" "$HERE/cv_presence.py" "$tar_path" --model "$CV_WEIGHTS" \
            --save-annotated "$SAMPLES" $force >/dev/null 2>&1; then
        echo "labelling failed for $STAMP -- frames are archived, so it can be re-run" >&2
        exit 1
    fi
fi
[ -f "$out" ] || { echo "labelling ran but wrote no $(basename "$out")" >&2; exit 1; }

python3 - "$out" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
frames = d.get("frames", [])
withp = sum(1 for f in frames if f.get("boxes"))
most = max((f.get("n", 0) for f in frames), default=0)
if frames:
    print("  cv: %d/%d frames with a person (%.1f%%), max %d in frame"
          % (withp, len(frames), 100.0 * withp / len(frames), most))
    if most > 1:
        # Worth saying out loud: frame-wide occupancy stops meaning "the
        # subject" the moment a second person is in shot.
        print("  cv: MORE THAN ONE PERSON in some frames -- score a chair ROI,"
              " not the whole frame")
PY
echo "  cv sidecar: $(basename "$out")"
