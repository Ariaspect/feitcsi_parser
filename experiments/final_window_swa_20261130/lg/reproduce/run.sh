#!/bin/bash
# Retrain the final models in a setup.sh work folder and compare them with this branch (compare.py):
#   60 s  cy_v2_eval.py v1_full_swa, seed 0 (SAVE=1 keeps the nets) -> export_final_model.py -> WORK/export60/tfm_deck.npz
#   30 s  export_final30_model.py (re-runs cy_final30.py, seed 0, and checks its rows against lg/results/final30)
#         -> WORK/export30/tfm_deck30.npz; SKIP30=1 (as for setup.sh) leaves it out
# The 60 s comparison runs even if the 30 s step fails; the exit status is non-zero if a step or a comparison fails.
# PY: a Python with numpy, pandas, scikit-learn and torch. The results were bit-identical in lg's venv
# (/home/lg_csi/feitcsi_parser-ml/.venv/bin/python; versions in DELIVERABLES.md section 5); other versions, BLAS or CPUs
# can move P slightly, and compare.py then lists the differences. On lg (2026-12-01) the 60 s part takes about a minute,
# the 30 s part about five (it cuts its pieces from the raw captures).
# Usage: [SKIP30=1] run.sh WORK [PY]
set -euo pipefail
W=$(cd "$1" && pwd); PY=${2:-python3}; HERE=$(cd "$(dirname "$0")" && pwd)
cd "$W/ml_lab/scripts"; export OMP_NUM_THREADS=1
rm -rf "$W/ml_lab/v2/out/v1_full_swa" "$W/export60" "$W/export30"
echo "60 s: training (log $W/train60.log)"; SAVE=1 SEEDS=0 NPROC=1 "$PY" cy_v2_eval.py v1_full_swa > "$W/train60.log" 2>&1
echo "60 s: export (log $W/export60.log)"; "$PY" export_final_model.py "$W/export60" > "$W/export60.log" 2>&1
rc=0
if [ -z "${SKIP30:-}" ]; then
  echo "30 s: training + export (log $W/export30.log)"
  "$PY" export_final30_model.py "$W/export30" > "$W/export30.log" 2>&1 || { echo "30 s step failed, see $W/export30.log"; rc=1; }
fi
"$PY" "$HERE/compare.py" "$W" ${SKIP30:+--only60} || rc=1
exit $rc
