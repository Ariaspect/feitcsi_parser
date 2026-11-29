#!/usr/bin/env bash
# run_board.sh SRC_ROOT SCRIPT OUTNAME CAP... : copy SRC_ROOT/backend + SCRIPT + caps to board /tmp/cy_opt, run pinned to core 3, fetch log, clean
set -euo pipefail
BOARD=root@192.168.50.80
SRC=$1; SCRIPT=$2; OUT=$3; shift 3
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/cy_opt/caps" "$TMP/cy_opt/data"
tar -c -C "$SRC" --exclude=__pycache__ backend | tar -x -C "$TMP/cy_opt"
cp "$SRC/data/gt_tables.csv" "$SRC/data/ml_heads_train.csv" "$TMP/cy_opt/data/" 2>/dev/null || true
cp "$SCRIPT" "$TMP/cy_opt/run.py"
for c in "$@"; do cp "$c" "$TMP/cy_opt/caps/"; done
ssh -o ConnectTimeout=8 $BOARD 'rm -rf /tmp/cy_opt' 2>/dev/null
scp -O -q -r "$TMP/cy_opt" "$BOARD:/tmp/" 2>/dev/null
ssh $BOARD "cd /tmp/cy_opt && echo load before: \$(cat /proc/loadavg) && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 3 python3 run.py ${ARGS:-} && echo load after: \$(cat /proc/loadavg)" 2>/dev/null > "$OUT" || echo "board run failed" >> "$OUT"
for f in ${FETCH:-}; do scp -O -q "$BOARD:/tmp/cy_opt/$f" "$(dirname "$OUT")/" 2>/dev/null || true; done
ssh $BOARD 'rm -rf /tmp/cy_opt' 2>/dev/null
echo "done -> $OUT"
