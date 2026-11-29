#!/usr/bin/env bash
# 30 s vs 1-min board timing of seq13pw / seq15pwu (bench_dlag_board.py) on the 8 windows of run_tfm_phys_board.sh.
set -euo pipefail
BOARD=root@192.168.50.80; ROOT=/home/cyphy/feitcsi_parser-wt-ml; CAPS=/home/cyphy/feitcsi_parser/captures
B=/tmp/claude-1000/-home-cyphy-feitcsi-parser-wt-ml/fa963124-939d-4e6f-93f8-1515da3c59dc/scratchpad/b30d
STEMS="20261001_151502 20261002_040002 20261013_120426 20261021_142736 20261023_111259 20261009_112535 20261013_164146 20261021_164727"
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/cy_pd30/caps" "$TMP/cy_pd30/data"
tar -c -C "$ROOT" --exclude=__pycache__ backend | tar -x -C "$TMP/cy_pd30"
cp "$ROOT/data/gt_tables.csv" "$ROOT/data/ml_heads_train.csv" "$TMP/cy_pd30/data/"; cp "$B/bench_dlag_board.py" "$TMP/cy_pd30/"
for s in $STEMS; do f=""; for c in "$CAPS/$s.bin" "$CAPS/lg_archive/${s:0:8}/$s.bin"; do [ -f "$c" ] && { f=$c; break; }; done
  [ -n "$f" ] || { echo "missing $s" >&2; exit 1; }; cp "$f" "$TMP/cy_pd30/caps/"; done
ssh -o ConnectTimeout=8 "$BOARD" 'rm -rf /tmp/cy_pd30; df -h /tmp | tail -1; echo "load $(cat /proc/loadavg)"'
scp -O -q -r "$TMP/cy_pd30" "$BOARD:/tmp/"
ssh "$BOARD" 'cd /tmp/cy_pd30 && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 3 python3 bench_dlag_board.py . 3 timing30.json caps/*.bin 2>&1 | grep -v -i warn | grep -v "^  *v\[j\]\|^  *return"; echo "load after $(cat /proc/loadavg)"' | tee "$B/board.log"
scp -O -q "$BOARD:/tmp/cy_pd30/timing30.json" "$B/board.json"
ssh "$BOARD" 'rm -rf /tmp/cy_pd30'; echo "fetched $B/board.json; board /tmp/cy_pd30 removed"
