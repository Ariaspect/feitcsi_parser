#!/bin/bash
# Build a work folder in which this branch's lg training scripts run as they ran on lg (/home/lg_csi/ml_lab), with only
# their paths changed, so run.sh can retrain the final 60 s and 30 s models from this checkout:
#   WORK/ml_lab/scripts   the lg scripts of experiments/final_deck_20261128, final_deck_20261130 and this package (a later
#                         package's file of the same name wins, as on lg) + lg/inputs/scripts    was /home/lg_csi/ml_lab/scripts
#   WORK/tmp              experiments/final_deck_20261128/lg/tmp modules + lg/inputs/tmp     was lg's /tmp
#   WORK/ml_lab/data      lg/inputs/data (in git) + links to the large inputs under LABDATA  was /home/lg_csi/ml_lab/data
#   WORK/ml_lab/v2/feat   link to FEAT, the feature caches                                   was /home/lg_csi/ml_lab/v2/feat
#   WORK/ml_lab/v2/out    the 60 s training's rows and nets
# Paths in the copied scripts (one pass, so an inserted path is never rewritten again): /home/lg_csi/ml_lab -> WORK/ml_lab,
# "/tmp -> "WORK/tmp, /home/lg_csi/feitcsi_parser-ml -> this checkout, /home/lg_csi/lg_csi_captures -> CAP, and
# cy_curve_eval's R + "/backend/ml_heads.json" -> WORK/ml_lab/data/ml_heads.json. Nothing outside WORK is written.
# WORK must be a new or empty folder, or one this script made before (it then replaces WORK/ml_lab and WORK/tmp).
# 2026-12-01 on lg (a fresh copy of this branch, every open logged): run.sh read nothing outside WORK and the checkout but
# FEAT (7 files), CAP (76) and LINKS (6), wrote nothing outside WORK, and compare.py found every P and both weight files equal.
# Inputs not in git (arguments; relative paths are taken from the current folder):
#   FEAT     v2/feat/{caps,scnA,scnB,scnC,refB}.npz (lg/scripts/cy_v2_extract.py) and {scnD,refD}.npz
#            (laptop/extract/v2_extract_d.py), 129 MB; see DELIVERABLES.md section 5 on rebuilding them
#   CAP      the raw captures (captures/<date>/<stem>.bin + _meta.json; the dataset delivered with the branch)
#   LABDATA  the 30 s model's large inputs in LINKS below (lg's ml_lab/data, 1.1 GB): its 30-s feature caches and the
#            11-23 streams it cuts the demo and Day 2 pieces from. SKIP30=1: not needed, run.sh then retrains the 60 s
#            model only
# A missing input stops the script. Usage: setup.sh WORK FEAT CAP LABDATA | SKIP30=1 setup.sh WORK FEAT CAP
set -euo pipefail
abs() { case "$1" in /*) echo "$1" ;; *) echo "$PWD/$1" ;; esac; }
PKG=$(cd "$(dirname "$0")/../.." && pwd); E=$(dirname "$PKG"); REPO=$(dirname "$E")
usage="usage: setup.sh WORK FEAT CAP LABDATA | SKIP30=1 setup.sh WORK FEAT CAP"
[ $# -ge 3 ] && { [ -n "${SKIP30:-}" ] || [ $# -ge 4 ]; } || { echo "$usage" >&2; exit 2; }
FEAT=$(abs "$2"); CAP=$(abs "$3"); LABDATA=$(abs "${4:-.}")
LINKS=(cy_short_phys_std_30.pkl env2data13/lowp5_seq13pw.pkl            # 30 s feature caches, 9 MB and 61 MB
       demo1123/demo.bin demo1123/install.bin                             # the 11-23 demo stream and its install minutes
       scnD1123/cat_scn_stream_1795411939929.bin scnD1123/cat_scn_stream_1795413023149.bin)   # Day 2 streams
[ -n "${SKIP30:-}" ] && LINKS=()
miss=0
for x in "$FEAT"/{caps,scnA,scnB,scnC,scnD,refB,refD}.npz "$CAP" "${LINKS[@]/#/$LABDATA/}"; do
  [ -e "$x" ] || { echo "missing input: $x" >&2; miss=1; }
done
[ $miss = 0 ] || exit 1

mkdir -p "$1"; W=$(cd "$1" && pwd)
if [ -n "$(ls -A "$W")" ] && [ ! -e "$W/.reproduce_work" ]; then
  echo "WORK must be a new or empty folder, or one setup.sh made: $W" >&2; exit 1
fi
touch "$W/.reproduce_work"
rm -rf "$W/ml_lab" "$W/tmp"; mkdir -p "$W/ml_lab/scripts" "$W/ml_lab/v2/out" "$W/ml_lab/data" "$W/tmp"
cp "$E"/final_deck_20261128/lg/tmp/*.py "$W/tmp/"
cp "$E"/final_deck_20261128/lg/scripts/*.py "$W/ml_lab/scripts/"
cp "$E"/final_deck_20261130/lg/scripts/*.py "$W/ml_lab/scripts/"
cp "$PKG"/lg/scripts/*.py "$W/ml_lab/scripts/"
cp "$PKG"/lg/inputs/scripts/*.py "$W/ml_lab/scripts/"
cp -r "$PKG"/lg/inputs/data/. "$W/ml_lab/data/"
cp "$PKG"/lg/inputs/tmp/* "$W/tmp/"
# rows the 30 s run checks itself against: this package's final30 rows (export_final30_model.py's STORED), and the 11-28
# deck's seed-1 30 s rows that cy_deck_cropmin30.scenarios30 prints its difference to (window times asserted equal)
mkdir -p "$W/ml_lab/data/env2data13/final30" "$W/ml_lab/data/demo1123"
cp "$PKG"/lg/results/final30/*.csv "$W/ml_lab/data/env2data13/final30/"
cp "$E"/final_deck_20261128/lg/results/scn5s30_seed_?.csv "$W/ml_lab/data/env2data13/"
cp "$E"/final_deck_20261128/laptop/rtp/cy_demo30_all.csv "$W/ml_lab/data/demo1123/"
ln -s "$FEAT" "$W/ml_lab/v2/feat"
for f in "${LINKS[@]}"; do mkdir -p "$(dirname "$W/ml_lab/data/$f")"; ln -s "$LABDATA/$f" "$W/ml_lab/data/$f"; done
python3 - "$W" "$REPO" "$CAP" "$W"/ml_lab/scripts/*.py "$W"/tmp/*.py <<'PY'
import re, sys
W, REPO, CAP, files = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
SUB = {'R + "/backend/ml_heads.json"': repr(f"{W}/ml_lab/data/ml_heads.json"), '"/tmp': f'"{W}/tmp',
       "/home/lg_csi/ml_lab": f"{W}/ml_lab", "/home/lg_csi/feitcsi_parser-ml": REPO, "/home/lg_csi/lg_csi_captures": CAP}
rx = re.compile("|".join(map(re.escape, SUB)))
for f in files:
    s = open(f).read(); t = rx.sub(lambda m: SUB[m.group(0)], s)
    if t != s: open(f, "w").write(t)
PY
echo "work folder ready: $W (repo $REPO)${SKIP30:+, 60 s only}"
