#!/bin/bash
# Build a work folder in which this branch's lg training scripts run as they ran on lg (/home/lg_csi/ml_lab), with only
# their paths changed, so run.sh can retrain the final 60 s and 30 s models from this checkout:
#   WORK/ml_lab/scripts   the lg scripts of experiments/final_deck_20261128, final_deck_20261130 and this package (a later
#                         package's file of the same name wins, as on lg)                    was /home/lg_csi/ml_lab/scripts
#   WORK/tmp              experiments/final_deck_20261128/lg/tmp modules + lg/inputs/tmp     was lg's /tmp
#   WORK/ml_lab/data      lg/inputs/data (in git) + links to the large inputs under LABDATA  was /home/lg_csi/ml_lab/data
#   WORK/ml_lab/v2/feat   link to FEAT, the feature caches                                   was /home/lg_csi/ml_lab/v2/feat
#   WORK/ml_lab/v2/out    the 60 s training's rows and nets
# Paths in the copied scripts: /home/lg_csi/ml_lab -> WORK/ml_lab, "/tmp -> "WORK/tmp, /home/lg_csi/feitcsi_parser-ml -> this
# checkout, /home/lg_csi/lg_csi_captures -> CAP. Nothing outside WORK is written. 2026-12-01 on lg (a fresh copy of this branch,
# every open logged): run.sh read nothing outside WORK and the checkout but FEAT (7 files), CAP (76) and LINKS (6), wrote
# nothing outside WORK, and compare.py found every P and both weight files equal.
# Inputs not in git (defaults = where they are on lg):
#   FEAT     v2/feat/{caps,scnA,scnB,scnC,scnD,refB,refD}.npz, 129 MB: lg/scripts/cy_v2_extract.py + laptop/extract/v2_extract_d.py
#            from the raw captures
#   CAP      the raw captures (captures/<date>/<stem>.bin + _meta.json; the dataset delivered with the branch)
#   LABDATA  the 30 s model's large inputs in LINKS below (under /home/lg_csi/ml_lab/data, 1.1 GB): its 30-s feature caches
#            and the 11-23 streams it cuts the demo and Day 2 pieces from
# Usage: setup.sh WORK [FEAT] [CAP] [LABDATA]
set -euo pipefail
PKG=$(cd "$(dirname "$0")/../.." && pwd); E=$(dirname "$PKG"); REPO=$(dirname "$E")
mkdir -p "$1"; W=$(cd "$1" && pwd)
FEAT=${2:-/home/lg_csi/ml_lab/v2/feat}; CAP=${3:-/home/lg_csi/lg_csi_captures}; LABDATA=${4:-/home/lg_csi/ml_lab/data}
LINKS=(cy_short_phys_std_30.pkl env2data13/lowp5_seq13pw.pkl            # 30 s feature caches, 9 MB and 61 MB
       demo1123/demo.bin demo1123/install.bin                             # the 11-23 demo stream and its install minutes
       scnD1123/cat_scn_stream_1795411939929.bin scnD1123/cat_scn_stream_1795413023149.bin)   # Day 2 streams

rm -rf "$W/ml_lab" "$W/tmp"; mkdir -p "$W/ml_lab/scripts" "$W/ml_lab/v2/out" "$W/ml_lab/data" "$W/tmp"
cp "$E"/final_deck_20261128/lg/tmp/*.py "$W/tmp/"
cp "$E"/final_deck_20261128/lg/scripts/*.py "$W/ml_lab/scripts/"
cp "$E"/final_deck_20261130/lg/scripts/*.py "$W/ml_lab/scripts/"
cp "$PKG"/lg/scripts/*.py "$W/ml_lab/scripts/"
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
sed -i -e "s#\"/tmp#\"$W/tmp#g" -e "s#/home/lg_csi/ml_lab#$W/ml_lab#g" -e "s#/home/lg_csi/feitcsi_parser-ml#$REPO#g" \
       -e "s#/home/lg_csi/lg_csi_captures#$CAP#g" "$W"/ml_lab/scripts/*.py "$W"/tmp/*.py
for x in "$FEAT"/caps.npz "$CAP" "${LINKS[@]/#/$LABDATA/}"; do [ -e "$x" ] || echo "missing input: $x"; done
echo "work folder ready: $W (repo $REPO)"
