"""Synthetic-load throughput per phase (alone / + 15F / + 13F) for one level, from the worker logs and the marks.
Usage: python3 throughput.py PERF_DIR LEVEL"""
import glob
import json
import os
import sys

import numpy as np

P, LV = sys.argv[1], sys.argv[2]
logs = sorted(glob.glob(os.path.join(P, "load", f"{LV}_*.log")))
rows = {os.path.basename(f)[len(LV) + 1:-4]: np.loadtxt(f, ndmin=2) for f in logs}
out = {}
for phase in ("alone", "15F", "13F"):
    mf = os.path.join(P, f"marks_S_{LV}_{phase}.txt")
    if not os.path.exists(mf):
        continue
    m = dict(l.split() for l in open(mf) if l.strip())
    t0, t1 = float(m["sample_start"]), float(m["sample_end"])
    per = {}
    for name, a in rows.items():
        sel = a[(a[:, 0] > t0 + 5) & (a[:, 0] <= t1)]
        if len(sel):
            per[name] = float(sel[:, 1].mean())
    kinds = {}
    for name, v in per.items():
        kinds.setdefault(name.rstrip("0123456789"), []).append(v)
    out[phase] = {k: float(np.mean(v)) for k, v in kinds.items()}
base = out.get("alone", {})
for phase, d in out.items():
    print(f"{LV} {phase:<5} " + ", ".join(
        f"{k} {v:.1f}/s per worker" + (f" ({100 * (v / base[k] - 1):+.1f} % vs alone)" if phase != "alone" and k in base else "")
        for k, v in d.items()))
json.dump(out, open(os.path.join(P, f"thr_{LV}.json"), "w"))
