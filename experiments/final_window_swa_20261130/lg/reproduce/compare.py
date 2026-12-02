"""Compare a run.sh retraining (WORK) with this branch: every P of the 60 s model's rows against lg/results/final60, every
P of the 30 s model's rows against lg/results/final30, the exported weights against backend/tfm_deck.npz and
models/tfm_deck30.npz (bit for bit: dtype, shape and bytes), and their JSON beside them (all but the provenance fields
"sources", "created" and "training.script"). Exit 1 if a window differs, any P differs by 1e-5 or more or is NaN on one side
only, a verdict flips, a file is missing, or a weight or JSON field differs.
Usage: python compare.py WORK [--only60]"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(sys.argv[1]).resolve(); PKG = Path(__file__).resolve().parents[2]; REPO = PKG.parents[1]
ONLY60 = "--only60" in sys.argv[2:]
KEYS = ("DD", "room", "stem", "t", "t0", "t1")
bad = []


def same_key(a, b, c):
    if c in ("room", "stem"): return a[c].astype(str).equals(b[c].astype(str))
    return bool(np.allclose(a[c], b[c], rtol=0, atol=1e-6))          # absolute: t is epoch seconds (~1.8e9)


def rows(name, new, old):
    if not new.exists():
        print(f"{name}: missing {new}"); bad.append(name); return
    a = pd.read_csv(new, dtype={"stem": str}); b = pd.read_csv(old, dtype={"stem": str})
    same = len(a) == len(b) and all(same_key(a, b, c) for c in KEYS if c in b)
    if same:
        pa, pb = a.p_base.to_numpy(float), b.p_base.to_numpy(float); both = ~np.isnan(pa) & ~np.isnan(pb)
        nan = int((np.isnan(pa) != np.isnan(pb)).sum())
        d = float(np.abs(pa[both] - pb[both]).max()) if both.any() else 0.0
        flips = int(((pa[both] > .5) != (pb[both] > .5)).sum())
    else:
        nan, d, flips = -1, np.inf, -1
    print(f"{name}: {len(a)} rows, same windows {same}, max |dP| {d:.1e}, verdict flips {flips}, NaN on one side {nan}")
    if not same or nan or d >= 1e-5 or flips: bad.append(name)


def strip(meta):
    m = {k: v for k, v in meta.items() if k not in ("sources", "created")}
    m["training"] = {k: v for k, v in m.get("training", {}).items() if k != "script"}
    return m


def weights(name, new, old):
    if not new.exists():
        print(f"{name}: missing {new}"); bad.append(name); return
    a, b = np.load(new), np.load(old)
    same = sorted(a.files) == sorted(b.files) and all(a[k].dtype == b[k].dtype and a[k].shape == b[k].shape
                                                      and a[k].tobytes() == b[k].tobytes() for k in a.files)
    ja, jb = (json.load(open(p.with_suffix(".json"))) for p in (new, old))
    js = strip(ja) == strip(jb)
    print(f"{name}: {len(a.files)} arrays, bit-identical to {old.relative_to(REPO)}: {same}; JSON equal: {js}")
    if not same or not js: bad.append(name)


for n in ("loeo_rows", "scn_A", "scn_B", "scn_C", "scn_D"):
    rows(f"60 s {n}", W / "ml_lab/v2/out/v1_full_swa/s0" / f"{n}.csv", PKG / "lg/results/final60" / f"{n}.csv")
weights("60 s weights", W / "export60/tfm_deck.npz", REPO / "backend/tfm_deck.npz")
if not ONLY60:
    for n in ("lowp5_rows30", "scn30_A", "scn30_B", "scn30_C", "scn30_D", "scn30_DEMO"):
        rows(f"30 s {n}", W / "export30/run" / f"{n}.csv", PKG / "lg/results/final30" / f"{n}.csv")
    weights("30 s weights", W / "export30/tfm_deck30.npz", PKG / "models/tfm_deck30.npz")
print(("ALL EQUAL" if not bad else f"DIFFERENT: {bad}") + (" (60 s only)" if ONLY60 else ""))
sys.exit(1 if bad else 0)
