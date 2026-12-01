"""Compare a run.sh retraining (WORK) with this branch: every P of the 60 s model's rows against lg/results/final60, every
P of the 30 s model's rows against lg/results/final30, and the exported weights against backend/tfm_deck.npz and
models/tfm_deck30.npz (bit for bit). Exit 1 if any P differs by 1e-5 or more, a verdict flips or a weight differs.
Usage: python compare.py WORK"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(sys.argv[1]).resolve(); PKG = Path(__file__).resolve().parents[2]; REPO = PKG.parents[1]
KEYS = ("DD", "room", "stem", "t", "t0", "t1")
bad = []


def rows(name, new, old):
    a = pd.read_csv(new, dtype={"stem": str}); b = pd.read_csv(old, dtype={"stem": str})
    same = len(a) == len(b) and all(a[c].astype(str).equals(b[c].astype(str)) if c in ("room", "stem") else np.allclose(a[c], b[c])
                                    for c in KEYS if c in b)
    d = float(np.abs(a.p_base.to_numpy() - b.p_base.to_numpy()).max()) if same else np.inf
    flips = int(((a.p_base > .5) != (b.p_base > .5)).sum()) if same else -1
    print(f"{name}: {len(a)} rows, same windows {same}, max |dP| {d:.1e}, verdict flips {flips}")
    if not same or d >= 1e-5 or flips: bad.append(name)


def weights(name, new, old):
    a, b = np.load(new), np.load(old)
    same = sorted(a.files) == sorted(b.files) and all(np.array_equal(a[k], b[k], equal_nan=True) for k in a.files)
    print(f"{name}: {len(a.files)} arrays, bit-identical to {old.relative_to(REPO)}: {same}")
    if not same: bad.append(name)


for n in ("loeo_rows", "scn_A", "scn_B", "scn_C", "scn_D"):
    rows(f"60 s {n}", W / "ml_lab/v2/out/v1_full_swa/s0" / f"{n}.csv", PKG / "lg/results/final60" / f"{n}.csv")
for n in ("lowp5_rows30", "scn30_A", "scn30_B", "scn30_C", "scn30_D", "scn30_DEMO"):
    rows(f"30 s {n}", W / "export30/run" / f"{n}.csv", PKG / "lg/results/final30" / f"{n}.csv")
weights("60 s weights", W / "export60/tfm_deck.npz", REPO / "backend/tfm_deck.npz")
weights("30 s weights", W / "export30/tfm_deck30.npz", PKG / "models/tfm_deck30.npz")
print("ALL EQUAL" if not bad else f"DIFFERENT: {bad}")
sys.exit(1 if bad else 0)
