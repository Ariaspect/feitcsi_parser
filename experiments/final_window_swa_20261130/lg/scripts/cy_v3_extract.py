"""Round 2 of the 11-30 comparison (user: "각 feature의 의미를 얻기 가장 좋은 연산으로 처리하되 inefficiency는 줄이자"):
the deployed 13 channels on the 40 Hz grid, 60 tokens (= v1r of round 1), with the breathing part changed one step at
a time (backend/phys_v2.series_grid_multi):
  a      each breathing operation run ONCE on the swing-removed ratio (rpm, bs_f from it too); windows as deployed
         (FarSense 10 s every 2 s, breathing lines 20 s every 4 s)
  w20    a + both on 20 s windows every 1 s          w15  a + both on 15 s windows every 1 s
  w20br  w20 + the STFT br_pk, br_com, br_f (16 channels)
Windows as round 1 (cy_v2_extract): [t1 - 60, t1). Out: /home/lg_csi/ml_lab/v2/feat3/{caps,scnA,scnB,scnC,refB}.npz."""
import sys; CODE = "/home/lg_csi/ml_lab/v2/code"; sys.path.insert(0, CODE)
import os; os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
from backend import mtk, tfm_phys_fast as TF, phys_v2 as V

CAP = Path("/home/lg_csi/lg_csi_captures"); OUT = Path("/home/lg_csi/ml_lab/v2/feat3"); OUT.mkdir(parents=True, exist_ok=True)
E2 = "/home/lg_csi/ml_lab/data/env2data13"
BREATHS = {"a": V.Breath(), "w20": V.Breath(20, 1, 20, 1), "w15": V.Breath(15, 1, 15, 1), "w20br": V.Breath(20, 1, 20, 1, True, True)}
REC = {"A": "20261022_172809", "B": "20261022_183500", "C": "20261023_132301"}


def job(a):
    stem, wins = a
    p = CAP / stem[:8] / f"{stem}.bin"; idx = mtk.MTKIndex(p); res = []
    for t1 in wins:
        r = {"stem": stem, "t1": t1}
        try:
            o = V.series_grid_multi(TF.load_grid(p, idx, t1 - 60.0, t1), BREATHS)
            if o is None:
                r["err"] = "ratio not finite"
            else:
                r.update({f"X3_{k}": v for k, v in o["X"].items()}); r["rate"] = o["rate"]
        except Exception as e:
            r["err"] = f"{type(e).__name__}: {str(e)[:100]}"
        res.append(r)
    return res


def pack(rows, name):
    ok = [r for r in rows if "err" not in r]
    d = {"stem": np.array([r["stem"] for r in ok]), "t1": np.array([r["t1"] for r in ok]), "rate": np.array([r["rate"] for r in ok])}
    for k in BREATHS:
        d[f"X3_{k}"] = np.stack([r[f"X3_{k}"] for r in ok])
    np.savez_compressed(OUT / f"{name}.npz", **d)
    print(name, len(ok), "windows, errors", [(r["stem"], r["t1"], r["err"]) for r in rows if "err" in r][:3], flush=True)


if __name__ == "__main__":
    with Pool(int(os.environ.get("NPROC", "16"))) as pl:
        R = pd.read_csv(f"{E2}/rate_survey.csv", dtype={"stem": str})
        pack([x for r in pl.map(job, [(s, [60.0]) for s in R.stem], chunksize=4) for x in r], "caps")
        for nm in ("A", "B", "C"):
            t1 = (pd.read_csv(f"{E2}/cropmin/scn_{nm}.csv").t0 + 61.0).tolist()
            pack([x for r in pl.map(job, [(REC[nm], t1[i:i + 40]) for i in range(0, len(t1), 40)]) for x in r], f"scn{nm}")
        pack([x for r in pl.map(job, [(REC["B"], [60.0 * i + 60.0]) for i in range(5)]) for x in r], "refB")
