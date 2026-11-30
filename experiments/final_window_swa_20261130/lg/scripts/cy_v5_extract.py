"""Final round of the 11-30 comparison (user: "기존에서 그냥 말 안되는 부분만 고치고 결과 뽑자"): the deployed seq13pw
code and grid (native rate, 61 tokens) with ONE change -- the breathing lines (bs_w, bs_f) every 1 s instead of every 4 s
(tfm_series.BS_HOP), so each token has a value; the 20 s window and every other channel unchanged. Windows as round 1:
v1's [t0, t0 + 61). Out: /home/lg_csi/ml_lab/v2/feat5/{caps,scnA,scnB,scnC,refB}.npz (key X5_bs1)."""
import sys; CODE = "/home/lg_csi/ml_lab/v2/code"; sys.path.insert(0, CODE)
import os; os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
from backend import mtk, tfm_phys as TP, tfm_phys_fast as TF, tfm_series as TS
TS.BS_HOP = 1.0
CAP = Path("/home/lg_csi/lg_csi_captures"); OUT = Path("/home/lg_csi/ml_lab/v2/feat5"); OUT.mkdir(parents=True, exist_ok=True)
E2 = "/home/lg_csi/ml_lab/data/env2data13"; CH1 = TP.META["models"]["seq13pw"]["channels"]
REC = {"A": "20261022_172809", "B": "20261022_183500", "C": "20261023_132301"}


def job(a):
    stem, wins = a
    p = CAP / stem[:8] / f"{stem}.bin"; idx = mtk.MTKIndex(p); res = []
    for t0, l1 in wins:
        r = {"stem": stem, "t1": t0 + l1}
        try:
            G = TF.load_grid(p, idx, t0, t0 + l1); s = TF.series_grid(G, CH1)
            tt = G["tt"]; r["rate"] = (len(tt) - 1) / float(tt[-1] - tt[0])
            if s is None: r["err"] = "ratio not finite"
            else: r["X5_bs1"] = TP.matrix(s["S"], "seq13pw")
        except Exception as e:
            r["err"] = f"{type(e).__name__}: {str(e)[:100]}"
        res.append(r)
    return res


def pack(rows, name):
    ok = [r for r in rows if "err" not in r]
    np.savez_compressed(OUT / f"{name}.npz", stem=np.array([r["stem"] for r in ok]), t1=np.array([r["t1"] for r in ok]),
                        rate=np.array([r["rate"] for r in ok]), X5_bs1=np.stack([r["X5_bs1"] for r in ok]))
    print(name, len(ok), "windows, errors", [(r["stem"], r["t1"], r["err"]) for r in rows if "err" in r][:3], flush=True)


if __name__ == "__main__":
    with Pool(int(os.environ.get("NPROC", "16"))) as pl:
        R = pd.read_csv(f"{E2}/rate_survey.csv", dtype={"stem": str})
        pack([x for r in pl.map(job, [(s, [(0.0, 61.0)]) for s in R.stem], chunksize=4) for x in r], "caps")
        for nm in ("A", "B", "C"):
            t0 = pd.read_csv(f"{E2}/cropmin/scn_{nm}.csv").t0.tolist()
            pack([x for r in pl.map(job, [(REC[nm], [(a, 61.0) for a in t0[i:i + 40]]) for i in range(0, len(t0), 40)]) for x in r], f"scn{nm}")
        pack([x for r in pl.map(job, [(REC["B"], [(60.0 * i, 60.0)]) for i in range(5)]) for x in r], "refB")
