"""Scenario B with its own 5-min empty reference (user 11-16: B is not env3, it has no separate empty captures; take the
reference from inside the recording). cy_short_phys_eval's "f5" B used env3's five install empties (wrong room). Here
the f5 B reference is B's first five empty minutes (18:35-18:40), each of those scored leave-same-minute-out; MAD
mixed half with the training rooms' pool as everywhere. Only the scnC fold (train env1 + env2), 60 / 30 s, std, the
three models; 30 s 15F = the u-defined retrain (cy_short_phys_u30 "nan"). Retrains (same seeds, so A / scnC must
reproduce cy_short_phys_eval). Out: data/cy_short_b5.{pkl,out}. cyphy session 2026-11-16."""
import sys; sys.path.insert(0, "/tmp"); sys.path.insert(0, "/home/lg_csi/ml_lab/scripts")
import os; os.environ["OMP_NUM_THREADS"] = "1"; ARG = sys.argv[1:]; sys.argv = ["x"]
import numpy as np, pandas as pd
from multiprocessing import Pool
import cy_short_phys_u30 as U
P, S = U.P, U.S
REF = np.arange(5)                                   # B minutes 0-4 = 18:35-18:40, all empty
assert (S.yB[REF] == 0).all()


def calB5(s, trr):
    pm = s.pool(trr); out = s.B.copy(); ref = np.isin(s.Bw, REF)
    for i in range(len(s.B)):
        med, sd = P.stats(s.B[ref & (s.Bw != s.Bw[i])]); sd = np.exp(0.5 * np.log(sd) + 0.5 * np.log(pm))
        out[i:i + 1] = s.calib(s.B[i:i + 1], med[None], sd[None])
    return out


def job(a):
    Dd, fs, sd = a
    U.MODE[0] = "nan" if (Dd == 30 and fs == "seq15pwu") else None
    d = P.data(Dd, fs, "f5", "std"); d.calB = calB5.__get__(d)
    _, o = P.job((Dd, fs, "f5", "std", 4, sd)); return a, o


def score(R):
    R0 = pd.read_pickle(f"{S.LAB}/cy_short_phys_eval.pkl"); U30 = pd.read_pickle(f"{S.LAB}/cy_short_phys_u30.pkl")
    old = {(Dd, fs, sd): o for (Dd, fs, rg, arm, oi, sd), o in R0 if rg == "f5" and arm == "std" and oi == 4}
    old.update({(30, "seq15pwu", sd): o for (m, oi, sd), o in U30 if m == "nan" and oi == 4})
    rows = {}
    for Dd in (60, 30):
        for fs in P.FSETS:
            new = [o for (d_, f_, sd), o in sorted(R, key=lambda r: r[0][2]) if d_ == Dd and f_ == fs]
            ol = [old[(Dd, fs, sd)] for sd in S.SEEDS]
            rep = max(float(np.abs(n["A"] - q["A"]).max()) for n, q in zip(new, ol))
            n = new[0]["B"].shape[0] // 15; yB = np.repeat(S.yB, n); w = np.repeat(np.arange(15), n)
            PB = np.mean([o["B"] for o in new], 0); PBo = np.mean([o["B"] for o in ol], 0); ok = (PB > .5) == yB
            rows[f"{Dd}s {fs}"] = {"B own5 (all)": 100 * ok.mean(), "B own5 (excl ref min)": 100 * ok[w >= 5].mean(),
                                  "B own5 empty": 100 * ok[yB == 0].mean(), "B own5 occupied": 100 * ok[yB == 1].mean(),
                                  "B env3-ref (old)": 100 * ((PBo > .5) == yB).mean(), "A max|dP| vs old": rep}
    print(pd.DataFrame(rows).T.round(3).to_string())


if __name__ == "__main__":
    if ARG and ARG[0] == "score": score(pd.read_pickle(f"{S.LAB}/cy_short_b5.pkl")); sys.exit()
    J = [(Dd, fs, sd) for Dd in (60, 30) for fs in P.FSETS for sd in S.SEEDS]; print("jobs", len(J), flush=True)
    with Pool(6, maxtasksperchild=5) as pl: R = pl.map(job, J)
    pd.to_pickle(R, f"{S.LAB}/cy_short_b5.pkl"); score(R)
