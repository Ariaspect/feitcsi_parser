"""13F or 15F (env ALL12_FS, default seq13pw) 1-min trained on EVERY env1 and env2 capture of the GT tables (user 11-24: "환경 1,2 모든 데이터"): the scnC fold's
rows (env1 270 = its Data picks, env2 442) + env2's 110 later captures (cy_env2_extra_series) + env1's 70 leftovers
(gt_tables env1 rows outside the Data pick: empty 20, rot fan 20, static fan 20, static fan + still 10; series here with
cy_short_phys_extract's 60 s path) = 892. Code, seeds, f5 calibration and packing as cy_env2data13. Fold name "all12".
Also judges what the scnC nets judge in cy_all110 (scnC minutes, scenario A with env3's reference, B with its own first
five minutes, cy_short_b5). Out: data/env2data13/tfm_phys_all12_<FS>.npz + all12_<FS>_abc.pkl. cyphy session 2026-11-24."""
import sys; sys.path.insert(0, "/tmp"); sys.path.insert(0, "/home/lg_csi/ml_lab/scripts"); sys.path.insert(0, "/home/lg_csi/feitcsi_parser-ml")
import os; os.environ["OMP_NUM_THREADS"] = "1"; sys.argv = ["x"]
import numpy as np, pandas as pd
from multiprocessing import Pool
import cy_env2data13 as E2
import cy_short_phys_extract as PX
import cy_short_b5 as B5
P, S, EX = E2.P, E2.S, E2.EX
FS = os.environ.get("ALL12_FS", "seq13pw"); CAP = "/home/lg_csi/lg_csi_captures"


def series(a):
    stem, y = a; r = PX.run((("train", stem, f"{CAP}/{stem[:8]}/{stem}.bin", 0, 0.0, 61.0), 60, "std")); return stem, y, r


def job(a):
    seed, L1 = a; s = P.data(60, FS, "f5", "std"); s.calB = B5.calB5.__get__(s); name, trr = S.OUTER[4]
    tr = np.flatnonzero(np.isin(S.ds[s.row], trr) & s.grid); Z = [s.pieces(tr, trr, False)]; y = [S.y[s.row[tr]]]
    for room, rows, yy in (("env2", E2.SER, np.ones(len(E2.SER), int)), ("env1", [r for _, _, r in L1], np.array([v for _, v, _ in L1], int))):
        e = np.flatnonzero(S.ds == room)[0]; X = EX.model_x(rows, FS, 60); n, K = X.shape[:2]
        Z.append(s.calib(X, np.broadcast_to(s.MED[e], (n, K)), np.broadcast_to(s.MAD[e], (n, K)))); y.append(yy)
    Ztr, ytr = np.concatenate(Z), np.concatenate(y)
    f = S.transform(Ztr); net = S.train(f(Ztr), ytr, seed, 25, 40)
    mu = np.nanmean(Ztr, axis=(0, 2)); sd = np.nanstd(Ztr, axis=(0, 2)); sd = np.where(sd > 1e-9, sd, 1.0)
    te = np.flatnonzero(s.grid & (S.ds[s.row] == "scnC") & ~P.ISREF[s.row])
    abc = dict(row=s.row[te], p=S.pred(net, f(s.pieces(te, trr, True))), A=S.pred(net, f(s.calA(trr))), B=S.pred(net, f(s.calB(trr))))
    return seed, dict(mu=mu, sd=sd, pool=s.pool(trr), W=E2.params(net), n=len(ytr), npos=int(ytr.sum()), abc=abc)


if __name__ == "__main__":
    GT = pd.read_csv("/home/lg_csi/feitcsi_parser-ml/data/gt_tables.csv"); G1 = GT[(GT.env == "env1") & ~GT.stem.isin(set(S.D.key))]
    assert len(G1) == 70, len(G1)
    with Pool(6) as pl: L1 = pl.map(series, list(zip(G1.stem, G1.y)))
    err = [st for st, _, r in L1 if "err" in r]; print("env1 leftovers", len(L1), "errors", err, flush=True); assert not err
    with Pool(5, maxtasksperchild=1) as pl: R = pl.map(job, [(sd, L1) for sd in S.SEEDS])
    Z = {}
    for sd, o in sorted(R, key=lambda r: r[0]):
        print(f"all12 seed {sd}: n {o['n']} (person {o['npos']})", flush=True)
        for k in ("mu", "sd", "pool"): Z[f"{FS}_all12_{k}"] = o[k]
        for k, v in o["W"].items(): Z[f"{FS}_all12_s{sd}_{k}"] = v
    np.savez(f"{E2.OUT}/tfm_phys_all12_{FS}.npz", **Z); pd.to_pickle({sd: o["abc"] for sd, o in R}, f"{E2.OUT}/all12_{FS}_abc.pkl")
    if FS == "seq13pw":
        old = np.load(f"{E2.OUT}/tfm_phys_all12.npz"); print("same nets as the first all12 run:", all(np.array_equal(old[k], Z[k]) for k in old.files), flush=True)
    print("saved", len(Z), "arrays", flush=True)
