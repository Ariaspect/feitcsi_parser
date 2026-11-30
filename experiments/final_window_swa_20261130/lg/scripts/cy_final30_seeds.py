"""30 s model, LOEO only, recipe x seed (the check behind the final 30 s recipe): RECIPE=crop20 (the deck's: S.train with
the 20-s crop, judged by one forward and by the min of four 20-s crops) or swa_full (the whole 31-token window + SWA, one
forward). Same data, rate filter, candidates and low-P5 reference as cy_final30.loeo30. Out: final30/seeds_<RECIPE>.csv."""
import sys; sys.path.insert(0, "/home/lg_csi/ml_lab/v2"); sys.path.insert(0, "/home/lg_csi/ml_lab/scripts")
import os; os.environ["OMP_NUM_THREADS"] = "1"
RECIPE = os.environ.get("RECIPE", "swa_full"); SEEDS = [int(x) for x in os.environ.get("SEEDS", "0,1,2,3,4").split(",")]
import numpy as np, pandas as pd
from multiprocessing import Pool
import cy_final30 as F
C, A30, P, S, FS, E2, sig, logit, VP = F.C, F.A30, F.P, F.S, F.FS, F.E2, F.sig, F.logit, F.VP
if RECIPE == "crop20":
    S.train = F._orig_train if hasattr(F, "_orig_train") else __import__("cy_short_eval").train
OFFS = (0, 4, 7, 11)


def job(a):
    room, seed, L1 = a
    R = pd.read_pickle(C.OUT); D = C.L.test_sets(); s = P.data(30, FS, "f5", "std"); trr = [r for r in C.ROOMS if r != room]
    f, net, n = A30.train(s, trr, L1, seed)
    fv = dict(zip(f.__code__.co_freevars, (c.cell_contents for c in f.__closure__)))
    o = dict(W=E2.params(net), mu=fv["mu"], sd=fv["sd"], pool=s.pool(trr), cal=list(s.cal))
    O = sorted([q for q in R if q["DD"] == 30 and q["room"] == room], key=lambda q: q["seed"])
    X = O[0]["X"]; st = np.array([k for k, _ in O[0]["pk"]]); keep = ~np.isin(st, list(F.LOW)); X, st = X[keep], st[keep]
    T = D[D.room == room].drop_duplicates("stem").set_index("stem"); sc = np.isin(st, list(T.index))
    med1, mad1 = S.stats(X); P1 = C.ens([o], X, med1, mad1); pick = list(pd.Series(P1).groupby(st).mean().sort_values().index[:5])
    med, mad = S.stats(X[np.isin(st, pick)]); MED = np.tile(med, (len(st), 1)); MAD = np.tile(mad, (len(st), 1))
    for c in pick:
        mi, ma = S.stats(X[np.isin(st, [q for q in pick if q != c])]); MED[st == c] = mi; MAD[st == c] = ma
    Z = np.stack([C.calib(o, X[i:i + 1], MED[i], MAD[i])[0] for i in range(len(st))])
    pb = sig(logit(o, Z)); pc = np.min([sig(logit(o, Z, s0, 20)) for s0 in OFFS], 0)
    t = T.loc[st[sc]]
    return pd.DataFrame(dict(recipe=RECIPE, seed=seed, room=room, stem=st[sc], y=t.y.to_numpy(), obj=t.obj.to_numpy(), p_base=pb[sc], p_cmin=pc[sc]))


if __name__ == "__main__":
    s = P.data(30, FS, "f5", "std"); GT = A30.L.GT; G1 = GT[(GT.env == "env1") & ~GT.stem.isin(set(S.D.key))]
    with Pool(6) as pl: L1 = pl.map(A30.series30, [(st, int(yv), o) for st, yv in zip(G1.stem, G1.y) for o in (0, 30)])
    with Pool(12) as pl: R = pd.concat(pl.map(job, [(r, sd, L1) for sd in SEEDS for r in C.ROOMS]))
    R.to_csv(f"{F.OUT}/seeds_{RECIPE}.csv", index=False)
    R13 = R[R.room != "env3-1"]
    for col in ("p_base", "p_cmin"):
        a = R13.assign(ok=(R13[col] > .5) == (R13.y == 1)).groupby("seed").apply(lambda g: pd.Series(dict(k1=100 * g[g.obj == 0].ok.mean(), k2=100 * g[g.obj == 1].ok.mean(), all=100 * g.ok.mean())))
        print(RECIPE, col, "per seed all:", a["all"].round(1).to_dict(), "| mean", a.mean().round(1).to_dict(), "sd all", round(a["all"].std(), 1), flush=True)
# gate (NOFILTER=1 RECIPE=crop20 SEEDS=1): p_base must equal the deck's cropmin/lowp5_rows.csv DD 30 rows
if __name__ == "__main__" and os.environ.get("NOFILTER"):
    A = pd.read_csv(f"{VP.E}/cropmin/lowp5_rows.csv", dtype={"stem": str}); A = A[A.DD == 30]
    R["stem"] = R.stem.astype(str); R["k"] = R.groupby(["room", "stem"]).cumcount(); A["k"] = A.groupby(["room", "stem"]).cumcount()
    M = R.merge(A[["room", "stem", "k", "p_base"]], on=["room", "stem", "k"], suffixes=("", "_deck"))
    print("gate:", len(M), "rows, max |p_base - deck|", float(np.abs(M.p_base - M.p_base_deck).max()), flush=True)
