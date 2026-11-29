"""LOEO with all data in training, judged on each room's Data-count set (user 11-24: "학습은 전체, 판정은 DATA 개수만큼").
Model env ALL12_FS (default seq15pwu), 60 s std f5, recipe as cy_short_phys_eval / cy_all12. For each held-out room the
other three rooms train with EVERY capture they have: env1 340 (its Data picks + the 70 leftovers), env2 552 (442 + the
110 later), env3 275, env3-1 110. Judged: env1's Data picks (gt_tables train), env2's Data picks (env2data13/pick.csv,
the merged tables), env3's Data counts (empty 50 of 54, static occupancy 20 of 21, date-balanced as gt_tables.py; the
rest 20 each), env3-1 all 110; the room's five install reference captures are not scored (as the bench).
Out: data/env2data13/loeo_<FS>.pkl (per capture: room, stem, cond, y, obj, P per seed). cyphy session 2026-11-24."""
import sys; sys.path.insert(0, "/tmp"); sys.path.insert(0, "/home/lg_csi/ml_lab/scripts"); sys.path.insert(0, "/home/lg_csi/feitcsi_parser-ml")
import os; os.environ["OMP_NUM_THREADS"] = "1"; sys.argv = ["x"]
import numpy as np, pandas as pd
from multiprocessing import Pool
import cy_env2data13 as E2
import cy_all12 as A12
P, S, EX = E2.P, E2.S, E2.EX
FS = os.environ.get("ALL12_FS", "seq15pwu"); ROOMS = ["env1", "env2", "env3", "env3-1"]
GT = pd.read_csv("/home/lg_csi/feitcsi_parser-ml/data/gt_tables.csv")
T = pd.read_csv("/home/lg_csi/feitcsi_parser-ml/data/ml_heads_train.csv")[["key", "ds", "cond", "y", "obj"]]


def env3_pick():
    t = T[T.ds == "env3"]; out = []
    for c, g in t.groupby("cond"):
        n = {"Empty": 50, "Static occupancy": 20}.get(c, len(g)); g = g.sort_values("key")
        dates = sorted(set(g.key.str[:8]))
        for d, k in zip(dates, E2.waterfill([int((g.key.str[:8] == d).sum()) for d in dates], n)): out += E2.spread(g[g.key.str[:8] == d].key.tolist(), k)
    return out


def test_sets():
    G2 = GT[GT.env == "env2"].set_index("stem"); pk = pd.read_csv(f"{E2.OUT}/pick.csv")
    obj = lambda c: int(any(w in c for w in ("fan", "vacuum", "Fan", "Robot")))
    rows = [dict(room="env1", stem=r.stem, cond=r.cond, y=int(r.y)) for r in GT[(GT.env == "env1") & GT.train].itertuples()]
    rows += [dict(room="env2", stem=r.stem, cond=r.grp, y=int(r.y)) for r in pk.itertuples()]
    e3 = set(env3_pick())
    rows += [dict(room="env3", stem=r.key, cond=r.cond, y=int(r.y)) for r in T[T.key.isin(e3)].itertuples()]
    rows += [dict(room="env3-1", stem=r.key, cond=r.cond, y=int(r.y)) for r in T[T.ds == "env3-1"].itertuples()]
    D = pd.DataFrame(rows); D["obj"] = D.cond.map(obj)
    ref = {k for v in P.META["ref_keys"].values() for k in v}
    return D[~D.stem.isin(ref)].reset_index(drop=True)


def job(a):
    room, seed, L1, TEST = a; s = P.data(60, FS, "f5", "std"); trr = [r for r in ROOMS if r != room]
    tr = np.flatnonzero(np.isin(S.ds[s.row], trr) & s.grid); Z = [s.pieces(tr, trr, False)]; y = [S.y[s.row[tr]]]
    extra = ([("env2", E2.SER, np.ones(len(E2.SER), int))] if "env2" in trr else []) + \
            ([("env1", [r for _, _, r in L1], np.array([v for _, v, _ in L1], int))] if "env1" in trr else [])
    for rm, rows, yy in extra:
        e = np.flatnonzero(S.ds == rm)[0]; X = EX.model_x(rows, FS, 60); n, K = X.shape[:2]
        Z.append(s.calib(X, np.broadcast_to(s.MED[e], (n, K)), np.broadcast_to(s.MAD[e], (n, K)))); y.append(yy)
    Ztr, ytr = np.concatenate(Z), np.concatenate(y); f = S.transform(Ztr); net = S.train(f(Ztr), ytr, seed, 25, 40)
    e = np.flatnonzero(S.ds == room)[0]; sd = np.exp(0.5 * np.log(s.MAD[e]) + 0.5 * np.log(s.pool(trr)))
    old = [S.ROW[k] for k in TEST if k in S.ROW]; idx = {r: i for i, r in enumerate(s.row) if s.grid[i]}
    Xo = s.X[[idx[r] for r in old]]
    new = [E2.SER[E2.SER_STEM.index(k)] for k in TEST if k not in S.ROW]
    Xs = [Xo] + ([EX.model_x(new, FS, 60)] if new else [])
    X = np.concatenate(Xs); n, K = X.shape[:2]
    p = S.pred(net, f(s.calib(X, np.broadcast_to(s.MED[e], (n, K)), np.broadcast_to(sd, (n, K)))))
    keys = [k for k in TEST if k in S.ROW] + [k for k in TEST if k not in S.ROW]
    return room, seed, dict(zip(keys, p)), len(ytr)


if __name__ == "__main__":
    D = test_sets(); print(D.groupby(["room", "cond"]).size().to_string(), flush=True)
    G1 = GT[(GT.env == "env1") & ~GT.stem.isin(set(S.D.key))]
    with Pool(6) as pl: L1 = pl.map(A12.series, list(zip(G1.stem, G1.y)))
    assert not [st for st, _, r in L1 if "err" in r]
    J = [(rm, sd, L1, D[D.room == rm].stem.tolist()) for rm in ROOMS for sd in S.SEEDS]
    with Pool(5, maxtasksperchild=1) as pl: R = pl.map(job, J)
    for rm, sd, p, n in R:
        D.loc[D.room == rm, f"p{sd}"] = D[D.room == rm].stem.map(p).to_numpy()
        if sd == 0: print(rm, "trained on", n, flush=True)
    D["P"] = D[[f"p{sd}" for sd in S.SEEDS]].mean(1); assert D.P.notna().all()
    D.to_pickle(f"{E2.OUT}/loeo_{FS}.pkl"); ok = (D.P > .5) == (D.y == 1)
    for rm in ROOMS + ["all"]:
        m = (D.room == rm) if rm != "all" else np.ones(len(D), bool)
        print(rm, "K1 %.1f K2 %.1f all %.1f n %d" % (100 * ok[m & (D.obj == 0)].mean(), 100 * ok[m & (D.obj == 1)].mean() if (m & (D.obj == 1)).any() else np.nan, 100 * ok[m].mean(), m.sum()), flush=True)
