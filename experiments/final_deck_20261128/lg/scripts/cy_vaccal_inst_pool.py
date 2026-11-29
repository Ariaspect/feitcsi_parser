"""Held-out room's candidate pool WITH its install minutes (user 11-28: 판정하는방에서는 또 왜 설치분 제외함? 하지마).
1-min LOEO, floor-in nets (vaccal_inst_nets.pkl), test reference = mb pick (5 minutes by motion rank among below-median
breathing rank) from the room's scored minutes + its 5 install minutes, w 0. Install minutes are candidates only, never
scored. Compared with the same nets on the pool without install, and the deck. Out: data/env2data13/vaccal_inst_pool.out"""
import sys; sys.path.insert(0, "/home/lg_csi/ml_lab/scripts")
import os; os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, pandas as pd
from multiprocessing import Pool
import cy_vaccal_inst as I
V, S, C, L, P, FP, TD, A12 = I.V, I.S, I.C, I.L, I.P, I.FP, I.TD, I.A12
if __name__ == "__main__":
    D = L.test_sets(); GT = L.GT; G1 = GT[(GT.env == "env1") & ~GT.stem.isin(set(S.D.key))]
    with Pool(6) as pl: L1 = pl.map(A12.series, list(zip(G1.stem, G1.y)))
    s = P.data(60, V.FS, "f5", "std"); NETS = pd.read_pickle(I.OUT + "_nets.pkl"); cur = pd.read_pickle(C.OUT); lab = TD.labels(); rows = []
    for r in V.ROOMS:
        rs = tuple(x for x in V.ROOMS if x != r); Oi = I.by_seed([o for o in NETS if o["rooms"] == rs]); Oc = I.by_seed([o for o in cur if o["DD"] == 60 and o["room"] == r])
        T = D[D.room == r]; Xt, stt = V.eval_cands(s, 60, r, T.stem.tolist())
        Xc, stc = TD.cands(s, 60, r, L1); ins = np.isin(stc, list(C.REF[r])); assert len(set(stc[ins])) == 5 and not set(stc[ins]) & set(stt)
        X = np.concatenate([Xt, Xc[ins]]); st = np.concatenate([stt, stc[ins]]); sc = np.arange(len(st)) < len(stt)
        t = T.set_index("stem").loc[stt]
        vac = t.cond.str.contains("vacuum|Robot", case=False).to_numpy(); y = t.y.to_numpy() == 1; ob = t.obj.to_numpy() == 1
        grp = np.select([vac & ~y, vac & y, ~ob & ~y, ~ob & y, ob & ~y], ["vacuum only", "vacuum + person", "empty", "person", "machine only"], "machine + person")
        mb_in = FP.pick(X, st, "motion+breath", set(st)); mb_out = FP.pick(X, st, "motion+breath", set(stt))
        name = lambda k: "install" if k in set(C.REF[r]) else lab.get(k, ("?", -1))[0]
        print(r, "mb with install:", [name(k) for k in mb_in], " without:", [name(k) for k in mb_out], flush=True)
        for mt in ("single", "mean5"):
            sel = (lambda OO: [OO[I.SEED1]]) if mt == "single" else (lambda OO: OO)
            keep_t = list(dict.fromkeys(stt))
            M = {"deck": V.judge_pick(sel(Oc), Xt, stt, V.lowp_pick(sel(Oc), Xt, stt, keep_t)[0], 0.5),
                 "floor-in, mb without install": V.judge_pick(sel(Oi), X, st, mb_out, 0.0)[sc],
                 "floor-in, mb with install": V.judge_pick(sel(Oi), X, st, mb_in, 0.0)[sc]}
            for nm, p in M.items():
                ok = (p > .5) == y
                rows += [dict(model=mt, method=nm, room=r, grp=g, n=int((grp == g).sum()), hits=int(ok[grp == g].sum())) for g in np.unique(grp)]
    T = pd.DataFrame(rows); T["kpi"] = np.where(T.grp.isin(["empty", "person"]), "KPI#1", "KPI#2"); pd.set_option("display.width", 250)
    pd.to_pickle(T, f"{I.D2}/vaccal_inst_pool.pkl")
    for mt in ("single", "mean5"):
        q = T[T.model == mt]
        rk = q.groupby(["method", "room", "kpi"], sort=False)[["hits", "n"]].sum(); RK = (100 * rk.hits / rk.n).unstack("kpi")
        ra = q.groupby(["method", "room"], sort=False)[["hits", "n"]].sum(); RK["전체"] = 100 * ra.hits / ra.n
        k = q.groupby(["method", "kpi"], sort=False)[["hits", "n"]].sum(); K = (100 * k.hits / k.n).unstack("kpi"); a = q.groupby("method", sort=False)[["hits", "n"]].sum(); K["전체"] = 100 * a.hits / a.n
        g = q.groupby(["method", "grp"], sort=False)[["hits", "n"]].sum(); G = (100 * g.hits / g.n).unstack("grp")
        print(f"\n== {mt}\n" + RK.round(1).to_string() + "\n" + pd.concat([K, G], axis=1).round(1).to_string())
