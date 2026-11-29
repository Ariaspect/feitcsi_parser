"""cy_vaccal follow-up 3 (user 11-27, robot vacuum): the floor-trained model lifts vacuum-only minutes but misses env3-1's
people (73 %). Dual reference: average P of the current model (f5 training, low-P5 own, w 0.5) and the floor-trained model
(test reference mb or ens-mean, w 0). Both label-free at the deployed room; pool without install minutes.
Floor triples retrained exactly as cy_vaccal (params saved). Out: data/env2data13/vaccal_dual.{pkl,out}"""
import sys; sys.path.insert(0, "/tmp"); sys.path.insert(0, "/home/lg_csi/ml_lab/scripts"); sys.path.insert(0, "/home/lg_csi/feitcsi_parser-ml")
import os; os.environ["OMP_NUM_THREADS"] = "1"; sys.argv = ["x"]
import itertools
import numpy as np, pandas as pd
from multiprocessing import Pool
import cy_vaccal as V
TD, FP, C, L, S, P, A12 = V.TD, V.FP, V.C, V.L, V.S, V.P, V.A12
ROOMS = V.ROOMS; DD = 60; SEED1 = V.SINGLE[60]; OUT = f"{V.E2.OUT}/vaccal_dual"

if __name__ == "__main__":
    D = L.test_sets(); GT = L.GT; G1 = GT[(GT.env == "env1") & ~GT.stem.isin(set(S.D.key))]
    with Pool(6) as pl: L1 = pl.map(A12.series, list(zip(G1.stem, G1.y)))
    s = P.data(DD, V.FS, "f5", "std"); CA = {t: TD.cands(s, DD, t, L1) for t in ROOMS}
    fl = {t: V.floor_stats(*CA[t], [k for k in dict.fromkeys(CA[t][1]) if k not in set(C.REF[t])]) for t in ROOMS}
    J = [(DD, "floor", rs, sd, L1, {t: fl[t] for t in rs}) for rs in itertools.combinations(ROOMS, 3) for sd in V.S.SEEDS]
    with Pool(5, maxtasksperchild=1) as pl: FM = list(pl.imap_unordered(V.train_job, J))
    cur = pd.read_pickle(C.OUT); rows = []
    for r in ROOMS:
        rs = tuple(x for x in ROOMS if x != r)
        Of = sorted([o for o in FM if o["rooms"] == rs], key=lambda o: o["seed"]); Oc = sorted([o for o in cur if o["DD"] == 60 and o["room"] == r], key=lambda o: o["seed"])
        T = D[D.room == r]; X, st = V.eval_cands(s, DD, r, T.stem.tolist()); t = T.set_index("stem").loc[st]
        vac = t.cond.str.contains("vacuum|Robot", case=False).to_numpy(); y = t.y.to_numpy() == 1; ob = t.obj.to_numpy() == 1
        grp = np.select([vac & ~y, vac & y, ~ob & ~y, ~ob & y, ob & ~y], ["vacuum only", "vacuum + person", "empty", "person", "machine only"], "machine + person")
        keep = list(dict.fromkeys(st)); mb = FP.pick(X, st, "motion+breath", set(keep)); flr = V.floor_stats(X, st, keep)
        for mt, OF, OC in (("mean5", Of, Oc), ("single", [Of[SEED1]], [Oc[SEED1]])):
            pc = V.judge_pick(OC, X, st, V.lowp_pick(OC, X, st, keep)[0], 0.5)
            pmb = V.judge_pick(OF, X, st, mb, 0.0)
            pens = np.mean([V.judge_pick(OF, X, st, V.lowp_pick(OF, X, st, keep)[0], 0.0), pmb, V.ens(OF, X, *flr, 0.0)], 0)
            for name, p in (("current", pc), ("floor/mb/0", pmb), ("floor/ens-mean/0", pens), ("dual: current + floor/mb/0", (pc + pmb) / 2),
                            ("dual: current + floor/ens-mean/0", (pc + pens) / 2)):
                ok = (p > .5) == y
                rows += [dict(model=mt, method=name, room=r, grp=g, n=int((grp == g).sum()), acc=100 * ok[grp == g].mean()) for g in np.unique(grp)]
                rows.append(dict(model=mt, method=name, room=r, grp="all", n=len(ok), acc=100 * ok.mean()))
    T = pd.DataFrame(rows); pd.to_pickle(dict(rows=T, FM=FM), OUT + ".pkl"); pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400)
    T["hits"] = T.acc * T.n / 100
    def pooled(gs): t = T[T.grp.isin(gs)].groupby(["model", "method"])[["hits", "n"]].sum(); return 100 * t.hits / t.n
    S_ = pd.DataFrame({"vacuum only": pooled(["vacuum only"]), "KPI#1": pooled(["empty", "person"]), "KPI#2 w/o vacuum only": pooled(["machine only", "vacuum + person", "machine + person"]),
                       "vacuum + person": pooled(["vacuum + person"]), "all": pooled(["empty", "person", "machine only", "vacuum only", "vacuum + person", "machine + person"])})
    print(S_.round(1).to_string())
    print(T[T.grp != "all"].pivot_table(index=["model", "method", "room"], columns="grp", values="acc").round(1).to_string())
