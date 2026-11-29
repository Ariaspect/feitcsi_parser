"""Single-seed models instead of the 5-seed mean (user 11-26: "train 할 때 5개 seed 를 한 5개 모델에 대해서 가장 좋은 하나의
모델만 골라봐"). Stored cy_lowp5 nets, no retraining. Each seed alone does both passes of the label-free low-P5 reference
(its own pass-1 P picks the 5 minutes; a picked minute is judged with the other four), as a one-model deployment would.
1 min and 30 s, candidates "a" (Data-count set + install minutes). The 5-seed mean is rescored as the check.
Out: data/env2data13/lowp5_seed.csv (DD, model, room, KPI1, KPI2, all, n). cyphy session 2026-11-26."""
import sys; sys.path.insert(0, "/home/lg_csi/ml_lab/scripts")
import numpy as np, pandas as pd
import cy_lowp5 as C
S = C.S


def low5(O, X, st, DD):
    med1, mad1 = S.stats(X); P1 = C.ens(O, X, med1, mad1)
    pick = list(pd.Series(P1).groupby(st).mean().sort_values().index[:5])
    med2, mad2 = S.stats(X[np.isin(st, pick)]); P2 = C.ens(O, X, med2, mad2)
    for c in pick:
        mi, ma = S.stats(X[np.isin(st, [q for q in pick if q != c])]); w = st == c; P2[w] = C.ens(O, X[w], mi, ma)
    return P2


def acc(ok, ob):
    k = lambda m: 100 * ok[m].mean() if m.any() else np.nan
    return k(ob == 0), k(ob == 1), 100 * ok.mean(), len(ok)


if __name__ == "__main__":
    R = pd.read_pickle(C.OUT); D = C.L.test_sets(); Dk = D.set_index(["room", "stem"]); rows = []
    for DD in (60, 30):
        res = {}
        for room in C.ROOMS:
            O = sorted([o for o in R if o["DD"] == DD and o["room"] == room], key=lambda o: o["seed"])
            X = O[0]["X"]; st = np.array([k for k, _ in O[0]["pk"]]); test = set(D[D.room == room].stem); sc = np.isin(st, list(test))
            yy = Dk.loc[[(room, k) for k in st[sc]], "y"].to_numpy(); ob = Dk.loc[[(room, k) for k in st[sc]], "obj"].to_numpy()
            for name, OO in [("mean5", O)] + [(f"seed{o['seed']}", [o]) for o in O]:
                P = low5(OO, X, st, DD); res.setdefault(name, {})[room] = ((P[sc] > .5) == (yy == 1), ob)
            print(DD, room, "done", flush=True)
        for name, r in res.items():
            for rm in C.ROOMS: rows.append(dict(DD=DD, model=name, room=rm, **dict(zip(["KPI1", "KPI2", "all", "n"], acc(*r[rm])))))
            ok = np.concatenate([r[rm][0] for rm in C.ROOMS]); ob = np.concatenate([r[rm][1] for rm in C.ROOMS])
            rows.append(dict(DD=DD, model=name, room="Total", **dict(zip(["KPI1", "KPI2", "all", "n"], acc(ok, ob)))))
    T = pd.DataFrame(rows); T.to_csv(f"{C.E2.OUT}/lowp5_seed.csv", index=False)
    pd.set_option("display.width", 200)
    print(T.pivot_table(index=["DD", "model"], columns="room", values="all").round(1).to_string())
    print(T[T.room == "Total"].round(1).to_string())
