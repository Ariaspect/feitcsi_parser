"""Seed check of the crop-min post-hoc rule (user 11-29, same request): every seed 0-4 of the current LOEO nets, each
with its own deck calibration (low-P5 own two passes, w .5), base vs 4 crops of 40 s (offsets 0/7/14/21) with min.
env1-3 800 min. Out: data/env2data13/vac_posthoc_seeds.out. cyphy session 2026-11-29."""
import sys; sys.path.insert(0, "/home/lg_csi/ml_lab/scripts")
import os; os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, pandas as pd
import cy_vac_posthoc as VP
import cy_vac_posthoc3 as V3
V, S, L, P, C = VP.V, VP.S, VP.L, VP.P, VP.C
if __name__ == "__main__":
    D = L.test_sets(); cur = pd.read_pickle(C.OUT); s = P.data(60, V.FS, "f5", "std"); rows = []
    data = {}
    for r in ["env1", "env2", "env3"]:
        T = D[D.room == r].drop_duplicates("stem"); X, st = V.eval_cands(s, 60, r, T.stem.tolist()); t = T.set_index("stem").loc[st]
        data[r] = (X, st, t.y.to_numpy(), t.obj.to_numpy(), np.array([VP.cat(c, y) for c, y in zip(t.cond, t.y)]))
    for sd in range(5):
        ok = {"base": [], "crop-min": []}; cats = []; objs = []
        for r, (X, st, y, ob, cc) in data.items():
            o = sorted([q for q in cur if q["DD"] == 60 and q["room"] == r], key=lambda q: q["seed"])[sd]; assert o["seed"] == sd
            lp, _ = V.lowp_pick([o], X, st, list(dict.fromkeys(st))); Z = V3.zcal(o, X, *V3.rowstats(X, st, lp), 0.5)
            ok["base"].append((V3.p_base(o, Z) > .5) == y); ok["crop-min"].append((V3.p_cmin(o, Z) > .5) == y); cats.append(cc); objs.append(ob)
        cc = np.concatenate(cats); ob = np.concatenate(objs)
        for m, v in ok.items():
            v = np.concatenate(v)
            rows.append(dict(seed=sd, method=m, vac=100 * v[cc == "vac"].mean(), **{"vac+p": 100 * v[cc == "vac+p"].mean()}, person=100 * v[cc == "person"].mean(),
                             fan=100 * v[cc == "fan"].mean(), **{"fan+p": 100 * v[cc == "fan+p"].mean()}, empty=100 * v[cc == "empty"].mean(),
                             KPI1=100 * v[ob == 0].mean(), KPI2=100 * v[ob == 1].mean(), all=100 * v.mean()))
        print(sd, "done", flush=True)
    R = pd.DataFrame(rows); pd.set_option("display.width", 220)
    print(R.round(1).to_string(index=False))
    print("\nmean over seeds\n" + R.groupby("method").mean(numeric_only=True).drop(columns="seed").round(1).to_string())
