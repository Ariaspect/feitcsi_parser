"""Deck numbers, third pass (user 11-28 via lg_csi_general): the held-out room's mb candidates also include its 5 install
minutes (candidates only, never scored), as cy_vaccal_inst_pool.py. Floor-in nets: 1 min vaccal_inst_nets.pkl (seed 3),
30 s embed/deck_newcal_inst_nets30.pkl (seed 1). No retraining. Out: embed/deck_newcal_pool_rows.csv. cyphy session 2026-11-28."""
import sys; sys.path.insert(0, "/tmp"); sys.path.insert(0, "/home/lg_csi/ml_lab/scripts"); sys.path.insert(0, "/home/lg_csi/feitcsi_parser-ml")
import os; os.environ["OMP_NUM_THREADS"] = "1"; sys.argv = ["x"]
import numpy as np, pandas as pd
import cy_vaccal as V
FP, L, S, P, C = V.FP, V.L, V.S, V.P, V.C; ROOMS = V.ROOMS; OUT = "/home/lg_csi/ml_lab/data/env2data13/embed"; SEED = V.SINGLE
D = L.test_sets(); rows = []
N60 = [o for o in pd.read_pickle(f"{V.E2.OUT}/vaccal_inst_nets.pkl") if o["DD"] == 60 and len(o["rooms"]) == 3 and o["seed"] == SEED[60]]
N30 = [o for o in pd.read_pickle(f"{OUT}/deck_newcal_inst_nets30.pkl")["N30"] if o["rule"] == "floor"]
for DD, NETS in ((60, N60), (30, N30)):
    s = P.data(DD, V.FS, "f5", "std")
    for r in ROOMS:
        rs = tuple(x for x in ROOMS if x != r); o = [n for n in NETS if n["rooms"] == rs][0]; assert o["seed"] == SEED[DD]
        T = D[D.room == r].drop_duplicates("stem"); test = T.stem.tolist(); inst = [k for k in C.REF[r] if k not in set(test)]
        X, st = V.eval_cands(s, DD, r, test + inst); cand = list(dict.fromkeys(st))
        mb = FP.pick(X, st, "motion+breath", set(cand)); p = V.judge_pick([o], X, st, mb, 0.0)
        sc = np.isin(st, test); t = T.set_index("stem").loc[st[sc]]
        rows.append(pd.DataFrame(dict(DD=DD, room=r, stem=st[sc], cond=t.cond.to_numpy(), y=t.y.to_numpy(), obj=t.obj.to_numpy(), P_new=p[sc], mb=np.isin(st[sc], mb))))
        print(DD, r, "cands", len(cand), "install in pool", sum(k in set(st) for k in inst), "mb", mb, "install picked", sum(k in set(inst) for k in mb), flush=True)
R = pd.concat(rows, ignore_index=True); R.to_csv(f"{OUT}/deck_newcal_pool_rows.csv", index=False)
R["ok"] = (R.P_new > .5) == (R.y == 1)
for DD in (60, 30):
    g = R[(R.DD == DD) & (R.room != "env3-1")]
    for rm, h in list(g.groupby("room")) + [("env1-3", g)]:
        print(DD, rm, round(100 * h[h.obj == 0].ok.mean(), 3), round(100 * h[h.obj == 1].ok.mean(), 3), round(100 * h.ok.mean(), 3), len(h))
