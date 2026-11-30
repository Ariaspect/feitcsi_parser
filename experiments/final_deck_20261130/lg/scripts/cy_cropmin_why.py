"""Why the crop-min verdict loses env2 large-move minutes (user 11-30: "5번 반영해" -- the drops go into the deck with
their reason). 1 min seed 3, the deck's low-P5 path (as cy_deck_cropmin_lowp5); per crop (offsets 0/7/14/21, 40 s) P and
the per-second motion level inside each crop for the env2 large-move rows. cyphy session 2026-11-30."""
import sys; sys.path.insert(0, "/tmp"); sys.path.insert(0, "/home/lg_csi/ml_lab/scripts"); sys.path.insert(0, "/home/lg_csi/feitcsi_parser-ml")
import os; os.environ["OMP_NUM_THREADS"] = "1"; sys.argv = ["x"]
import numpy as np, pandas as pd
import cy_lowp5 as C
import cy_vac_posthoc as VP
S, sig, logit = C.S, VP.sig, VP.logit
R = pd.read_pickle(C.OUT); D = C.L.test_sets(); Dk = D.drop_duplicates(["room", "stem"]).set_index(["room", "stem"]); room = "env2"
O = sorted([o for o in R if o["DD"] == 60 and o["room"] == room], key=lambda o: o["seed"]); o = [q for q in O if q["seed"] == 3][0]
X = O[0]["X"]; st = np.array([k for k, _ in O[0]["pk"]])
med1, mad1 = S.stats(X); P1 = C.ens([o], X, med1, mad1); pick = list(pd.Series(P1).groupby(st).mean().sort_values().index[:5])
med, mad = S.stats(X[np.isin(st, pick)]); Z = C.calib(o, X, med, mad)
cond = np.array([Dk.loc[(room, s_), "cond"] if (room, s_) in Dk.index else "install" for s_ in st])
m = cond == "large move"; CH = list(VP.CH); mot = [CH.index(c) for c in ("s025", "s2")]
pc = np.stack([sig(logit(o, Z[m], s0, 40)) for s0 in (0, 7, 14, 21)], 1); pb = sig(logit(o, Z[m]))
lv = np.nanmean(Z[m][:, mot], 1)                                       # calibrated motion level per second
for i, s_ in enumerate(st[m]):
    seg = [np.nanmean(lv[i, a:a + 40]) for a in (0, 7, 14, 21)]
    q = [np.nanmean(lv[i, a:a + 10]) for a in range(0, 60, 10)]
    print(s_, f"full {pb[i]:.2f} crops", " ".join(f"{v:.2f}" for v in pc[i]), "| crop motion", " ".join(f"{v:.1f}" for v in seg),
          "| 10 s motion", " ".join(f"{v:.1f}" for v in q), "MISS" if pc[i].min() <= .5 else "")
