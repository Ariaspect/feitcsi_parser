"""LOEO of the E2E deploy candidate on 13F's balanced test sets (user 11-25, deck p39: "테스트셋 균형 맞추기"): each room's
Data-count set without its 5 install refs (cy_all12_loeo.test_sets -> data/env2data13/loeo_testsets.csv: 265 / 270 / 265 /
105), judged by the 3-room model that never saw the room; 3 crops x offsets 0/8 x seeds 0-2 mean logit > 0 (the deployed
3x2x3). Args: cfg names (default .xt = all-data training, and the old one for reference). cyphy session 2026-11-25."""
import sys
sys.path.insert(0, "/home/lg_csi/ml_lab/data/e2e")
import numpy as np, pandas as pd
import e2e as E, tta_study as T
M = E.load_meta(); D = pd.read_csv("/home/lg_csi/ml_lab/data/env2data13/loeo_testsets.csv", dtype={"stem": str})
for cfg in (sys.argv[1:] or ["sbo.B.lfhftl.st16.att.noaug.xt", "sbo.B.lfhftl.st16.att.noaug"]):
    rows = []
    for h in E.ROOMS:
        rs = tuple(r for r in E.ROOMS if r != h); L = [np.load(T.TTA / cfg / f"{E.rs_name(rs)}__s{s}.npy") for s in range(3)]
        lg = np.mean([T.pick(l, 3, 2, l.shape[2]) for l in L], axis=0)
        b = M[(M.part == "bench") & (M.room == h) & M.set.isin(["loeo", "env2_later", "unused"])]
        k2i = dict(zip(b.key, b.index)); assert len(k2i) == len(b)
        for r in D[D.room == h].itertuples():
            i = k2i[r.stem]; rows.append(dict(room=h, stem=r.stem, y=int(r.y), obj=int(r.obj), my=int(M.y[i]), logit=float(lg[i])))
    R = pd.DataFrame(rows); assert (R.y == R.my).all(), R[R.y != R.my]
    R["ok"] = (R.logit > 0) == (R.y == 1)
    f = lambda q: (round(100 * q.ok[q.obj == 0].mean(), 1), round(100 * q.ok[q.obj == 1].mean(), 1) if (q.obj == 1).any() else None, round(100 * q.ok.mean(), 1), len(q))
    print(cfg); [print(f"  {h:7s} KPI1/KPI2/all/n", f(R[R.room == h])) for h in E.ROOMS]; print("  Total  ", f(R))
    R.to_csv(f"/home/lg_csi/ml_lab/data/env2data13/e2e_loeo_{cfg}.csv", index=False)
