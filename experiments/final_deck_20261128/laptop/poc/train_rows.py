"""The training captures of cy_all12_loeo.py per room (what each held-out room's model trains on), with y."""
import sys; sys.path.insert(0, "/home/lg_csi/ml_lab/scripts")
import numpy as np, pandas as pd
import cy_all12_loeo as L
S, P, E2, GT = L.S, L.P, L.E2, L.GT
s = P.data(60, "seq13pw", "f5", "std")
rows = []
for room in L.ROOMS:
    tr = np.flatnonzero((S.ds[s.row] == room) & s.grid)
    rows += [dict(room=room, stem=S.D.key.iloc[r] if hasattr(S.D.key, "iloc") else S.D.key[r], y=int(S.y[r]), src="D") for r in s.row[tr]]
G1 = GT[(GT.env == "env1") & ~GT.stem.isin(set(S.D.key))]
rows += [dict(room="env1", stem=r.stem, y=int(r.y), src="env1_leftover") for r in G1.itertuples()]
rows += [dict(room="env2", stem=k, y=1, src="env2_110") for k in E2.SER_STEM]
D = pd.DataFrame(rows)
print(D.groupby(["room", "src"]).size().to_string()); print(D.groupby("room").size().to_dict())
assert not D.duplicated(["room", "stem"]).any()
D.to_csv("/tmp/poc_train_rows.csv", index=False)
