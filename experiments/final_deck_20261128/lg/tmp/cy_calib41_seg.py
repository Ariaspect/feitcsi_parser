"""41F hidden layer with the empty-room calibration (cy_calib4 recipe): scenario C per segment, trained on env1 + env2. cyphy session 2026-11-03."""
import sys; sys.path.insert(0, "/tmp")
import numpy as np, pandas as pd
import cy_calib4 as K
D, H = K.D, K.H
mc = (D.ds == "scnC").to_numpy(); tr = D.ds.isin(["env1", "env2"]).to_numpy(); y = D.y.to_numpy(int)
SEG = [("13:23", "14:02", "2 people"), ("14:02", "14:08", "1 person"), ("14:08", "14:21", "Empty room"), ("14:21", "14:36", "1 person"),
       ("14:36", "14:46", "2 people"), ("14:46", "14:51", "2 people + ceiling fan"), ("14:51", "14:57", "Empty room + ceiling fan"), ("14:57", "16:01", "2 people + ceiling fan")]
hm = K.hm[mc]; Dc = D[mc]
seg = pd.Series([next((f"{a}-{b} {s}" for a, b, s in SEG if a <= t < b), "?") for t in hm], index=Dc.index)
seg[seg.str.startswith("14:46") & (Dc.y == 0)] = "14:51-14:57 Empty room + ceiling fan"
if __name__ == "__main__":
  for v in ("empty calib", "no calib"):
      Z = K.VAR[v][K.CFG["41F"]].to_numpy(float)
      ok = pd.Series(H.fit("mlp", Z[tr], y[tr]).predict(Z[mc]) == y[mc], index=Dc.index); g = ok.groupby(seg)
      print(f"== 41F HL, {v}: overall {100 * ok.mean():.1f} occupied {100 * ok[Dc.y == 1].mean():.1f} empty {100 * ok[Dc.y == 0].mean():.1f}")
      for a, b, s in SEG:
          k = f"{a}-{b} {s}"; print(f"   {k:40s} {100 * g.mean()[k]:5.1f} ({int(g.sum()[k])}/{int(g.size()[k])})")
