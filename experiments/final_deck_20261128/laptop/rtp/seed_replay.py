"""all_replay2 windows (11-23: scenario D span, the four hard runs, the demo; 5 s hop, last 61 s, live install reference)
rescored by each seed of the all-data 13F (fold all12) alone (user 11-26: 1-min numbers from seed 3). The 5-seed mean
must equal all_replay2.csv 13_all12. Out: seed_replay.csv (t, p, p_s0..p_s4). cyphy session 2026-11-26."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/home/cyphy/feitcsi_parser-wt-ml")
from backend import stream_phys as SP, tfm_phys as TP
OUT = "/tmp/claude-1000/-home-cyphy-feitcsi-parser-wt-ml/fa963124-939d-4e6f-93f8-1515da3c59dc/scratchpad/rtp"
M = "seq13pw"; E = np.load(f"{OUT}/tfm_phys_all12_{M}.npz")
TP.FOLD[M]["all12"] = {k: E[f"{M}_all12_{k}"].astype(float) for k in ("mu", "sd", "pool")}
NETS = [{k: E[f"{M}_all12_s{s}_{k}"].astype(float) for k in TP._PARAMS} for s in range(TP.SEEDS)]
z = np.load("/home/cyphy/.cache/csi-realtime/reference.npz"); ch = [str(c) for c in z["channels"]]
ref = SP.Reference(M, [X[[ch.index(c) for c in TP.META["models"][M]["channels"]]] for X in z["minutes"]])
d = np.load(f"{OUT}/all_replay2_X.npz"); T, XX = d["t"], d["X"][:, :13]
P = np.zeros((len(T), len(NETS)))
for s, net in enumerate(NETS):
    TP.NETS[M]["all12"] = [net]
    P[:, s] = [SP.judge(X, ref, "all12")["p"] for X in XX]
r2 = pd.read_csv(f"{OUT}/all_replay2.csv").set_index("t")
df = pd.DataFrame({"t": T, "p": P.mean(1), **{f"p_s{s}": P[:, s] for s in range(len(NETS))}}).sort_values("t").drop_duplicates("t")
print("max|mean - 13_all12|", float(np.abs(df.p.to_numpy() - r2.loc[df.t, "13_all12"].to_numpy()).max()), len(df))
df.to_csv(f"{OUT}/seed_replay.csv", index=False)
