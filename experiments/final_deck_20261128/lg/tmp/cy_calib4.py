"""41F / 50F / 53F / 64F with and without the install-time empty-room calibration (lg_csi peer recipe, cy_relscale_empty_calib.py):
positive columns log(x) - median log(x) over the room's empty minutes, others x - median. scnC calibrated with env3-1's empties.
An empty minute's own calibration excludes itself (leave-one-out median). LOEO over 4 rooms + scnC trained on env1+env2 (user rule).
LR and hidden layer, no augmentation. cyphy session 2026-11-03."""
import sys; sys.path.insert(0, "/tmp")
import numpy as np, pandas as pd
from multiprocessing import Pool
import cy_curve_eval as V
H = V.H
B = pd.read_pickle("/tmp/cy_brsep.pkl"); BS = [c for c in B.columns if c.startswith("bs_")]
F41 = [f for f in V.F if not f.startswith("bs_")]; assert len(F41) == 41
B8 = ["ml_F_pkmax", "ml_F_pkmed", "ml_F_run", "ml_F_rpm_sd", "breath_run", "breath_peak10", "breath_run20", "breath_rpm"]
MOT = ["ml_A_slope3", "ml_A_r025_2", "ml_A_r5_2", "ml_A_p90", "step_p90", "step_p50", "lag1_p20", "step_norm", "log_step_norm_own", "liu_step_spread", "ml_C3_revisit"]
CFG = {"41F": F41, "50F": F41 + BS, "53F": V.ND + B8 + BS, "64F": V.ND + B8 + BS + MOT}
ALL = list(dict.fromkeys(F41 + BS + V.ND))
A0 = V.A.drop(columns=[c for c in BS if c in V.A]).merge(B[["key"] + BS], on="key", how="left").set_index(V.A.index)
C0 = V.C.drop(columns=[c for c in BS if c in V.C]).merge(B[["key"] + BS], on="key", how="left").set_index(V.C.index)
D = pd.concat([A0, C0]).reset_index(drop=True)
X = D[ALL].astype(float).replace([np.inf, -np.inf], np.nan)
pos = [c for c in ALL if (X[c].dropna() > 0).all()]
L = X.copy(); L[pos] = np.log(L[pos])
empty = (D.y == 0) & (D.obj == 0)
REF = {"env1": "env1", "env2": "env2", "env3": "env3", "env3-1": "env3-1", "scnC": "env3-1"}
REL = L.copy()
for ds, r in REF.items():
    m = (D.ds == ds).to_numpy(); ref = ((D.ds == r) & empty).to_numpy()
    med = L[ref].median()
    REL.loc[m] = L.loc[m] - med
    if ds == r:                                    # an empty minute is not calibrated by itself
        idx = np.flatnonzero(ref)
        for i in idx:
            REL.iloc[i] = L.iloc[i] - L.iloc[np.setdiff1d(idx, [i])].median()
VAR = {"no calib": X, "empty calib": REL}
ROOMS = ["env1", "env2", "env3", "env3-1"]
hm = pd.Series("", index=D.index); mc = D.ds == "scnC"
w = D.key[mc].str[1:].astype(int); hm[mc] = [f"{13 + (23 + i) // 60:02d}:{(23 + i) % 60:02d}" for i in w]
def job(a):
    v, cfg, k = a; Z = VAR[v][CFG[cfg]].to_numpy(float); y = D.y.to_numpy(int)
    ok = pd.Series(False, index=D.index)
    for e in ROOMS:
        tr = (D.ds.isin(ROOMS) & (D.ds != e)).to_numpy(); te = (D.ds == e).to_numpy()
        ok[te] = H.fit(k, Z[tr], y[tr]).predict(Z[te]) == y[te]
    tr = D.ds.isin(["env1", "env2"]).to_numpy(); te = mc.to_numpy()
    okc = pd.Series(H.fit(k, Z[tr], y[tr]).predict(Z[te]) == y[te], index=D.index[te])
    R = D.ds.isin(ROOMS); out = {"pooled": 100 * ok[R].mean(), "K1": 100 * ok[R & (D.obj == 0)].mean(), "K2": 100 * ok[R & (D.obj == 1)].mean()}
    for e in ROOMS: out[e] = (100 * ok[(D.ds == e) & (D.obj == 0)].mean(), 100 * ok[(D.ds == e) & (D.obj == 1)].mean() if ((D.ds == e) & (D.obj == 1)).any() else np.nan, 100 * ok[D.ds == e].mean())
    Dc = D[te]; out["C"] = 100 * okc.mean(); out["C occ"] = 100 * okc[Dc.y == 1].mean(); out["C empty"] = 100 * okc[Dc.y == 0].mean()
    out["C 2p+fan"] = 100 * okc[(hm[te] >= "14:57").to_numpy()].mean()
    return a, out
if __name__ == "__main__":
    jobs = [(v, c, k) for v in VAR for c in CFG for k in ("lr", "mlp")]
    with Pool(6) as p: R = dict(p.map(job, jobs))
    for (v, c, k), o in R.items():
        print(f"{v:12s} {c} {k:3s} | LOEO K1 {o['K1']:.1f} K2 {o['K2']:.1f} overall {o['pooled']:.1f} | " + " ".join(f"{e} {o[e][0]:.1f}/{o[e][1]:.1f}/{o[e][2]:.1f}" for e in ROOMS) +
              f" | scnC(env1+2) {o['C']:.1f} occ {o['C occ']:.1f} empty {o['C empty']:.1f} 2p+fan {o['C 2p+fan']:.1f}", flush=True)
    print("DONE")
