"""Which of the 41 need the empty-room calibration? 41F hidden layer, cy_calib4 recipe (all empties, LOO for empties).
Calibrate only one family (others raw) / all but one family; LOEO 4 rooms + scnC trained on env1+env2.
Also a per-column diagnostic: how far a room's empty median sits from the other rooms', in within-room empty IQR units.
cyphy session 2026-11-03."""
import sys; sys.path.insert(0, "/tmp")
import numpy as np, pandas as pd
from multiprocessing import Pool
import cy_calib4 as K
import cy_calib41_seg as S
D, H = K.D, K.H
FAM = {"motion": ["ml_A_slope3", "ml_A_r025_2", "ml_A_r5_2", "ml_A_p90", "step_p90", "step_p50", "lag1_p20", "step_norm",
                  "log_step_norm_own", "liu_step_spread", "ml_C3_revisit"],
       "breath": ["ml_F_pkmax", "ml_F_pkmed", "ml_F_run", "ml_F_rpm_sd", "breath_run", "breath_peak10", "breath_run20",
                  "breath_rpm", "ml_C3xRun_diff", "ml_X_gate_dc"],
       "acf": ["acf_amp_median", "acf_amp_p90", "acf_phase_median", "acf_phase_p90", "liu_acf_peak", "liu_acf_valley",
               "liu_acf_period", "liu_acf_period_spread", "liu_ms_mrc", "liu_ms_spread", "liu_speed", "liu_speed_spread", "liu_speed_fast"],
       "structure": ["lam_share_median", "ev_drift_p90", "delay_spread", "liu_coh1", "liu_coh32", "liu_coh1_breath", "liu_coh32_breath"]}
F41 = K.F41; assert sorted(sum(FAM.values(), [])) == sorted(F41)
RAW, REL = K.X[F41], K.REL[F41]
CFG = {"none": [], "all": F41}
for f, c in FAM.items():
    CFG[f"only {f}"] = c
    CFG[f"all but {f}"] = [x for x in F41 if x not in c]
y = D.y.to_numpy(int)
def job(name):
    Zd = RAW.copy(); Zd[CFG[name]] = REL[CFG[name]]; Z = Zd.to_numpy(float)
    ok = pd.Series(False, index=D.index)
    for e in K.ROOMS:
        tr = (D.ds.isin(K.ROOMS) & (D.ds != e)).to_numpy(); te = (D.ds == e).to_numpy()
        ok[te] = H.fit("mlp", Z[tr], y[tr]).predict(Z[te]) == y[te]
    Dc = D[S.mc]; okc = pd.Series(H.fit("mlp", Z[S.tr], y[S.tr]).predict(Z[S.mc]) == y[S.mc], index=Dc.index)
    R = D.ds.isin(K.ROOMS); g = okc.groupby(S.seg).mean()
    return name, dict(K1=ok[R & (D.obj == 0)].mean(), K2=ok[R & (D.obj == 1)].mean(), LOEO=ok[R].mean(),
                      C=okc.mean(), Cocc=okc[Dc.y == 1].mean(), Cemp=okc[Dc.y == 0].mean(),
                      p1=g["14:21-14:36 1 person"], fan2=g["14:57-16:01 2 people + ceiling fan"], efan=g["14:51-14:57 Empty room + ceiling fan"],
                      **{f"{e}": ok[D.ds == e].mean() for e in K.ROOMS})
if __name__ == "__main__":
    L = K.L[F41]; emp = K.empty
    rows = []
    for c in F41:
        med = {e: L.loc[(D.ds == e) & emp, c].median() for e in K.ROOMS}
        iqr = np.median([L.loc[(D.ds == e) & emp, c].quantile(.75) - L.loc[(D.ds == e) & emp, c].quantile(.25) for e in K.ROOMS])
        ref12 = L.loc[D.ds.isin(["env1", "env2"]) & emp, c].median()
        fam = next(f for f, v in FAM.items() if c in v)
        rows.append(dict(col=c, fam=fam, room_spread=(max(med.values()) - min(med.values())) / iqr,
                         scnC_vs_12=(med["env3-1"] - ref12) / iqr))
    T = pd.DataFrame(rows).sort_values("room_spread", ascending=False)
    print("== empty-median offset between rooms, in within-room empty IQR (log for positive columns)")
    print(T.round(2).to_string(index=False), flush=True)
    with Pool(5) as p: R = dict(p.map(job, list(CFG)))
    O = pd.DataFrame(R).T.mul(100).round(1)
    print("== 41F HL, calibrated columns -> LOEO / scnC (env1+2)"); print(O.to_string())
    pd.to_pickle(dict(T=T, O=O), "/tmp/cy_calib41_fam.pkl")
