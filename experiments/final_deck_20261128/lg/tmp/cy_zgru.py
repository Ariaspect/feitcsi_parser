"""GRU + 41 on the z w0.5 base, my protocol (all empties with LOO, scnC on env3-1 empties, LOEO 4 rooms + scnC env1+2).
41 columns: cy_znorm z w0.5. Per-second series (cy_ts2.pkl, 15 ch x 61 s): same recipe as the peer's step 2
(log for s025 s2 s5 drift ret g15, (x - empty median) / empty MAD pooled over seconds, rpm and bs_f uncalibrated),
but with LOO for empty minutes and the test room's MAD shrunk halfway toward the training rooms' (as the 41).
Models (peer code, cy_step4_pretrain.finetune / pretrain): GRU + 41 random start, GRU + 41 pretrained on the training
rooms' minutes + their unlabelled captures (masked reconstruction, labels unused). Base = HL 16 on the same 41. 5 seeds.
cyphy session 2026-11-04."""
import sys; sys.path.insert(0, "/tmp"); sys.path.insert(0, "/home/lg_csi/ml_lab/scripts")
import os; os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, pandas as pd
from multiprocessing import Pool
import cy_znorm as Z
import cy_proto as C
import cy_step2_seq as Q
import cy_step4_pretrain as P4
D, y, ds, mc, EMP = Z.D, Z.y, Z.ds, Z.mc, Z.EMP
R = pd.read_pickle(f"{C.LAB}/data/cy_ts2.pkl").set_index("key")
S = np.stack(R.loc[D.key, "X"].values).astype(float); S[:, Q.LOGC] = np.log(np.clip(S[:, Q.LOGC], 1e-6, None))
SU, DSU = P4.SU, P4.DSU; CAL = P4.CAL
def stats(v):
    med = np.array([np.nanmedian(v[:, c]) for c in range(15)])
    mad = np.array([np.nanmedian(np.abs(v[:, c] - med[c])) * 1.4826 for c in range(15)])
    sd = np.array([np.nanstd(v[:, c]) for c in range(15)])
    return med, np.where(mad > 1e-9, mad, np.where(sd > 1e-9, sd, 1.0))
MED = np.full((len(D), 15), np.nan); MAD = np.full((len(D), 15), np.nan); RM = {}; RMED = {}
for d_, r in Z.REFROOM.items():
    rows = np.flatnonzero(ds == d_); ref = np.flatnonzero((ds == r) & EMP); m, s = stats(S[ref]); MED[rows] = m; MAD[rows] = s
    if d_ == r:
        RM[r] = s; RMED[r] = m
        for i in ref: MED[i], MAD[i] = stats(S[ref[ref != i]])
def calib(rows, tr_rooms, test):
    s = MAD[rows]
    if test:
        pool = np.exp(np.median(np.log(np.stack([RM[r] for r in tr_rooms])), 0)); s = np.exp(0.5 * np.log(s) + 0.5 * np.log(pool))
    out = S[rows].copy(); out[:, CAL] = (S[rows][:, CAL] - MED[rows][:, CAL, None]) / s[:, CAL, None]; return out
def calib_unlab(tr_rooms):
    m = np.isin(DSU, tr_rooms); out = SU[m].copy()
    for r in tr_rooms:
        k = DSU[m] == r; out[np.ix_(k, CAL)] = (SU[m][k][:, CAL] - RMED[r][CAL, None]) / RM[r][CAL, None]
    return out
def job(arg):
    model, fi, seed = arg; tr_rooms, te_rooms, isC = list(Z.folds())[fi]
    tr = np.flatnonzero(np.isin(ds, tr_rooms)); te = np.flatnonzero(mc) if isC else np.flatnonzero(np.isin(ds, te_rooms))
    Ftr = Z.feats(tr, "z", tr_rooms); Fte = Z.feats(te, "z", tr_rooms, True, 0.5)
    if model == "HL 16":
        return arg, te, C.mlp16(seed)(Ftr, y[tr], Fte)
    xf, tf = C.prep(Ftr, Fte)
    Ztr = calib(tr, tr_rooms, False); Zte = calib(te, tr_rooms, True); f = P4.transform(Ztr)
    state = P4.pretrain(f(np.concatenate([Ztr, calib_unlab(tr_rooms)])), seed) if "pretrained" in model else None
    return arg, te, P4.finetune(f(Ztr), xf, y[tr], f(Zte), tf, seed, state)
MODELS = ["HL 16", "GRU + 41 random", "GRU + 41 pretrained"]
if __name__ == "__main__":
    A = [(m, fi, s) for m in MODELS for fi in range(5) for s in range(5)]
    with Pool(6) as pl: out = pl.map(job, A)
    P = {m: [np.full(len(D), np.nan) for _ in range(5)] for m in MODELS}
    for (m, fi, s), te, p in out: P[m][s][te] = p
    pd.to_pickle(dict(P=P, idx=D.index), "/tmp/cy_zgru.pkl")
    import cy_ztune as T
    pd.set_option("display.width", 300)
    print(pd.DataFrame({m: T.row(P[m]) for m in MODELS}).T.round(1).to_string())
    Pm = {m: np.nanmean(P[m], 0) for m in MODELS}
    print("== seed-averaged probability"); print(pd.DataFrame({m: T.row([Pm[m]]) for m in MODELS}).T.round(1).to_string())
