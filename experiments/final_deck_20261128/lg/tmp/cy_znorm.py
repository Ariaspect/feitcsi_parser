"""z-normalised calibration on MY protocol (41F, hidden 16 x 5 seeds, no augmentation), vs the shift-only calibration.
  shift      log/x minus the room's empty median (cy_calib4 REL)
  z w0       shift, then divided by the room's empty MAD (own spread)
  z w0.5     test room's MAD shrunk halfway (geometric) toward the training rooms' median MAD (peer step 1 recipe)
Static: every room calibrated on all its empties (LOO for an empty minute); scnC on env3-1's empties.
Deployment "grow": install = first 10 consecutive empties, then every minute with P(human) < 0.2 joins the pool;
centre and MAD from the pool (MAD shrunk as above). Training rooms: all their empties. Scored after the install block.
LOEO 4 rooms + scnC (env1+2). Zero MAD falls back to the training rooms' median MAD. cyphy session 2026-11-04."""
import sys; sys.path.insert(0, "/tmp")
import os; os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, pandas as pd
from multiprocessing import Pool
import cy_calib41_fam as M
import cy_calib41_seg as S
import cy_calib_deploy as P
K = M.K; D, H = K.D, K.H; F41 = M.F41
LV = K.L[F41].to_numpy(float); y = D.y.to_numpy(int); EMP = K.empty.to_numpy(); ds = D.ds.to_numpy()
t = P.t; mc = ds == "scnC"; ROOMS = K.ROOMS
REFROOM = {"env1": "env1", "env2": "env2", "env3": "env3", "env3-1": "env3-1", "scnC": "env3-1"}
def medmad(V):
    m = np.nanmedian(V, 0); return m, np.nanmedian(np.abs(V - m), 0)
# static centre / own MAD per row (LOO for empties)
CEN = np.full(LV.shape, np.nan); MAD = np.full(LV.shape, np.nan); RMAD = {}
for d_, r in REFROOM.items():
    rows = np.flatnonzero(ds == d_); ref = np.flatnonzero((ds == r) & EMP)
    m, s = medmad(LV[ref]); CEN[rows] = m; MAD[rows] = s
    if d_ == r:
        RMAD[r] = s
        for i in ref:
            o = ref[ref != i]; m, s = medmad(LV[o]); CEN[i] = m; MAD[i] = s
def spread(s_own, train_rooms, w):
    sm = np.nanmedian(np.array([RMAD[r] for r in train_rooms]), 0)
    s = s_own.copy(); bad = ~(s > 0); s[bad] = sm[bad] if s.ndim == 1 else np.broadcast_to(sm, s.shape)[bad]
    if w: s = np.exp((1 - w) * np.log(s) + w * np.log(sm))
    s[~(s > 0)] = 1.0; return s
def feats(rows, mode, train_rooms, test=False, w=0.0):
    Z = LV[rows] - CEN[rows]
    if mode == "shift": return Z
    return Z / spread(MAD[rows], train_rooms, w if test else 0.0)
def fit(Z, yy, seed):
    m = H.model("mlp"); m.set_params(mlpclassifier__random_state=seed); m.fit(Z, yy, mlpclassifier__sample_weight=H.balanced(yy)); return m
VAR = {"shift": ("shift", 0.0), "z w0": ("z", 0.0), "z w0.5": ("z", 0.5)}
def folds():
    for e in ROOMS: yield [r for r in ROOMS if r != e], [e], False
    yield ["env1", "env2"], ["env3-1", "scnC"], True
def job(arg):
    name, seed = arg; mode, w = VAR[name]
    st = np.full(len(D), np.nan); gr = np.full(len(D), np.nan)
    for tr_rooms, te_rooms, isC in folds():
        tr = np.flatnonzero(np.isin(ds, tr_rooms)); m = fit(feats(tr, mode, tr_rooms), y[tr], seed)
        te = np.flatnonzero(np.isin(ds, te_rooms)); te_score = np.flatnonzero(mc) if isC else te
        st[te_score] = m.predict_proba(feats(te_score, mode, tr_rooms, True, w))[:, 1]
        # grow
        tl = D.index.get_indexer(t.iloc[te].sort_values().index); e = EMP[tl]
        k = next(i for i in range(len(tl) - 9) if e[i:i + 10].all()); pool = list(tl[k:k + 10])
        sm = np.nanmedian(np.array([RMAD[r] for r in tr_rooms]), 0)
        for i in tl[k + 10:]:
            c, s = medmad(LV[pool]); z = LV[i] - c
            if mode == "z":
                s = s.copy(); s[~(s > 0)] = sm[~(s > 0)]
                if w: s = np.exp((1 - w) * np.log(s) + w * np.log(sm))
                s[~(s > 0)] = 1.0; z = z / s
            p = m.predict_proba(z[None])[0, 1]
            if not isC or mc[i]: gr[i] = p
            if p < 0.2: pool.append(i)
    return arg, st, gr
G = {"empty": ["empty", "Empty"], "static fan only": ["static fan", "Fan still (empty)"], "rot fan only": ["rot fan", "Fan rot (empty)"],
     "robot vacuum only": ["vacuum", "Robot (empty)"], "still": ["still", "Static occupancy"], "small move": ["small move", "Small mov"],
     "large move": ["large move", "Big mov", "standing/walking"],
     "object + still": ["rot fan + still", "static fan + still", "vacuum + still", "Fan rot + static occ", "Fan still + static occ", "Robot + static occ / small mov"],
     "object + small": ["rot fan + small", "static fan + small", "Fan rot + small mov", "Fan still + small mov"]}
CG = pd.Series({c: g for g, v in G.items() for c in v}).reindex(D.cond).to_numpy()
def table(PP):
    out = {}
    for key, arrs in PP.items():
        rs = []
        for p in arrs:
            sc = ~np.isnan(p); ok = (p > 0.5) == y; R4 = sc & ~mc; C = sc & mc
            r = {"K1": ok[R4 & (D.obj == 0).to_numpy()].mean(), "K2": ok[R4 & (D.obj == 1).to_numpy()].mean(), "LOEO": ok[R4].mean()}
            for e in ROOMS: r[e] = ok[R4 & (ds == e)].mean()
            for g in G: r["L " + g] = ok[R4 & (CG == g)].mean()
            r["scnC"] = ok[C].mean(); r["scnC K1"] = ok[C & (y == 0)].mean(); r["scnC K2"] = ok[C & (y == 1)].mean()
            okc = pd.Series(ok[C], index=D.index[C]); sg = S.seg.reindex(okc.index)
            for a_, b_, s_ in S.SEG: r[f"C {a_}-{b_} {s_}"] = okc[sg == f"{a_}-{b_} {s_}"].mean()
            rs.append(r)
        T = pd.DataFrame(rs) * 100; out[key] = T.mean(); out[key + " min"] = T.min()
        pr = np.array([a > 0.5 for a in arrs]); sc = ~np.isnan(arrs[0]); fl = (pr != pr[0]).any(0)
        out[key]["flip% LOEO"] = 100 * fl[sc & ~mc].mean(); out[key]["flip% scnC"] = 100 * fl[sc & mc].mean()
    return pd.DataFrame(out).round(1)
if __name__ == "__main__":
    nz = {r: int((RMAD[r] == 0).sum()) for r in RMAD}; print("zero-MAD columns per room:", nz)
    A = [(n, s) for n in VAR for s in range(5)]
    with Pool(6) as pl: R = pl.map(job, A)
    pd.to_pickle(dict(R=R, idx=D.index), "/tmp/cy_znorm.pkl")
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 50)
    print("== static: all empties"); print(table({n: [st for (a, _), st, _ in R if a == n] for n in VAR}).to_string())
    print("== deployment grow (scored after install block)"); print(table({n: [gr for (a, _), _, gr in R if a == n] for n in VAR}).to_string())
