"""Tuning on top of z w0.5 (41F, my protocol: all empties with LOO, scnC on env3-1 empties; deployment grow).
  normalisation: shrink w (0 .. 1 = training rooms' spread only), spread estimator (MAD / IQR),
                 zero-spread fallback (none = shift only for those columns / sd of the room's empties / pooled sd)
  hidden layer : hidden 8 / 16 / 32 x alpha 1 / 3 / 10 on z w0.5
Selection rule: LOEO (static, all empties) -- scnC is reported, never used to pick. 5 seeds. cyphy session 2026-11-04."""
import sys; sys.path.insert(0, "/tmp")
import os; os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, pandas as pd
from multiprocessing import Pool
import cy_znorm as Z
D, H, LV, y, EMP, ds, mc, t = Z.D, Z.H, Z.LV, Z.y, Z.EMP, Z.ds, Z.mc, Z.t
ROOMS = Z.ROOMS; REFROOM = Z.REFROOM
def center_spread(V, est):
    m = np.nanmedian(V, 0)
    if est == "mad": s = np.nanmedian(np.abs(V - m), 0) * 1.4826
    else: s = (np.nanpercentile(V, 75, 0) - np.nanpercentile(V, 25, 0)) / 1.349
    return m, s, np.nanstd(V, 0)
CACHE = {}
def static_stats(est):
    if est in CACHE: return CACHE[est]
    CEN = np.full(LV.shape, np.nan); SP = np.full(LV.shape, np.nan); SD = np.full(LV.shape, np.nan); RS = {}; RSD = {}
    for d_, r in REFROOM.items():
        rows = np.flatnonzero(ds == d_); ref = np.flatnonzero((ds == r) & EMP)
        m, s, sd = center_spread(LV[ref], est); CEN[rows] = m; SP[rows] = s; SD[rows] = sd
        if d_ == r:
            RS[r] = s; RSD[r] = sd
            for i in ref:
                m, s, sd = center_spread(LV[ref[ref != i]], est); CEN[i] = m; SP[i] = s; SD[i] = sd
    CACHE[est] = (CEN, SP, SD, RS, RSD); return CACHE[est]
def fix_spread(s, sd, tr_rooms, RS, RSD, fb, w):
    """s, sd: (n, 41) or (41,). Returns spread used to divide."""
    s = np.array(s, float); sd = np.array(sd, float)
    pm = np.nanmedian(np.array([RS[r] for r in tr_rooms]), 0); psd = np.nanmedian(np.array([RSD[r] for r in tr_rooms]), 0)
    if fb == "sd": s = np.where(s > 1e-9, s, sd)
    if fb == "pooled sd": s = np.where(s > 1e-9, s, psd)
    pmf = np.where(pm > 1e-9, pm, psd if fb != "none" else pm)
    if w:
        ok = (s > 1e-9) & (pmf > 1e-9)
        s = np.where(ok, np.exp((1 - w) * np.log(np.where(ok, s, 1)) + w * np.log(np.where(ok, pmf, 1))), np.where(s > 1e-9, s, pmf))
    return np.where(s > 1e-9, s, 1.0)
def fit(Zm, yy, seed, h, a):
    m = H.model("mlp"); m.set_params(mlpclassifier__random_state=seed, mlpclassifier__hidden_layer_sizes=(h,), mlpclassifier__alpha=a)
    m.fit(Zm, yy, mlpclassifier__sample_weight=H.balanced(yy)); return m
def job(arg):
    cfg, seed = arg; w, est, fb, h, a = cfg
    CEN, SP, SD, RS, RSD = static_stats(est)
    st = np.full(len(D), np.nan); gr = np.full(len(D), np.nan)
    for tr_rooms, te_rooms, isC in Z.folds():
        tr = np.flatnonzero(np.isin(ds, tr_rooms))
        Ztr = (LV[tr] - CEN[tr]) / fix_spread(SP[tr], SD[tr], tr_rooms, RS, RSD, fb, 0.0)
        m = fit(Ztr, y[tr], seed, h, a)
        te = np.flatnonzero(np.isin(ds, te_rooms)); sc = np.flatnonzero(mc) if isC else te
        st[sc] = m.predict_proba((LV[sc] - CEN[sc]) / fix_spread(SP[sc], SD[sc], tr_rooms, RS, RSD, fb, w))[:, 1]
        tl = D.index.get_indexer(t.iloc[te].sort_values().index); e = EMP[tl]
        k = next(i for i in range(len(tl) - 9) if e[i:i + 10].all()); pool = list(tl[k:k + 10])
        for i in tl[k + 10:]:
            c, s, sd = center_spread(LV[pool], est)
            p = m.predict_proba(((LV[i] - c) / fix_spread(s, sd, tr_rooms, RS, RSD, fb, w))[None])[0, 1]
            if not isC or mc[i]: gr[i] = p
            if p < 0.2: pool.append(i)
    return arg, st, gr
CFGS = [(w, "mad", "none", 16, 3.0) for w in (0.0, 0.25, 0.5, 0.75, 1.0)]
CFGS += [(0.5, est, fb, 16, 3.0) for est in ("mad", "iqr") for fb in ("none", "sd", "pooled sd") if (est, fb) != ("mad", "none")]
CFGS += [(0.5, "mad", "none", h, a) for h in (8, 16, 32) for a in (1.0, 3.0, 10.0) if (h, a) != (16, 3.0)]
def row(arrs):
    rs = []
    for p in arrs:
        sc = ~np.isnan(p); ok = (p > 0.5) == y; R4 = sc & ~mc; C = sc & mc
        okc = pd.Series(ok[C], index=D.index[C]); sg = Z.S.seg.reindex(okc.index)
        r = {"LOEO": ok[R4].mean(), "K1": ok[R4 & (D.obj == 0).to_numpy()].mean(), "K2": ok[R4 & (D.obj == 1).to_numpy()].mean(),
             "env1": ok[R4 & (ds == "env1")].mean(), "fan only": ok[R4 & np.isin(Z.CG, ["static fan only", "rot fan only"])].mean(),
             "obj+person": ok[R4 & np.isin(Z.CG, ["object + still", "object + small"])].mean(), "robot": ok[R4 & (Z.CG == "robot vacuum only")].mean(),
             "large": ok[R4 & (Z.CG == "large move")].mean(), "scnC": ok[C].mean(), "C K1": ok[C & (y == 0)].mean(), "C K2": ok[C & (y == 1)].mean(),
             "C 1p": okc[sg == "14:21-14:36 1 person"].mean(), "C e+fan": okc[sg == "14:51-14:57 Empty room + ceiling fan"].mean()}
        rs.append(r)
    T = pd.DataFrame(rs).mean() * 100
    pr = np.array([a > 0.5 for a in arrs]); sc = ~np.isnan(arrs[0]); T["flip"] = 100 * (pr != pr[0]).any(0)[sc].mean(); return T
if __name__ == "__main__":
    A = [(c, s) for c in CFGS for s in range(5)]
    with Pool(6) as pl: R = pl.map(job, A)
    pd.to_pickle(dict(R=R, idx=D.index), "/tmp/cy_ztune.pkl")
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 50)
    lab = lambda c: f"w{c[0]} {c[1]} fb:{c[2]} h{c[3]} a{c[4]:g}"
    for k, nm in ((1, "static, all empties"), (2, "deployment grow")):
        T = pd.DataFrame({lab(c): row([r[k] for r in R if r[0][0] == c]) for c in CFGS}).T.round(1)
        print(f"== {nm}"); print(T.to_string())
