"""Deployment-style calibration of the new room, 41F hidden layer. Each room's captures in time order
(env3-1 + scenario C = one 10-23 timeline). Training rooms calibrated on all their empties, as before.
  A  install 10: the first 10 consecutive empty (no person, no object) minutes, fixed forever
  B-gt   rolling: the 10 most recent empty minutes before this one (labels known), starting from the install block
  B-self rolling: the 10 most recent minutes the model itself called "no person" (P < thr), starting from the install block;
         fan-only minutes can enter, as in deployment
Minutes up to the end of the install block are not scored (same set for every variant).
Columns: all 41 / structure 7. cyphy session 2026-11-04."""
import sys; sys.path.insert(0, "/tmp")
import numpy as np, pandas as pd
from multiprocessing import Pool
import cy_calib41_fam as M
import cy_calib41_seg as S
K = M.K; D, H = K.D, K.H; L = K.L[M.F41]; X = K.X[M.F41]; F41 = M.F41
y = D.y.to_numpy(int); emp = (K.empty).to_numpy()
t = pd.to_datetime(D.key.where(D.ds != "scnC"), format="%Y%m%d_%H%M%S", errors="coerce")
mc = D.ds == "scnC"
t[mc] = pd.Timestamp("2026-10-23 13:23") + pd.to_timedelta(D.key[mc].str[1:].astype(int) * 60 + 30, unit="s")
Q = ["ml_A_p90", "step_p90", "step_p50", "liu_step_spread"]
COLS = {"all 41": F41, "structure 7": M.FAM["structure"]}
def train_cal(rooms, cols):
    Z = []
    for r in rooms:
        rows = D.index[D.ds == r]; ref = D.index[(D.ds == r) & K.empty]
        out = X.loc[rows].copy(); R = L.loc[rows, cols] - L.loc[ref, cols].median()
        for i in ref: R.loc[i] = L.loc[i, cols] - L.loc[ref.drop(i), cols].median()
        out[cols] = R; Z.append(out)
    Z = pd.concat(Z); return Z.to_numpy(float), y[D.index.get_indexer(Z.index)]
def run(timeline, m, cols, mode, thr=0.5):
    """timeline: row labels in time order. returns {row: (pred, scored)}"""
    tl = list(timeline); e = emp[D.index.get_indexer(tl)]
    k = next(i for i in range(len(tl) - 9) if e[i:i + 10].all())
    install = tl[k:k + 10]; pool = list(install); res = {}
    for i, r in enumerate(tl):
        if i < k + 10: continue
        ref = install if mode == "A" else pool[-10:]
        z = X.loc[[r]].copy(); z[cols] = L.loc[[r], cols].to_numpy() - L.loc[ref, cols].median().to_numpy()
        p = m.predict_proba(z.to_numpy(float))[0, 1]; res[r] = p > 0.5
        if mode == "B-gt" and emp[D.index.get_loc(r)]: pool.append(r)
        if mode.startswith("B-self") and p < thr: pool.append(r)
    return res, install
MODES = [("A", 0.5), ("B-gt", 0.5), ("B-self", 0.5), ("B-self", 0.2)]
def job(a):
    cs, (mode, thr) = a; cols = COLS[cs]; out = {}; info = {}
    for e in K.ROOMS:
        Z, yy = train_cal([r for r in K.ROOMS if r != e], cols); m = H.fit("mlp", Z, yy)
        tl = t[D.ds == e].sort_values().index
        res, ins = run(tl, m, cols, mode, thr); out.update(res); info[e] = (t[ins[0]], len(res))
    Z, yy = train_cal(["env1", "env2"], cols); m = H.fit("mlp", Z, yy)
    tl = t[D.ds.isin(["env3-1", "scnC"])].sort_values().index
    res, ins = run(tl, m, cols, mode, thr); resC = {r: v for r, v in res.items() if mc[r]}
    ok = pd.Series({r: v == y[D.index.get_loc(r)] for r, v in out.items()}); Dd = D.loc[ok.index]
    okc = pd.Series({r: v == y[D.index.get_loc(r)] for r, v in resC.items()}); Dc = D.loc[okc.index]
    g = okc.groupby(S.seg.reindex(okc.index)).mean()
    row = dict(K1=ok[Dd.obj == 0].mean(), K2=ok[Dd.obj == 1].mean(), LOEO=ok.mean(),
               **{e: ok[Dd.ds == e].mean() for e in K.ROOMS}, C=okc.mean(), Cocc=okc[Dc.y == 1].mean(), Cemp=okc[Dc.y == 0].mean(),
               p1=g["14:21-14:36 1 person"], fan2=g["14:57-16:01 2 people + ceiling fan"], efan=g["14:51-14:57 Empty room + ceiling fan"])
    return (cs, f"{mode} thr{thr}" if mode == "B-self" else mode), row, info, len(okc)
if __name__ == "__main__":
    A = [(cs, md) for cs in COLS for md in MODES]
    with Pool(6) as p: R = p.map(job, A)
    for e, (t0, n) in R[0][2].items(): print(f"{e}: install block starts {t0}, scored {n}")
    print("scnC scored", R[0][3])
    O = pd.DataFrame({k: v for k, v, _, _ in R}).T.mul(100).round(1)
    pd.set_option("display.width", 250); print(O.to_string()); pd.to_pickle(O, "/tmp/cy_calib_deploy.pkl")
