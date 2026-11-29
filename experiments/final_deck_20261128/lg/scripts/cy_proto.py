"""Shared test protocol for the 11-03 model steps (lg ml_lab). Data = ml_heads_train.csv (1,246 minutes) + the env2
10/30 + 11/02 set (70). Calibration: training rooms on all their empty minutes, the new room on few minutes:
  LOEO      env1/env2/env3/env3-1 held out in turn; the held-out room's first 10 empties calibrate it, and the first 20
            empties of every room are never scored (one test set for every variant);
  scnC      trained on env1 + env2 (user rule); env3-1's last 10 empties (~1 h before) or first 20 (1.5-2 h before);
  new70     trained on all rows; env2's 10/01-02 empties (4-5 weeks before)."""
import sys, warnings
import numpy as np, pandas as pd

warnings.filterwarnings("ignore")
WT = "/home/lg_csi/feitcsi_parser-ml"; LAB = "/home/lg_csi/ml_lab"
sys.path.insert(0, WT); sys.path.insert(0, WT + "/scripts")
import fit_ml_heads as H

D = pd.read_csv(f"{WT}/data/ml_heads_train.csv")
BS = [c for c in D.columns if c.startswith("bs_")]
F41 = [c for c in D.columns if c not in H.META + H.NOT_INPUTS + BS]
assert len(F41) == 41
_G = pd.read_csv(f"{WT}/data/gt_tables.csv", dtype={"date": str})
_G = _G[(_G.env == "env2") & _G.date.isin(["1030", "1102"])]
_T = _G.merge(pd.read_csv(f"{LAB}/data/cy_score50_feats_1030_1102.csv"), on="stem")
assert len(_T) == 70
_T = pd.DataFrame({"key": _T.stem, "ds": "env2new", "cond": _T.cond, "y": _T.y, "obj": _T.cond.str.contains("fan").astype(int),
                   **{c: _T[c] for c in F41 + BS}})
A = pd.concat([D[["key", "ds", "cond", "y", "obj"] + F41 + BS], _T], ignore_index=True)
X = A[F41 + BS].astype(float).replace([np.inf, -np.inf], np.nan)
POS = [c for c in X.columns if (X[c].dropna() > 0).all()]
L = X.copy(); L[POS] = np.log(L[POS])
ROOMS = H.ROOMS; ds = A.ds.to_numpy()
emp = ((A.y == 0) & (A.obj == 0) & A.ds.isin(ROOMS)).to_numpy()
rk = (A[emp].groupby("ds").key.rank(method="first").reindex(A.index) - 1).to_numpy()
rev = (A[emp].groupby("ds").key.rank(method="first", ascending=False).reindex(A.index) - 1).to_numpy()
HOLD = rk < 20
SEL = {"all": emp, "first10": rk < 10, "first20": rk < 20, "last10": rev < 10, "first5": rk < 5}
Y = A.y.to_numpy(int); OBJ = A.obj.to_numpy(int)
GRP = (A.ds + "|" + A.cond + "|" + A.key.str[:8]).to_numpy()
ONE = (ds == "scnC") & (A.cond == "1 person").to_numpy()


def tasks(k_new="first10"):
    """[(name, train mask, test mask, {ds: (reference room, selection)})]"""
    out = []
    for e in ROOMS:
        tr = [r for r in ROOMS if r != e]
        out.append((f"loeo:{e}", np.isin(ds, tr), ds == e, {**{r: (r, "all") for r in tr}, e: (e, k_new)}))
    for sel in ("last10", "first20"):
        out.append((f"scnC:{sel}", np.isin(ds, ["env1", "env2"]), ds == "scnC",
                    {"env1": ("env1", "all"), "env2": ("env2", "all"), "scnC": ("env3-1", sel)}))
    out.append(("new70", np.isin(ds, H.ENVS), ds == "env2new",
                {**{r: (r, "all") for r in ROOMS}, "scnC": ("env3-1", "all"), "env2new": ("env2", "all")}))
    return out


def _scale(R, how):
    med = R.median()
    mad = (R - med).abs().median() * 1.4826
    iqr = (R.quantile(0.75) - R.quantile(0.25)) / 1.349
    sd = R.std()
    s = mad if how == "mad" else iqr
    for alt in (iqr, sd):                         # a zero spread (discrete column) falls back
        s = s.where(s > 1e-9, alt)
    return s.where(s > 1e-9, 1.0)


def normalize(assign, cols, method="shift", w=1.0, M=None):
    """Inputs relative to each row's reference empties. method: shift | z (÷ spread; the new room's log-spread shrunk
    toward the training rooms' median by weight w on its own) | z_iqr | tanh (3 tanh(z / 3)) | ecdf (rank among the
    reference empties) | raw. M: the matrix to normalise (default L, log of positive columns)."""
    M = L[cols] if M is None else M[cols]
    if method == "raw":
        return X[cols].to_numpy(float)
    Z = M.copy()
    train_rooms = [d for d, (r, s) in assign.items() if s == "all" and d in ROOMS]
    pool = None
    if method in ("z", "tanh", "z_iqr"):
        pool = np.exp(np.log(pd.concat([_scale(M[(ds == r) & SEL["all"]], "mad") for r in train_rooms], axis=1)).median(axis=1))
    for d, (ref, sel) in assign.items():
        R = M[(ds == ref) & SEL[sel]]; m = ds == d
        if method == "ecdf":
            for c in cols:
                v = np.sort(R[c].dropna().to_numpy()); x = M.loc[m, c].to_numpy()
                q = ((np.searchsorted(v, x, "left") + np.searchsorted(v, x, "right")) / 2 + 0.5) / (len(v) + 1)
                q[~np.isfinite(x)] = np.nan
                Z.loc[m, c] = q
            continue
        z = M.loc[m] - R.median()
        if method == "shift":
            Z.loc[m] = z; continue
        s = _scale(R, "iqr" if method == "z_iqr" else "mad")
        if sel != "all":
            s = np.exp(w * np.log(s) + (1 - w) * np.log(pool))
        z = z / s
        Z.loc[m] = 3 * np.tanh(z / 3) if method == "tanh" else z
    return Z.to_numpy(float)


def prep(Xtr, Xte):
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    imp = SimpleImputer(strategy="median").fit(Xtr); sc = StandardScaler().fit(imp.transform(Xtr))
    return sc.transform(imp.transform(Xtr)), sc.transform(imp.transform(Xte))


def mlp16(seed):
    def f(Xtr, ytr, Xte, **k):
        from sklearn.neural_network import MLPClassifier
        a, b = prep(Xtr, Xte)
        m = MLPClassifier((16,), activation="tanh", solver="lbfgs", alpha=3.0, max_iter=3000, random_state=seed)
        m.fit(a, ytr, sample_weight=H.balanced(ytr))
        return m.predict_proba(b)[:, 1]
    return f


def lr(Xtr, ytr, Xte, **k):
    return H.fit("lr", Xtr, ytr).predict_proba(Xte)[:, 1]


def signflip(d, groups, n=20000):
    g = pd.Series(d).groupby(groups).sum().to_numpy(); s = np.random.default_rng(0).choice([-1, 1], size=(n, len(g))) @ g
    return (np.abs(s) >= abs(g.sum()) - 1e-9).mean()


def assemble(results, TS):
    """results: [(task name, test-row probabilities)] -> full-length probability per task name."""
    P = {t[0]: np.full(len(A), np.nan) for t in TS}
    for tn, p in results:
        P[tn][dict((t[0], t[2]) for t in TS)[tn]] = p
    return P


def summary(P, base_ok=None):
    """One row: LOEO, scnC (~1 h / 1.5-2 h), the 1-person segment, new70; KPI1/KPI2 % and, vs base_ok, the LOEO change."""
    hum = Y == 1; obj = OBJ == 1
    k = lambda ok, m: (100 * ok[m & ~obj].mean(), 100 * ok[m & obj].mean())
    loeo = np.nanmax(np.stack([P[f"loeo:{e}"] for e in ROOMS]), 0); okL = (loeo > 0.5) == hum; mL = np.isin(ds, ROOMS) & ~HOLD
    o1 = (P["scnC:last10"] > 0.5) == hum; o2 = (P["scnC:first20"] > 0.5) == hum; oN = (P["new70"] > 0.5) == hum
    r = dict(L=k(okL, mL), C1=k(o1, ds == "scnC"), C2=k(o2, ds == "scnC"), one=(100 * o1[ONE].mean(), 100 * o2[ONE].mean()),
             N=k(oN, ds == "env2new"), okL=okL)
    r["per_room"] = {e: 100 * okL[mL & (ds == e)].mean() for e in ROOMS}
    if base_ok is not None:
        d = (okL.astype(float) - base_ok)[mL]; r["dL"] = (100 * d.mean(), signflip(d, GRP[mL]))
    return r


def fmt(name, r):
    f = lambda t: f"{t[0]:.1f} / {t[1]:.1f}"
    d = f"{r['dL'][0]:+.1f} (p {r['dL'][1]:.2f})" if "dL" in r else ""
    return (f"| {name} | {f(r['L'])} | {f(r['C1'])} | {f(r['C2'])} | {r['one'][0]:.0f} / {r['one'][1]:.0f} | {f(r['N'])} | {d} |")


HEADER = ("| model | 4 rooms held out | scnC cal ~1 h | scnC cal 1.5-2 h | 1 person (~1 h / 1.5-2 h) | env2 new 70 | held-out vs base |\n"
          "|---|---|---|---|---|---|---|")
