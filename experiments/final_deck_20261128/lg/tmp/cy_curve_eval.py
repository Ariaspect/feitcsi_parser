"""Curves/series from r(t, k) as model input vs the 41 hand features. LOEO over 4 rooms + scenario C (trained on all 4), KPI in %, no augmentation.
Also a rate probe: can the input tell a capture's native frame rate inside env2 empty? cyphy session 2026-11-02."""
import sys, json, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore"); R = "/home/lg_csi/feitcsi_parser-ml"; sys.path.insert(0, R); sys.path.insert(0, R + "/scripts")
import fit_ml_heads as H
import torch, torch.nn as nn
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
torch.set_num_threads(1)
D = pd.read_csv(R + "/data/ml_heads_train.csv"); F = [f for f in json.load(open(R + "/backend/ml_heads.json"))["features"] if f not in ("revisit", "revisit_tau")]
X = pd.read_pickle("/tmp/cy_curve.pkl"); X = X[X.get("err", pd.Series(np.nan, index=X.index)).isna()] if "err" in X else X
D = D.merge(X, on="key"); print("rows", len(D), D.groupby("ds").size().to_dict())
nD = 18; nR = 30; nP = 19
D50 = [f"D50_{j}" for j in range(nD)]; D90 = [f"D90_{j}" for j in range(nD)]; RR = [f"R_{j}" for j in range(nR)]; PP = [f"P_{j}" for j in range(nP)]; HH = ["H_0", "H_1", "H_2"]
for c in D50 + D90: D["l" + c] = np.log(D[c]); D["n" + c] = np.log(D[c]) - np.log(D["floor"])     # raw log curve; curve over the capture's own jitter floor
LD = ["l" + c for c in D50 + D90]; ND = ["n" + c for c in D50 + D90]
CURV_RAW = LD + RR + PP + HH; CURV_N = ND + RR + PP + HH
ALL = list(dict.fromkeys(F + CURV_RAW + CURV_N)); D[ALL] = D[ALL].replace([np.inf, -np.inf], np.nan)
ROOMS = ["env1", "env2", "env3", "env3-1"]; A = D[D.ds.isin(ROOMS)].copy(); C = D[D.ds == "scnC"].copy(); A["cl"] = A.ds + "|" + A.key.str[:8] + "|" + A.cond; rng = np.random.default_rng(0)
SETS = {"41 (now)": F, "curves raw log (93)": CURV_RAW, "curves / own floor (93)": CURV_N, "D curves / own floor only (36)": ND, "41 + curves / own floor (134)": F + CURV_N}

# ---- 1D CNN on the per-second series (5 lags x 60 s), log and minus the capture's own floor
def series(S):
    Z = np.stack([np.stack(S[f"S{j}"].to_numpy()) for j in range(5)], 1)                # n x 5 x 60
    Z = np.log(np.clip(Z, 1e-6, None)) - np.log(S["floor"].to_numpy())[:, None, None]; return Z.astype(np.float32)
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.c = nn.Sequential(nn.Conv1d(5, 16, 5, padding=2), nn.ReLU(), nn.Conv1d(16, 16, 5, padding=2), nn.ReLU()); s.o = nn.Linear(32, 1)
    def forward(s, x):
        m = torch.isfinite(x).all(1, keepdim=True).float(); h = s.c(torch.nan_to_num(x)) ; hm = h * m
        avg = hm.sum(-1) / m.sum(-1).clamp(min=1); mx = (h - 1e4 * (1 - m)).amax(-1); return s.o(torch.cat([avg, mx], 1)).squeeze(1)
class CNN:
    def fit(s, Z, y, seeds=5):
        s.mu = np.nanmean(Z, axis=(0, 2), keepdims=True); s.sd = np.nanstd(Z, axis=(0, 2), keepdims=True) + 1e-6; Zt = torch.tensor((Z - s.mu) / s.sd); yt = torch.tensor(y, dtype=torch.float32)
        pw = torch.tensor((y == 0).sum() / max((y == 1).sum(), 1), dtype=torch.float32); s.nets = []
        for sd in range(seeds):
            torch.manual_seed(sd); net = Net(); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-3); lf = nn.BCEWithLogitsLoss(pos_weight=pw); g = np.random.default_rng(sd)
            for ep in range(150):
                for bi in np.array_split(g.permutation(len(y)), max(1, len(y) // 64)):
                    st = g.integers(0, 21); xb = Zt[bi][:, :, st:st + 40]           # random 40 s crop
                    opt.zero_grad(); lf(net(xb), yt[bi]).backward(); opt.step()
            net.eval(); s.nets.append(net)
        return s
    def predict(s, Z):
        with torch.no_grad(): x = torch.tensor((Z - s.mu) / s.sd); return np.mean([torch.sigmoid(n(x)).numpy() for n in s.nets], 0) > 0.5

def run(cols, t, k):
    ok = pd.Series(False, index=A.index)
    for e in ROOMS:
        Tr, Te = A[A.ds != e], A[A.ds == e]
        if k == "cnn": m = CNN().fit(series(Tr), Tr[t].to_numpy(int)); ok[Te.index] = m.predict(series(Te)) == Te[t].to_numpy(int)
        else: ok[Te.index] = H.fit(k, Tr[cols].to_numpy(float), Tr[t].to_numpy(int)).predict(Te[cols].to_numpy(float)) == Te[t].to_numpy(int)
    if k == "cnn": q = CNN().fit(series(A), A[t].to_numpy(int)).predict(series(C)) == C[t].to_numpy(int)
    else: q = H.fit(k, A[cols].to_numpy(float), A[t].to_numpy(int)).predict(C[cols].to_numpy(float)) == C[t].to_numpy(int)
    return ok, q
def pv(u, v, m):
    g = (v[m].astype(int) - u[m].astype(int)).groupby(A[m].cl).sum().to_numpy(float); s = rng.choice([-1., 1.], size=(50000, len(g))); return round(float((np.abs((s * g).sum(1)) >= abs(g.sum()) - 1e-9).mean()), 2)
def pct(x, m): return f"{100 * x[m].mean():.1f}" if m.any() else "-"
def rooms(x): return " ".join(f"{e}:{pct(x, (A.ds == e) & (A.obj == 0))}/{pct(x, (A.ds == e) & (A.obj == 1))}" for e in ROOMS)
if __name__ == "__main__":
    print("native fs by room:", A.groupby("ds").fs.describe()[["min", "50%", "max"]].round(2).to_dict("index"))
    # rate probe inside env2 empty: 41.7 Hz vs other
    E2 = A[(A.ds == "env2") & A.cond.isin(["empty", "Empty"])].copy(); r = (np.abs(E2.fs - 41.67) < .3).astype(int).to_numpy(); print("env2 empty n", len(E2), "share at 41.7 Hz", round(r.mean(), 3))
    if 5 <= r.sum() <= len(r) - 5:
        for n, c in list(SETS.items())[:4]:
            p = cross_val_predict(H.model("lr"), E2[c].to_numpy(float), r, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]; print(f"  rate probe AUC {n:32s} {roc_auc_score(r, p):.3f}")
        Z = series(E2); Zf = np.nan_to_num(Z.reshape(len(Z), -1)); p = cross_val_predict(H.model("lr"), Zf, r, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]; print(f"  rate probe AUC {'series flat (LR)':32s} {roc_auc_score(r, p):.3f}")
    k1 = A.obj == 0; k2 = A.obj == 1; cc = C.obj == 0
    for tn, t in (("human", "y"), ("anom", "obj")):
        for k in ("lr", "mlp"):
            u = None
            for n, c in SETS.items():
                v, q = run(c, t, k); u = v if u is None else u
                print(tn, k, f"{n:32s}", pct(v, k1), pct(v, k2), "C", pct(q, cc), pct(q, ~cc), "p", pv(u, v, k1), pv(u, v, k2), "|", rooms(v), flush=True)
            if k == "lr": base = u
        v, q = run(None, t, "cnn"); print(tn, "cnn", f"{'CNN on per-second series (5x60)':32s}", pct(v, k1), pct(v, k2), "C", pct(q, cc), pct(q, ~cc), "p vs 41 LR", pv(base, v, k1), pv(base, v, k2), "|", rooms(v), flush=True)
    print("DONE")
