"""Shorter captures (user 11-13): the deployed +plf Transformer recipe retrained and judged on 30 s / 15 s captures.
Series from cy_short_extract (each piece computed from its own D seconds only). A piece = one capture = one verdict.
Recipe = cy_tfm_tta2 "trs" base (17 ch, log on s025 s2 s5 drift ret g15, z w0.5 calibration on the room's empty
captures -- here its empty D-second pieces, a reference piece without its own capture's pieces -- training standardisation,
NaN -> 0 + masks, d16 L1 CLS, AdamW 2e-3 wd 0.1, balanced BCE, random crops of 2/3 of the series (40 of 61 s at
D 60), 5 seeds, ensemble = P mean > 0.5). Outer folds: 4 LOEO rooms (all other rooms train) + scnC (env1 + env2);
scenarios A (env3 reference) / B (its own empty minutes, leave-one-minute-out) by the scnC nets. Labels: the
minute's label for each of its pieces; "no boundary" scores leave out scenario minutes spanning a timeline change.
Arms (fixed in advance; D 60 = std only, which must reproduce the 1-minute base):
  std            deployed features, training pieces = the non-overlapping test grid (offsets multiple of D), 25 epochs
  std+slide      training pieces every HOP s (30 s: 10 s, 15 s: 5 s; same capture only), epochs cut to keep the
                 optimiser steps of "std" (30 s 13, 15 s 10)
  adapt+slide    cy_short_extract "adapt" features (FarSense every 1 s, bs_* window min(20, 2D/3) s every 2 s) + slide
  adapt+slide-T  the same without the swing-period channels pk_diff ret plf_res plf_g
Round 2 (argument "r2"; cy_short_extra channels added to adapt+slide):
  +fan           g15_res (log, calibrated) + fss (not calibrated): period-free blade cues
  +br            pk_cap + bs_cap (calibrated): breathing on one window = the whole capture
  +all           all four
Out: data/cy_short_eval.{pkl,out}. cyphy session 2026-11-13."""
import sys; sys.path.insert(0, "/tmp"); sys.path.insert(0, "/home/lg_csi/ml_lab/scripts")
import os; os.environ["OMP_NUM_THREADS"] = "1"
ARG = sys.argv[1:]; sys.argv = ["x"]
import numpy as np, pandas as pd, json, datetime as dt
from multiprocessing import Pool
import cy_znorm as Z, cy_proto as C
import lgg_scn_ab as AB, lgg_gru_overfit as O
LAB = "/home/lg_csi/ml_lab/data"
D, y, ds, mc, EMP = Z.D, Z.y, Z.ds, Z.mc, Z.EMP
obj = D.obj.to_numpy(int); ROOMS = ["env1", "env2", "env3", "env3-1"]
OUTER = [(e, [r for r in ROOMS if r != e]) for e in ROOMS] + [("scnC", ["env1", "env2"])]
CH = ["s025", "s2", "s5", "pk", "rpm", "pk_diff", "pk_res", "drift", "ret", "g15", "bs_all", "bs_r1", "bs_r2", "bs_tap", "bs_f", "plf_res", "plf_g"]
LOGN = ("s025", "s2", "s5", "drift", "ret", "g15", "g15_res"); NOCALN = ("rpm", "bs_f", "plf_res", "plf_g", "fss")
XCH = ["g15_res", "fss", "pk_cap", "bs_cap"]; EXTRA = {"+fan": ("g15_res", "fss"), "+br": ("pk_cap", "bs_cap"), "+all": tuple(XCH)}
PERIOD = ("pk_diff", "ret", "plf_res", "plf_g")
yA = O.A_.y.to_numpy(int).copy(); yA[[1, 14, 24]] = 0; WA = O.A_.w.astype(int).to_numpy(); yB = AB.b_labels().y.to_numpy(int)
ROW = {k: i for i, k in enumerate(D.key)}
ARMS2 = {30: ["adapt+slide+fan", "adapt+slide+br", "adapt+slide+all"], 15: ["adapt+slide+fan", "adapt+slide+br", "adapt+slide+all"]}
ARMS = {60: ["std"], 30: ["std", "std+slide", "adapt+slide", "adapt+slide-T"], 15: ["std", "std+slide", "adapt+slide", "adapt+slide-T"]}
EP_SLIDE = {30: 13, 15: 10}; SEEDS = range(5)
GRP = (D.ds + "|" + D.cond + "|" + D.key.str[:8]).to_numpy()


def boundary(meta, starts):
    """Per minute (start s from capture start): does [s, s + 60) overlap timeline segments of both presences?"""
    m = json.load(open(meta)); t0 = float(m["capture_start_utc_epoch"]); KST = dt.timezone(dt.timedelta(hours=9))
    day = dt.datetime.fromtimestamp(t0, KST)
    at = lambda s: day.replace(hour=int(s[:2]), minute=int(s[3:5]), second=0, microsecond=0).timestamp() - t0
    tl = [(at(s["from"]), at(s["to"]), s["presence"]) for s in m["presence_timeline"]]
    return np.array([len({p for a, b, p in tl if a < s + 60 and s < b}) > 1 for s in starts])


CAPD = "/home/lg_csi/lg_csi_captures"
SCN_ROWS = np.flatnonzero(mc); SCN_W = np.array([int(k[1:]) for k in D.key[mc]])
BND_C = np.zeros(len(D), bool); BND_C[SCN_ROWS] = boundary(f"{CAPD}/20261023/20261023_132301_meta.json", 60.0 * SCN_W)
BND_A = boundary(f"{CAPD}/20261022/20261022_172809_meta.json", 60.0 * WA)
BND_B = boundary(f"{CAPD}/20261022/20261022_183500_meta.json", 60.0 * np.arange(15))


def stats(v):
    """v (n, K, T): median / MAD x 1.4826 per channel over every second of every piece; SD then 1 where MAD is 0."""
    K = v.shape[1]; f = v.transpose(1, 0, 2).reshape(K, -1)
    med = np.nanmedian(f, 1); mad = np.nanmedian(np.abs(f - med[:, None]), 1) * 1.4826; sd = np.nanstd(f, 1)
    return med, np.where(mad > 1e-9, mad, np.where(sd > 1e-9, sd, 1.0))


class Data:
    def __init__(s, var, Dsec, drop=(), extra=()):
        R = [r for r in pd.read_pickle(f"{LAB}/cy_short_series_{var}_{Dsec}.pkl") if "err" not in r]
        if extra:
            XR = {(r["part"], r["key"], r["off"]): r["X"] for r in pd.read_pickle(f"{LAB}/cy_short_extra_{Dsec}.pkl") if "err" not in r}
            xi = [XCH.index(c) for c in extra]
            R = [dict(r, X=np.concatenate([r["X"], XR[(r["part"], r["key"], r["off"])][xi]])) for r in R if (r["part"], r["key"], r["off"]) in XR]
        allch = CH + list(extra); keep = [c for c in range(len(allch)) if allch[c] not in drop]; s.ch = [allch[c] for c in keep]
        logc = [i for i, c in enumerate(s.ch) if c in LOGN]; s.cal = [i for i, c in enumerate(s.ch) if c not in NOCALN]
        def X(r):
            x = np.asarray(r["X"], float)[keep]
            x[logc] = np.log(np.clip(x[logc], 1e-6, None)); return x
        tr = [r for r in R if r["part"] == "train"]
        s.row = np.array([ROW[r["key"]] for r in tr]); s.off = np.array([r["off"] for r in tr]); s.X = np.stack([X(r) for r in tr])
        s.grid = (s.off % Dsec) == 0
        a = {(int(r["key"][1:]), r["off"]): X(r) for r in R if r["part"] == "A"}; b = {(int(r["key"][1:]), r["off"]): X(r) for r in R if r["part"] == "B"}
        offs = list(range(0, 60, Dsec))
        s.A = np.stack([a[(w, o)] for w in WA for o in offs]); s.Aw = np.repeat(np.arange(len(WA)), len(offs))
        s.B = np.stack([b[(w, o)] for w in range(15) for o in offs]); s.Bw = np.repeat(np.arange(15), len(offs))
        miss = sorted(set(range(len(D))) - set(s.row[s.grid].tolist())); assert not miss, ("missing rows", len(miss))
        # per-row reference statistics (the room's empty grid pieces; an empty reference row without its own pieces)
        K = s.X.shape[1]; s.MED = np.zeros((len(D), K)); s.MAD = np.zeros((len(D), K)); s.RM, s.RMED = {}, {}
        for d_, r in Z.REFROOM.items():
            rows = np.flatnonzero(ds == d_); refp = np.flatnonzero(s.grid & (ds[s.row] == r) & EMP[s.row])
            m, sd = stats(s.X[refp]); s.MED[rows] = m; s.MAD[rows] = sd
            if d_ == r:
                s.RM[r], s.RMED[r] = sd, m; pr = s.row[refp]
                for i in np.unique(pr):
                    s.MED[i], s.MAD[i] = stats(s.X[refp[pr != i]])

    def pool(s, trr): return np.exp(np.median(np.log(np.stack([s.RM[r] for r in trr])), 0))

    def calib(s, X, med, sd):
        out = X.copy(); c = s.cal; out[:, c] = (X[:, c] - med[:, c, None]) / sd[:, c, None]; return out

    def pieces(s, idx, trr, test):
        sd = s.MAD[s.row[idx]]
        if test: sd = np.exp(0.5 * np.log(sd) + 0.5 * np.log(s.pool(trr)))
        return s.calib(s.X[idx], s.MED[s.row[idx]], sd)

    def calA(s, trr):
        sd = np.exp(0.5 * np.log(s.RM["env3"]) + 0.5 * np.log(s.pool(trr)))
        n, K = s.A.shape[:2]
        return s.calib(s.A, np.broadcast_to(s.RMED["env3"], (n, K)), np.broadcast_to(sd, (n, K)))

    def calB(s, trr):
        pm = s.pool(trr); out = s.B.copy(); own = np.isin(s.Bw, np.flatnonzero(yB == 0))
        for i in range(len(s.B)):
            med, sd = stats(s.B[own & (s.Bw != s.Bw[i])]); sd = np.exp(0.5 * np.log(sd) + 0.5 * np.log(pm))
            out[i:i + 1] = s.calib(s.B[i:i + 1], med[None], sd[None])
        return out


def transform(Zfit):
    mu = np.nanmean(Zfit, axis=(0, 2)); sd = np.nanstd(Zfit, axis=(0, 2)); sd = np.where(sd > 1e-9, sd, 1.0)
    return lambda Zx: np.concatenate([np.nan_to_num((Zx - mu[None, :, None]) / sd[None, :, None]), np.isfinite(Zx).astype(float)], 1).astype(np.float32)


def train(xs, yy, seed, ep, crop):
    import torch, torch.nn as nn
    torch.set_num_threads(1); torch.manual_seed(seed); rng = np.random.default_rng(seed)
    cin, n = xs.shape[1], xs.shape[2]; d = 16

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.inp = nn.Sequential(nn.Linear(cin, d)); s.pos = nn.Parameter(0.02 * torch.randn(n, d)); s.cls = nn.Parameter(0.02 * torch.randn(1, 1, d))
            s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 2, 2 * d, 0.1, batch_first=True), 1, enable_nested_tensor=False)
            s.drop = nn.Dropout(0.5); s.h = nn.Sequential(nn.Linear(d, 1))

        def forward(s, x, s0=0):
            z = s.inp(x.permute(0, 2, 1)) + s.pos[s0:s0 + x.shape[2]]
            return s.h(s.drop(s.enc(torch.cat([s.cls.expand(len(x), 1, d), z], 1))[:, 0])).squeeze(-1)
    net = Net(); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.1)
    p = yy.mean(); w = torch.tensor(np.where(yy == 1, 0.5 / p, 0.5 / (1 - p)), dtype=torch.float32)
    yt = torch.tensor(yy, dtype=torch.float32); X = torch.tensor(xs); bce = nn.BCEWithLogitsLoss(reduction="none"); N = len(yy)
    for _ in range(ep):
        net.train()
        for b in np.array_split(rng.permutation(N), max(1, N // 64)):
            s0 = int(rng.integers(0, n - crop + 1))
            opt.zero_grad(); loss = (bce(net(X[b, :, s0:s0 + crop], s0), yt[b]) * w[b]).mean(); loss.backward(); opt.step()
    net.eval(); return net


def pred(net, x):
    import torch
    with torch.no_grad(): return torch.sigmoid(net(torch.tensor(x), 0)).numpy()


_DATA = {}


def data(Dsec, arm):
    var = "adapt" if arm.startswith("adapt") else "std"; drop = PERIOD if arm.endswith("-T") else ()
    ex = next((v for k_, v in EXTRA.items() if arm.endswith(k_)), ())
    k = (Dsec, var, drop, ex)
    if k not in _DATA: _DATA[k] = Data(var, Dsec, drop, ex)
    return _DATA[k]


def job(a):
    Dsec, arm, oi, seed = a; s = data(Dsec, arm); name, trr = OUTER[oi]
    slide = "slide" in arm; ep = EP_SLIDE[Dsec] if slide else 25; crop = int(round((Dsec + 1) * 40 / 61)) if Dsec < 60 else 40
    tr = np.flatnonzero(np.isin(ds[s.row], trr) & (True if slide else s.grid))
    te = np.flatnonzero(s.grid & ((ds[s.row] == "scnC") if name == "scnC" else (ds[s.row] == name)))
    Ztr = s.pieces(tr, trr, False); f = transform(Ztr); net = train(f(Ztr), y[s.row[tr]], seed, ep, crop)
    out = {"row": s.row[te], "off": s.off[te], "p": pred(net, f(s.pieces(te, trr, True)))}
    if name == "scnC": out["A"] = pred(net, f(s.calA(trr))); out["B"] = pred(net, f(s.calB(trr)))
    return a, out


if __name__ == "__main__":
    r2 = "r2" in ARG; ARG = [a for a in ARG if a != "r2"]; AR = ARMS2 if r2 else ARMS
    Ds = [int(x) for x in ARG[0].split(",")] if ARG else [60, 30, 15]
    J = [(Dd, arm, oi, sd) for Dd in Ds for arm in AR[Dd] for oi in range(len(OUTER)) for sd in SEEDS]
    if len(ARG) > 1: J = J[:int(ARG[1])]
    print("jobs", len(J), flush=True); R = []
    with Pool(6) as pl:
        for i, r in enumerate(pl.imap_unordered(job, J)):
            R.append(r)
            if (i + 1) % 25 == 0: print(f"{i + 1}/{len(J)}", flush=True)
    tag = "_".join(map(str, Ds)) + ("_r2" if r2 else ""); pd.to_pickle(R, f"{LAB}/cy_short_eval_{tag}.pkl" if len(ARG) < 2 else f"/tmp/cy_short_eval_t.pkl")
