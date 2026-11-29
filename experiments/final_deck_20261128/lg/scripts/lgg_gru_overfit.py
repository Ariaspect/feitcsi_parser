"""lg_csi_general 2026-11-05, user: "is GRU + 41 (z w0.5) overfitting?" Three checks, same code and protocol as cy_zgru.py.
1. Epoch curve: GRU + 41 z w0.5 (LOEO 4 rooms + scnC trained on env1+2, 5 seeds), training accuracy (full 61 s inputs) and
   held-out accuracy at epochs 10 / 25 / 50 / 100 / 150 (the setting used) / 250. HL 16 z w0.5 training vs held-out.
2. Data never used to choose anything (z, w, GRU settings were chosen on LOEO + scnC):
   new70     env2 10/30 + 11/02 (70 one-minute captures); trained on all 1,246 rows; calibrated with env2's empties
             (10/01-02, 4-5 weeks earlier), unshrunk as cy_proto's new70.
   scenario A  20261022_172809, 37 windows [60w, 60w + 60) s, operator timeline, any part occupied = occupied (labels and
             41 columns from the laptop, classifier.item_values, identical to the CSV builder); trained on env1 + env2
             (as scnC); calibrated with env3's empties, test MAD shrunk 0.5. Series extracted here (cy_ts_extract2.one).
3. GRU + 41 vs HL 16 (both z w0.5, lgg_gru_ablation.pkl): per-minute difference, sign flip over ds|cond|date groups.
Out: data/lgg_gru_overfit.{out,pkl}."""
import sys; sys.path.insert(0, "/tmp"); sys.path.insert(0, "/home/lg_csi/ml_lab/scripts")
import os; os.environ["OMP_NUM_THREADS"] = "1"
from pathlib import Path
import numpy as np, pandas as pd
from multiprocessing import Pool
import cy_zgru as G
import cy_znorm as Z
import cy_proto as C
import cy_step2_seq as Q
import cy_step4_pretrain as P4
import cy_calib4 as K

LAB = "/home/lg_csi/ml_lab"
y, ds, mc = Z.y, Z.ds, Z.mc
FOLDS = list(Z.folds())
F41 = list(Z.F41)
POS = [c for c in F41 if (K.X[c].dropna() > 0).all()]
CK = (10, 25, 50, 100, 150, 250)


def logit41(df):
    V = df[F41].astype(float).replace([np.inf, -np.inf], np.nan).copy()
    with np.errstate(invalid="ignore", divide="ignore"):
        V[POS] = np.log(V[POS].where(V[POS] > 0))
    return V.to_numpy(float)


def z41(LVx, room, tr_rooms, shrink):
    ref = np.flatnonzero((ds == room) & Z.EMP); cen = np.nanmedian(Z.LV[ref], 0)
    s = Z.spread(Z.RMAD[room].copy(), tr_rooms, 0.5 if shrink else 0.0)
    return (LVx - cen) / s


def zseq(Sx, room, tr_rooms, shrink):
    s = G.RM[room].copy()
    if shrink:
        pool = np.exp(np.median(np.log(np.stack([G.RM[r] for r in tr_rooms])), 0)); s = np.exp(0.5 * np.log(s) + 0.5 * np.log(pool))
    out = Sx.copy(); out[:, G.CAL] = (Sx[:, G.CAL] - G.RMED[room][G.CAL, None]) / s[G.CAL, None]; return out


def finetune_ck(xs, xf, yy, ts, tf, seed, epochs=max(CK), crop=40):
    """P4.finetune, unchanged, with held-out and training probabilities read at the CK epochs."""
    import torch, torch.nn as nn
    torch.set_num_threads(1); torch.manual_seed(seed); rng = np.random.default_rng(seed)

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.f = P4.gru_parts(xs.shape[1]); s.a = nn.Linear(48, 1); s.drop = nn.Dropout(0.2)
            s.g = nn.Sequential(nn.Linear(xf.shape[1], 16), nn.Tanh()); s.h = nn.Linear(64, 1)

        def forward(s, x, f):
            h = s.f(x.transpose(1, 2))[0]; w = torch.softmax(s.a(h).squeeze(-1), 1)
            e = s.drop((h * w[..., None]).sum(1))
            return s.h(torch.cat([e, s.g(f)], 1)).squeeze(-1)

    net = Net()
    opt = torch.optim.AdamW([{"params": list(net.f.parameters()), "lr": 2e-3},
                             {"params": [p for n_, p in net.named_parameters() if not n_.startswith("f.")], "lr": 2e-3}], weight_decay=1e-2)
    w = torch.tensor(C.H.balanced(yy), dtype=torch.float32); yt = torch.tensor(yy, dtype=torch.float32)
    X = torch.tensor(xs); Fq = torch.tensor(xf, dtype=torch.float32); bce = nn.BCEWithLogitsLoss(reduction="none")
    n = len(yy); T = xs.shape[2]; out = {}
    for ep in range(1, epochs + 1):
        net.train()
        for b in np.array_split(rng.permutation(n), max(1, n // 64)):
            s0 = rng.integers(0, T - crop + 1)
            opt.zero_grad(); loss = (bce(net(X[b, :, s0:s0 + crop], Fq[b]), yt[b]) * w[b]).mean(); loss.backward(); opt.step()
        if ep in CK:
            net.eval()
            with torch.no_grad():
                pt = torch.sigmoid(net(torch.tensor(ts), torch.tensor(tf, dtype=torch.float32))).numpy()
                lg = net(X, Fq); ptr = torch.sigmoid(lg).numpy(); ltr = float((bce(lg, yt) * w).mean())
            out[ep] = (pt, ptr, ltr)
    return out


def job_curve(arg):
    fi, seed = arg; tr_rooms, te_rooms, isC = FOLDS[fi]
    tr = np.flatnonzero(np.isin(ds, tr_rooms)); te = np.flatnonzero(mc) if isC else np.flatnonzero(np.isin(ds, te_rooms))
    xf, tf = C.prep(Z.feats(tr, "z", tr_rooms), Z.feats(te, "z", tr_rooms, True, 0.5))
    Ztr = G.calib(tr, tr_rooms, False); Zte = G.calib(te, tr_rooms, True); f = P4.transform(Ztr)
    r = finetune_ck(f(Ztr), xf, y[tr], f(Zte), tf, seed)
    hl_tr = C.mlp16(seed)(Z.feats(tr, "z", tr_rooms), y[tr], Z.feats(tr, "z", tr_rooms))
    hl_te = C.mlp16(seed)(Z.feats(tr, "z", tr_rooms), y[tr], Z.feats(te, "z", tr_rooms, True, 0.5))
    return arg, tr, te, r, hl_tr, hl_te


# ---- fresh sets
A_ = pd.read_csv(f"{LAB}/data/lgg_scnA_41.csv")
NEW = C.A[C.A.ds == "env2new"].reset_index(drop=True)
assert len(NEW) == 70 and len(A_) == 37


def a_series():
    import cy_ts_extract2 as TS
    TS.SCN = Path("/home/lg_csi/lg_csi_captures/20261022/20261022_172809.bin")
    rows = [TS.one((f"C{w}", "scnC")) for w in A_.w]
    bad = [r for r in rows if "err" in r]
    assert not bad, bad[:2]
    S = np.stack([r["X"] for r in rows]).astype(float); S[:, Q.LOGC] = np.log(np.clip(S[:, Q.LOGC], 1e-6, None)); return S


def new_series():
    R = G.R
    miss = [k for k in NEW.key if k not in R.index]
    assert not miss, miss[:3]
    S = np.stack(R.loc[NEW.key, "X"].values).astype(float); S[:, Q.LOGC] = np.log(np.clip(S[:, Q.LOGC], 1e-6, None)); return S


def job_fresh(arg):
    name, model, seed, SA = arg
    if name == "new70":
        tr_rooms = list(Z.ROOMS); tr = np.arange(len(Z.D)); room, shrink, df, Sx = "env2", False, NEW, SA
    else:
        tr_rooms = ["env1", "env2"]; tr = np.flatnonzero(np.isin(ds, tr_rooms)); room, shrink, df, Sx = "env3", True, A_, SA
    Ftr = Z.feats(tr, "z", tr_rooms); Fte = z41(logit41(df), room, tr_rooms, shrink)
    if model == "HL 16":
        return arg[:3], C.mlp16(seed)(Ftr, y[tr], Fte)
    xf, tf = C.prep(Ftr, Fte)
    Ztr = G.calib(tr, tr_rooms, False); Zte = zseq(Sx, room, tr_rooms, shrink); f = P4.transform(Ztr)
    return arg[:3], P4.finetune(f(Ztr), xf, y[tr], f(Zte), tf, seed, None)


def acc(p, yy, m=None):
    m = np.ones(len(yy), bool) if m is None else m
    return 100 * ((p[m] > 0.5) == yy[m]).mean() if m.any() else np.nan


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    SA, SN = a_series(), new_series()
    print("series: scenario A", SA.shape, "new70", SN.shape, flush=True)
    jobs_c = [(fi, s) for fi in range(len(FOLDS)) for s in range(5)]
    jobs_f = [(nm, m, s, (SN if nm == "new70" else SA)) for nm in ("new70", "A") for m in ("GRU + 41", "HL 16") for s in range(5)]
    with Pool(int(os.environ.get("NPROC", "8"))) as pl:
        Fr = pl.map(job_fresh, jobs_f, chunksize=1)
        Cr = pl.map(job_curve, jobs_c, chunksize=1)
    pd.to_pickle(dict(curve=Cr, fresh=Fr), f"{LAB}/data/lgg_gru_overfit.pkl")

    print("\n== 1. epoch curve, GRU + 41 z w0.5 (mean over 5 seeds; LOEO pooled over 4 folds; scnC trained on env1+2)")
    obj = Z.D.obj.to_numpy(int); rows = []
    for ep in CK:
        P = [np.full(len(Z.D), np.nan) for _ in range(5)]; trA, trL = [], []
        for (fi, s), tr, te, r, _, _ in Cr:
            P[s][te] = r[ep][0]
            if not FOLDS[fi][2]:
                trA.append(acc(r[ep][1], y[tr])); trL.append(r[ep][2])
        L4 = ~mc
        rows.append(dict(epoch=ep, train_acc=np.mean(trA), train_loss=np.mean(trL),
                         LOEO=np.mean([acc(p, y, L4 & ~np.isnan(p)) for p in P]),
                         LOEO_K1=np.mean([acc(p, y, L4 & (obj == 0) & ~np.isnan(p)) for p in P]),
                         LOEO_K2=np.mean([acc(p, y, L4 & (obj == 1) & ~np.isnan(p)) for p in P]),
                         scnC=np.mean([acc(p, y, mc) for p in P]),
                         flip=100 * (np.array([p > 0.5 for p in P]) != (P[0] > 0.5)).any(0)[~np.isnan(P[0])].mean()))
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    hl_tr = np.mean([acc(h, y[tr]) for (fi, s), tr, te, r, h, _ in Cr if not FOLDS[fi][2]])
    Ph = [np.full(len(Z.D), np.nan) for _ in range(5)]
    for (fi, s), tr, te, r, _, h in Cr:
        Ph[s][te] = h
    print(f"HL 16 z w0.5: train acc {hl_tr:.2f}, LOEO {np.mean([acc(p, y, ~mc) for p in Ph]):.2f}, scnC {np.mean([acc(p, y, mc) for p in Ph]):.2f}")

    print("\n== 2. never-used data (mean over 5 seeds)")
    yN, oN = NEW.y.to_numpy(int), NEW.obj.to_numpy(int); yA, oA = A_.y.to_numpy(int), A_.obj.to_numpy(int); bA = (A_.seg != "경계").to_numpy()
    out = {}
    for (nm, m, s), p in Fr:
        d = out.setdefault((nm, m), [])
        if nm == "new70":
            d.append(dict(all=acc(p, yN), K1=acc(p, yN, oN == 0), K2=acc(p, yN, oN == 1), occupied=acc(p, yN, yN == 1), empty=acc(p, yN, yN == 0)))
        else:
            d.append(dict(all=acc(p, yA), K1=acc(p, yA, oA == 0), K2=acc(p, yA, oA == 1), occupied=acc(p, yA, yA == 1), empty=acc(p, yA, yA == 0),
                          no_boundary=acc(p, yA, bA)))
    print(pd.DataFrame({f"{nm} | {m}": pd.DataFrame(v).mean() for (nm, m), v in out.items()}).T.round(1).to_string())
    print("new70 n", len(yN), "occupied", int(yN.sum()), "fan", int(oN.sum()), "| A n", len(yA), "occupied", int(yA.sum()), "fan", int(oA.sum()))

    print("\n== 3. GRU + 41 vs HL 16 (z w0.5), seed-averaged correctness, sign flip over ds|cond|date groups")
    AB = pd.read_pickle(f"{LAB}/data/lgg_gru_ablation.pkl")["P"]
    okg = np.mean([(p > 0.5) == y for p in AB[("GRU + 41", "z w0.5")]], 0); okh = np.mean([(p > 0.5) == y for p in AB[("HL 16", "z w0.5")]], 0)
    grp = (Z.D.ds + "|" + Z.D.cond + "|" + Z.D.key.str[:8]).to_numpy()
    for nm, m in (("LOEO", ~mc), ("scnC", mc)):
        d = (okg - okh)[m]
        print(f"{nm}: +{100 * d.mean():.2f} pp, groups {len(set(grp[m]))}, p = {C.signflip(d, grp[m]):.3f}")
