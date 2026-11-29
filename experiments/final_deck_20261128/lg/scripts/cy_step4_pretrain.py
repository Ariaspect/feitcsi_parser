"""Step 4: self-supervised pretraining of the step 2 GRU encoder (per-second series) before fitting GRU + 41.
Objective: masked reconstruction -- 5 s spans covering ~25 % of a 40 s crop are blanked (values and availability), the
encoder's per-second outputs reconstruct the blanked, available values (MSE). 200 epochs. Then the step 2 GRU + 41
model is fitted with the pretrained GRU (its learning rate x0.3) -- 150 epochs, crops, balanced weights, as step 2.
Pools (labels never used in pretraining):
  strict      the task's training rooms: their labelled minutes' inputs + their unlabelled minutes (cy_ts2_unlab.pkl)
  + new room  also the new room's minutes, unlabelled, calibrated as the test is (what a deployed device collects
              after install; includes the very minutes it is tested on -- transductive)
Control: the same fit from a random GRU in this run. 5 seeds averaged."""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, "/home/lg_csi/ml_lab/scripts")
import cy_proto as C
import cy_step2_seq as Q

U = pd.read_pickle(f"{C.LAB}/data/cy_ts2_unlab.pkl").reset_index(drop=True)
SU = np.stack(U.X.values).astype(float); SU[:, Q.LOGC] = np.log(np.clip(SU[:, Q.LOGC], 1e-6, None))
DSU = U.ds.to_numpy()
CAL = [c for c in range(len(Q.CH)) if c not in Q.NOCAL]


def calib_rows(Sx, dsx, assign):
    Z = Sx.copy()
    tr = [d for d, (r, s) in assign.items() if s == "all" and d in C.ROOMS]
    pool = np.exp(np.median(np.log(np.stack([Q._stats((C.ds == r) & C.SEL["all"])[1] for r in tr])), 0))
    for d, (ref, sel) in assign.items():
        med, mad = Q._stats((C.ds == ref) & C.SEL[sel])
        if sel != "all":
            mad = np.exp(Q.W_OWN * np.log(mad) + (1 - Q.W_OWN) * np.log(pool))
        m = dsx == d
        Z[np.ix_(m, CAL)] = (Sx[np.ix_(m, CAL)] - med[CAL, None]) / mad[CAL, None]
    return Z


def transform(Zfit):
    mu = np.nanmean(Zfit, axis=(0, 2)); sd = np.nanstd(Zfit, axis=(0, 2)); sd = np.where(sd > 1e-9, sd, 1.0)
    return lambda Z: np.concatenate([np.nan_to_num((Z - mu[None, :, None]) / sd[None, :, None]), np.isfinite(Z).astype(float)], 1).astype(np.float32)


def pools(t):
    """(strict pool, new-room extra) as calibrated (n, 15, 61) arrays."""
    tn, tr, te, assign = t
    Zl = Q.calib_seq(assign)
    rooms = [d for d, (r, s) in assign.items() if s == "all" and d in C.ROOMS]
    strict = np.concatenate([Zl[tr], calib_rows(SU, DSU, assign)[np.isin(DSU, rooms)]])
    if tn.startswith("loeo:"):
        e = tn[5:]; extra = np.concatenate([Zl[C.ds == e], calib_rows(SU, DSU, assign)[DSU == e]])
    elif tn.startswith("scnC:"):
        a2 = {**assign, "env3-1": assign["scnC"]}
        Z2 = calib_rows(Q.S, C.ds, a2)
        extra = np.concatenate([Z2[(C.ds == "scnC") | (C.ds == "env3-1")], calib_rows(SU, DSU, a2)[DSU == "env3-1"]])
    else:
        extra = Zl[C.ds == "env2new"]
    return Zl, strict, extra


def gru_parts(cin):
    import torch.nn as nn
    return nn.GRU(cin, 24, batch_first=True, bidirectional=True)


def pretrain(xp, seed, epochs=200, crop=40, span=5, frac=0.25):
    import torch, torch.nn as nn
    torch.set_num_threads(1); torch.manual_seed(seed); rng = np.random.default_rng(seed + 100)
    nc = xp.shape[1] // 2
    gru = gru_parts(xp.shape[1]); dec = nn.Linear(48, nc)
    opt = torch.optim.AdamW(list(gru.parameters()) + list(dec.parameters()), lr=2e-3, weight_decay=1e-2)
    X = torch.tensor(xp); n = len(xp); T = xp.shape[2]; k = int(round(frac * crop / span))
    for ep in range(epochs):
        for b in np.array_split(rng.permutation(n), max(1, n // 64)):
            s0 = rng.integers(0, T - crop + 1); x = X[b, :, s0:s0 + crop].clone()
            m = torch.zeros(len(b), crop, dtype=torch.bool)
            for i in range(len(b)):
                for st in rng.integers(0, crop - span + 1, k):
                    m[i, st:st + span] = True
            tgt = x[:, :nc].clone(); avail = x[:, nc:] > 0.5
            x[:, :, :][m[:, None, :].expand(-1, 2 * nc, -1)] = 0.0
            h = gru(x.transpose(1, 2))[0]; rec = dec(h).transpose(1, 2)
            sel = m[:, None, :] & avail
            opt.zero_grad(); loss = ((rec - tgt) ** 2)[sel].mean(); loss.backward(); opt.step()
    return gru.state_dict()


def finetune(xs, xf, y, ts, tf, seed, state=None, epochs=150, crop=40):
    import torch, torch.nn as nn
    torch.set_num_threads(1); torch.manual_seed(seed); rng = np.random.default_rng(seed)

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.f = gru_parts(xs.shape[1]); s.a = nn.Linear(48, 1); s.drop = nn.Dropout(0.2)
            s.g = nn.Sequential(nn.Linear(xf.shape[1], 16), nn.Tanh()); s.h = nn.Linear(64, 1)
        def forward(s, x, f):
            h = s.f(x.transpose(1, 2))[0]; w = torch.softmax(s.a(h).squeeze(-1), 1)
            e = s.drop((h * w[..., None]).sum(1))
            return s.h(torch.cat([e, s.g(f)], 1)).squeeze(-1)

    net = Net()
    if state is not None:
        net.f.load_state_dict(state)
    enc = list(net.f.parameters()); rest = [p for n_, p in net.named_parameters() if not n_.startswith("f.")]
    opt = torch.optim.AdamW([{"params": enc, "lr": 2e-3 * (0.3 if state is not None else 1.0)}, {"params": rest, "lr": 2e-3}], weight_decay=1e-2)
    w = torch.tensor(C.H.balanced(y), dtype=torch.float32); yt = torch.tensor(y, dtype=torch.float32)
    X = torch.tensor(xs); F = torch.tensor(xf, dtype=torch.float32); bce = nn.BCEWithLogitsLoss(reduction="none")
    n = len(y); T = xs.shape[2]
    for ep in range(epochs):
        net.train()
        for b in np.array_split(rng.permutation(n), max(1, n // 64)):
            s0 = rng.integers(0, T - crop + 1)
            opt.zero_grad(); loss = (bce(net(X[b, :, s0:s0 + crop], F[b]), yt[b]) * w[b]).mean(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(torch.tensor(ts), torch.tensor(tf, dtype=torch.float32))).numpy()


MODELS = ["gru + 41, random start (control)", "gru + 41, pretrained strict", "gru + 41, pretrained + new room unlabelled"]


def job(a):
    model, t, seed = a
    tn, tr, te, assign = t
    Zl, strict, extra = pools(t)
    f = transform(Zl[tr])
    F = C.normalize(assign, C.F41, "z", Q.W_OWN); xf, tf = C.prep(F[tr], F[te])
    state = None
    if "strict" in model:
        state = pretrain(f(strict), seed)
    elif "new room" in model:
        state = pretrain(f(np.concatenate([strict, extra])), seed)
    return model, tn, seed, finetune(f(Zl[tr]), xf, C.Y[tr], f(Zl[te]), tf, seed, state), len(strict), len(extra)


if __name__ == "__main__":
    TS = C.tasks("first10")
    with ProcessPoolExecutor(22) as ex:
        out = list(ex.map(job, [(m, t, s) for m in MODELS for t in TS for s in range(5)]))
    res, sizes = {}, {}
    for m, tn, s, p, ns, ne in out:
        res.setdefault(m, {}).setdefault(tn, []).append(p); sizes[tn] = (ns, ne)
    pd.to_pickle(res, f"{C.LAB}/data/cy_step4_pretrain.pkl")
    print("pretraining pool sizes (strict, new-room extra):", sizes)
    base = None
    print(C.HEADER.split("\n")[0] + " seed disagreement |")
    for m in MODELS:
        P = C.assemble([(tn, np.mean(ps, 0)) for tn, ps in res[m].items()], TS)
        r = C.summary(P, base)
        if base is None:
            base = r["okL"].astype(float)
        dis = np.mean([np.mean(np.std([(p > 0.5) for p in ps], 0)) for ps in res[m].values()])
        print(C.fmt(m, r) + f" {100 * dis:.1f} % |  rooms " + " ".join(f"{e} {x:.0f}" for e, x in r["per_room"].items()), flush=True)
