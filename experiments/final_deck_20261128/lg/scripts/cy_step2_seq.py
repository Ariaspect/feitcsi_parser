"""Step 2: sequence models over the per-second series (cy_ts2.pkl, 15 channels x 61 s), alone and with the 41 columns.
Channels calibrated like step 1's best: (value - median of the reference empties' seconds) / their MAD, the new room's
log-spread shrunk halfway toward the training rooms'; s025 s2 s5 drift ret g15 in log; rpm and bs_f (rates) not
calibrated. Then per-fold standardisation, NaN -> 0 plus a mask channel per channel (30 inputs).
Models (torch, 5 seeds averaged): 1D CNN (avg + max pool), bidirectional GRU + attention pooling, transformer encoder +
attention pooling; "+41" adds the 41 columns (step 1 normalisation) through a small branch before the head. Training:
random 40 s crops of the minute (same capture), 150 epochs, AdamW, balanced weights. Base: hidden 16 x 5 on the 41."""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, "/home/lg_csi/ml_lab/scripts")
import cy_proto as C

CH = ["s025", "s2", "s5", "pk", "rpm", "pk_diff", "pk_res", "drift", "ret", "g15", "bs_all", "bs_r1", "bs_r2", "bs_tap", "bs_f"]
LOGC = [CH.index(c) for c in ("s025", "s2", "s5", "drift", "ret", "g15")]
NOCAL = [CH.index(c) for c in ("rpm", "bs_f")]
R = pd.read_pickle(f"{C.LAB}/data/cy_ts2.pkl").set_index("key")
assert R.index.is_unique and set(C.A.key) <= set(R.index)
S = np.stack(R.loc[C.A.key, "X"].values).astype(float)          # (n, 15, 61)
S[:, LOGC] = np.log(np.clip(S[:, LOGC], 1e-6, None))
W_OWN = 0.5


def _stats(rows):
    v = S[rows]                                                   # (m, 15, 61)
    med = np.array([np.nanmedian(v[:, c]) for c in range(len(CH))])
    mad = np.array([np.nanmedian(np.abs(v[:, c] - med[c])) * 1.4826 for c in range(len(CH))])
    sd = np.array([np.nanstd(v[:, c]) for c in range(len(CH))])
    mad = np.where(mad > 1e-9, mad, np.where(sd > 1e-9, sd, 1.0))
    return med, mad


def calib_seq(assign):
    Z = S.copy()
    tr = [d for d, (r, s) in assign.items() if s == "all" and d in C.ROOMS]
    pool = np.exp(np.median(np.log(np.stack([_stats((C.ds == r) & C.SEL["all"])[1] for r in tr])), 0))
    for d, (ref, sel) in assign.items():
        med, mad = _stats((C.ds == ref) & C.SEL[sel])
        if sel != "all":
            mad = np.exp(W_OWN * np.log(mad) + (1 - W_OWN) * np.log(pool))
        m = C.ds == d
        cal = [c for c in range(len(CH)) if c not in NOCAL]
        Z[np.ix_(m, cal)] = (S[np.ix_(m, cal)] - med[cal, None]) / mad[cal, None]
    return Z


def seq_inputs(Ztr, Zte):
    mu = np.nanmean(Ztr, axis=(0, 2)); sd = np.nanstd(Ztr, axis=(0, 2)); sd = np.where(sd > 1e-9, sd, 1.0)
    f = lambda Z: np.concatenate([np.nan_to_num((Z - mu[None, :, None]) / sd[None, :, None]), np.isfinite(Z).astype(float)], 1)
    return f(Ztr).astype(np.float32), f(Zte).astype(np.float32)


def fit_seq(arch, hybrid, xs, xf, y, ts, tf, seed, epochs=150, crop=40):
    import torch, torch.nn as nn
    torch.set_num_threads(1); torch.manual_seed(seed); rng = np.random.default_rng(seed)
    cin = xs.shape[1]; nf = xf.shape[1]

    class AttnPool(nn.Module):
        def __init__(s, d):
            super().__init__(); s.a = nn.Linear(d, 1)
        def forward(s, h):                                       # h (B, T, d)
            w = torch.softmax(s.a(h).squeeze(-1), 1); return (h * w[..., None]).sum(1)

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            if arch == "cnn":
                s.f = nn.Sequential(nn.Conv1d(cin, 32, 5, padding=2), nn.GELU(), nn.Dropout(0.2),
                                    nn.Conv1d(32, 32, 5, padding=4, dilation=2), nn.GELU(), nn.Dropout(0.2)); d = 64
            elif arch == "gru":
                s.f = nn.GRU(cin, 24, batch_first=True, bidirectional=True); s.p = AttnPool(48); d = 48
            else:
                s.inp = nn.Linear(cin, 32); s.pos = nn.Parameter(torch.zeros(1, 61, 32))
                s.f = nn.TransformerEncoder(nn.TransformerEncoderLayer(32, 2, 64, 0.1, batch_first=True), 2); s.p = AttnPool(32); d = 32
            s.drop = nn.Dropout(0.2)
            if hybrid:
                s.g = nn.Sequential(nn.Linear(nf, 16), nn.Tanh()); d += 16
            s.h = nn.Linear(d, 1)
        def forward(s, x, f):                                    # x (B, C, T)
            if arch == "cnn":
                h = s.f(x); e = torch.cat([h.mean(2), h.amax(2)], 1)
            elif arch == "gru":
                e = s.p(s.f(x.transpose(1, 2))[0])
            else:
                T = x.shape[2]; e = s.p(s.f(s.inp(x.transpose(1, 2)) + s.pos[:, :T]))
            e = s.drop(e)
            if hybrid:
                e = torch.cat([e, s.g(f)], 1)
            return s.h(e).squeeze(-1)

    net = Net(); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2)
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


MODELS = ["base: hidden 16 x5 on 41"] + [f"{a}{' + 41' if h else ''}" for h in (False, True) for a in ("cnn", "gru", "transformer")]


def job(a):
    model, t, seed = a
    tn, tr, te, assign = t
    F = C.normalize(assign, C.F41, "z", W_OWN)
    if model.startswith("base"):
        return model, tn, seed, C.mlp16(seed)(F[tr], C.Y[tr], F[te])
    a_, h = model.split(" + ")[0], " + 41" in model
    Zs = calib_seq(assign); xs, ts = seq_inputs(Zs[tr], Zs[te])
    xf, tf = C.prep(F[tr], F[te])
    return model, tn, seed, fit_seq(a_, h, xs, xf, C.Y[tr], ts, tf, seed)


if __name__ == "__main__":
    TS = C.tasks("first10")
    with ProcessPoolExecutor(22) as ex:
        out = list(ex.map(job, [(m, t, s) for m in MODELS for t in TS for s in range(5)]))
    res = {}
    for m, tn, s, p in out:
        res.setdefault(m, {}).setdefault(tn, []).append(p)
    pd.to_pickle(res, f"{C.LAB}/data/cy_step2_seq.pkl")
    base = None
    print(C.HEADER.split("\n")[0] + " seed disagreement |")
    for m in MODELS:
        P = C.assemble([(tn, np.mean(ps, 0)) for tn, ps in res[m].items()], TS)
        r = C.summary(P, base)
        if base is None:
            base = r["okL"].astype(float)
        dis = np.mean([np.mean(np.std([(p > 0.5) for p in ps], 0)) for ps in res[m].values()])
        print(C.fmt(m, r) + f" {100 * dis:.1f} % |  rooms " + " ".join(f"{e} {x:.0f}" for e, x in r["per_room"].items()), flush=True)
