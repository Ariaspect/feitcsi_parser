"""The deck's 13F transformer ablation (cy_ablation_deck.CONFIGS: 18 configs, one axis at a time from d16 / L1 / h2 /
FFN 32 / CLS) re-run on the final recipe (user 11-30 "그래 이 방식으로 갱신하자"): cy_v2_eval's v1_full_swa harness --
seq13pw features, windows under 30 Hz left out, trained on the whole 61-s window, SWA, one forward per window, the held-out
room's label-free low-P5 reference in two passes. Rooms env1 / env2 / env3 (scored on their 798 minutes), seeds 0-4.
Epochs: the base config runs 60 epochs; for E in 10/15/25/40/60 its net is the SWA mean of epochs E//2 + 1 .. E (one run,
the same random stream, so E = 25 is exactly the deployed recipe: epochs 13-25). Other configs: 25 epochs, SWA 13-25.
Gate: base seed 0 E 25 must equal out/v1_full_swa/s0/loeo_rows.csv (the deployed net's rows).
Table as cy_ablation_cropmin.py: 5-seed mean, Δ vs base E 25 with a session-level sign-flip test; s0 = the deployed seed.
Out: out/ablation/{rows.csv.gz, table.csv}. cyphy session 2026-11-30."""
import sys; sys.path.insert(0, "/home/lg_csi/ml_lab/v2"); sys.path.insert(0, "/home/lg_csi/ml_lab/scripts")
import os; os.environ["OMP_NUM_THREADS"] = "1"
import time
import numpy as np, pandas as pd
from multiprocessing import Pool
import cy_v2_eval as E
import cy_ablation_deck as AB
S, L = E.S, E.L
SCORED = ["env1", "env2", "env3"]; SEEDS = [0, 1, 2, 3, 4]; EPOCHS = [10, 15, 25, 40, 60]
OUT = E.OUTD / "ablation"


def train_cfg_swa(xs, yy, seed, c, eps):
    """E.train_swa with AB.make_net(c) (the same module order: base draws the same weights) and one SWA mean per E in eps."""
    import torch, torch.nn as nn
    torch.set_num_threads(1); torch.manual_seed(seed); rng = np.random.default_rng(seed)
    cin, n = xs.shape[1], xs.shape[2]; net = AB.make_net(cin, n, c); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.1)
    p = yy.mean(); w = torch.tensor(np.where(yy == 1, 0.5 / p, 0.5 / (1 - p)), dtype=torch.float32)
    yt = torch.tensor(yy, dtype=torch.float32); X = torch.tensor(xs); bce = nn.BCEWithLogitsLoss(reduction="none"); N = len(yy)
    avg = {e: None for e in eps}; cnt = {e: 0 for e in eps}
    for epoch in range(max(eps)):
        net.train()
        for b in np.array_split(rng.permutation(N), max(1, N // 64)):
            s0 = int(rng.integers(0, n - n + 1))
            opt.zero_grad(); loss = (bce(net(X[b, :, s0:s0 + n], s0), yt[b]) * w[b]).mean(); loss.backward(); opt.step()
        sd = {k: v.detach().clone() for k, v in net.state_dict().items()}
        for e in eps:
            if e // 2 <= epoch < e:
                avg[e] = sd if avg[e] is None else {k: avg[e][k] + (sd[k] - avg[e][k]) / (cnt[e] + 1) for k in avg[e]}; cnt[e] += 1
    return net, avg


def job(a):
    cn, fold, seed = a; c = AB.CONFIGS[cn]; import torch
    v = E.VARIANTS["v1_full_swa"]; caps, scn, cal = E.data(v); lab = E.labels(); TEST = L.test_sets()
    ok = np.isfinite(caps["rate"]) & (caps["rate"] >= E.MIN_RATE); stem = caps["stem"]; X = caps["X"]; rm = caps["room"]
    RM, RMED = {}, {}
    for r in E.ROOMS:
        RMED[r], RM[r] = S.stats(X[np.isin(stem, E.REFK[r])])
    trr = E.TRAINED_ON[fold]
    tr = np.flatnonzero(np.isin(rm, trr) & ok & np.array([s_ in lab for s_ in stem]))
    Ztr = np.stack([E.calib(X[i], RMED[rm[i]], RM[rm[i]], cal) for i in tr]); ytr = np.array([lab[stem[i]] for i in tr])
    f = S.transform(Ztr); xs = f(Ztr); half = xs.shape[1] // 2
    sl = (lambda x: x) if c["mask"] else (lambda x: np.ascontiguousarray(x[:, :half]))
    t0 = time.perf_counter(); net, snaps = train_cfg_swa(sl(xs), ytr, seed, c, EPOCHS if cn == "base" else [25]); dt = time.perf_counter() - t0
    pool = np.exp(np.median(np.log(np.stack([RM[r] for r in trr])), 0)); sdw = lambda mad: np.exp(0.5 * np.log(mad) + 0.5 * np.log(pool))
    te = TEST[TEST.room == fold]; cand = list(dict.fromkeys(list(te.stem) + list(E.REFK[fold])))
    ci = np.array([int(np.flatnonzero(stem == s_)[0]) for s_ in cand if (stem == s_).any()]); ci = ci[ok[ci]]; cs = stem[ci]; Xc = X[ci]
    sc = np.isin(cs, list(te.stem)); res = {}
    for e, sd in snaps.items():
        net.load_state_dict(sd); net.eval()
        fwd = lambda Z: torch.sigmoid(net(torch.tensor(sl(f(Z))), 0)).detach().numpy().astype(float)
        m1, a1 = S.stats(Xc)
        with torch.no_grad(): P1 = fwd(np.stack([E.calib(x, m1, sdw(a1), cal) for x in Xc]))
        pick = list(pd.Series(P1).groupby(cs).mean().sort_values().index[:5]); mp, ap = S.stats(Xc[np.isin(cs, pick)]); Z = []
        for s_, x in zip(cs, Xc):
            if s_ in pick:
                mi, ai = S.stats(Xc[np.isin(cs, [q for q in pick if q != s_])]); Z.append(E.calib(x, mi, sdw(ai), cal))
            else:
                Z.append(E.calib(x, mp, sdw(ap), cal))
        with torch.no_grad(): res[e] = fwd(np.stack(Z))[sc]
    t2 = te.set_index("stem").loc[cs[sc]]
    return dict(cn=cn, room=fold, seed=seed, stems=cs[sc], y=t2.y.to_numpy(), obj=t2.obj.to_numpy(), res=res, fit_s=dt)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); t0 = time.time()
    J = [(cn, r, sd) for cn in AB.CONFIGS for r in SCORED for sd in SEEDS]
    J.sort(key=lambda j: j[0] != "base")                           # the 60-epoch base jobs first
    R = []
    with Pool(int(os.environ.get("NPROC", "20")), maxtasksperchild=4) as pl:
        for x in pl.imap_unordered(job, J):
            R.append(x)
            if len(R) % 20 == 0: print(f"{len(R)}/{len(J)} {time.time() - t0:.0f}s", flush=True)
    rows = []
    for x in R:
        for e, p in x["res"].items():
            rows.append(pd.DataFrame(dict(cn=x["cn"], epoch=e, seed=x["seed"], room=x["room"], stem=x["stems"], obj=x["obj"], y=x["y"] == 1, P=p, fit_s=x["fit_s"])))
    A = pd.concat(rows, ignore_index=True); A["stem"] = A.stem.astype(str); A.to_csv(OUT / "rows.csv.gz", index=False)
    G = pd.read_csv(E.OUTD / "v1_full_swa" / "s0" / "loeo_rows.csv", dtype={"stem": str}); G = G[G.room.isin(SCORED)]
    g = A[(A.cn == "base") & (A.epoch == 25) & (A.seed == 0)].merge(G, on=["room", "stem"])
    print("gate: base seed 0 E 25 vs the deployed rows", len(g), "of", len(G), "max |P - p_base|", float(np.abs(g.P - g.p_base).max()), flush=True)
    F = pd.read_csv("/home/lg_csi/ml_lab/data/challengers/repo/experiments/challengers/manifests/frozen/rows.csv", dtype={"key": str, "session": str})
    ses = F.drop_duplicates("key").set_index("key").session
    A["session"] = A.stem.map(ses); miss = A.session.isna(); A.loc[miss, "session"] = A.room[miss] + "_" + A.stem[miss].str[:8]
    rng = np.random.default_rng(0); SG = rng.choice([-1, 1], (20000, A.session.nunique())); out = []
    A["ok"] = (A.P > .5) == A.y
    b = A[(A.cn == "base") & (A.epoch == 25)].groupby(["room", "stem"]).agg(ok=("ok", "mean"), session=("session", "first"))
    for (cn, e), h in A.groupby(["cn", "epoch"]):
        ps = h.groupby("seed").apply(lambda q: pd.Series(dict(all=100 * q.ok.mean(), k1=100 * q[q.obj == 0].ok.mean(), k2=100 * q[q.obj == 1].ok.mean())))
        m = h.groupby(["room", "stem"]).ok.mean().reindex(b.index); d = (m - b.ok).groupby(b.session).sum()
        sgn = SG[:, :len(d)]; p = (np.abs((sgn * d.to_numpy()).sum(1)) >= abs(d.sum()) - 1e-12).mean()
        out.append(dict(verdict="P_final", cn=cn, epoch=e, all=ps["all"].mean(), k1=ps.k1.mean(), k2=ps.k2.mean(), sd=ps["all"].std(ddof=0),
                        s0=ps.loc[0, "all"], s0_k1=ps.loc[0, "k1"], s0_k2=ps.loc[0, "k2"], d_all=100 * d.sum() / len(b), p_session=p, n_sessions=len(d),
                        fit_s=h.drop_duplicates(["room", "seed"]).fit_s.mean()))
    T = pd.DataFrame(out); T.to_csv(OUT / "table.csv", index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
    print(T.drop(columns="verdict").round(2).to_string(index=False)); print(f"done {time.time() - t0:.0f} s", flush=True)
