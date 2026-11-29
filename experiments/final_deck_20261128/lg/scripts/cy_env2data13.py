"""13F 1-min (seq13pw, 60 s std, f5) trained on env2 ONLY, each GT condition limited to its 'Data' count (user 11-24,
the env2 tables): empty 50, large move 30 (= large move + standing/walking), small move 20, still 50, vacuum 20,
vacuum + still 20 (none recorded), static fan 20, static fan + still 20, static fan + small 20 (5 exist), rot fan 20,
rot fan + still 20, rot fan + small 20 -- the later sessions (10/30, 11/02-05) are part of the tables now. The pick is
scripts/gt_tables.py's date/session-balanced pick over each condition's sessions (checked: it reproduces the `train`
flag where a condition has no later sessions). Network / training as cy_short_phys_eval (d16 L1 CLS, balanced BCE,
crop 40 of 61, 25 epochs, 5 seeds); calibration f5 (env2's five install empties; test MAD shrunk w0.5 toward env2's).
Control "scnCb": the same code on the scnC fold (env1 + env2, as cy_short_phys_eval; checked against its stored P).
Both packed in backend/tfm_phys.npz's layout (mu, sd, pool, per-seed params) so backend.stream_phys.judge runs them.
Out: data/env2data13/{tfm_phys_extra.npz, pick.csv, run.out}. cyphy session 2026-11-24."""
import sys; sys.path.insert(0, "/tmp"); sys.path.insert(0, "/home/lg_csi/ml_lab/scripts"); sys.path.insert(0, "/home/lg_csi/feitcsi_parser-ml")
import os; os.environ["OMP_NUM_THREADS"] = "1"; sys.argv = ["x"]
import numpy as np, pandas as pd
from multiprocessing import Pool
import cy_short_phys_eval as P, cy_short_eval as S, cy_env2_extra as EX
from backend.tfm_model import forward as np_forward
OUT = "/home/lg_csi/ml_lab/data/env2data13"; os.makedirs(OUT, exist_ok=True)
FS = "seq13pw"
DATA = {"empty": 50, "large move": 30, "small move": 20, "still": 50, "vacuum": 20, "vacuum + still": 20, "static fan": 20,
        "static fan + still": 20, "static fan + small": 20, "rot fan": 20, "rot fan + still": 20, "rot fan + small": 20}
MERGE = {"standing/walking": "large move"}
SER = pd.read_pickle(f"{S.LAB}/cy_env2_extra_series.pkl")[60]; SER_STEM = [r["stem"] for r in SER]


def waterfill(caps, n):
    caps = np.array(caps); take = np.zeros(len(caps), int)
    while take.sum() < min(n, caps.sum()):
        open_ = np.flatnonzero(take < caps); i = open_[np.argmin(take[open_])]; take[i] += 1
    return take


def spread(lst, k):
    if k >= len(lst): return list(lst)
    return [lst[int(i)] for i in np.round(np.linspace(0, len(lst) - 1, k))]


def pick(df, n):
    sess = list(dict.fromkeys(zip(df.date.astype(str), df.session)))
    st = {s: df[(df.date.astype(str) == s[0]) & (df.session == s[1])].stem.tolist() for s in sess}
    dates = sorted({s[0] for s in sess}); out = []
    for d, k in zip(dates, waterfill([sum(len(st[s]) for s in sess if s[0] == d) for d in dates], n)):
        ss = [s for s in sess if s[0] == d]
        for s, kk in zip(ss, waterfill([len(st[x]) for x in ss], k)): out += spread(st[s], kk)
    return out


def params(net):
    sd = {k: v.detach().numpy().astype(np.float64) for k, v in net.state_dict().items()}; L = "enc.layers.0."
    return {"inp_w": sd["inp.0.weight"], "inp_b": sd["inp.0.bias"], "pos": sd["pos"], "cls": sd["cls"][0],
            "in_w": sd[L + "self_attn.in_proj_weight"], "in_b": sd[L + "self_attn.in_proj_bias"],
            "out_w": sd[L + "self_attn.out_proj.weight"], "out_b": sd[L + "self_attn.out_proj.bias"],
            "l1_w": sd[L + "linear1.weight"], "l1_b": sd[L + "linear1.bias"], "l2_w": sd[L + "linear2.weight"], "l2_b": sd[L + "linear2.bias"],
            "n1_g": sd[L + "norm1.weight"], "n1_b": sd[L + "norm1.bias"], "n2_g": sd[L + "norm2.weight"], "n2_b": sd[L + "norm2.bias"],
            "h_w": sd["h.0.weight"], "h_b": sd["h.0.bias"]}


def job(a):
    fold, seed, TRAIN = a; s = P.data(60, FS, "f5", "std")
    if fold == "scnCb":
        name, trr = S.OUTER[4]; tr = np.flatnonzero(np.isin(S.ds[s.row], trr) & s.grid); Ztr = s.pieces(tr, trr, False); ytr = S.y[s.row[tr]]
    else:
        trr = ["env2"]; old = [S.ROW[k] for k in TRAIN if k in S.ROW]; new = [SER_STEM.index(k) for k in TRAIN if k not in S.ROW]
        tr = np.flatnonzero(np.isin(s.row, old) & s.grid); assert len(tr) == len(old)
        e2 = np.flatnonzero(S.ds == "env2")[0]; Xn = EX.model_x([SER[i] for i in new], FS, 60); n, K = Xn.shape[:2]
        Ztr = np.concatenate([s.pieces(tr, trr, False), s.calib(Xn, np.broadcast_to(s.MED[e2], (n, K)), np.broadcast_to(s.MAD[e2], (n, K)))])
        ytr = np.r_[S.y[s.row[tr]], np.array([TRAIN[k] for k in TRAIN if k not in S.ROW], int)]
    f = S.transform(Ztr); net = S.train(f(Ztr), ytr, seed, 25, 40)
    mu = np.nanmean(Ztr, axis=(0, 2)); sd = np.nanstd(Ztr, axis=(0, 2)); sd = np.where(sd > 1e-9, sd, 1.0)
    te = np.flatnonzero(s.grid & (S.ds[s.row] == "scnC") & ~P.ISREF[s.row]); x = f(s.pieces(te, ["env1", "env2"] if fold == "scnCb" else trr, True))
    p_t = S.pred(net, x); W = params(net); p_n = 1 / (1 + np.exp(-np.array([np_forward(W, xi.astype(float)) for xi in x[:40]])))
    return fold, seed, dict(mu=mu, sd=sd, pool=s.pool(trr), W=W, p_scn=p_t, np_err=float(np.abs(p_n - p_t[:40]).max()), n=len(ytr), npos=int(ytr.sum()))


if __name__ == "__main__":
    GT = pd.read_csv("/home/lg_csi/feitcsi_parser-ml/data/gt_tables.csv"); G2 = GT[GT.env == "env2"].copy(); G2["grp"] = G2.cond.replace(MERGE)
    for c in ("empty", "vacuum", "static fan", "static fan + small", "rot fan", "large move", "standing/walking"):
        d = G2[G2.cond == c]; n = {"large move": 20, "standing/walking": 10}.get(c, DATA.get(c))
        assert set(pick(d, n)) == set(d[d.train].stem), c
    print("pick reproduces the train flag on the conditions without later sessions", flush=True)
    rows = []
    for g, n in DATA.items():
        d = G2[G2.grp == g]
        if len(d): rows += [dict(grp=g, stem=k, y=int(d[d.stem == k].y.iloc[0]), date=str(d[d.stem == k].date.iloc[0])) for k in pick(d, n)]
    PK = pd.DataFrame(rows); PK.to_csv(f"{OUT}/pick.csv", index=False)
    print(PK.groupby("grp", sort=False).agg(n=("stem", "size"), dates=("date", lambda v: dict(pd.Series(v).value_counts().sort_index()))).to_string(), "\ntotal", len(PK), flush=True)
    TRAIN = dict(zip(PK.stem, PK.y))
    J = [(fold, sd, TRAIN) for fold in ("env2data", "scnCb") for sd in S.SEEDS]
    with Pool(6, maxtasksperchild=1) as pl: R = pl.map(job, J)
    old = {sd: o["p"] for (Dd, fs, rg, arm, oi, sd), o in pd.read_pickle(f"{S.LAB}/cy_short_phys_eval.pkl") if (Dd, fs, rg, arm, oi) == (60, FS, "f5", "std", 4)}
    Z = {}
    for fold, sd, o in sorted(R, key=lambda r: (r[0], r[1])):
        msg = f"{fold} seed {sd}: n {o['n']} (person {o['npos']}), numpy-vs-torch max |dP| {o['np_err']:.1e}"
        if fold == "scnCb": msg += f", scnC vs cy_short_phys_eval max |dP| {np.abs(o['p_scn'] - old[sd]).max():.1e}"
        print(msg, flush=True)
        for k in ("mu", "sd", "pool"): Z[f"{FS}_{fold}_{k}"] = o[k]
        for k, v in o["W"].items(): Z[f"{FS}_{fold}_s{sd}_{k}"] = v
    np.savez(f"{OUT}/tfm_phys_extra.npz", **Z); print("saved", len(Z), "arrays", flush=True)
