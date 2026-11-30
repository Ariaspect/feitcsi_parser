"""The deck's 13F ablation (cy_ablation_deck.py, kind old = the final deck's protocol: f5 training, held-out room low-P5
own two passes, w .5) re-run with the crop-min verdict (user 11-29: 보정후 슬라이드 수치 모두, 기존 모델 + 40초 구간 4개 판정).
Same configs, seeds and RNG path, so the full-window P must equal the stored ablation_deck_rows.csv.gz (gate). The
reference pick stays the full-window low-P5; only the final P is min over the four 40-s crops (offsets 0, 7, 14, 21).
Table as cy_ablation_deck_table.py: 5-seed mean, delta vs the deployed config at ep 25 (both crop-min), session-level
sign-flip test. Out: embed/ablation_cropmin_rows.csv.gz, embed/ablation_cropmin_table.csv. cyphy session 2026-11-29."""
import sys; sys.path.insert(0, "/tmp"); sys.path.insert(0, "/home/lg_csi/ml_lab/scripts"); sys.path.insert(0, "/home/lg_csi/feitcsi_parser-ml")
import os; os.environ["OMP_NUM_THREADS"] = "1"; sys.argv = ["x"]
import time
import numpy as np, pandas as pd
from multiprocessing import Pool
import cy_ablation_deck as AB
V, TD, S, P = AB.V, AB.TD, AB.S, AB.P
OFFS = (0, 7, 14, 21); EMB = AB.EMB


def job(a):
    cn, r, seed = a; c = AB.CONFIGS[cn]; import torch
    s = P.data(60, V.FS, "f5", "std"); trr = [x for x in AB.ROOMS if x != r]; refs = TD.f5refs(s, trr)
    Ztr, ytr = TD.build(s, 60, trr, AB.G["LL"], refs); f = S.transform(Ztr); xs = f(Ztr); half = xs.shape[1] // 2
    sl = (lambda x: x) if c["mask"] else (lambda x: np.ascontiguousarray(x[:, :half]))
    net, snaps = AB.train_cfg(sl(xs), ytr, seed, c, AB.EPOCHS if cn == "base" else [25])
    D = AB.G["D"]; T = D[D.room == r].drop_duplicates("stem"); X, st = V.eval_cands(s, 60, r, T.stem.tolist())
    o = dict(pool=TD.pool(refs, trr), cal=list(s.cal)); res = {}
    for e, sd in snaps.items():
        net.load_state_dict(sd); net.eval()

        def fn(Z):
            with torch.no_grad(): return torch.sigmoid(net(torch.tensor(sl(f(Z))), 0)).numpy().astype(float)

        def fnc(Z):
            x = torch.tensor(sl(f(Z)))
            with torch.no_grad(): return np.min([torch.sigmoid(net(x[:, :, s0:s0 + 40], s0)).numpy().astype(float) for s0 in OFFS], 0)
        o["fn"] = fn; pk, _ = V.lowp_pick([o], X, st, list(dict.fromkeys(st))); pb = V.judge_pick([o], X, st, pk, 0.5)
        o["fn"] = fnc; pc = V.judge_pick([o], X, st, pk, 0.5)
        res[e] = (pb, pc)
    return dict(cn=cn, room=r, seed=seed, stems=st, res=res)


if __name__ == "__main__":
    t0 = time.time(); AB.setup(); print(f"setup {time.time() - t0:.0f} s", flush=True)
    J = [(cn, r, sd) for cn in AB.CONFIGS for r in AB.SCORED for sd in S.SEEDS]; R = []
    with Pool(6) as pl:
        for x in pl.imap_unordered(job, J):
            R.append(x)
            if len(R) % 30 == 0: print(f"{len(R)}/{len(J)} {time.time() - t0:.0f}s", flush=True)
    D = AB.G["D"].drop_duplicates(["room", "stem"]).set_index(["room", "stem"]); rows = []
    for x in R:
        ix = [(x["room"], k) for k in x["stems"]]; y = D.loc[ix, "y"].to_numpy() == 1; ob = D.loc[ix, "obj"].to_numpy()
        for e, (pb, pc) in x["res"].items():
            rows.append(pd.DataFrame(dict(cn=x["cn"], epoch=e, seed=x["seed"], room=x["room"], stem=x["stems"], obj=ob, y=y, P_base=pb, P_cmin=pc)))
    A = pd.concat(rows, ignore_index=True); A.to_csv(f"{EMB}/ablation_cropmin_rows.csv.gz", index=False)
    # gate 1: the full-window P equals the stored ablation (kind old)
    O = pd.read_csv(f"{EMB}/ablation_deck_rows.csv.gz", dtype={"stem": str}); O = O[O.kind == "old"]
    M = A.astype({"stem": str}).merge(O, on=["cn", "epoch", "seed", "room", "stem"], how="outer", indicator=True)
    print("gate 1: rows", len(A), "stored", len(O), "unmatched", int((M._merge != "both").sum()), "max |P_base - stored|", float(np.abs(M.P_base - M.P).max()),
          "flips", int(((M.P_base > .5) != (M.P > .5)).sum()), flush=True)
    # gate 2: base seed 3 ep 25 equals the numpy crop-min of cy_deck_cropmin.py
    L = pd.read_csv(f"{AB.EMB}/../cropmin/loeo_rows.csv", dtype={"stem": str})
    g = A[(A.cn == "base") & (A.epoch == 25) & (A.seed == 3)].astype({"stem": str}).merge(L, on=["room", "stem"])
    print("gate 2: base seed 3 vs cy_deck_cropmin rows", len(g), "max |P_cmin - p_cmin|", float(np.abs(g.P_cmin - g.p_cmin).max()),
          "max |P_base - p_base|", float(np.abs(g.P_base - g.p_base).max()), flush=True)
    # table
    A["stem"] = A.stem.astype(str)
    F = pd.read_csv("/home/lg_csi/ml_lab/data/challengers/repo/experiments/challengers/manifests/frozen/rows.csv", dtype={"key": str, "session": str})
    ses = F.drop_duplicates("key").set_index("key").session
    A["session"] = A.stem.map(ses); miss = A.session.isna(); A.loc[miss, "session"] = A.room[miss] + "_" + A.stem[miss].str[:8]
    rng = np.random.default_rng(0); SG = rng.choice([-1, 1], (20000, A.session.nunique())); out = []
    for col in ("P_base", "P_cmin"):
        A["ok"] = (A[col] > .5) == A.y
        b = A[(A.cn == "base") & (A.epoch == 25)].groupby(["room", "stem"]).agg(ok=("ok", "mean"), session=("session", "first"))
        for (cn, e), g in A.groupby(["cn", "epoch"]):
            ps = g.groupby("seed").apply(lambda h: pd.Series(dict(all=100 * h.ok.mean(), k1=100 * h[h.obj == 0].ok.mean(), k2=100 * h[h.obj == 1].ok.mean())))
            m = g.groupby(["room", "stem"]).ok.mean().reindex(b.index); d = (m - b.ok).groupby(b.session).sum()
            sgn = SG[:, :len(d)]; p = (np.abs((sgn * d.to_numpy()).sum(1)) >= abs(d.sum()) - 1e-12).mean()
            out.append(dict(verdict=col, cn=cn, epoch=e, all=ps["all"].mean(), k1=ps.k1.mean(), k2=ps.k2.mean(), sd=ps["all"].std(ddof=0),
                            s3=ps.loc[3, "all"], s3_k1=ps.loc[3, "k1"], s3_k2=ps.loc[3, "k2"], d_all=100 * d.sum() / len(b), p_session=p, n_sessions=len(d)))
    T = pd.DataFrame(out); T.to_csv(f"{EMB}/ablation_cropmin_table.csv", index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
    for col in ("P_base", "P_cmin"): print(f"\n== {col}"); print(T[T.verdict == col].drop(columns="verdict").round(2).to_string(index=False))
    print(f"done {time.time() - t0:.0f} s", flush=True)
