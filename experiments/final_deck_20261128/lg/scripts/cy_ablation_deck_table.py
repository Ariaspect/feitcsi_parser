"""Slide table for the 13F ablation under the deck protocols (cy_ablation_deck.py rows): 5-seed mean accuracy per config,
Δ vs the deployed config (ep 25) with a session-level sign-flip test (sessions from the challenger rows.csv; a capture
without one falls back to room + capture date). Out: embed/ablation_deck_table.csv. cyphy session 2026-11-28."""
import numpy as np, pandas as pd
EMB = "/home/lg_csi/ml_lab/data/env2data13/embed"
A = pd.read_csv(f"{EMB}/ablation_deck_rows.csv.gz", dtype={"stem": str})
F = pd.read_csv("/home/lg_csi/ml_lab/data/challengers/repo/experiments/challengers/manifests/frozen/rows.csv", dtype={"key": str, "session": str})
ses = F.drop_duplicates("key").set_index("key").session
A["session"] = A.stem.map(ses); miss = A.session.isna(); A.loc[miss, "session"] = A.room[miss] + "_" + A.stem[miss].str[:8]
print("minutes without a benchmark session:", A[miss].stem.nunique(), "of", A.stem.nunique(), "; sessions", A.session.nunique())
rng = np.random.default_rng(0); S = rng.choice([-1, 1], (20000, A.session.nunique())); out = []
for kind in ("old", "new"):
    a = A[A.kind == kind]; b = a[(a.cn == "base") & (a.epoch == 25)].groupby(["room", "stem"]).agg(ok=("ok", "mean"), session=("session", "first"))
    for (cn, e), g in a.groupby(["cn", "epoch"]):
        ps = g.groupby("seed").apply(lambda h: pd.Series(dict(all=100 * h.ok.mean(), k1=100 * h[h.obj == 0].ok.mean(), k2=100 * h[h.obj == 1].ok.mean())))
        m = g.groupby(["room", "stem"]).ok.mean().reindex(b.index); d = (m - b.ok).groupby(b.session).sum()
        s = S[:, :len(d)]; p = (np.abs((s * d.to_numpy()).sum(1)) >= abs(d.sum()) - 1e-12).mean()
        out.append(dict(kind=kind, cn=cn, epoch=e, all=ps["all"].mean(), k1=ps.k1.mean(), k2=ps.k2.mean(), sd=ps["all"].std(ddof=0),
                        s3=ps.loc[3, "all"], s3_k1=ps.loc[3, "k1"], s3_k2=ps.loc[3, "k2"], d_all=100 * d.sum() / len(b), p_session=p, n_sessions=len(d)))
O = pd.DataFrame(out); O.to_csv(f"{EMB}/ablation_deck_table.csv", index=False)
pd.set_option("display.width", 200)
for kind in ("old", "new"): print(f"\n== {kind}"); print(O[O.kind == kind].drop(columns="kind").round(2).to_string(index=False))
