"""Scores of cy_short_eval (user 11-13). A piece = one capture = one verdict; headline = 5-seed ensemble (P mean > 0.5),
accuracy over pieces. Paired tests per minute (the share of its pieces judged right), sign-flip over the
room|condition|day groups (LOEO) and scenario C segments. Usage: cy_short_score.py <pkl> [<pkl> ...]."""
import sys; sys.path.insert(0, "/tmp"); sys.path.insert(0, "/home/lg_csi/ml_lab/scripts")
ARG = sys.argv[1:]; sys.argv = ["x"]
import numpy as np, pandas as pd
import cy_short_eval as S, cy_proto as C, cy_calib41_seg as SG
D, y, ds, mc, obj = S.D, S.y, S.ds, S.mc, S.obj
CG = S.Z.CG; seg = SG.seg.reindex(D.index[mc]).to_numpy()


def order(R):
    """Per (D, arm): rows of the judged pieces, P (5 seeds x pieces), and A / B P from the scnC nets."""
    out = {}
    for (Dd, arm, oi, sd), o in R:
        out.setdefault((Dd, arm), {}).setdefault(oi, {})[sd] = o
    res = {}
    for k, F in out.items():
        rows = np.concatenate([F[o][0]["row"] for o in sorted(F)])
        P = np.stack([np.concatenate([F[o][s]["p"] for o in sorted(F)]) for s in range(5)])
        sc = [o for o in F if "A" in F[o][0]][0]
        res[k] = dict(row=rows, P=P, PA=np.stack([F[sc][s]["A"] for s in range(5)]), PB=np.stack([F[sc][s]["B"] for s in range(5)]))
    return res


def metrics(c, ens=True):
    row = c["row"]; yy = y[row]
    def ok(P, yv): return ((P.mean(0) > 0.5) == yv)[None] if ens else ((P > 0.5) == yv)
    o = ok(c["P"], yy); L = ds[row] != "scnC"; acc = lambda m: 100 * o[:, m].mean() if m.any() else np.nan
    r = {"LOEO": acc(L), "K1": acc(L & (obj[row] == 0)), "K2": acc(L & (obj[row] == 1))}
    for e in S.ROOMS:
        r[f"{e}"] = acc(ds[row] == e); r[f"{e} K1"] = acc((ds[row] == e) & (obj[row] == 0)); r[f"{e} K2"] = acc((ds[row] == e) & (obj[row] == 1))
    Cm = ds[row] == "scnC"; r["scnC"] = acc(Cm); r["scnC nb"] = acc(Cm & ~S.BND_C[row])
    n = c["PA"].shape[1] // len(S.WA); yA = np.repeat(S.yA, n); bA = np.repeat(S.BND_A, n)
    oA = ok(c["PA"], yA); r["A"] = 100 * oA.mean(); r["A nb"] = 100 * oA[:, ~bA].mean()
    yB = np.repeat(S.yB, n); bB = np.repeat(S.BND_B, n); oB = ok(c["PB"], yB); r["B"] = 100 * oB.mean(); r["B nb"] = 100 * oB[:, ~bB].mean()
    return r


def per_row(c):
    o = ((c["P"].mean(0) > 0.5) == y[c["row"]]).astype(float)
    return pd.Series(o).groupby(c["row"]).mean().reindex(range(len(D))).to_numpy()


def groups(c):
    row = c["row"]; o = (c["P"].mean(0) > 0.5) == y[row]; L = ds[row] != "scnC"
    return pd.Series(o[L]).groupby(CG[row][L]).mean() * 100


if __name__ == "__main__":
    R = sum([pd.read_pickle(f) for f in ARG], []); res = order(R)
    pd.set_option("display.width", 320); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 200)
    AO = {d: S.ARMS.get(d, []) + S.ARMS2.get(d, []) for d in (60, 30, 15)}
    keys = sorted(res, key=lambda k: (-k[0], AO[k[0]].index(k[1])))
    lab = lambda k: f"{k[0]}s {k[1]}"
    print("== ensemble accuracy (%), piece = capture\n" + pd.DataFrame({lab(k): metrics(res[k]) for k in keys}).T.round(1).to_string())
    print("\n== seed-mean accuracy (%)\n" + pd.DataFrame({lab(k): metrics(res[k], False) for k in keys}).T[["LOEO", "K1", "K2", "scnC", "A", "B"]].round(1).to_string())
    print("\n== LOEO by condition group (ensemble %)\n" + pd.DataFrame({lab(k): groups(res[k]) for k in keys}).round(1).to_string())
    base = (60, "std") if (60, "std") in res else None
    print("\n== paired, per minute (share of its pieces right): LOEO / scnC difference (pp) and sign-flip p")
    for k in keys:
        refs = ([base] if base else []) + ([(k[0], "std")] if k[1] != "std" else []) + ([(k[0], "adapt+slide")] if k[1].startswith("adapt+slide+") else [])
        for ref in refs:
            if ref not in res: continue
            if ref is None or ref == k: continue
            d = per_row(res[k]) - per_row(res[ref]); L = ~mc
            print(f"  {lab(k):20s} - {lab(ref):12s}: LOEO {100 * np.nanmean(d[L]):+5.1f} p={C.signflip(np.nan_to_num(d[L]), S.GRP[L]):.3f} | "
                  f"K2 {100 * np.nanmean(d[L & (obj == 1)]):+5.1f} | scnC {100 * np.nanmean(d[mc]):+5.1f} p={C.signflip(np.nan_to_num(d[mc]), seg):.3f}")
