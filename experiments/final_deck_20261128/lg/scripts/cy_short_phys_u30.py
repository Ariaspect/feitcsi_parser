"""30 s seq15pwu with a defined pk_u / bs_u (user 11-16 board check). In 30 s pieces the swing period T is > 15 s in
97.6 % of pieces, so the piece holds < 2 swing cycles and g - sync_average(g, T) is ~0: pk_u / bs_u are then round-off
(bs_u ~ -60, or -inf on the fast path; the board / fast path does not reproduce them). Two definitions for T > D / 2,
retrained exactly as cy_short_phys_eval (f5, std, 25 epochs, 5 seeds):
  nan    pk_u, bs_u missing
  plain  pk_u = pk_w, bs_u = bs_w (the w = 0 convention of the swing removal)
Out: data/cy_short_phys_u30.{pkl,out}. cyphy session 2026-11-16."""
import sys; sys.path.insert(0, "/tmp"); sys.path.insert(0, "/home/lg_csi/ml_lab/scripts")
import os; os.environ["OMP_NUM_THREADS"] = "1"
ARG = sys.argv[1:]; sys.argv = ["x"]
import numpy as np, pandas as pd
from multiprocessing import Pool
import cy_short_phys_eval as P, cy_short_eval as S, cy_short_score as SS, cy_proto as C, cy_calib41_seg as SG
CH = P.PHYS; IU = [CH.index("pk_u"), CH.index("bs_u")]; IW = [CH.index("pk_w"), CH.index("bs_w")]
_rp = pd.read_pickle; MODE = [None]


def rp(path, *a, **k):
    R = _rp(path, *a, **k)
    if MODE[0] and str(path).endswith("cy_short_phys_std_30.pkl"):
        out = []
        for r in R:
            if "err" in r or not r["T"] > 15.0: out.append(r); continue
            X = np.array(r["X"], float)
            X[IU] = np.nan if MODE[0] == "nan" else X[IW]
            out.append(dict(r, X=X))
        return out
    return R


pd.read_pickle = rp
P.pd.read_pickle = rp


def job(a):
    mode, oi, sd = a; MODE[0] = mode; _, o = P.job((30, "seq15pwu", "f5", "std", oi, sd)); return a, o


if __name__ == "__main__":
    if not (ARG and ARG[0] == "score"):
        J = [(m, oi, sd) for m in ("nan", "plain") for oi in range(len(S.OUTER)) for sd in S.SEEDS]
        print("jobs", len(J), flush=True); R = []
        with Pool(6, maxtasksperchild=5) as pl:
            for i, r in enumerate(pl.imap_unordered(job, J)):
                R.append(r)
                if (i + 1) % 10 == 0: print(f"{i + 1}/{len(J)}", flush=True)
        _rp.__call__  # noqa
        pd.to_pickle(R, f"{S.LAB}/cy_short_phys_u30.pkl")
    R = _rp(f"{S.LAB}/cy_short_phys_u30.pkl"); R0 = _rp(f"{S.LAB}/cy_short_phys_eval.pkl")
    res = {}
    for (m, oi, sd), o in R: res.setdefault(m, []).append(((30, "std", oi, sd), o))
    for (Dd, fs, rg, arm, oi, sd), o in R0:
        if Dd == 30 and rg == "f5" and arm == "std" and fs in ("seq13pw", "seq15pwu"): res.setdefault(fs + " (as run)", []).append(((30, "std", oi, sd), o))
    res = {k: SS.order(v)[(30, "std")] for k, v in res.items()}
    y, ds, mc = S.y, S.ds, S.mc
    def miss(c):
        row = c["row"]; Pm = c["P"].mean(0); L = ds[row] != "scnC"; yy = y[row]; n = c["PA"].shape[1] // len(S.WA)
        r = {"LOEO miss": 100 * (Pm[L & (yy == 1)] <= .5).mean(), "LOEO FA": 100 * (Pm[L & (yy == 0)] > .5).mean(),
             "scnC miss": 100 * (Pm[~L & (yy == 1)] <= .5).mean(), "scnC FA": 100 * (Pm[~L & (yy == 0)] > .5).mean()}
        for part, yv in (("A", S.yA), ("B", S.yB)):
            PP = c["P" + part].mean(0); yr = np.repeat(yv, n); r[f"{part} miss"] = 100 * (PP[yr == 1] <= .5).mean(); r[f"{part} FA"] = 100 * (PP[yr == 0] > .5).mean()
        return r
    keys = ["seq13pw (as run)", "seq15pwu (as run)", "nan", "plain"]
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40)
    print("== ensemble accuracy (%)\n" + pd.DataFrame({k: SS.metrics(res[k]) for k in keys}).T.round(1).to_string())
    print("\n== seed-mean\n" + pd.DataFrame({k: SS.metrics(res[k], False) for k in keys}).T[["LOEO", "K1", "K2", "scnC", "A", "B"]].round(1).to_string())
    print("\n== miss / FA (%)\n" + pd.DataFrame({k: miss(res[k]) for k in keys}).T.round(1).to_string())
    print("\n== paired per minute (pp), sign-flip p")
    for a, b in [("nan", "seq15pwu (as run)"), ("plain", "seq15pwu (as run)"), ("nan", "seq13pw (as run)"), ("plain", "seq13pw (as run)")]:
        d = SS.per_row(res[a]) - SS.per_row(res[b]); m = ~mc & np.isfinite(d); mcm = mc & np.isfinite(d)
        print(f"  {a:6s} - {b:18s}: LOEO {100 * d[m].mean():+5.1f} p={C.signflip(d[m], S.GRP[m]):.3f} | K2 {100 * d[m & (S.obj == 1)].mean():+5.1f} | scnC {100 * d[mcm].mean():+5.1f} p={C.signflip(d[mcm], SS.seg[mcm[mc]]):.3f}")
