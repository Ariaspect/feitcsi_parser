"""env2 accuracy with the 110 later env2 captures added as test rows (user 11-16): 10/30 small move + still,
11/02 static / rotating fan + still, 11/04 and 11/05 rotating fan + small / still (gt_tables.csv rows, all occupied;
fan conditions = KPI#2). 13F / 15F, 60 / 30 s, f5 reference (env2's five install empties), std arm, env2 LOEO fold
(train env1 + env3 + env3-1), 5 seeds, ensemble. The new captures' series come from tfm_phys_fast (user rule 11-15)
with the cy_short_phys_extract "std" settings; 30 s 15F pk_u / bs_u missing when T > 15 s (cy_short_phys_u30 "nan").
The env2 fold is retrained with the same seeds; the old env2 rows must reproduce cy_short_phys_eval.
Out: data/cy_env2_extra.{pkl,out}. cyphy session 2026-11-16."""
import sys; sys.path.insert(0, "/tmp"); sys.path.insert(0, "/home/lg_csi/ml_lab/scripts"); sys.path.insert(0, "/home/lg_csi/feitcsi_parser-ml")
import os, warnings; os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"; ARG = sys.argv[1:]; sys.argv = ["x"]
import numpy as np, pandas as pd
from pathlib import Path
from multiprocessing import Pool
import cy_short_phys_u30 as U
P, S = U.P, U.S
LAB = S.LAB; CAP = "/home/lg_csi/lg_csi_captures"; DAYS = ("20261030_", "20261102_", "20261104_", "20261105_")
GT = pd.read_csv("/home/lg_csi/feitcsi_parser-ml/data/gt_tables.csv")
NEW = GT[GT.stem.str.startswith(DAYS) & (GT.env == "env2")].reset_index(drop=True)
assert len(NEW) == 110 and (NEW.y == 1).all(), (len(NEW), NEW.y.value_counts())
NEW["obj"] = NEW.cond.str.contains("fan").astype(int)
CH = P.PHYS; IU = [CH.index("pk_u"), CH.index("bs_u")]


def extract(a):
    stem, Dd, off = a
    import cy_short_phys_extract as X
    from backend import tfm_phys_fast as TF, mtk
    X.patch(Dd, "std"); TF.N = Dd + 1
    p = Path(f"{CAP}/{stem[:8]}/{stem}.bin"); t1 = 61.0 if Dd == 60 else off + Dd
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); s = TF.series(p, float(off), t1, mtk.MTKIndex(p))
    return dict(stem=stem, D=Dd, off=off, X=np.array([s["S"][c] for c in CH], np.float32), T=s["T"])


def model_x(rows, fs, Dd):
    m = P.META["models"][fs]; keep = [CH.index(c) for c in m["channels"]]; logc = [i for i, c in enumerate(m["channels"]) if c in m["log_channels"]]
    out = []
    for r in rows:
        x = np.asarray(r["X"], float).copy()
        if Dd == 30 and fs == "seq15pwu" and r["T"] > 15.0: x[IU] = np.nan
        x = x[keep]
        with np.errstate(invalid="ignore"): x[logc] = np.log(np.clip(x[logc], 1e-6, None))
        out.append(x)
    return np.stack(out)


def job(a):
    Dd, fs, sd, rows = a
    U.MODE[0] = "nan" if (Dd == 30 and fs == "seq15pwu") else None
    s = P.data(Dd, fs, "f5", "std"); name, trr = S.OUTER[1]; assert name == "env2"
    crop = int(round((Dd + 1) * 40 / 61)) if Dd < 60 else 40
    tr = np.flatnonzero(np.isin(S.ds[s.row], trr) & s.grid)
    te = np.flatnonzero(s.grid & (S.ds[s.row] == "env2") & ~P.ISREF[s.row])
    Ztr = s.pieces(tr, trr, False); f = S.transform(Ztr); net = S.train(f(Ztr), S.y[s.row[tr]], sd, 25, crop)
    p_old = S.pred(net, f(s.pieces(te, trr, True)))
    e2 = s.row[te[0]]; med = s.MED[e2]; sdv = np.exp(0.5 * np.log(s.MAD[e2]) + 0.5 * np.log(s.pool(trr)))
    Xn = model_x(rows, fs, Dd); n, K = Xn.shape[:2]
    Zn = s.calib(Xn, np.broadcast_to(med, (n, K)), np.broadcast_to(sdv, (n, K)))
    return (Dd, fs, sd), dict(row=s.row[te], off=s.off[te], p=p_old, p_new=S.pred(net, f(Zn)))


def report(R, SER):
    R0 = pd.read_pickle(f"{LAB}/cy_short_phys_eval.pkl"); U30 = pd.read_pickle(f"{LAB}/cy_short_phys_u30.pkl")
    old = {(Dd, fs, sd): o for (Dd, fs, rg, arm, oi, sd), o in R0 if rg == "f5" and arm == "std" and oi == 1}
    old.update({(30, "seq15pwu", sd): o for (m, oi, sd), o in U30 if m == "nan" and oi == 1})
    cg = S.Z.CG; out = {}; cond = {}
    for Dd in (60, 30):
        for fs in ("seq13pw", "seq15pwu"):
            rr = [R[(Dd, fs, sd)] for sd in S.SEEDS]
            rep = max(float(np.abs(r["p"] - old[(Dd, fs, sd)]["p"]).max()) for r, sd in zip(rr, S.SEEDS) if len(r["p"]) == len(old[(Dd, fs, sd)]["p"]))
            row = rr[0]["row"]; Po = np.mean([r["p"] for r in rr], 0); Pn = np.mean([r["p_new"] for r in rr], 0)
            meta = pd.DataFrame(SER[Dd]).merge(NEW[["stem", "cond", "obj"]], on="stem")
            ok_o = (Po > .5) == S.y[row]; ob_o = S.obj[row]; ok_n = Pn > .5; ob_n = meta.obj.to_numpy()
            ok = np.r_[ok_o, ok_n]; ob = np.r_[ob_o, ob_n]
            k = f"{'1분' if Dd == 60 else '30초'} {'13F' if fs == 'seq13pw' else '15F'}"
            out[k] = {"기존 KPI1": 100 * ok_o[ob_o == 0].mean(), "기존 KPI2": 100 * ok_o[ob_o == 1].mean(), "기존 Overall": 100 * ok_o.mean(),
                      "추가후 KPI1": 100 * ok[ob == 0].mean(), "추가후 KPI2": 100 * ok[ob == 1].mean(), "추가후 Overall": 100 * ok.mean(),
                      "추가분만": 100 * ok_n.mean(), "old rows max|dP| vs eval": rep}
            cond[k] = pd.Series(ok_n).groupby(meta.cond.to_numpy()).mean() * 100
    pd.set_option("display.width", 250)
    print("== env2 accuracy (%), ensemble\n" + pd.DataFrame(out).T.round(3).to_string())
    print("\n== added captures by condition (%)\n" + pd.DataFrame(cond).round(1).to_string())


if __name__ == "__main__":
    pk = f"{LAB}/cy_env2_extra_series.pkl"
    if os.path.exists(pk): SER = pd.read_pickle(pk)
    else:
        J = [(s_, 60, 0) for s_ in NEW.stem] + [(s_, 30, o) for s_ in NEW.stem for o in (0, 30)]
        with Pool(6) as pl: L = pl.map(extract, J)
        SER = {Dd: [r for r in L if r["D"] == Dd] for Dd in (60, 30)}; pd.to_pickle(SER, pk); print("extracted", len(L), flush=True)
    J = [(Dd, fs, sd, SER[Dd]) for Dd in (60, 30) for fs in ("seq13pw", "seq15pwu") for sd in S.SEEDS]
    with Pool(6, maxtasksperchild=5) as pl: R = dict(pl.map(job, J))
    pd.to_pickle(R, f"{LAB}/cy_env2_extra.pkl"); report(R, SER)
