"""Shorter captures with the Physics tab's channel sets (user 11-14): seq13pw (13) and seq15pwu (15) retrained and judged
on 60 / 30 / 15 s pieces, next to the deployed 17 (tfm17), the same network / training as cy_short_eval (d16 L1 CLS,
balanced BCE, 2/3 crops, 25 epochs, 5 seeds, ensemble P mean > 0.5). Physics log / calibrated channels as
backend/tfm_phys.json. Two reference regimes:
  f5    the physics models' own recipe (benchmark regime B): the room's five frozen install empty captures (here their
        D-second grid pieces), scnC by env3-1's, A and B by env3's; the reference captures are not scored (as the bench)
  all   the deployed Transformer's: every labelled empty capture of the room, a reference row without its own pieces;
        A by env3's, B by its own other empty minutes (cy_short_eval)
Arms: std (as exported, non-overlapping training pieces, 25 epochs) and adapt+slide (FarSense every 1 s, bs window
min(20, 2D/3) s every 2 s; training pieces every 10 / 5 s; epochs 13 / 10). D 60: std only.
Out: data/cy_short_phys_eval.{pkl,out}. cyphy session 2026-11-14."""
import sys; sys.path.insert(0, "/tmp"); sys.path.insert(0, "/home/lg_csi/ml_lab/scripts")
import os; os.environ["OMP_NUM_THREADS"] = "1"
ARG = sys.argv[1:]; sys.argv = ["x"]
import numpy as np, pandas as pd, json
from multiprocessing import Pool
import cy_short_eval as S
LAB = S.LAB; D, y, ds = S.D, S.y, S.ds
META = json.load(open("/home/lg_csi/feitcsi_parser-ml/backend/tfm_phys.json")); PHYS = META["phys_channels"]
REFK = {r: set(v) for r, v in META["ref_keys"].items()}
ISREF = np.array([k in REFK.get(d_, set()) for k, d_ in zip(D.key, ds)])
FSETS = ["tfm17", "seq13pw", "seq15pwu"]; REGIMES = ["f5", "all"]
ARMS = {60: ["std"], 30: ["std", "adapt+slide"], 15: ["std", "adapt+slide"]}
stats = S.stats


class Data:
    def __init__(s, fset, var, Dsec, regime):
        if fset == "tfm17":
            R = pd.read_pickle(f"{LAB}/cy_short_series_{var}_{Dsec}.pkl"); s.ch = list(S.CH); keep = list(range(len(S.CH)))
            logn, caln = S.LOGN, [c for c in S.CH if c not in S.NOCALN]
        else:
            R = pd.read_pickle(f"{LAB}/cy_short_phys_{var}_{Dsec}.pkl"); m = META["models"][fset]; s.ch = m["channels"]
            keep = [PHYS.index(c) for c in s.ch]; logn, caln = m["log_channels"], m["calibrated_channels"]
        R = [r for r in R if "err" not in r]
        logc = [i for i, c in enumerate(s.ch) if c in logn]; s.cal = [i for i, c in enumerate(s.ch) if c in caln]

        def X(r):
            x = np.asarray(r["X"], float)[keep]
            with np.errstate(invalid="ignore"): x[logc] = np.log(np.clip(x[logc], 1e-6, None))
            return x
        tr = [r for r in R if r["part"] == "train"]
        s.row = np.array([S.ROW[r["key"]] for r in tr]); s.off = np.array([r["off"] for r in tr]); s.X = np.stack([X(r) for r in tr])
        s.grid = (s.off % Dsec) == 0
        a = {(int(r["key"][1:]), r["off"]): X(r) for r in R if r["part"] == "A"}; b = {(int(r["key"][1:]), r["off"]): X(r) for r in R if r["part"] == "B"}
        offs = list(range(0, 60, Dsec))
        s.A = np.stack([a[(w, o)] for w in S.WA for o in offs]); s.B = np.stack([b[(w, o)] for w in range(15) for o in offs])
        s.Bw = np.repeat(np.arange(15), len(offs)); s.regime = regime
        K = s.X.shape[1]; s.MED = np.zeros((len(D), K)); s.MAD = np.zeros((len(D), K)); s.RM, s.RMED = {}, {}
        for d_, r in S.Z.REFROOM.items():
            rows = np.flatnonzero(ds == d_)
            if regime == "f5":
                refp = np.flatnonzero(s.grid & ISREF[s.row] & (ds[s.row] == r))
            else:
                refp = np.flatnonzero(s.grid & (ds[s.row] == r) & S.EMP[s.row])
            m_, sd = stats(s.X[refp]); s.MED[rows] = m_; s.MAD[rows] = sd
            if d_ == r:
                s.RM[r], s.RMED[r] = sd, m_
                if regime == "all":
                    pr = s.row[refp]
                    for i in np.unique(pr): s.MED[i], s.MAD[i] = stats(s.X[refp[pr != i]])

    pool = S.Data.pool; calib = S.Data.calib; pieces = S.Data.pieces

    def calA(s, trr, X=None):
        X = s.A if X is None else X; sd = np.exp(0.5 * np.log(s.RM["env3"]) + 0.5 * np.log(s.pool(trr))); n, K = X.shape[:2]
        return s.calib(X, np.broadcast_to(s.RMED["env3"], (n, K)), np.broadcast_to(sd, (n, K)))

    def calB(s, trr):
        if s.regime == "f5": return s.calA(trr, s.B)
        pm = s.pool(trr); out = s.B.copy(); own = np.isin(s.Bw, np.flatnonzero(S.yB == 0))
        for i in range(len(s.B)):
            med, sd = stats(s.B[own & (s.Bw != s.Bw[i])]); sd = np.exp(0.5 * np.log(sd) + 0.5 * np.log(pm))
            out[i:i + 1] = s.calib(s.B[i:i + 1], med[None], sd[None])
        return out


_DATA = {}


def data(Dsec, fset, regime, arm):
    k = (Dsec, fset, regime, "adapt" if arm.startswith("adapt") else "std")
    if k not in _DATA: _DATA[k] = Data(fset, k[3], Dsec, regime)
    return _DATA[k]


def job(a):
    Dsec, fset, regime, arm, oi, seed = a; s = data(Dsec, fset, regime, arm); name, trr = S.OUTER[oi]
    slide = "slide" in arm; ep = S.EP_SLIDE[Dsec] if slide else 25; crop = int(round((Dsec + 1) * 40 / 61)) if Dsec < 60 else 40
    tr = np.flatnonzero(np.isin(ds[s.row], trr) & (True if slide else s.grid))
    te = np.flatnonzero(s.grid & ((ds[s.row] == "scnC") if name == "scnC" else (ds[s.row] == name)) & ~(ISREF[s.row] & (regime == "f5")))
    Ztr = s.pieces(tr, trr, False); f = S.transform(Ztr); net = S.train(f(Ztr), y[s.row[tr]], seed, ep, crop)
    out = {"row": s.row[te], "off": s.off[te], "p": S.pred(net, f(s.pieces(te, trr, True)))}
    if name == "scnC": out["A"] = S.pred(net, f(s.calA(trr))); out["B"] = S.pred(net, f(s.calB(trr)))
    return a, out


def report(R):
    import cy_short_score as SS, cy_proto as C
    F = {}
    for (Dd, fset, regime, arm, oi, sd), o in R: F.setdefault((Dd, fset, regime, arm), []).append(((Dd, arm, oi, sd), o))
    res = {k: SS.order(v)[(k[0], k[3])] for k, v in F.items()}
    keys = [(Dd, fs, rg, arm) for rg in REGIMES for Dd in (60, 30, 15) for arm in ARMS[Dd] for fs in FSETS if (Dd, fs, rg, arm) in res]
    lab = lambda k: f"{k[2]:3s} {k[0]}s {k[1]:8s} {k[3]}"
    pd.set_option("display.width", 340); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 200)
    print("== ensemble accuracy (%), piece = capture\n" + pd.DataFrame({lab(k): SS.metrics(res[k]) for k in keys}).T.round(1).to_string())
    print("\n== seed-mean accuracy (%)\n" + pd.DataFrame({lab(k): SS.metrics(res[k], False) for k in keys}).T[["LOEO", "K1", "K2", "scnC", "A", "B"]].round(1).to_string())
    print("\n== LOEO by condition group (ensemble %)\n" + pd.DataFrame({lab(k): SS.groups(res[k]) for k in keys}).round(1).to_string())
    print("\n== paired per minute: LOEO / K2 / scnC difference (pp), sign-flip p")
    L = ~S.mc
    for k in keys:
        refs = [(60, k[1], k[2], "std")] + ([(k[0], "tfm17", k[2], k[3])] if k[1] != "tfm17" else [])
        for r in refs:
            if r == k or r not in res: continue
            d = SS.per_row(res[k]) - SS.per_row(res[r]); m = L & np.isfinite(d); mc = S.mc & np.isfinite(d)
            print(f"  {lab(k):32s} - {lab(r):32s}: LOEO {100 * d[m].mean():+5.1f} p={C.signflip(d[m], S.GRP[m]):.3f} | "
                  f"K2 {100 * d[m & (S.obj == 1)].mean():+5.1f} | scnC {100 * d[mc].mean():+5.1f} p={C.signflip(d[mc], SS.seg[mc[S.mc]]):.3f}")
    return res


if __name__ == "__main__":
    if ARG and ARG[0] == "score":
        report(pd.read_pickle(f"{LAB}/cy_short_phys_eval.pkl")); sys.exit()
    J = [(Dd, fs, rg, arm, oi, sd) for Dd in (60, 30, 15) for fs in FSETS for rg in REGIMES for arm in ARMS[Dd]
         for oi in range(len(S.OUTER)) for sd in S.SEEDS]
    if ARG: J = [j for j in J if j[0] == int(ARG[0]) and j[4] == 4][:int(ARG[1])]
    print("jobs", len(J), flush=True); R = []
    with Pool(6) as pl:
        for i, r in enumerate(pl.imap_unordered(job, J)):
            R.append(r)
            if (i + 1) % 50 == 0: print(f"{i + 1}/{len(J)}", flush=True)
    if ARG: print([(a, round(float(((o["p"] > .5) == y[o["row"]]).mean()), 3), round(float(((o["A"] > .5) == S.yA).mean()), 3)) for a, o in R]); sys.exit()
    pd.to_pickle(R, f"{LAB}/cy_short_phys_eval.pkl"); report(R)
