"""lg_csi_general 2026-11-05, user: train on env1 + env2, accuracy on natural scenarios A and B.
  A  20261022_172809, 37 windows, operator timeline (labels/41 columns from lgg_scnA_41.csv, laptop item_values)
  B  20261022_183500, 15 windows, operator timeline (18:35-18:40 empty, 18:40-18:46 two people, 18:46-18:49 empty,
     18:49-18:50 back); setup changed after 18:09; no fan. Windows [60w, 60w + 60) s from the first frame (features),
     labelled on the capture-start clock, any part occupied = occupied.
Models trained on env1 + env2 (5 seeds): GRU + 41 z w0.5, HL 16 z w0.5, HL 16 on raw 41 (no calibration), and the
deployed 11F screen model (af8_env1.evaluate, env1+2 + SNR augmentation) for reference.
Calibration (user 11-05), test MAD shrunk 0.5 toward env1/env2's in every case:
  own    the scenario's own labelled empty minutes (no person, no non-human mover); an empty minute is calibrated by
         the others (leave-one-out). A: 3 such minutes, B: 8.
  env3   A only: all of env3's empty minutes (49 on 10/22 04:00-04:56 + 5 on 10/21). B has no separately recorded empties.
Out: data/lgg_scn_ab.{out,pkl}."""
import sys; sys.path.insert(0, "/tmp"); sys.path.insert(0, "/home/lg_csi/ml_lab/scripts"); sys.path.insert(0, "/home/lg_csi/feitcsi_parser-ml")
import os; os.environ["OMP_NUM_THREADS"] = "1"
import json, datetime as dt
from pathlib import Path
import numpy as np, pandas as pd
from multiprocessing import Pool
import lgg_gru_overfit as O
import cy_zgru as G
import cy_znorm as Z
import cy_proto as C
import cy_step2_seq as Q
import cy_step4_pretrain as P4

LAB = "/home/lg_csi/ml_lab"; CAP = "/home/lg_csi/lg_csi_captures/20261022"
KST = dt.timezone(dt.timedelta(hours=9))
TR = ["env1", "env2"]; tr = np.flatnonzero(np.isin(Z.ds, TR)); y = Z.y


def feat41(a):
    stem, w = a
    from backend import classifier
    from backend.tiles import get_index
    p = f"{CAP}/{stem}.bin"; tf = float(get_index(p).times[0])
    r = classifier.item_values(p, tf + 60.0 * w, tf + 60.0 * w + 60)
    return dict(w=w, **{k: float(x) for k, x in r["values"].items() if isinstance(x, (int, float, np.floating, np.integer)) and not isinstance(x, bool)})


def series(stem, ws):
    import cy_ts_extract2 as TS
    TS.SCN = Path(f"{CAP}/{stem}.bin")
    rows = [TS.one((f"C{w}", "scnC")) for w in ws]
    assert not [r for r in rows if "err" in r]
    S = np.stack([r["X"] for r in rows]).astype(float); S[:, Q.LOGC] = np.log(np.clip(S[:, Q.LOGC], 1e-6, None)); return S


def deployed(a):
    stem, w = a
    from backend import af8_env1 as E
    return E.evaluate(f"{CAP}/{stem}.bin", 60.0 * w, 60.0 * w + 60)["p_person"]


def b_labels():
    m = json.load(open(f"{CAP}/20261022_183500_meta.json")); start = float(m["capture_start_utc_epoch"])
    at = lambda s: dt.datetime(2026, 10, 22, *map(int, s.split(":")), tzinfo=KST).timestamp() - start
    tl = [(at(s["from"]), at(s["to"]), s["presence"] == "occupied", s["from"] + "–" + s["to"]) for s in m["presence_timeline"]]
    out = []
    for w in range(15):
        a, b = 60.0 * w, 60.0 * w + 60; ov = [g for g in tl if g[0] < b and a < g[1]]
        out.append(dict(w=w, y=int(any(g[2] for g in ov)), obj=0, seg=ov[0][3] if len(ov) == 1 else "경계"))
    return pd.DataFrame(out)


def z41_own(LVx, pool_rows):
    sm = np.nanmedian(np.array([Z.RMAD[r] for r in TR]), 0)
    out = np.empty_like(LVx)
    for i in range(len(LVx)):
        rows = [j for j in pool_rows if j != i]; c, s = Z.medmad(LVx[rows])
        s = s.copy(); s[~(s > 0)] = sm[~(s > 0)]; s = np.exp(0.5 * np.log(s) + 0.5 * np.log(sm)); s[~(s > 0)] = 1.0
        out[i] = (LVx[i] - c) / s
    return out


def zseq_own(Sx, pool_rows):
    poolm = np.exp(np.median(np.log(np.stack([G.RM[r] for r in TR])), 0))
    def cal(i, rows):
        med, s = G.stats(Sx[rows]); s = np.exp(0.5 * np.log(s) + 0.5 * np.log(poolm))
        o = Sx[i].copy(); o[G.CAL] = (Sx[i][G.CAL] - med[G.CAL, None]) / s[G.CAL, None]; return o
    return np.stack([cal(i, [j for j in pool_rows if j != i] if i in pool_rows else pool_rows) for i in range(len(Sx))])


def job(arg):
    model, seed, TE41, TESQ = arg
    Ftr = Z.feats(tr, "z", TR)
    if model == "HL 16 z":
        return arg[:2], C.mlp16(seed)(Ftr, y[tr], TE41)
    if model == "HL 16 raw":
        return arg[:2], C.mlp16(seed)(Z.LV[tr], y[tr], TE41)
    xf, tf = C.prep(Ftr, TE41)
    Ztr = G.calib(tr, TR, False); f = P4.transform(Ztr)
    return arg[:2], P4.finetune(f(Ztr), xf, y[tr], f(TESQ), tf, seed, None)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    A = O.A_.copy(); B = b_labels()
    with Pool(8) as pl:
        FB = pd.DataFrame(pl.map(feat41, [("20261022_183500", w) for w in range(15)])).sort_values("w").reset_index(drop=True)
        dA = pl.map(deployed, [("20261022_172809", w) for w in A.w]); dB = pl.map(deployed, [("20261022_183500", w) for w in range(15)])
    B = B.merge(FB, on="w")
    SA, SB = series("20261022_172809", A.w.tolist()), series("20261022_183500", range(15))
    LA, LB = O.logit41(A), O.logit41(B)
    ownA = np.flatnonzero((A.y == 0) & (A.obj == 0)).tolist(); ownB = np.flatnonzero((B.y == 0) & (B.obj == 0)).tolist()
    print("own empties: A", [A.w[i] for i in ownA], "B", [B.w[i] for i in ownB], flush=True)
    sets = {"A own": (z41_own(LA, ownA), zseq_own(SA, ownA), LA),
            "A env3": (O.z41(LA, "env3", TR, True), O.zseq(SA, "env3", TR, True), LA),
            "B own": (z41_own(LB, ownB), zseq_own(SB, ownB), LB)}
    jobs = []
    for nm, (z41, zs, raw) in sets.items():
        for s in range(5):
            jobs += [(("GRU + 41 z", s, nm), s, z41, zs), (("HL 16 z", s, nm), s, z41, None), (("HL 16 raw", s, nm), s, raw, None)]
    with Pool(8) as pl:
        R = pl.map(job, [(m[0], s, a, b) for (m, s, a, b) in jobs], chunksize=1)
    P = {}
    for (key, s, a, b), ((model, sd), p) in zip(jobs, R):
        P.setdefault((key[0], key[2]), []).append(p)
    pd.to_pickle(dict(P=P, A=A, B=B, dA=dA, dB=dB), f"{LAB}/data/lgg_scn_ab.pkl")

    def summ(ps, lab, mask=None):
        yy = lab.y.to_numpy(); oo = lab.obj.to_numpy(); m = np.ones(len(yy), bool) if mask is None else mask
        rs = []
        for p in ps:
            ok = (np.asarray(p) > 0.5) == yy
            rs.append({"all": ok[m].mean(), "occupied": ok[m & (yy == 1)].mean(), "empty": ok[m & (yy == 0)].mean(),
                       "K1": ok[m & (oo == 0)].mean(), "K2": ok[m & (oo == 1)].mean() if (m & (oo == 1)).any() else np.nan,
                       "n": m.sum()})
        return pd.DataFrame(rs).mean() * [100, 100, 100, 100, 100, 1]
    rows = {}
    for nm, lab in (("A", A), ("B", B)):
        rows[f"{nm} | deployed 11F (no calibration)"] = summ([dA if nm == "A" else dB], lab)
        rows[f"{nm} | HL 16 raw (no calibration)"] = summ(P[("HL 16 raw", nm + " own")], lab)
        for cal in (("own", "env3") if nm == "A" else ("own",)):
            for model in ("GRU + 41 z", "HL 16 z"):
                rows[f"{nm} | {model} | cal {cal}"] = summ(P[(model, f"{nm} {cal}")], lab)
    print(pd.DataFrame(rows).T.round(1).to_string())
    print("\n== per segment (seed-mean correct / n)")
    for nm, lab in (("A", A), ("B", B)):
        cases = [("deployed 11F", [dA if nm == "A" else dB]), ("HL 16 raw", P[("HL 16 raw", nm + " own")])]
        for cal in (("own", "env3") if nm == "A" else ("own",)):
            cases += [(f"{m} cal {cal}", P[(m, f"{nm} {cal}")]) for m in ("GRU + 41 z", "HL 16 z")]
        seg = lab.seg.to_numpy()
        for name, ps in cases:
            ok = np.array([(np.asarray(p) > 0.5) == lab.y.to_numpy() for p in ps])
            print(nm, name, {s_: f"{ok[:, seg == s_].sum(1).mean():.1f}/{(seg == s_).sum()}" for s_ in pd.unique(seg)})
    print("\nB labels", B[["w", "y", "seg"]].to_dict("records"))
