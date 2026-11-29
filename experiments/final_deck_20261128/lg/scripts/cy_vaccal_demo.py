"""8-min demo (11-23, deck p.36) under the robot-vacuum calibration (user 11-27: 8분 데모의 경우 정확도는?).
Models: 13F seq13pw trained on env1 + env2 (all12, 892 min; no 실생활룸 data), current training (f5: install empties) and the
new training (floor: per channel the quietest 10 % of each training room's minutes, install minutes out), 5 seeds each.
Deployed room, label-free: candidate pool = the 11-23 recordings before the demo (14:22-16:57, install 14:15-14:21 not in
the cache), non-overlapping 61-s windows 65 s apart from the window cache all_replay2_X.npz (lg copy day2_all_replay2_X).
Demo = the 97 windows ending 17:06:00-17:14:00 every 5 s; GT = a person anywhere in [t-61, t] (17:07:30-17:11:40, or the
window starts before 17:05:20) -- seed_score.py's rule, deck 95.9 reproduced from day2_demo_replay_s3.csv.
Methods: deck (deck nets, install reference.npz), retrained current nets + install (check), current nets + low-P5 from the
pool (w .5), new: floor nets + mb from the pool (w 0), dual = mean P of current low-P5 and new.
Out: data/env2data13/vaccal_demo.{pkl,out}"""
import sys; sys.path.insert(0, "/home/lg_csi/ml_lab/scripts"); sys.path.insert(0, "/home/lg_csi/feitcsi_parser-ml")
import os; os.environ["OMP_NUM_THREADS"] = "1"; sys.argv = ["x"]
import time, calendar
import numpy as np, pandas as pd
from multiprocessing import Pool
import cy_vaccal as V
TD, FP, C, L, S, P, A12 = V.TD, V.FP, V.C, V.L, V.S, V.P, V.A12
DD = 60; SEED1 = V.SINGLE[60]; RS = ("env1", "env2"); D2 = V.E2.OUT; OUT = f"{D2}/vaccal_demo"
META = P.META["models"]["seq13pw"]; CH13 = list(META["channels"]); LOGC = [i for i, c in enumerate(CH13) if c in META["log_channels"]]
assert CH13 == ['s025', 's2', 'lgrow', 'g15_res', 'sT', 'u_g15v', 'pk_w', 'bs_w', 'rpm', 'bs_f', 'plf_res', 'plf_g', 'swing_ab']
KST = 9 * 3600                                     # lg has no zoneinfo: KST by hand
ts = lambda s: calendar.timegm(time.strptime("2026-11-23 " + s, "%Y-%m-%d %H:%M:%S")) - KST
hm = lambda t: time.strftime("%H:%M:%S", time.gmtime(t + KST))
ENTER, EXIT, PRE = ts("17:07:30"), ts("17:11:40"), ts("17:05:20")
SEG = [("17:06:00", "0:00~1:30 빈방"), ("17:07:30", "1:30~2:30 걸어다님"), ("17:08:30", "2:30~4:00 앉아 있기"),
       ("17:10:00", "4:00~5:30 사람+선풍기"), ("17:11:30", "5:30~5:40 퇴실"), ("17:11:40", "5:40~8:00 빈방+선풍기")]
OCC = [("14:21:00", "14:50:00"), ("15:00:00", "15:27:00"), ("15:40:00", "15:45:29"), ("15:55:00", "16:00:10"), ("16:36:00", "16:41:10"), ("16:44:00", "16:49:10")]
FAN = [("15:00:00", "15:40:00", "rot fan"), ("16:44:00", "16:49:10", "ceiling fan"), ("16:52:00", "16:57:10", "ceiling fan")]


def to_x(X13):
    x = np.asarray(X13, float).copy()
    with np.errstate(invalid="ignore"): x[:, LOGC] = np.log(np.clip(x[:, LOGC], 1e-6, None))
    return x


def state(t):
    ov = lambda a, b: t - 61 < ts(b) and t > ts(a)
    return ("person" if any(ov(a, b) for a, b in OCC) else "empty") + "".join(f" + {k}" for a, b, k in FAN if ov(a, b))


if __name__ == "__main__":
    GT = L.GT; G1 = GT[(GT.env == "env1") & ~GT.stem.isin(set(S.D.key))]
    with Pool(6) as pl: L1 = pl.map(A12.series, list(zip(G1.stem, G1.y)))
    s = P.data(DD, V.FS, "f5", "std"); CA = {r: TD.cands(s, DD, r, L1) for r in RS}
    fl = {r: V.floor_stats(*CA[r], [k for k in dict.fromkeys(CA[r][1]) if k not in set(C.REF[r])]) for r in RS}
    f5 = TD.f5refs(s, list(RS))
    J = [(DD, "f5", RS, sd, L1, f5) for sd in S.SEEDS] + [(DD, "floor", RS, sd, L1, fl) for sd in S.SEEDS]
    if os.path.exists(OUT + "_nets.pkl"): NETS = pd.read_pickle(OUT + "_nets.pkl")
    else:
        with Pool(5, maxtasksperchild=1) as pl: NETS = list(pl.imap_unordered(V.train_job, J))
        pd.to_pickle(NETS, OUT + "_nets.pkl")
    Oc = sorted([o for o in NETS if o["rule"] == "f5"], key=lambda o: o["seed"]); Of = sorted([o for o in NETS if o["rule"] == "floor"], key=lambda o: o["seed"])
    print("train n", Oc[0]["n"], Of[0]["n"])

    z = np.load(f"{D2}/day2_all_replay2_X.npz"); o = np.argsort(z["t"]); t = z["t"][o]; X = to_x(z["X"][o][:, :13])
    demo = (t >= ts("17:06:00")) & (t <= ts("17:14:00")); assert demo.sum() == 97; td = t[demo]
    pre = np.flatnonzero(t < ts("17:05:00")); spans = np.split(pre, np.flatnonzero(np.diff(t[pre]) > 5.5) + 1)
    pool = np.concatenate([sp[::13] for sp in spans])          # 65 s apart: non-overlapping 61-s windows, as reference.npz
    print("pool spans", [(hm(t[sp[0]]), hm(t[sp[-1]])) for sp in spans], "pool windows", len(pool))
    Xa = np.concatenate([X[pool], X[demo]]); keep = [f"p{int(v)}" for v in t[pool]]; dst = [f"d{int(v)}" for v in td]
    st = np.array(keep + dst); dm = np.isin(st, dst)
    g = np.array([((v - 61 < EXIT) and (v > ENTER)) or (v - 61 < PRE) for v in td])
    sb = [ts(a) for a, _ in SEG]; seg = np.array([SEG[np.searchsorted(sb, v, side="right") - 1][1] for v in td])
    ref = np.load(f"{D2}/day2_install_reference.npz"); rch = [str(c) for c in ref["channels"]]
    mi, ai = S.stats(to_x(ref["minutes"][:, [rch.index(c) for c in CH13]]))
    dk = pd.read_csv(f"{D2}/day2_demo_replay_s3.csv"); dk = dk[(dk.t >= ts("17:06:00")) & (dk.t <= ts("17:14:00"))]; assert np.allclose(dk.t, td)
    mb = FP.pick(Xa, st, "motion+breath", set(keep))
    print("pool states", pd.Series([state(v) for v in t[pool]]).value_counts().to_dict())
    print("mb picks (new):", [(hm(int(k[1:])), state(int(k[1:]))) for k in mb])
    rows, picks = [], {"mb": mb}
    for mt, OF, OC, pdk in (("single", [Of[SEED1]], [Oc[SEED1]], dk.p13.to_numpy()), ("mean5", Of, Oc, dk.p13_mean5.to_numpy())):
        p_inst = V.ens(OC, X[demo], mi, ai, 0.5)
        lp = V.lowp_pick(OC, Xa, st, keep)[0]; picks[f"lowP {mt}"] = lp
        print(f"{mt}: retrained current + install vs deck nets, max |dP| {np.abs(p_inst - pdk).max():.4f}, flips {int(((p_inst > .5) != (pdk > .5)).sum())}")
        print(f"{mt} lowP picks (current):", [(hm(int(k[1:])), state(int(k[1:]))) for k in lp])
        p_low = V.judge_pick(OC, Xa, st, lp, 0.5)[dm]; p_new = V.judge_pick(OF, Xa, st, mb, 0.0)[dm]
        M = {"deck: install 5 min (deck nets)": pdk, "current nets + install 5 min": p_inst, "current: low-P5 from the pool": p_low,
             "new: floor training + mb, w0": p_new, "dual: current low-P5 + new": (p_low + p_new) / 2, "dual: install current + new": (p_inst + p_new) / 2}
        for name, p in M.items():
            ok = (p > .5) == g
            rows += [dict(model=mt, method=name, seg=k, acc=100 * ok[seg == k].mean()) for _, k in SEG] + [dict(model=mt, method=name, seg="전체", acc=100 * ok.mean())]
            rows[-1]["p"] = p
    T = pd.DataFrame(rows); pd.to_pickle(dict(T=T, NETS=NETS, picks=picks, t_demo=td, g=g), OUT + ".pkl")
    pd.set_option("display.width", 250)
    print(T.pivot_table(index=["model", "method"], columns="seg", values="acc", sort=False)[[k for _, k in SEG] + ["전체"]].round(1).to_string())
