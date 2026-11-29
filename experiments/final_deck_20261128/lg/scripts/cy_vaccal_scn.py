"""Day 1 (scenario C, 10-23), Day 2 (scenario D, 11-23) and the 8-min demo under the robot-vacuum calibration (user 11-27:
시나리오도 이 방식으로 보정하면 day1, day2, demo 각각 어떻게 변하는지). 13F 1 min, all12 nets (env1 + env2, no 실생활룸 data)
from vaccal_demo_nets.pkl: current = f5 nets with w .5 (the deck), new = floor nets with w 0, dual = mean P of the two.
References as the deck (p.49): Day 1 = env3-1's five install empties, Day 2 and the demo = the live install reference.npz
(14:15-14:21). Windows every 5 s on the last 61 s, scored as rtp/seed_score.py (any-part occupancy; KPI#2 = window
overlaps a fan period; segments = windows wholly inside; Day 2 inside 14:21:00-15:45:29; demo = window end in the scene).
Checks: current single seed 3 vs the deck's p_s3 (scn5s_seed_C.csv, day2_seed_replay.csv), mean5 vs p.
Out: data/env2data13/vaccal_scn.{out,pkl}"""
import sys; sys.path.insert(0, "/home/lg_csi/ml_lab/scripts")
import os; os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, pandas as pd
import cy_vaccal_demo as Dm
import cy_scn5s as B
V, S, D2, ts, to_x = Dm.V, Dm.S, Dm.D2, Dm.ts, Dm.to_x
SEED1 = Dm.SEED1

if __name__ == "__main__":
    NETS = pd.read_pickle(Dm.OUT + "_nets.pkl")
    Oc = sorted([o for o in NETS if o["rule"] == "f5"], key=lambda o: o["seed"]); Of = sorted([o for o in NETS if o["rule"] == "floor"], key=lambda o: o["seed"])
    rows = []

    def judge(X, mi, ai):
        out = {}
        for mt, OC, OF in (("single", [Oc[SEED1]], [Of[SEED1]]), ("mean5", Oc, Of)):
            pc = V.ens(OC, X, mi, ai, 0.5); pn = V.ens(OF, X, mi, ai, 0.0); out[mt] = {"current": pc, "new": pn, "dual": (pc + pn) / 2}
        return out

    def add(scn, P, ok_fn, masks):
        for mt, d in P.items():
            for meth, p in d.items():
                ok = ok_fn(p)
                for k, m in masks.items(): rows.append(dict(scn=scn, model=mt, method=meth, col=k, acc=100 * ok[m].mean() if m.any() else np.nan, n=int(m.sum())))

    # ---- Day 1: scenario C, env3-1 install reference ----
    c = B.SCN["C"]; Z = np.load(f"{B.OUT}/scn5s_X_C.npz"); T0, XC = Z["t0"], to_x(Z["X"])
    keys = B.TP.META["ref_keys"]["env3-1"]
    R1 = to_x(np.stack(list(B.run([(f"{B.CAP}/{k[:8]}/{k}.bin", 0.0, 61.0) for k in keys]).values())))
    P1 = judge(XC, *S.stats(R1))
    old = pd.read_csv(f"{B.OUT}/scn5s_seed_C.csv")
    print("Day 1 check: single current vs deck p_s3 max|dP|", float(np.abs(P1["single"]["current"] - old.p_s3.to_numpy()).max()),
          " mean5 vs p", float(np.abs(P1["mean5"]["current"] - old.p.to_numpy()).max()), flush=True)
    H = lambda h, m: h * 3600 + m * 60
    OCC1 = [(H(13, 23), H(14, 8)), (H(14, 21), H(14, 50) + 40), (H(14, 56) + 45, H(16, 1))]; FAN1 = [(H(14, 46), H(16, 1))]
    st = H(13, 23) + 1; a, b = st + T0, st + T0 + 61.0
    ov = lambda iv: np.array([any(x < hi and y > lo for lo, hi in iv) for x, y in zip(a, b)])
    y1, f1 = ov(OCC1), ov(FAN1)
    SEG1 = [("13:23", "14:02", "13:23~14:02 2명"), ("14:02", "14:08", "14:02~14:08 1명 (누움)"), ("14:08", "14:21", "14:08~14:21 빈방"),
            ("14:21", "14:36", "14:21~14:36 1명"), ("14:36", "14:46", "14:36~14:46 2명"), ("14:46", "14:51", "14:46~14:51 2명 + 실링팬"),
            ("14:51", "14:57", "14:51~14:57 빈방 + 실링팬"), ("14:57", "16:01", "14:57~16:01 2명 + 실링팬")]
    hm = lambda s: H(int(s[:2]), int(s[3:]))
    M1 = {"KPI#1": ~f1, "KPI#2": f1, "전체": np.ones(len(a), bool), **{lab: (a >= hm(x)) & (b <= hm(y)) for x, y, lab in SEG1}}
    add("Day 1", P1, lambda p: (p > .5) == y1, M1)

    # ---- Day 2 + demo: 11-23 windows, live install reference ----
    z = np.load(f"{D2}/day2_all_replay2_X.npz"); o = np.argsort(z["t"]); t = z["t"][o]; X = to_x(z["X"][o][:, :13])
    ref = np.load(f"{D2}/day2_install_reference.npz"); rch = [str(c) for c in ref["channels"]]
    P2 = judge(X, *S.stats(to_x(ref["minutes"][:, [rch.index(c) for c in Dm.CH13]])))
    sr = pd.read_csv(f"{D2}/day2_seed_replay.csv").set_index("t").loc[t]
    print("Day 2 check: single current vs deck p_s3 max|dP|", float(np.abs(P2["single"]["current"] - sr.p_s3.to_numpy()).max()),
          " mean5 vs p", float(np.abs(P2["mean5"]["current"] - sr.p.to_numpy()).max()), flush=True)
    a, b = t - 61, t
    ovd = lambda iv: np.array([any(x < ts(hi) and y > ts(lo) for lo, hi in iv) for x, y in zip(a, b)])
    y2, f2 = ovd(Dm.OCC[:3]), ovd([("15:00:00", "15:40:00")]); inD = (a >= ts("14:21:00")) & (b <= ts("15:45:29"))
    SEG2 = [("14:21:00", "14:35:00", "14:21~14:35 1명, 걸어다님"), ("14:35:00", "14:50:00", "14:35~14:50 1명, TV 시청"), ("14:50:00", "15:00:00", "14:50~15:00 빈방"),
            ("15:00:00", "15:15:00", "15:00~15:15 1명 앉음 + 회전 선풍기"), ("15:15:00", "15:27:00", "15:15~15:27 1명 걸음 + 회전 선풍기"),
            ("15:27:00", "15:40:00", "15:27~15:40 빈방 + 회전 선풍기"), ("15:40:00", "15:45:29", "15:40~15:45 1명, TV 시청")]
    M2 = {"KPI#1": inD & ~f2, "KPI#2": inD & f2, "전체": inD, **{lab: (a >= ts(x)) & (b <= ts(y)) for x, y, lab in SEG2}}
    add("Day 2", P2, lambda p: (p > .5) == y2, M2)
    # demo: window end 17:06:00-17:14:00, any part incl. the pre-demo movement before 17:05:20
    dm = (t >= ts("17:06:00")) & (t <= ts("17:14:00")); assert dm.sum() == 97
    yd = ((a < ts("17:11:40")) & (b > ts("17:07:30"))) | (a < ts("17:05:20"))
    SB = [ts(x) for x, _ in Dm.SEG] + [ts("17:14:00") + 1]
    MD = {"전체": dm, **{lab: dm & (b >= SB[i]) & (b < SB[i + 1]) for i, (_, lab) in enumerate(Dm.SEG)}}
    MD["KPI#1"] = dm & (b <= ts("17:10:00")); MD["KPI#2"] = dm & (b > ts("17:10:00"))
    add("demo", P2, lambda p: (p > .5) == yd, MD)

    T = pd.DataFrame(rows); pd.to_pickle(dict(T=T, P1=P1, P2=P2, t=t, T0=T0), f"{D2}/vaccal_scn.pkl")
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
    for scn in ("Day 1", "Day 2", "demo"):
        q = T[T.scn == scn]; cols = list(dict.fromkeys(q.col))
        print(f"\n== {scn}\n" + q.pivot_table(index="col", columns=["model", "method"], values="acc", sort=False).loc[cols].round(1).to_string())
