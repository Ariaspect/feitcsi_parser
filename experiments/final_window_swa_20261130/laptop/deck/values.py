"""(11-30 copy for the pipeline comparison: D and WIN set by the caller, D windows WIN s long, no 800-row assert --
the rate filter drops two env2 minutes.)
Every deck quantity from the verdict files (cropmin/*.csv, lg cy_deck_cropmin.py) for a P column: p_base (the final
deck's verdict, must reproduce the final deck) or p_cmin (min over four 40-s crops). Scoring rules as rtp/seed_score.py
and newcal/bylabel_newcal.py (any-part occupancy; segments = windows wholly inside; hard runs by window-end minute;
demo by window end; pooled condition table = env rows + Day 1 / Day 2 windows at 1/12 minute each)."""
import calendar, decimal, os, time
import numpy as np, pandas as pd
WIN = 61
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "lg", "results", "final60")   # print_values.py sets it too
H = lambda x: str(decimal.Decimal(repr(round(float(x), 6))).quantize(decimal.Decimal("0.1"), rounding=decimal.ROUND_HALF_UP))
P = lambda v: "100%" if H(v) == "100.0" else H(v) + "%"
Q = lambda v: "100" if H(v) == "100.0" else H(v)
T = lambda h, m, s=0: h * 3600 + m * 60 + s
ts = lambda s: calendar.timegm(time.strptime("2026-11-23 " + s, "%Y-%m-%d %H:%M:%S")) - 9 * 3600      # KST
CFG = {"A": dict(start=T(17, 28, 9), occ=[(T(17, 30), T(17, 40)), (T(17, 43), T(17, 50)), (T(17, 53), T(18, 0))], fan=[(T(17, 43), T(18, 6))], lo=None),
       "B": dict(start=T(18, 35), occ=[(T(18, 40), T(18, 46)), (T(18, 49), T(18, 51))], fan=[], lo=T(18, 40)),
       "C": dict(start=T(13, 23, 1), occ=[(T(13, 23), T(14, 8)), (T(14, 21), T(14, 50, 40)), (T(14, 56, 45), T(16, 1))], fan=[(T(14, 46), T(16, 1))], lo=None)}
DOCC = [("14:21:00", "14:50:00"), ("15:00:00", "15:27:00"), ("15:40:00", "15:45:29")]; DFAN = [("15:00:00", "15:40:00")]
SEG = {"A": [("17:28", "17:30"), ("17:40", "17:43"), ("17:50", "17:53")], "B": [("18:40", "18:46"), ("18:46", "18:49")],
       "C": [("13:23", "14:02"), ("14:02", "14:08"), ("14:08", "14:21"), ("14:21", "14:36"), ("14:36", "14:46"), ("14:46", "14:51"), ("14:51", "14:57"), ("14:57", "16:01")]}
DSEG = [("14:21:00", "14:35:00"), ("14:35:00", "14:50:00"), ("14:50:00", "15:00:00"), ("15:00:00", "15:15:00"), ("15:15:00", "15:27:00"), ("15:27:00", "15:40:00"), ("15:40:00", "15:45:29")]
HARD = [("lying_ceiling", "15:55:00", 1), ("lying_side", "16:36:00", 1), ("ceilfan_still", "16:44:00", 1), ("ceilfan_empty", "16:52:00", 0)]
DEMO = [("17:06:00", "17:07:30"), ("17:07:30", "17:08:30"), ("17:08:30", "17:10:00"), ("17:10:00", "17:11:30"), ("17:11:30", "17:11:40"), ("17:11:40", None)]
NAME = {"empty": "빈방", "Empty": "빈방", "large move": "큰 움직임", "Big mov": "큰 움직임", "small move": "작은 움직임", "Small mov": "작은 움직임",
        "still": "정적 재실", "Static occupancy": "정적 재실", "vacuum": "로봇청소기 (빈방)", "Robot (empty)": "로봇청소기 (빈방)",
        "vacuum + still": "로봇청소기 + 사람", "Robot + static occ / small mov": "로봇청소기 + 사람",
        "static fan": "고정 선풍기 (빈방)", "Fan still (empty)": "고정 선풍기 (빈방)", "static fan + still": "고정 선풍기 + 정적 재실",
        "Fan still + static occ": "고정 선풍기 + 정적 재실", "static fan + small": "고정 선풍기 + 작은 움직임", "Fan still + small mov": "고정 선풍기 + 작은 움직임",
        "rot fan": "회전 선풍기 (빈방)", "Fan rot (empty)": "회전 선풍기 (빈방)", "rot fan + still": "회전 선풍기 + 정적 재실",
        "Fan rot + static occ": "회전 선풍기 + 정적 재실", "rot fan + small": "회전 선풍기 + 작은 움직임", "Fan rot + small mov": "회전 선풍기 + 작은 움직임"}
K1 = ["빈방", "큰 움직임", "작은 움직임", "정적 재실"]
K2 = ["로봇청소기 (빈방)", "로봇청소기 + 사람", "고정 선풍기 (빈방)", "고정 선풍기 + 정적 재실", "고정 선풍기 + 작은 움직임", "회전 선풍기 (빈방)", "회전 선풍기 + 정적 재실", "회전 선풍기 + 작은 움직임"]
ov = lambda a, b, iv: np.array([any(x < hi and y > lo for lo, hi in iv) for x, y in zip(a, b)]) if iv else np.zeros(len(a), bool)
rate = lambda ok, m: 100 * ok[m].mean() if m.any() else np.nan


def compute(col):
    V = {}
    L = pd.read_csv(f"{D}/loeo_rows.csv"); L = L[L.room != "env3-1"].reset_index(drop=True); L["lab"] = L.cond.map(NAME); assert L.lab.notna().all()
    L["ok"] = (L[col] > .5) == (L.y == 1)
    for rm, g in list(L.groupby("room")) + [("all", L)]:
        V[("env", rm)] = (100 * g[g.obj == 0].ok.mean(), 100 * g[g.obj == 1].ok.mean(), 100 * g.ok.mean())
        V[("n", rm)] = (int(g[g.obj == 0].ok.sum()), int((g.obj == 0).sum()), int(g[g.obj == 1].ok.sum()), int((g.obj == 1).sum()), int(g.ok.sum()), len(g))
        if rm != "all":
            for lab, h in g.groupby("lab"): V[("cond", rm, lab)] = 100 * h.ok.mean(); V[("condn", rm, lab)] = (int(h.ok.sum()), len(h))
    alls = [float(H(V[("env", r)][2])) for r in ("env1", "env2", "env3")]; V["spread"] = max(alls) - min(alls); V["range"] = (min(alls), max(alls))
    W = {}
    for nm in "ABC":
        d = pd.read_csv(f"{D}/scn_{nm}.csv"); c = CFG[nm]; a = c["start"] + d.t0.to_numpy(); b = c["start"] + d.t1.to_numpy(); p = d[col].to_numpy()
        occ, fan = ov(a, b, c["occ"]), ov(a, b, c["fan"]); ok = (p > .5) == occ; m = a >= c["lo"] if c["lo"] else np.ones(len(a), bool)
        hm = lambda s: T(int(s[:2]), int(s[3:]))
        V[("scn", nm)] = dict(k1=rate(ok, m & ~fan), k2=rate(ok, m & fan), all=rate(ok, m), segs=[rate(ok, m & (a >= hm(x)) & (b <= hm(y))) for x, y in SEG[nm]],
                              nseg=[int((m & (a >= hm(x)) & (b <= hm(y))).sum()) for x, y in SEG[nm]], n=int(m.sum()))
        W[nm] = (a[m], b[m], occ[m], fan[m], ok[m])
    r = pd.read_csv(f"{D}/scn_D.csv"); t = r.t.to_numpy(); p = r[col].to_numpy(); a, b = t - WIN, t
    occ = ov(a, b, [(ts(x), ts(y)) for x, y in DOCC]); fan = ov(a, b, [(ts(x), ts(y)) for x, y in DFAN]); ok = (p > .5) == occ
    inD = (a >= ts("14:21:00")) & (b <= ts("15:45:29"))
    V[("scn", "D")] = dict(k1=rate(ok, inD & ~fan), k2=rate(ok, inD & fan), all=rate(ok, inD), segs=[rate(ok, (a >= ts(x)) & (b <= ts(y))) for x, y in DSEG],
                           nseg=[int(((a >= ts(x)) & (b <= ts(y))).sum()) for x, y in DSEG], n=int(inD.sum()))
    W["D"] = (a[inD], b[inD], occ[inD], fan[inD], ok[inD])
    for name, st, o in HARD:
        m = (a >= ts(st)) & (b <= ts(st) + 300); okh = (p > .5) == bool(o)
        V[("hard", name)] = dict(mins=[rate(okh, m & (b > ts(st) + 60 * k) & (b <= ts(st) + 60 * (k + 1))) for k in range(1, 5)], all=rate(okh, m),
                                 nmin=[int((m & (b > ts(st) + 60 * k) & (b <= ts(st) + 60 * (k + 1))).sum()) for k in range(1, 5)], n=int(m.sum()))
    # 11-30: windows that still hold the person who left at 17:05:20, before the demo, are not scored (the first 5)
    dm = (t >= ts("17:06:00")) & (t <= ts("17:14:00")) & (a >= ts("17:05:20")); docc = (a < ts("17:11:40")) & (b > ts("17:07:30")); okd = (p > .5) == docc
    V["demo"] = dict(segs=[rate(okd, dm & (b >= ts(x)) & (b < (ts(y) if y else ts("17:14:00") + 1))) for x, y in DEMO], all=rate(okd, dm), n=int(dm.sum()))
    # pooled condition table: env rows (weight 1) + Day 1 (C) and Day 2 (D) windows (weight 1/12)
    FAN = {"C": "실링팬", "D": "회전 선풍기"}; rows = [pd.DataFrame(dict(lab=L.lab, obj=L.obj == 1, ok=L.ok, w=1.0))]
    for nm in "CD":
        a_, b_, oc, fa, k = W[nm]
        lab = np.where(fa, np.where(oc, FAN[nm] + " + 일상 재실", FAN[nm] + " (빈방)"), np.where(oc, "일상 재실", "빈방"))
        rows.append(pd.DataFrame(dict(lab=lab, obj=fa, ok=k, w=1 / 12)))
    Dp = pd.concat(rows, ignore_index=True); acc = lambda g: 100 * np.average(g.ok, weights=g.w)
    for lab, g in Dp.groupby("lab"): V[("pool", lab)] = acc(g)
    V[("pool", "KPI1")] = acc(Dp[~Dp.obj]); V[("pool", "KPI2")] = acc(Dp[Dp.obj])
    return V


if __name__ == "__main__":
    for col in ("p_base", "p_cmin"):
        V = compute(col); print("=====", col)
        for r in ("env1", "env2", "env3", "all"): print(r, [H(x) for x in V[("env", r)]], V[("n", r)])
        print("spread", round(V["spread"], 1), V["range"])
        for nm in "CDBA": s = V[("scn", nm)]; print("scn", nm, "KPI", H(s["k1"]), H(s["k2"]) if not np.isnan(s["k2"]) else "-", H(s["all"]), "segs", [Q(x) for x in s["segs"]], s["nseg"], s["n"])
        for name, _, _ in HARD: h = V[("hard", name)]; print("hard", name, [Q(x) for x in h["mins"]], Q(h["all"]), h["nmin"], h["n"])
        print("demo", [Q(x) for x in V["demo"]["segs"]], Q(V["demo"]["all"]), V["demo"]["n"])
        print("pool", {k[1]: P(v) for k, v in V.items() if isinstance(k, tuple) and k[0] == "pool"})
        for rm in ("env1", "env2", "env3"): print(rm, {k[2]: Q(v) for k, v in V.items() if isinstance(k, tuple) and k[0] == "cond" and k[1] == rm})
