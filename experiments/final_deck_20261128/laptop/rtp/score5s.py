"""5-s scenario scores (any-part GT, KPI#2 = window overlaps a fan period, B from 18:40 after its 5 calibration minutes,
D inside 14:21:00-15:45:29) for the 61 s 13F, the 30 s 13F and the e2e model. cyphy session 2026-11-25."""
import calendar, time, os, numpy as np, pandas as pd
S = "/tmp/claude-1000/-home-cyphy-feitcsi-parser-wt-ml/fa963124-939d-4e6f-93f8-1515da3c59dc/scratchpad/rtp"          # importers (newcal/bylabel_newcal.py) find their own inputs through SC.S
HERE = os.path.dirname(os.path.abspath(__file__))               # 2026-12-01: this script's inputs, in this folder (were in S)
T = lambda h, m, s=0: h * 3600 + m * 60 + s
CFG = {"A": dict(start=T(17, 28, 9), occ=[(T(17, 30), T(17, 40)), (T(17, 43), T(17, 50)), (T(17, 53), T(18, 0))], fan=[(T(17, 43), T(18, 6))], lo=None),
       "B": dict(start=T(18, 35), occ=[(T(18, 40), T(18, 46)), (T(18, 49), T(18, 51))], fan=[], lo=T(18, 40)),
       "C": dict(start=T(13, 23, 1), occ=[(T(13, 23), T(14, 8)), (T(14, 21), T(14, 50, 40)), (T(14, 56, 45), T(16, 1))], fan=[(T(14, 46), T(16, 1))], lo=None)}
ts = lambda s: calendar.timegm(time.strptime("2026-11-23 " + s, "%Y-%m-%d %H:%M:%S")) - 9 * 3600     # KST, whatever the process's time zone
DOCC = [("14:21:00", "14:50:00"), ("15:00:00", "15:27:00"), ("15:40:00", "15:45:29")]; DFAN = [("15:00:00", "15:40:00")]


def score(a, b, p, occ_iv, fan_iv):
    ov = lambda iv: np.array([any(x < hi and y > lo for lo, hi in iv) for x, y in zip(a, b)]) if iv else np.zeros(len(a), bool)
    occ, fan = ov(occ_iv), ov(fan_iv); ok = (p > .5) == occ
    k = lambda m: 100 * ok[m].mean() if m.any() else np.nan
    return k(~fan), k(fan), k(np.ones(len(ok), bool)), len(ok)


def scn(name, d, pcol, W=None):
    c = CFG[name]; a = c["start"] + d.t0.to_numpy(); b = c["start"] + d.t1.to_numpy(); p = d[pcol].to_numpy()
    m = a >= c["lo"] if c["lo"] else np.ones(len(a), bool)
    return score(a[m], b[m], p[m], c["occ"], c["fan"])


def scnD(t, p, W):
    a, b = t - W, t; m = (a >= ts("14:21:00")) & (b <= ts("15:45:29"))
    return score(a[m], b[m], p[m], [(ts(x), ts(y)) for x, y in DOCC], [(ts(x), ts(y)) for x, y in DFAN])


rows = {}
for name in "ABC":
    rows[("13F 61 s", name)] = scn(name, pd.read_csv(f"{HERE}/scn5s_{name}.csv"), "p")
    rows[("13F 30 s", name)] = scn(name, pd.read_csv(f"{HERE}/scn5s30_{name}.csv"), "p")
    for tag, pre in (("E2E 61 s", "e2e5s_"), ("E2E xt 61 s", "e2e5s_xt_")):
        if os.path.exists(f"{HERE}/{pre}{name}.csv"):
            e = pd.read_csv(f"{HERE}/{pre}{name}.csv"); e["p"] = (e.logit > 0).astype(float); rows[(tag, name)] = scn(name, e, "p")
r2 = pd.read_csv(f"{HERE}/all_replay2.csv"); rows[("13F 61 s", "D")] = scnD(r2.t.to_numpy(), r2["13_all12"].to_numpy(), 61)
d30 = pd.read_csv(f"{HERE}/scn5s30_D.csv"); rows[("13F 30 s", "D")] = scnD(d30.t.to_numpy(), d30.p.to_numpy(), 30)
for tag, pre in (("E2E 61 s", "e2e5s_"), ("E2E xt 61 s", "e2e5s_xt_")):
    if os.path.exists(f"{HERE}/{pre}D.csv"):
        e = pd.read_csv(f"{HERE}/{pre}D.csv"); rows[(tag, "D")] = scnD(e.t.to_numpy(), (e.logit > 0).to_numpy().astype(float), 61)
print(pd.DataFrame(rows, index=["KPI1", "KPI2", "all", "n"]).T.round(1).to_string())
