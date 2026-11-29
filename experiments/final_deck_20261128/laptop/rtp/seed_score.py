"""Deck tables from seed_replay.csv (scenario D, hard runs, demo) and scn5s(_seed)_<A|B|C>.csv for a chosen P column.
Rules (reproduce the deck with the 5-seed mean): scenarios = any-part occupancy, segment = windows wholly inside it;
hard runs = windows inside the 5-min run grouped by window-end minute; demo = window-end inside the scene."""
import sys, time
import numpy as np, pandas as pd
import score5s as SC
COL = sys.argv[1] if len(sys.argv) > 1 else "p"
ts = SC.ts; pc = lambda v: "-" if v is None or np.isnan(v) else ("100" if round(v, 1) == 100 else f"{v:.1f}")
r = pd.read_csv("seed_replay.csv"); t = r.t.to_numpy(); p = r[COL].to_numpy()
def rate(ok, m): return 100 * ok[m].mean() if m.any() else np.nan
# scenario D
a, b = t - 61, t; occ = np.array([any(x < ts(hi) and y > ts(lo) for lo, hi in SC.DOCC) for x, y in zip(a, b)]); ok = (p > .5) == occ
inD = (a >= ts("14:21:00")) & (b <= ts("15:45:29"))
print("D line", pc(rate(ok, inD)), pc(rate(ok, inD & occ)), pc(rate(ok, inD & ~occ)))
fan = np.array([any(x < ts(hi) and y > ts(lo) for lo, hi in SC.DFAN) for x, y in zip(a, b)])
print("D KPI", pc(rate(ok, inD & ~fan)), pc(rate(ok, inD & fan)), pc(rate(ok, inD)))
print("D segs", [pc(rate(ok, (a >= ts(x)) & (b <= ts(y)))) for x, y in [("14:21:00","14:35:00"),("14:35:00","14:50:00"),("14:50:00","15:00:00"),("15:00:00","15:15:00"),("15:15:00","15:27:00"),("15:27:00","15:40:00"),("15:40:00","15:45:29")]])
# hard runs
for name, st, o in [("lying ceiling", "15:55:00", 1), ("lying side", "16:36:00", 1), ("ceilfan still", "16:44:00", 1), ("ceilfan empty", "16:52:00", 0)]:
    m = (a >= ts(st)) & (b <= ts(st) + 300); okh = (p > .5) == bool(o)
    mins = [pc(rate(okh, m & (b > ts(st) + 60 * k) & (b <= ts(st) + 60 * (k + 1)))) for k in range(1, 5)]
    print("hard", name, mins, pc(rate(okh, m)))
# demo (deck page: window ends 17:06:00..17:14:00, any-part incl. the pre-demo movement at 17:05:20, last scene inclusive)
dm = (t >= ts("17:06:00")) & (t <= ts("17:14:00")); docc = ((a < ts("17:11:40")) & (b > ts("17:07:30"))) | (a < ts("17:05:20")); okd = (p > .5) == docc
SCN = [("17:06:00", "17:07:30"), ("17:07:30", "17:08:30"), ("17:08:30", "17:10:00"), ("17:10:00", "17:11:30"), ("17:11:30", "17:11:40"), ("17:11:40", "17:14:01")]
print("demo", [pc(rate(okd, dm & (b >= ts(x[:8])) & (b < (ts(y) if len(y) == 8 else ts("17:14:00") + 1)))) for x, y in SCN], pc(rate(okd, dm)))
# exit delay on the demo (exit 17:11:40): first empty verdict after it
e = ts("17:11:40"); mm = (t > e) & (t <= e + 240) & (p <= .5); print("demo exit delay", float(t[mm][0] - e) if mm.any() else None)
# scenarios A-C
SEG = {"A": [("17:28","17:30"),("17:30","17:40"),("17:40","17:43"),("17:43","17:50"),("17:50","17:53"),("17:53","18:00"),("18:00","18:05")],
       "B": [("18:35","18:40"),("18:40","18:46"),("18:46","18:49"),("18:49","18:50")],
       "C": [("13:23","14:02"),("14:02","14:08"),("14:08","14:21"),("14:21","14:36"),("14:36","14:46"),("14:46","14:51"),("14:51","14:57"),("14:57","16:01")]}
hm = lambda s: SC.T(int(s[:2]), int(s[3:]))
for nm in "ABC":
    fn = f"scn5s_{nm}.csv" if COL == "p" else f"scn5s_seed_{nm}.csv"
    try: d = pd.read_csv(fn)
    except FileNotFoundError: print(nm, "missing", fn); continue
    c = SC.CFG[nm]; aa = c["start"] + d.t0.to_numpy(); bb = c["start"] + d.t1.to_numpy(); pp = d[COL].to_numpy()
    oc = np.array([any(x < hi and y > lo for lo, hi in c["occ"]) for x, y in zip(aa, bb)]); fa = np.array([any(x < hi and y > lo for lo, hi in c["fan"]) for x, y in zip(aa, bb)])
    k = (pp > .5) == oc; m = aa >= c["lo"] if c["lo"] else np.ones(len(aa), bool)
    print(nm, "line", pc(rate(k, m)), pc(rate(k, m & oc)), pc(rate(k, m & ~oc)), "KPI", pc(rate(k, m & ~fa)), pc(rate(k, m & fa)), pc(rate(k, m)))
    print(nm, "segs", [pc(rate(k, m & (aa >= hm(x)) & (bb <= hm(y)))) for x, y in SEG[nm]])
