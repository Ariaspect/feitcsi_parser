"""Entry and exit delays of the 5-s judgments (user 11-30: "2번은 최소 최대 시간 써줘" -- the "입장 후 5초 이내" line).
Delay = end of the first window after the event whose verdict matches the new state, minus the event time (data time;
the board's computation comes on top). Entry: first window end > e with P > .5; exit: first window end > e with P <= .5.
`before` = verdict of the last window ending at or before the event (an entry is only a real detection if the room was
judged 부재 there). Events = the GT changes of the deck's scenario tables (rtp/score5s.py CFG / DOCC, the demo scenes).
The verdict is the final model's P, the p_base column of lg/results/final60/scn_*.csv (60) or
lg/results/final30/scn30_*.csv + scn30_DEMO.csv (30): one forward over the whole window (column "p_final" in the output).
Writes delays_60.csv / delays_30.csv beside this script. Usage (any folder, any TZ): python delays.py [60|30]"""
import calendar, sys, time
from pathlib import Path
import numpy as np, pandas as pd
DD = sys.argv[1] if len(sys.argv) > 1 else "60"
HERE = Path(__file__).resolve().parent; RES = HERE.parents[1] / "lg" / "results" / f"final{DD}"
H = lambda s: sum(int(x) * m for x, m in zip(s.split(":"), (3600, 60, 1)))
ep = lambda s: calendar.timegm(time.strptime("2026-11-23 " + s, "%Y-%m-%d %H:%M:%S")) - 9 * 3600   # KST
START = {"A": H("17:28:09"), "B": H("18:35:00"), "C": H("13:23:01")}
EV = [("Day 1", "C", "exit", "14:08:00"), ("Day 1", "C", "entry", "14:21:00"), ("Day 1", "C", "exit", "14:50:40"), ("Day 1", "C", "entry", "14:56:45"),
      ("Day 2", "D", "exit", "14:50:00"), ("Day 2", "D", "entry", "15:00:00"), ("Day 2", "D", "exit", "15:27:00"), ("Day 2", "D", "entry", "15:40:00"),
      ("데모", "M", "entry", "17:07:30"), ("데모", "M", "exit", "17:11:40"),
      ("Discussion 1", "B", "entry", "18:40:00"), ("Discussion 1", "B", "exit", "18:46:00"), ("Discussion 1", "B", "entry", "18:49:00"),
      ("Limitation 3", "A", "entry", "17:30:00"), ("Limitation 3", "A", "exit", "17:40:00"), ("Limitation 3", "A", "entry", "17:43:00"),
      ("Limitation 3", "A", "exit", "17:50:00"), ("Limitation 3", "A", "entry", "17:53:00"), ("Limitation 3", "A", "exit", "18:00:00")]
pre = "scn_" if DD == "60" else "scn30_"
F = {k: pd.read_csv(RES / f"{pre}{k}.csv") for k in "ABCD"}
F["M"] = F["D"] if DD == "60" else pd.read_csv(RES / "scn30_DEMO.csv")   # the demo: in the 1-min D replay, a file of its own at 30 s
rows = []
for scn, k, kind, hh in EV:
    d = F[k]
    if k in "DM": t = d.t.to_numpy(); e = ep(hh)
    else: t = START[k] + d.t1.to_numpy(); e = H(hh)
    o = np.argsort(t); t = t[o]
    out = {"scenario": scn, "event": kind, "time": hh}
    for col, src in (("p_final", "p_base"),):
        p = d[src].to_numpy()[o]; ok = np.isfinite(p)
        b = ok & (t <= e); after = ok & (t > e)
        hit = after & ((p > .5) if kind == "entry" else (p <= .5))
        out[f"{col} before"] = ("재실" if p[b][-1] > .5 else "부재") if b.any() else "-"
        out[f"{col} delay s"] = float(t[hit][0] - e) if hit.any() else np.nan
        out[f"{col} first after"] = float(t[after][0] - e) if after.any() else np.nan
    rows.append(out)
R = pd.DataFrame(rows); pd.set_option("display.width", 250)
print(f"== {DD} s model, verdict p_final (one forward over the whole window)")
print(R.to_string(index=False))
R.to_csv(HERE / f"delays_{DD}.csv", index=False)
