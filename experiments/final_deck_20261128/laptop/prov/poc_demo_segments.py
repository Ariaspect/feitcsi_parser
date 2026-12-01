"""Recreation of the inline heredoc run 2026-11-26T11:24:51Z (session fa963124, transcript line 125186) that produced deck p36's PoC column.
2026-12-01: inputs from this package's laptop/rtp (was the session scratchpad), Korean time set here, and the final deck's
rule added: the 5-s points before 17:06:25 are not scored, as for Ours (the first 5 windows still hold the person who left
at 17:05:20) -- 45.7 % at 21 dB, the final deck's p36; every point from 17:06:00 gives the 11-26 deck's 48.5 %.
Usage (repo root): .venv/bin/python <this file>"""
import json, time, numpy as np, os
os.environ["TZ"] = "Asia/Seoul"; time.tzset()
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rtp")
ts = lambda s: time.mktime(time.strptime("2026-11-23 " + s, "%Y-%m-%d %H:%M:%S"))
o = json.load(open(f"{R}/poc_off.json")); T00 = o["st0"] / 1e3 + o["off"]
def pocfun(fn):
    r = json.load(open(fn)); EVT = np.array([T00 + e["t"] for e in r["events"]]); EVP = np.array([e["kind"] == "+" for e in r["events"]])
    return lambda t: bool(EVP[np.searchsorted(EVT, t, side="right") - 1]) if np.searchsorted(EVT, t, side="right") else False
ENTER, EXIT = ts("17:07:30"), ts("17:11:40")
SEG = [("0:00~1:30", "17:06:00", "17:07:30"), ("1:30~2:30", "17:07:30", "17:08:30"), ("2:30~4:00", "17:08:30", "17:10:00"), ("4:00~5:30", "17:10:00", "17:11:30"), ("5:30~5:40", "17:11:30", "17:11:40"), ("5:40~8:00", "17:11:40", "17:14:00")]
for rule, g0 in (("11-26 deck, every point from 17:06:00", "17:06:00"), ("final deck (11-30 rule), points from 17:06:25", "17:06:25")):
    grid = np.arange(ts(g0), ts("17:14:00") + 0.1, 5.0); print(rule)
    for fn, lab in (("poc_demo_t21_80.json", "21 dB"), ("poc_demo_t37_80.json", "37 dB")):
        poc = pocfun(f"{R}/{fn}"); ok = np.array([poc(t) == (ENTER <= t < EXIT) for t in grid]); out = []
        for i, (nm, a, b) in enumerate(SEG):
            last = i == len(SEG) - 1; m = (grid >= ts(a)) & ((grid <= ts(b)) if last else (grid < ts(b))); out.append((nm, int(m.sum()), round(100 * ok[m].mean(), 1)))
        print(" ", lab, out, "total", round(100 * ok.mean(), 1), len(grid))
