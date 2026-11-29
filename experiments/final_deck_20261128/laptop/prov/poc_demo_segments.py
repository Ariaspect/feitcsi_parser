"""Recreation of the inline heredoc run 2026-11-26T11:24:51Z (session fa963124, transcript line 125186) that produced deck p36's PoC column."""
import json, time, numpy as np, os
R = "/tmp/claude-1000/-home-cyphy-feitcsi-parser-wt-ml/fa963124-939d-4e6f-93f8-1515da3c59dc/scratchpad/rtp"
ts = lambda s: time.mktime(time.strptime("2026-11-23 " + s, "%Y-%m-%d %H:%M:%S"))
o = json.load(open(f"{R}/poc_off.json")); T00 = o["st0"] / 1e3 + o["off"]
def pocfun(fn):
    r = json.load(open(fn)); EVT = np.array([T00 + e["t"] for e in r["events"]]); EVP = np.array([e["kind"] == "+" for e in r["events"]])
    return lambda t: bool(EVP[np.searchsorted(EVT, t, side="right") - 1]) if np.searchsorted(EVT, t, side="right") else False
ENTER, EXIT = ts("17:07:30"), ts("17:11:40")
SEG = [("0:00~1:30", "17:06:00", "17:07:30"), ("1:30~2:30", "17:07:30", "17:08:30"), ("2:30~4:00", "17:08:30", "17:10:00"), ("4:00~5:30", "17:10:00", "17:11:30"), ("5:30~5:40", "17:11:30", "17:11:40"), ("5:40~8:00", "17:11:40", "17:14:00")]
grid = np.arange(ts("17:06:00"), ts("17:14:00") + 0.1, 5.0)
for fn, lab in (("poc_demo_t21_80.json", "21 dB"), ("poc_demo_t37_80.json", "37 dB")):
    poc = pocfun(f"{R}/{fn}"); ok = np.array([poc(t) == (ENTER <= t < EXIT) for t in grid]); out = []
    for i, (nm, a, b) in enumerate(SEG):
        last = i == len(SEG) - 1; m = (grid >= ts(a)) & ((grid <= ts(b)) if last else (grid < ts(b))); out.append((nm, int(m.sum()), round(100 * ok[m].mean(), 1)))
    print(lab, out, "total", round(100 * ok.mean(), 1), len(grid))
