"""Summary of the 11-30 pipeline comparison: every variant x seed x verdict scored by the deck's own scorer
(values_v2.compute = laptop/deck/values.py with the window length as a parameter) and the deck's delay rule (entries /
exits of Day 1, Day 2, the demo and Discussion 1 whose previous verdict was the old state; Day 2's 14:50 exit is left
out as on the slides -- the stream has a 55-90 s gap there). Run with TZ=Asia/Seoul.
Out: /home/lg_csi/ml_lab/v2/out/summary.csv (one row per variant, seed, verdict) and summary.txt (means over seeds)."""
import sys, time, os
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "/home/lg_csi/ml_lab/v2")
import values_v2 as VV

OUTD = Path("/home/lg_csi/ml_lab/v2/out")
H = lambda s: sum(int(x) * m for x, m in zip(s.split(":"), (3600, 60, 1)))
ep = lambda s: time.mktime(time.strptime("2026-11-23 " + s, "%Y-%m-%d %H:%M:%S"))
START = {"A": H("17:28:09"), "B": H("18:35:00"), "C": H("13:23:01")}
EV = [("Day 1", "C", "exit", "14:08:00"), ("Day 1", "C", "entry", "14:21:00"), ("Day 1", "C", "exit", "14:50:40"), ("Day 1", "C", "entry", "14:56:45"),
      ("Day 2", "D", "entry", "15:00:00"), ("Day 2", "D", "exit", "15:27:00"), ("Day 2", "D", "entry", "15:40:00"),
      ("데모", "D", "entry", "17:07:30"), ("데모", "D", "exit", "17:11:40"),
      ("Discussion 1", "B", "entry", "18:40:00"), ("Discussion 1", "B", "exit", "18:46:00"), ("Discussion 1", "B", "entry", "18:49:00")]


def delays(d, col):
    F = {k: pd.read_csv(d / f"scn_{k}.csv") for k in "BCD"}; ent, ext = [], []
    for scn, k, kind, hh in EV:
        f = F[k]
        if k == "D": t = f.t.to_numpy(); e = ep(hh)
        else: t = START[k] + f.t1.to_numpy(); e = H(hh)
        o = np.argsort(t); t = t[o]; p = f[col].to_numpy()[o]; ok = np.isfinite(p)
        b = ok & (t <= e); after = ok & (t > e)
        if not b.any(): continue
        before_occ = p[b][-1] > .5
        if before_occ == (kind == "entry"): continue           # already in the new state: not a detection
        hit = after & ((p > .5) if kind == "entry" else (p <= .5))
        if hit.any(): (ent if kind == "entry" else ext).append(float(t[hit][0] - e))
    return ent, ext


rows = []
for vd in sorted(p for p in OUTD.iterdir() if p.is_dir()):
    for sd in sorted(vd.glob("s*")):
        VV.D = str(sd); VV.WIN = 61 if vd.name in ("v1", "v1_all", "v5_bs1", "v1_swa", "v1_full", "v1_full_swa") else 60
        has_mean = "p_cmean" in pd.read_csv(sd / "scn_D.csv", nrows=1).columns
        for col in ("p_base", "p_cmin") + (("p_cmean",) if has_mean else ()):
            V = VV.compute(col); r = dict(variant=vd.name, seed=int(sd.name[1:]), verdict=col)
            for rm in ("env1", "env2", "env3", "all"):
                k1, k2, a = V[("env", rm)]; r[f"{rm}_k1"], r[f"{rm}_k2"], r[f"{rm}_all"] = k1, k2, a
            r["spread"] = V["spread"]; r["n_all"] = V[("n", "all")][5]
            for nm, lab in (("C", "day1"), ("D", "day2"), ("B", "disc1")): r[lab] = V[("scn", nm)]["all"]
            r["lim3_nextroom"] = V[("scn", "A")]["segs"][2]
            for nm, lab in (("lying_ceiling", "lim1"), ("ceilfan_still", "lim2"), ("lying_side", "disc2"), ("ceilfan_empty", "disc3")):
                r[lab] = V[("hard", nm)]["all"]
            r["demo"] = V["demo"]["all"]
            r["vacuum_only"] = V[("pool", "로봇청소기 (빈방)")]; r["rotfan_only"] = V[("pool", "회전 선풍기 (빈방)")]
            r["env2_large_move"] = V[("cond", "env2", "큰 움직임")]
            ent, ext = delays(sd, col)
            r["entry_min"], r["entry_max"], r["n_entry"] = (min(ent), max(ent), len(ent)) if ent else (np.nan, np.nan, 0)
            r["exit_min"], r["exit_max"], r["n_exit"] = (min(ext), max(ext), len(ext)) if ext else (np.nan, np.nan, 0)
            rows.append(r)
S = pd.DataFrame(rows); S.to_csv(OUTD / "summary.csv", index=False)
KEYS = ["all_all", "all_k1", "all_k2", "spread", "env1_all", "env2_all", "env3_all", "day1", "day2", "demo", "disc1", "disc3",
        "lim1", "lim2", "vacuum_only", "rotfan_only", "env2_large_move", "entry_min", "entry_max", "exit_min", "exit_max"]
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
with open(OUTD / "summary.txt", "w") as fh:
    for col in ("p_cmin", "p_base"):
        g = S[S.verdict == col].groupby("variant")[KEYS]
        txt = f"===== {col}: mean over each variant's seeds (0-4, or 0-19 where 20 were run)\n{g.mean().round(1).to_string()}\n----- sd over seeds\n{g.std().round(1).to_string()}\n" \
              f"----- seed 3\n{S[(S.verdict == col) & (S.seed == 3)].set_index('variant')[KEYS].round(1).to_string()}\n"
        print(txt); fh.write(txt)
