"""LG PoC, LOEO like 13F: for each held-out room the threshold is picked on the training captures 13F trains on
(cy_all12_loeo: the other three rooms, every capture: env1 340, env2 552, env3 275, env3-1 110), then the held-out
room's Data-count rows (the 905-row manifest) are judged with it.
Verdict per capture = a '+' anywhere in the minute  <=>  T* > threshold (T* from poc_tstar*.py).
Threshold: whole dB 1..300 with the best pooled training accuracy; ties go to the one nearest the PoC's 26 dB."""
import json
import os

import numpy as np
import pandas as pd

S = os.path.dirname(os.path.abspath(__file__))
ROOMS = ["env1", "env2", "env3", "env3-1"]
GRID = np.arange(1, 301)
M = pd.read_csv(f"{S}/loeo_testsets.csv", dtype={"stem": str})
TR = pd.read_csv(f"{S}/train_rows.csv", dtype={"stem": str})


def load(*fns):
    out = {}
    for fn in fns:
        for s in open(f"{S}/{fn}"):
            r = json.loads(s); assert "error" not in r, r
            out[os.path.basename(r["path"])[:-4]] = r["tstar"]
    return out


def table(pred, d):
    ok = pred == (d.y == 1).to_numpy(); o = (d.obj == 1).to_numpy()
    rows = {}
    for room in ROOMS:
        m = (d.room == room).to_numpy()
        rows[room] = [100 * ok[m & ~o].mean(), 100 * ok[m & o].mean() if (m & o).any() else np.nan, 100 * ok[m].mean()]
    rows["Total"] = [100 * ok[~o].mean(), 100 * ok[o].mean(), 100 * ok.mean()]
    return pd.DataFrame(rows, index=["KPI#1", "KPI#2", "Overall"]).T


M["grp"] = np.select([(M.y == 0) & (M.obj == 0), (M.y == 1) & (M.obj == 0), (M.y == 0) & (M.obj == 1)],
                     ["empty", "person", "machine only"], "person+machine")
res = {}
for name, suf in (("PoC as written", ""), ("PoC 80 MHz only", "80")):
    t = load(f"poc_tstar{suf}.jsonl", f"ref_tstar{suf}.jsonl", f"extra_tstar{suf}.jsonl")
    tr_t = TR.stem.map(t); assert tr_t.notna().all(), name
    M["tstar"] = M.stem.map(t); assert M.tstar.notna().all(), name
    pred = np.zeros(len(M), bool); thr = {}
    for room in ROOMS:
        m = (TR.room != room).to_numpy()
        tt, yy = tr_t[m].to_numpy(), (TR.y[m] == 1).to_numpy()
        acc = np.array([((tt > c) == yy).mean() for c in GRID])
        idx = np.flatnonzero(acc == acc.max()); c = int(GRID[idx[np.argmin(np.abs(GRID[idx] - 26))]])
        thr[room] = (c, round(100 * acc.max(), 1), int(m.sum()))
        k = (M.room == room).to_numpy(); pred[k] = M.tstar[k] > c
    res[name] = table(pred, M)
    print(f"\n== {name}: threshold per held-out room (dB, training accuracy, training n): {thr}")
    print(res[name].round(1).to_string())
    M["fired"] = pred
    print(M.groupby(["room", "grp"]).fired.mean().round(3).unstack("grp").to_string())
d = pd.read_pickle(f"{S}/loeo_seq13pw.pkl"); d["stem"] = d.stem.astype(str)
d = M[["room", "stem", "y", "obj"]].merge(d[["room", "stem", "P"]], on=["room", "stem"], how="left"); assert d.P.notna().all()
res["13F"] = table((d.P > .5).to_numpy(), d)
print("\n== 13F\n" + res["13F"].round(1).to_string())
pd.concat(res, axis=0).to_csv(f"{S}/poc_loeo_table.csv")
