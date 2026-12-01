"""Deck p20 PoC rows and p49 thresholds (80 MHz records only): laptop/poc/score_loeo.py run in memory without writing its
table, then the env1-3 pooled row. score_loeo.py also scores the PoC on every record ("PoC as written", poc_tstar.jsonl,
ref_tstar.jsonl, extra_tstar.jsonl) and the old 13F (loeo_seq13pw.pkl); the deck uses neither and their inputs are not
in this package, so only its 80 MHz pass runs here. Usage (repo root): .venv/bin/python <this file> (2026-12-01: paths
inside the package; they were the scratchpad of the session that wrote it)."""
import io, contextlib, os, numpy as np, pandas as pd
PKG = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = f"{PKG}/laptop/poc"


def sub(s, a, b):
    assert a in s, a
    return s.replace(a, b)


src = open(f"{P}/score_loeo.py").read()
src = sub(src, 'pd.concat(res, axis=0).to_csv(f"{S}/poc_loeo_table.csv")', '')
src = sub(src, 'S = os.path.dirname(os.path.abspath(__file__))', f'S = "{P}"')
src = sub(src, 'f"{S}/loeo_testsets.csv"', f'"{PKG}/lg/results/loeo_testsets.csv"')
src = sub(src, '(("PoC as written", ""), ("PoC 80 MHz only", "80"))', '(("PoC 80 MHz only", "80"),)')
src = src.split("d = pd.read_pickle")[0]
g = {"__name__": "x"}
with contextlib.redirect_stdout(io.StringIO()) as buf:
    exec(compile(src, "score_loeo.py", "exec"), g)
out = buf.getvalue(); print(out[:1500])
M = g["M"]
# recompute 80 MHz preds env1-3 pooled
t = g["load"]("poc_tstar80.jsonl", "ref_tstar80.jsonl", "extra_tstar80.jsonl"); TR = g["TR"]; tr_t = TR.stem.map(t)
M["tstar"] = M.stem.map(t); pred = np.zeros(len(M), bool)
for room in g["ROOMS"]:
    m = (TR.room != room).to_numpy(); tt, yy = tr_t[m].to_numpy(), (TR.y[m] == 1).to_numpy()
    acc = np.array([((tt > c) == yy).mean() for c in g["GRID"]]); idx = np.flatnonzero(acc == acc.max()); c = int(g["GRID"][idx[np.argmin(np.abs(g["GRID"][idx] - 26))]])
    k = (M.room == room).to_numpy(); pred[k] = M.tstar[k] > c; print(room, "thr", c, "train n", int(m.sum()))
ok = pred == (M.y == 1).to_numpy(); o = (M.obj == 1).to_numpy(); e = (M.room != "env3-1").to_numpy()
print("env1-3 pooled n", e.sum(), round(100*ok[e & ~o].mean(), 2), round(100*ok[e & o].mean(), 2), round(100*ok[e].mean(), 2))
for r in ["env1","env2","env3"]:
    m = (M.room == r).to_numpy(); print(r, (m & ~o).sum(), (m & o).sum())
