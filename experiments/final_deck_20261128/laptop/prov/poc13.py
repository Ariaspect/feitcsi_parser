import io, contextlib, runpy, numpy as np, pandas as pd
P = "/tmp/claude-1000/-home-cyphy-feitcsi-parser-wt-ml/6f17e5fa-6cdc-40d3-a6b5-96367c0714c5/scratchpad/poc"
src = open(f"{P}/score_loeo.py").read().replace('pd.concat(res, axis=0).to_csv(f"{S}/poc_loeo_table.csv")', '')
src = src.replace('S = os.path.dirname(os.path.abspath(__file__))', f'S = "{P}"')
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
