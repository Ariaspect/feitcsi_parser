"""LG PoC threshold for the 11-23 demo (user 11-26: "영상도 23쪽처럼 80 MHz 기록만 비교하고, 환경 1, 2 데이터로 threshold를 다시 정해서"):
page 23's rule (peer lg_csi_general's score_loeo.py) on env1 + env2 only -- the training rows 13F trains on (train_rows.csv:
env1 340, env2 552), per-capture T* with 80 MHz records only (poc_tstar80.py), whole dB 1..300, best accuracy, ties nearest 26."""
import json, os
import numpy as np, pandas as pd
P = "/tmp/claude-1000/-home-cyphy-feitcsi-parser-wt-ml/6f17e5fa-6cdc-40d3-a6b5-96367c0714c5/scratchpad/poc"
t = {}
for fn in ("poc_tstar80.jsonl", "ref_tstar80.jsonl", "extra_tstar80.jsonl"):
    for s in open(f"{P}/{fn}"):
        r = json.loads(s); assert "error" not in r, r; t[os.path.basename(r["path"])[:-4]] = r["tstar"]
TR = pd.read_csv(f"{P}/train_rows.csv", dtype={"stem": str})
print(TR.room.value_counts().to_dict())
d = TR[TR.room.isin(["env1", "env2"])].copy(); d["tstar"] = d.stem.map(t); assert d.tstar.notna().all()
G = np.arange(1, 301); yy = (d.y == 1).to_numpy(); tt = d.tstar.to_numpy()
acc = np.array([((tt > c) == yy).mean() for c in G])
idx = np.flatnonzero(acc == acc.max()); c = int(G[idx[np.argmin(np.abs(G[idx] - 26))]])
print(f"env1+2 n={len(d)}  threshold {c} dB  train acc {100*acc.max():.1f} %  ties {G[idx].tolist()}")
for room in ("env1", "env2"):
    m = (d.room == room).to_numpy(); print(room, f"acc at {c}: {100*((tt[m] > c) == yy[m]).mean():.1f} %")
for cc in (20, 24, 26, 28, 30, 33, 35, 37, 40, 45):
    print(cc, round(100 * acc[cc - 1], 1))
# check: the other-three-room thresholds page 23 used
for room in ("env1", "env2", "env3", "env3-1"):
    m = (TR.room != room); tr = TR.stem[m].map(t).to_numpy(); y = (TR.y[m] == 1).to_numpy()
    a = np.array([((tr > q) == y).mean() for q in G]); i = np.flatnonzero(a == a.max())
    print("held-out", room, int(G[i[np.argmin(np.abs(G[i] - 26))]]))
