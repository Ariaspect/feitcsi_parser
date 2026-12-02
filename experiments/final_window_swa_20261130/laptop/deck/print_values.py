"""Print the final deck's numbers from this package's verdict files (2026-11-30, the whole-window + SWA model, seed 0):
1 min from lg/results/final60 (values.py, the deck's scoring rules; the verdict column is p_base = one forward over the
61-s window), 30 s from lg/results/final30 (gen30.v30's rules on p_base), the entry / exit delays from delays_60.csv /
delays_30.csv (written by delays.py from the same rows).
Usage (repo root, the repo .venv): TZ=Asia/Seoul python experiments/final_window_swa_20261130/laptop/deck/print_values.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import values as VV  # noqa: E402

VV.D = str(HERE.parents[1] / "lg" / "results" / "final60"); VV.WIN = 61
R30 = HERE.parents[1] / "lg" / "results" / "final30"
P, Q = VV.P, VV.Q
V = VV.compute("p_base")
for rm, name in (("env1", "작은 방"), ("env2", "큰 방"), ("env3", "가정집"), ("all", "세 환경")):
    k1, k2, a = V[("env", rm)]
    print(f"{name}: KPI#1 {P(k1)}, KPI#2 {P(k2)}, 전체 {P(a)}  (n {V[('n', rm)]})")
print(f"KPI#3 spread {V['spread']:.1f} %p, range {V['range']}")
for k, name in (("C", "Day 1"), ("D", "Day 2"), ("B", "Discussion 1"), ("A", "Limitation 3")):
    s = V[("scn", k)]; f = lambda x: "-" if x != x else VV.H(x)
    print(f"{name}: KPI#1 {f(s['k1'])}, KPI#2 {f(s['k2'])}, 전체 {f(s['all'])}; segments {[f(x) for x in s['segs']]}")
for nm, _, _ in VV.HARD:
    h = V[("hard", nm)]; print(f"{nm}: per minute {[Q(x) for x in h['mins']]}, all {Q(h['all'])}")
print("demo:", [Q(x) for x in V["demo"]["segs"]], "all", Q(V["demo"]["all"]))
print("pooled conditions:", {k[1]: P(v) for k, v in V.items() if isinstance(k, tuple) and k[0] == "pool"})
# 30 s (gen30.v30 on the 30-s files)
L = pd.read_csv(R30 / "lowp5_rows30.csv")
for r in ("env1", "env2", "env3", "all"):
    g = L[L.room.isin(["env1", "env2", "env3"])] if r == "all" else L[L.room == r]; ok = (g.p_base > .5) == (g.y == 1)
    print(f"30 s {r}: KPI#1 {P(100 * ok[g.obj == 0].mean())}, KPI#2 {P(100 * ok[g.obj == 1].mean())}, 전체 {P(100 * ok.mean())}")
ov = lambda iv, a, b: np.array([any(x < hi and y > lo for lo, hi in iv) for x, y in zip(a, b)])
c = VV.CFG["C"]; d = pd.read_csv(R30 / "scn30_C.csv"); a, b = c["start"] + d.t0.to_numpy(), c["start"] + d.t1.to_numpy()
occ, fan = ov(c["occ"], a, b), ov(c["fan"], a, b); ok = (d.p_base.to_numpy() > .5) == occ
print(f"30 s Day 1: KPI#1 {P(100 * ok[~fan].mean())}, KPI#2 {P(100 * ok[fan].mean())}, 전체 {P(100 * ok.mean())}")
d = pd.read_csv(R30 / "scn30_D.csv"); b = d.t.to_numpy(); a = b - 30; m = (a >= VV.ts("14:21:00")) & (b <= VV.ts("15:45:29"))
iv = lambda L_: [(VV.ts(x), VV.ts(y)) for x, y in L_]
occ, fan = ov(iv(VV.DOCC), a[m], b[m]), ov(iv(VV.DFAN), a[m], b[m]); ok = (d.p_base.to_numpy()[m] > .5) == occ
print(f"30 s Day 2: KPI#1 {P(100 * ok[~fan].mean())}, KPI#2 {P(100 * ok[fan].mean())}, 전체 {P(100 * ok.mean())}")
for dd in ("60", "30"):
    print(f"delays, {dd} s model (s):")
    print(pd.read_csv(HERE / f"delays_{dd}.csv").to_string(index=False))
