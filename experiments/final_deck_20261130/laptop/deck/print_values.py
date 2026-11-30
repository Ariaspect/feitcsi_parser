"""Print the final deck's numbers from this package's verdict files (written for the package, 2026-11-30): values.py
reads lg/results/cropmin/ instead of the session scratchpad it ran from. P column p_cmin = the deck's verdict (smallest P
of the four 40-s crops), p_base = one full-window P (the verdict of the earlier deck), for comparison.
Usage (repo root, the repo .venv): TZ=Asia/Seoul python experiments/final_deck_20261130/laptop/deck/print_values.py [p_cmin|p_base]"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import values as VV  # noqa: E402

VV.D = str(HERE.parents[1] / "lg" / "results" / "cropmin")
col = sys.argv[1] if len(sys.argv) > 1 else "p_cmin"
f = lambda x: "-" if x != x else VV.H(x)                       # rounded half up to 0.1, as on the slides
V = VV.compute(col)
print(f"verdict column {col}")
for rm, name in (("env1", "작은 방"), ("env2", "큰 방"), ("env3", "가정집"), ("all", "세 환경")):
    k1, k2, a = V[("env", rm)]
    print(f"  {name}: KPI#1 {VV.P(k1)}, KPI#2 {VV.P(k2)}, 전체 {VV.P(a)}  (n {V[('n', rm)]})")
print(f"  KPI#3 spread {V['spread']:.1f} %p")
for k, name in (("C", "Day 1"), ("D", "Day 2"), ("B", "Discussion 1"), ("A", "Limitation 3")):
    s = V[("scn", k)]
    print(f"  {name}: KPI#1 {f(s['k1'])}, KPI#2 {f(s['k2'])}, 전체 {f(s['all'])}; segments {[f(x) for x in s['segs']]}")
for k, v in V.items():
    if isinstance(k, tuple) and k[0] == "hard":
        print(f"  {k[1]}: per minute {[f(x) for x in v['mins']]}, all {f(v['all'])}")
print(f"  demo: segments {[f(x) for x in V['demo']['segs']]}, all {f(V['demo']['all'])} (n {V['demo']['n']})")
