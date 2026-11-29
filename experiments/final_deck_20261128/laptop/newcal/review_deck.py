"""End-to-end check of the new deck's numbers against the computed rows (11-28). Expected values: 1 min / 30 s LOEO from
deck_newcal_pool_rows.csv (env1-3, half-up rounding), condition tables from bylabel (pool rows). Scenario values are the
unchanged deck values (seed 3 old model)."""
import re, sys, decimal
import pandas as pd, numpy as np
T = open("deck_final.txt").read()
R = pd.read_csv("newcal/deck_newcal_pool_rows.csv"); R = R[R.room != "env3-1"]; R["ok"] = (R.P_new > .5) == (R.y == 1)
H = lambda x: str(decimal.Decimal(repr(round(float(x), 6))).quantize(decimal.Decimal("0.1"), rounding=decimal.ROUND_HALF_UP))
def pc(x): s = H(x); return "100%" if s == "100.0" else s + "%"
E = {}
for DD in (60, 30):
    g = R[R.DD == DD]
    for rm, h in list(g.groupby("room")) + [("all", g)]:
        E[(DD, rm)] = (100 * h[h.obj == 0].ok.mean(), 100 * h[h.obj == 1].ok.mean(), 100 * h.ok.mean())
issues = []
def seg(start, end):
    i = T.find(start); j = T.find(end, i + 1)
    if i < 0 or j < 0: issues.append(f"segment not found: {start} .. {end}"); return ""
    return T[i:j]
def expect_seq(name, s, vals):
    pos = 0
    for v in vals:
        k = s.find(v, pos)
        if k < 0: issues.append(f"{name}: '{v}' not found after position {pos}"); return
        pos = k + len(v)
    print(f"ok  {name}: {' '.join(vals)}")
e1, e2, e3, ea = (E[(60, r)] for r in ("env1", "env2", "env3", "all")); f1, f2, f3, fa = (E[(30, r)] for r in ("env1", "env2", "env3", "all"))
spread = float(H(max(e1[2], e2[2], e3[2]))) - float(H(min(e1[2], e2[2], e3[2])))
print("1 min", [H(x) for x in e1 + e2 + e3 + ea], "\n30 s ", [H(x) for x in f1 + f2 + f3 + fa], "\nspread", round(spread, 1))
expect_seq("p2 KPI table", seg("KPI\n최종 목표", "Wi-Fi 통신 환경에서"), [pc(ea[0]), pc(ea[1]), f"{spread:.1f}%p"])
expect_seq("p19 bars", seg("환경별 정확도", "25년도 PoC 대비"), [pc(e1[0]), pc(e1[1]), pc(e2[0]), pc(e2[1]), pc(e3[0]), pc(e3[1]), pc(ea[0]), pc(ea[1])])
p20 = seg("25년도 PoC 대비", "LG PoC 정확도 (발표 메모)")
expect_seq("p20 Ours bars", p20[p20.find("25’LG PoC"):], [pc(e1[2]), "38.9%", pc(e2[2]), "56.7%", pc(e3[2]), "46.0%", pc(ea[2]), "47.3%"])
expect_seq("p20 Ours table", p20[p20.find("↓Ours 세부 성능"):], [pc(x) for x in e1 + e2 + e3 + ea])
expect_seq("p27", seg("실시간 판정: 60초 → 30초", "Limitation"), [f"전체 {pc(ea[2])} → {pc(fa[2])}"])
expect_seq("p28", seg("Limitation", "Limitation 1"), [f"{pc(min(e1[2], e2[2], e3[2]))[:-1]}~{pc(max(e1[2], e2[2], e3[2]))}", f"{pc(ea[2])}에서 {pc(fa[2])}로"])
expect_seq("p34", seg("KPI 목표 대비 결과", "Appendix"), [pc(ea[0]), f"{pc(e1[0])}, {pc(e2[0])}, {pc(e3[0])}", pc(ea[1]), f"{pc(e1[1])}, {pc(e2[1])}, {pc(e3[1])}", f"{spread:.1f}%p",
                                                    f"{pc(min(e1[2], e2[2], e3[2]))[:-1]}~{pc(max(e1[2], e2[2], e3[2]))}"])
p44 = seg("1분 판정 vs 30초 판정 모델 정확도 비교", "1분 판정 vs 30초 판정 모델 정확도 \n")
expect_seq("p44 chart", p44, [pc(e1[0]), pc(f1[0]), pc(e2[0]), pc(f2[0]), pc(e3[0]), pc(f3[0]), "96.6%", "82.3%", "99.5%", "98.4%",
                              pc(e1[1]), pc(f1[1]), pc(e2[1]), pc(f2[1]), pc(e3[1]), pc(f3[1]), "97.9%", "70.3%", "83.1%", "71.8%"])
p45 = seg("1분 판정 vs 30초 판정 모델 정확도 \n", "Future Work: E2E")
row = lambda a, b: [pc(a[0]), pc(b[0]), pc(a[1]), pc(b[1]), pc(a[2]), pc(b[2])]
expect_seq("p45 table", p45, row(e1, f1) + row(e2, f2) + row(e3, f3) + row(ea, fa) + ["96.6%", "82.3%", "97.9%", "70.3%", "97.2%", "76.6%", "99.5%", "98.4%", "83.1%", "71.8%", "90.6%", "84.4%"])
p47 = seg("E2E vs Feature 모델 (Ours) 정확도", "E2E vs Feature 모델 정확도\n")
expect_seq("p47 chart", p47, ["100%", pc(e1[0]), "93.8%", pc(e2[0]), "100%", pc(e3[0]), "52.8%", "96.6%", "100%", "99.5%", "70.0%", pc(e1[1]), "88.0%", pc(e2[1]), "85.6%", pc(e3[1]), "94.0%", "97.9%", "69.5%", "83.1%"])
p48 = seg("E2E vs Feature 모델 정확도\n", "보정 방식 정리")
expect_seq("p48 Feature table", p48[p48.find("Feature 모델"):][p48[p48.find("Feature 모델"):].find("판정 환경", 20):], [pc(x) for x in e1 + e2 + e3 + ea] + ["96.6%", "97.9%", "97.2%", "99.5%", "83.1%", "90.6%"])
print("\n".join(["ISSUES:"] + issues) if issues else "no issues")
