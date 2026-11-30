"""11-30 end-to-end check of the 보정수정후 deck after gen30.py: (1) every 1-min target of review.py still holds (the 30-s
cells of the 30 s table are now checked against the crop-min 30-s values instead of the final deck); (2) 30-s cells,
labels and bars; (3) the delay / reason / note sentences; (4) no old delay wording left in slide bodies."""
import re, sys
import numpy as np
import deck, gen, values as VV
sys.argv = ["x", "fin3.json"]
H, P, Q = VV.H, VV.P, VV.Q
rn, N, on = deck.load("fin3.json"); ro, O, oo = deck.load("old_full.json"); V = VV.compute("p_cmin"); T = gen.targets(V, "P_cmin", O); G = gen.bars(V, O)
import importlib.util
spec = importlib.util.spec_from_file_location("g30", "gen30.py")
src = open("gen30.py").read(); cut = src.index("REQ, OPS = [], {}")
ns = {}; exec(compile(src[:cut].replace("rn, N, on = deck.load(sys.argv[1])", "rn, N, on = deck.load('fin3.json')"), "gen30_head", "exec"), ns)
N30, LAB, CELL, S = ns["N30"], ns["LAB"], ns["CELL"], ns["S"]
want = dict(T)
for r, k, c0 in CELL:
    for j in range(3): want[(S, r, c0 + 2 * j + 1)] = P(N30[k][j])
G30 = {}
for lab, (bar, k, j) in LAB.items():
    want[lab] = P(N30[k][j]); h = float(H(N30[k][j])) * 11176.0; top = {0: 2311400, 1: 4241800}[j] - h; G30[bar] = (top, h); G30[lab] = top - 228600
bad = [(k, N[k]["text"], v) for k, v in want.items() if N[k]["text"].strip() != v]
for k, g in {**G, **G30}.items():
    x, y, w, h = gen.geo(N[k])
    if isinstance(g, tuple):
        if abs(y - g[0]) > 300 or abs(h - g[1]) > 300: bad.append((k, (round(y), round(h)), g))
    elif abs(y - g) > 300: bad.append((k, round(y), g))
print(f"1-2. {len(want)} texts + {len(G) + len(G30)} geometry checked, {len(bad)} wrong"); [print("   ", b) for b in bad]
body = lambda k: N[k]["text"]
S2 = [("rt_pro_b", "입장 후 5~26초 안에 재실 판정"), ("rt_con_b", "퇴장 후 빈방 판정까지 56~75초 (창 안에"),
      ("h4f7758df5ea63f9f_0_192", "빈방 판정까지 56~75초 지연됨"), ("h4f7758df5ea63f9f_0_199", "딜레이 감소: 11~70초 (60초 모델 56~75초)\n싱글 코어"),
      ("h4f7758df5ea63f9f_0_201", "정확도 하락: 전체 92.4% → 82.8%\n비인체물 구분 약화\n입장 후 재실 판정 11~35초로 늦어짐 (60초 모델 5~26초)"),
      ("h36d3379fb85ca886_3_332", "퇴장 후 빈방 판정까지 56~75초 지연이"), ("h36d3379fb85ca886_3_332", "지연은 11~70초로 줄지만, 전체 정확도가 92.4%에서 82.8%로"),
      ("h36d3379fb85ca886_3_332", "판정 방식(40초 구간 4개가 모두 재실이어야 재실) 때문에 위 상황에서 정확도가 더 낮아짐, 뒤 슬라이드 3장 참고"),
      ("acc42chart_89", "1분 95.9%, 30초 66.6%로 29.3%p"), ("p47_why", "(60초 창 하나로 판정하면 62.5%)"), ("p48_why", "(60초 창 하나로 판정하면 60.4%)"),
      ("cm43_note", "※ 큰 움직임 76.7%:"), ("calib_note", "40초 구간 4개(30초 모델은 20초 구간 4개)가 모두 P > 0.5일 때 재실")]
miss = [(k, s) for k, s in S2 if s not in body(k)]
print(f"3. sentences {len(S2)} checked, {len(miss)} missing"); [print("   ", m) for m in miss]
OLD = ["5초 이내", "약 60초", "약 45초", "84.6%로", "→ 84.6%", "70.3%로", "기존 판정 그대로임"]
left = [(N[k]["page"], k, s) for k in on for s in OLD if s in N[k]["text"] and (N[k]["where"] == "body" or s == "기존 판정 그대로임")]
print(f"4. old wording left: {len(left)}"); [print("   ", x) for x in left]
print("revision", rn)
