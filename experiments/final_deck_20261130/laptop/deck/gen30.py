"""11-30 follow-up batch for the 보정수정후 deck (user: "2번은 최소 최대 시간 써줘 / 4번 5번 반영해"):
  - the 30 s model on the crop-min verdict (20-s crops, offsets 0/4/7/11): p46 table 30-s columns, p45 30-s bars and
    labels and the Day 1 sentence, p27 / p28 overall accuracy (lg cy_deck_cropmin_lowp5.py -> lowp5_rows.csv for the
    environment rows, cy_deck_cropmin30.py -> scn30_C / scn30_D for Day 1 / Day 2);
  - entry / exit delays as min~max over the measured events (delays.py: Day 1, Day 2, demo, Discussion 1);
  - the reason for the notable drops on p29, p30 (a third line) and p43 (a note under the KPI#2 table), p28 summary;
  - calib_note names the 30 s crops; speaker notes record the change.
p_base must reproduce every 30-s number of the final deck before anything is built.
Usage: python gen30.py <deck.json> [out.json]"""
import json, sys
import numpy as np, pandas as pd
import deck, gen, values as VV
H, P, Q = VV.H, VV.P, VV.Q
rn, N, on = deck.load(sys.argv[1]); ro, O, oo = deck.load("old_full.json")
V = VV.compute("p_cmin"); E = {r: V[("env", r)] for _, r in gen.ENV}; C1 = V[("scn", "C")]


def kpis(ok, ob): return 100 * ok[ob == 0].mean(), 100 * ok[ob == 1].mean(), 100 * ok.mean()


def v30(col):
    L = pd.read_csv("lowp5_rows.csv"); L = L[L.DD == 30]; out = {}
    for r in ("env1", "env2", "env3", "all"):
        g = L[L.room.isin(["env1", "env2", "env3"])] if r == "all" else L[L.room == r]
        out[r] = kpis(((g[col] > .5) == (g.y == 1)).to_numpy(), g.obj.to_numpy())
    c = VV.CFG["C"]; d = pd.read_csv("scn30_C.csv"); a = c["start"] + d.t0.to_numpy(); b = c["start"] + d.t1.to_numpy()
    ov = lambda iv, a, b: np.array([any(x < hi and y > lo for lo, hi in iv) for x, y in zip(a, b)])
    occ, fan = ov(c["occ"], a, b), ov(c["fan"], a, b); ok = (d[col].to_numpy() > .5) == occ
    out["C"] = (100 * ok[~fan].mean(), 100 * ok[fan].mean(), 100 * ok.mean())
    d = pd.read_csv("scn30_D.csv"); b = d.t.to_numpy(); a = b - 30; m = (a >= VV.ts("14:21:00")) & (b <= VV.ts("15:45:29"))
    iv = lambda L: [(VV.ts(x), VV.ts(y)) for x, y in L]
    occ, fan = ov(iv(VV.DOCC), a[m], b[m]), ov(iv(VV.DFAN), a[m], b[m]); ok = (d[col].to_numpy()[m] > .5) == occ
    out["D"] = (100 * ok[~fan].mean(), 100 * ok[fan].mean(), 100 * ok.mean())
    return out


B30, N30 = v30("p_base"), v30("p_cmin")
S = "s30_l1m"; CELL = [(2, "env1", 2), (3, "env2", 1), (4, "env3", 1), (5, "all", 1), (6, "C", 2), (7, "D", 1)]
for r, k, c0 in CELL:                                   # gate: the final verdict reproduces the final deck's 30-s cells
    for j in range(3):
        assert P(B30[k][j]) == O[(S, r, c0 + 2 * j + 1)]["text"].strip(), (r, k, j, P(B30[k][j]), O[(S, r, c0 + 2 * j + 1)]["text"])
LAB = {"acc42chart_16": ("acc42chart_15", "env1", 0), "acc42chart_21": ("acc42chart_20", "env2", 0), "acc42chart_26": ("acc42chart_25", "env3", 0),
       "acc42chart_41": ("acc42chart_40", "C", 0), "acc42chart_46": ("acc42chart_45", "D", 0),
       "acc42chart_60": ("acc42chart_59", "env1", 1), "acc42chart_65": ("acc42chart_64", "env2", 1), "acc42chart_70": ("acc42chart_69", "env3", 1),
       "acc42chart_82": ("acc42chart_81", "C", 1), "acc42chart_87": ("acc42chart_86", "D", 1)}
BASE = {0: 2311400, 1: 4241800}
for lab, (bar, k, j) in LAB.items():
    assert P(B30[k][j]) == O[lab]["text"].strip(), (lab, O[lab]["text"])
    h = float(H(B30[k][j])) * 11176.0; x, y, w, hh = gen.geo(O[bar])
    assert abs(y - (BASE[j] - h)) < 300 and abs(hh - h) < 300, (bar, y, hh, h)
print("gate passed: p_base reproduces the final deck's 30-s cells, labels and bars")
print("30 s crop-min:", {k: tuple(H(x) for x in v) for k, v in N30.items()})

# delays (delays.py outputs): events where the verdict before the event was the old state
D60, D30 = pd.read_csv("delays_60.csv"), pd.read_csv("delays_30.csv")


def rng(d, kind):
    g = d[(d.event == kind) & d.scenario.isin(["Day 1", "Day 2", "데모", "Discussion 1"])]
    g = g[(g["p_cmin before"] == ("부재" if kind == "entry" else "재실")) & (g["p_cmin first after"] <= 10)]
    v = g["p_cmin delay s"].dropna().to_numpy(); return int(v.min()), int(v.max()), len(v)


en60, ex60, en30, ex30 = rng(D60, "entry"), rng(D60, "exit"), rng(D30, "entry"), rng(D30, "exit")
print("delays 60 s: entry %d~%d s (%d), exit %d~%d s (%d); 30 s: entry %d~%d s (%d), exit %d~%d s (%d)" % (en60 + ex60 + en30 + ex30))
R60en, R60ex, R30en, R30ex = (f"{a}~{b}초" for a, b, _ in (en60, ex60, en30, ex30))

REQ, OPS = [], {}


def rep(k, old, new):
    """Replace the one occurrence of `old` in shape k, keeping the style of its first character: the new text goes in
    right after that character, then the old characters on both sides are deleted."""
    raw = N[k]["raw"]; assert raw.count(old) == 1, (k, old); assert all(ord(ch) < 0x10000 for ch in raw + new)
    OPS.setdefault(k, []).append((raw.index(old), "rep", old, new))


def ins(k, i, text, bold=None):
    """Insert at index i (style of the preceding character). bold: substrings of `text` set bold, the rest not bold."""
    OPS.setdefault(k, []).append((i, "ins", text, bold))


def dele(k, a, b, expect):
    assert N[k]["raw"][a:b] == expect, (k, N[k]["raw"][a:b]); OPS.setdefault(k, []).append((a, "del", b, None))


def flush():
    """Per shape, last index first, so every index stays valid."""
    rng = lambda k, a, b: {"objectId": k, "textRange": {"type": "FIXED_RANGE", "startIndex": a, "endIndex": b}}
    for k, L in OPS.items():
        L.sort(key=lambda o: -o[0])
        for i, kind, x, y in L:
            if kind == "rep":
                old, new = x, y
                REQ.append({"insertText": {"objectId": k, "insertionIndex": i + 1, "text": new}})
                REQ.append({"deleteText": rng(k, i + 1 + len(new), i + len(old) + len(new))}); REQ.append({"deleteText": rng(k, i, i + 1)})
            elif kind == "ins":
                REQ.append({"insertText": {"objectId": k, "insertionIndex": i, "text": x}})
                if y is not None:
                    REQ.append({"updateTextStyle": dict(rng(k, i, i + len(x)), style={"bold": False}, fields="bold")})
                    for sub in y: j = x.index(sub); REQ.append({"updateTextStyle": dict(rng(k, i + j, i + j + len(sub)), style={"bold": True}, fields="bold")})
            else: REQ.append({"deleteText": rng(k, i, x)})
    OPS.clear()


# --- 30 s numbers ---
for r, k, c0 in CELL:
    for j in range(3):
        key = (S, r, c0 + 2 * j + 1); new = P(N30[k][j])
        if N[key]["text"].strip() != new: REQ.extend(gen.cell_edit(key, N[key], new))
for lab, (bar, k, j) in LAB.items():
    new = P(N30[k][j])
    if N[lab]["text"].strip() != new: REQ.extend(gen.cell_edit(lab, N[lab], new))
    h = float(H(N30[k][j])) * 11176.0; top = BASE[j] - h
    REQ.append(gen.tf_req(bar, N[bar], ty=top, h=h)); REQ.append(gen.tf_req(lab, N[lab], ty=top - 228600))
d1 = float(H(C1["k2"])) - float(H(N30["C"][1]))
rep("acc42chart_89", P(B30["C"][1]), P(N30["C"][1])); rep("acc42chart_89", f"{float(H(C1['k2'])) - float(H(B30['C'][1])):.1f}%p", f"{d1:.1f}%p")
rep("h4f7758df5ea63f9f_0_201", P(B30["all"][2]), P(N30["all"][2]))
raw = N["h4f7758df5ea63f9f_0_201"]["raw"]; t = f"\n입장 후 재실 판정 {R30en}로 늦어짐 (60초 모델 {R60en})"
ins("h4f7758df5ea63f9f_0_201", len(raw) - 1, t, bold=[R30en])
# --- delays ---
rep("rt_pro_b", "5초 이내", f"{R60en} 안에")
rep("rt_con_b", "약 60초", R60ex)
rep("h4f7758df5ea63f9f_0_192", "약 60초", R60ex)
raw = N["h4f7758df5ea63f9f_0_199"]["raw"]; p2 = "입장 후 재실 판정은 60초 모델과 같이 5초 이내 감지\n"; a2 = raw.index(p2)
dele("h4f7758df5ea63f9f_0_199", a2, a2 + len(p2), p2)
t = f": {R30ex} (60초 모델 {R60ex})"; ins("h4f7758df5ea63f9f_0_199", raw.index("딜레이 감소") + len("딜레이 감소"), t, bold=[R30ex])
LIM = "h36d3379fb85ca886_3_332"
rep(LIM, "약 60초", R60ex); rep(LIM, "약 45초", R30ex); rep(LIM, P(B30["all"][2]), P(N30["all"][2]))
raw = N[LIM]["raw"]; ins(LIM, raw.index("에서는 정확도 저하") + len("에서는 정확도 저하"), " (40초 구간 4개 판정으로 더 낮아짐)")
# --- the reasons for the drops ---
base = VV.compute("p_base")
lc_b, lc_n = base[("hard", "lying_ceiling")]["all"], V[("hard", "lying_ceiling")]["all"]
cs_b, cs_n = base[("hard", "ceilfan_still")]["all"], V[("hard", "ceilfan_still")]["all"]
lm_b, lm_n = base[("cond", "env2", "큰 움직임")], V[("cond", "env2", "큰 움직임")]
print("drops: lying ceiling", H(lc_b), "->", H(lc_n), "| ceiling fan + still", H(cs_b), "->", H(cs_n), "| env2 large move", H(lm_b), "->", H(lm_n))
REQ.append({"insertText": {"objectId": "p47_why", "insertionIndex": len(N["p47_why"]["raw"]) - 1,
                           "text": f"\n40초 구간 4개가 모두 재실이어야 재실로 판정하므로, 호흡이 약한 구간이 하나라도 있으면 부재로 판정됨 (60초 창 하나로 판정하면 {Q(lc_b)}%)"}})
REQ.append({"insertText": {"objectId": "p48_why", "insertionIndex": len(N["p48_why"]["raw"]) - 1,
                           "text": f"\n40초 구간 4개 중 하나라도 부재로 판정되면 부재가 되어 정확도가 더 낮아짐 (60초 창 하나로 판정하면 {Q(cs_b)}%)"}})
for k in ("p47_why", "p48_why"):
    f = N[k]; x, y, w, h = gen.geo(f); REQ.append(gen.tf_req(k, f, h=h + 300000))
NOTE = f"※ 큰 움직임 {Q(lm_n)}%: 멈춤 없이 계속 움직인 분은 로봇청소기처럼 보여 40초 구간 하나가 부재로 판정됨 (60초 창 하나로 판정하면 {Q(lm_b)}%)"
REQ += [{"createShape": {"objectId": "cm43_note", "shapeType": "TEXT_BOX", "elementProperties": {"pageObjectId": "h1dcc368025deaaba_0_327",
         "size": {"width": {"magnitude": 7620000, "unit": "EMU"}, "height": {"magnitude": 260000, "unit": "EMU"}},
         "transform": {"scaleX": 1, "scaleY": 1, "translateX": 778900, "translateY": 4780000, "unit": "EMU"}}}},
        {"insertText": {"objectId": "cm43_note", "insertionIndex": 0, "text": NOTE}},
        {"updateTextStyle": {"objectId": "cm43_note", "textRange": {"type": "ALL"}, "fields": "fontFamily,fontSize,foregroundColor",
                             "style": {"fontFamily": "Noto Sans KR", "fontSize": {"magnitude": 8, "unit": "PT"}, "foregroundColor": {"opaqueColor": {"rgbColor": {"red": 0.129, "green": 0.129, "blue": 0.129}}}}}},
        {"updateParagraphStyle": {"objectId": "cm43_note", "textRange": {"type": "ALL"}, "fields": "lineSpacing", "style": {"lineSpacing": 110}}},
        {"updateShapeProperties": {"objectId": "cm43_note", "fields": "contentAlignment,autofit.autofitType", "shapeProperties": {"contentAlignment": "TOP", "autofit": {"autofitType": "NONE"}}}}]
raw = N["calib_note"]["raw"]; assert raw.count("40초 구간 4개가 모두") == 1
ins("calib_note", raw.index("40초 구간 4개가 모두") + len("40초 구간 4개"), "(30초 모델은 20초 구간 4개)")
flush()
# --- speaker notes ---
NID = json.load(open("notes_ids.json"))
NOTE30 = "30초 모델도 11-30에 같은 판정(30초 창 안의 20초 구간 4개, 7초 대신 약 4초 간격)으로 다시 계산함."
for slide in ("h4f7758df5ea63f9f_0_187", "h36d3379fb85ca886_3_363", "s30_slide"):
    nid = NID[slide]; raw = N[nid]["raw"]; old = "30초 모델 수치는 기존 모델, 기존 판정 그대로임."
    if old in raw:
        i = raw.index(old); REQ += [{"deleteText": {"objectId": nid, "textRange": {"type": "FIXED_RANGE", "startIndex": i, "endIndex": i + len(old)}}},
                                    {"insertText": {"objectId": nid, "insertionIndex": i, "text": NOTE30}}]
ADD = {"rt_slide": f"[11-30 수정] 입장, 퇴장 지연을 측정한 범위로 바꿈: 입장 {R60en}(입장 {en60[2]}회), 퇴장 {R60ex}(퇴장 {ex60[2]}회). Day 1, Day 2, 데모, Discussion 1에서 판정 창 끝 기준, 보드 계산 시간 별도. 보드 판정 시간(1.88 s)은 보드에 접속할 수 없어 다시 재지 못함.\n",
       "h4f7758df5ea63f9f_0_187": f"[11-30 수정] 30초 모델 수치와 지연을 같은 판정으로 다시 계산함. 30초 모델 입장 {R30en}, 퇴장 {R30ex}. 입장이 60초 모델보다 늦어 한계로 옮김.\n",
       "lim_pg": f"[11-30 수정] 지연을 측정한 범위(60초 모델 퇴장 {R60ex}, 30초 모델 퇴장 {R30ex})로 바꾸고, 30초 모델 전체 정확도를 같은 판정으로 다시 계산함. 판정 방식 때문에 어려운 자세에서 정확도가 더 낮아진다는 내용을 넣음.\n",
       "h4f7758df5ea63f9f_0_79": f"[11-30 수정] 판정 방식 때문에 정확도가 낮아진 이유를 세 번째 줄로 넣음 (60초 창 하나로 판정하면 {Q(lc_b)}%).\n",
       "h4f7758df5ea63f9f_0_95": f"[11-30 수정] 판정 방식 때문에 정확도가 낮아진 이유를 세 번째 줄로 넣음 (60초 창 하나로 판정하면 {Q(cs_b)}%).\n",
       "h1dcc368025deaaba_0_327": f"[11-30 수정] 큰 움직임이 {Q(lm_b)}%에서 {Q(lm_n)}%로 낮아진 이유를 표 아래에 넣음. 틀린 분은 1분 내내 움직임이 큰 상태로 이어진 분이었음.\n",
       "h36d3379fb85ca886_3_363": "[11-30 수정] 30초 막대와 문장을 같은 판정으로 다시 계산함.\n",
       "s30_slide": "[11-30 수정] 30초 열을 같은 판정으로 다시 계산함.\n",
       "calib_slide": "[11-30 수정] 30초 모델의 판정 구간(20초 구간 4개)을 아래 설명에 넣음.\n"}
missing = [x for x in list(ADD) + ['s30_slide', 'h36d3379fb85ca886_3_363'] if x not in NID]; assert not missing, missing
for slide, text in ADD.items(): REQ.append({"insertText": {"objectId": NID[slide], "insertionIndex": 0, "text": text}})
print(len(REQ), "requests")
json.dump(REQ, open(sys.argv[2] if len(sys.argv) > 2 else "b30.json", "w"), ensure_ascii=False)
