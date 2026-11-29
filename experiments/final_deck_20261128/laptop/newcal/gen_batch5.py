"""Batch 5 (11-28): mb candidates of the held-out room include its install minutes; replaces the batch-2 values. Batch 2 (11-28): floor training reference with the install minutes among the candidates (user via lg_csi_general).
Replaces the batch-1 values now in the deck. Values from newcal/deck_newcal_inst_rows.csv (lg cy_deck_newcal_inst.py),
rounded half up as the deck does. Condition tables have the GT column, so their accuracy column is 3."""
import json, sys
R = []
def cell(t, r, c, old, new):
    if old == new: return
    R.append({"insertText": {"objectId": t, "cellLocation": {"rowIndex": r, "columnIndex": c}, "text": new, "insertionIndex": 0}})
    R.append({"deleteText": {"objectId": t, "cellLocation": {"rowIndex": r, "columnIndex": c}, "textRange": {"type": "FIXED_RANGE", "startIndex": len(new), "endIndex": len(new) + len(old)}}})
def box(o, old, new):
    R.append({"insertText": {"objectId": o, "text": new, "insertionIndex": 0}})
    R.append({"deleteText": {"objectId": o, "textRange": {"type": "FIXED_RANGE", "startIndex": len(new), "endIndex": len(new) + len(old)}}})
def tf(o, sx, sy, tx, ty):
    R.append({"updatePageElementTransform": {"objectId": o, "applyMode": "ABSOLUTE", "transform": {"scaleX": sx, "scaleY": round(sy, 6), "shearX": 0, "shearY": 0, "translateX": round(tx, 1), "translateY": round(ty, 1), "unit": "EMU"}}})
P = lambda v: "100%" if v == 100 else f"{v:.1f}%"; Q = lambda v: "100" if v == 100 else f"{v:.1f}"
def bar(o, sx, tx, v, base, k, lo, lab, lsx, lsy, ltx, off, old):
    h = (v - lo) * k; top = base - h; tf(o, sx, h / 3e6, tx, top); tf(lab, lsx, lsy, ltx, top - off); box(lab, old, P(v))
def rat(page, old, new): R.append({"replaceAllText": {"containsText": {"text": old, "matchCase": True}, "replaceText": new, "pageObjectIds": [page]}})
def note(o, text, at=0): R.append({"insertText": {"objectId": o, "text": text, "insertionIndex": at}})
def renote(o, old, new): R.append({"deleteText": {"objectId": o, "textRange": {"type": "FIXED_RANGE", "startIndex": 0, "endIndex": len(old)}}}); note(o, new)

p2 = "h7701e02d4fbee395_1_19"; rat(p2, "89.0%", "88.5%"); rat(p2, "9.4%p", "9.0%p")
B19, K19 = 4412689.0, (4412689.0 - 1452589.0) / 40
for b, tx, v, lab, ltx, old in (("vbar24bar0_1", 1361899.555, 81.9, "vbar24value0_1", 1236007.38, "81.3%"), ("vbar24bar2_1", 5020749.555, 88.1, "vbar24value2_1", 4889157.68, "90.0%"),
                                 ("vbar24bar4_1", 6850174.555, 88.5, "vbar24value4_1", 6730843.48, "89.0%")):
    bar(b, 0.0944, tx, v, B19, K19, 60, lab, 0.2132, 0.1072, ltx, 321600, old)
for b, tx, v, lab, ltx, old in (("p24_bar0_0", 596392.595, 89.1, "p24_val0_0", 425847.5, "88.7%"), ("p24_bar2_0", 2834806.09, 92.5, "p24_val2_0", 2664260.995, "93.6%"),
                                 ("p24_bar4_0", 3953994.6, 93.3, "p24_val4_0", 3783449.5, "93.5%")):
    bar(b, 0.0994, tx, v, 4481995.0, 28779.3, 0, lab, 0.2132, 0.0853, ltx, 266476, old)
T20 = "h3935d6d5117594b7_15_100"
for r, c, o, n in ((1, 2, "81.3%", 81.9), (1, 3, "88.7%", 89.1), (3, 2, "90.0%", 88.1), (3, 3, "93.6%", 92.5), (4, 2, "89.0%", 88.5), (4, 3, "93.5%", 93.3)):
    cell(T20, r, c, o, P(n))
rat("h4f7758df5ea63f9f_0_187", "93.5% → 87.9%", "93.3% → 88.1%")
rat("lim_pg", "88.7~98.1%", "89.1~98.1%"); rat("lim_pg", "93.5%에서 87.9%로", "93.3%에서 88.1%로")
p34 = "h3935d6d5117594b7_15_84"
for o, n in (("89.0%", "88.5%"), ("81.3%, 97.6%, 90.0%", "81.9%, 97.6%, 88.1%"), ("9.4%p", "9.0%p"), ("88.7~98.1%", "89.1~98.1%")): rat(p34, o, n)
for r, o, n in ((1, "90.0%", 91.7), (2, "87.5%", 85.0), (3, "91.7%", 90.0), (5, "88.9%", 77.8), (6, "74.2%", 78.4), (8, "96.7%", 98.3), (12, "89.7%", 89.4)): cell("h36d3379fb85ca886_3_210", r, 3, o, P(n))
for r, o, n in ((2, "75.0", 80.0), (3, "75.0", 70.0), (8, "90.0", 95.0), (9, "81.3", 81.9)): cell("h1dcc368025deaaba_0_579", r, 3, o, Q(n))
for r, o, n in ((1, "90.0", 95.0), (2, "100", 90.0), (5, "80.0", 55.0), (6, "55.0", 70.0), (9, "90.0", 88.1)): cell("h1c056d24b64585c7_8_39", r, 3, o, Q(n))
K44 = 11176.0
for b, tx, v, base, lab, lsx, ltx, old in (
        ("acc42chart_57", 1130300, 81.9, 4241800, "acc42chart_58", 0.1711, 1007751.76, "81.3%"), ("acc42chart_59", 1562100, 76.3, 4241800, "acc42chart_60", 0.1711, 1455158.42, "76.6%"),
        ("acc42chart_67", 4330700, 88.1, 4241800, "acc42chart_68", 0.1711, 4197523.4875, "90.0%"), ("acc42chart_69", 4762500, 83.1, 4241800, "acc42chart_70", 0.1711, 4644930.15, "81.9%")):
    bar(b, 0.0931, tx, v, base, K44, 0, lab, lsx, 0.0847, ltx, 228600, old)
for r, c, o, n in ((2, 4, "81.3%", 81.9), (2, 5, "76.6%", 76.3), (2, 6, "88.7%", 89.1), (2, 7, "85.8%", 85.7),
                   (4, 4, "90.0%", 88.1), (4, 5, "81.9%", 83.1), (4, 6, "93.6%", 92.5), (4, 7, "89.1%", 89.8),
                   (5, 4, "89.0%", 88.5), (5, 5, "79.0%", 79.3), (5, 6, "93.5%", 93.3), (5, 7, "87.9%", 88.1)):
    cell("s30_l1m", r, c, o, P(n))
for b, tx, v, lab, lsx, ltx, old in (("acc44chart_64", 1551950, 81.9, "acc44chart_65", 0.1763, 1425292.8, "81.3%"), ("acc44chart_74", 4762550, 88.1, "acc44chart_75", 0.1771, 4669579.5, "90.0%")):
    bar(b, 0.0847, tx, v, 4241800, K44, 0, lab, lsx, 0.0847, ltx, 228600, old)
for r, c, o, n in ((1, 2, "81.3%", 81.9), (1, 3, "88.7%", 89.1), (3, 2, "90.0%", 88.1), (3, 3, "93.6%", 92.5), (4, 2, "89.0%", 88.5), (4, 3, "93.5%", 93.3)):
    cell("acc_r", r, c, o, P(n))
L3 = "[11-28 수정 2] 판정할 방의 기준 5분 후보에 그 방의 설치 직후 빈방 5분도 넣어(채점에는 쓰지 않음) 다시 계산해 수치를 바꿈.\n"
for o in ("h7701e02d4fbee395_1_41", "SLIDES_API50754834_1", "h36d3379fb85ca886_3_324", "h4f7758df5ea63f9f_0_205", "SLIDES_API1493513083_0", "h3935d6d5117594b7_15_92",
          "h36d3379fb85ca886_3_207", "h1dcc368025deaaba_0_582", "h1c056d24b64585c7_8_42", "h36d3379fb85ca886_3_371", "SLIDES_API1887866361_1", "h36d3379fb85ca886_3_358", "SLIDES_API4785931_8"):
    note(o, L3)
# slide 11 explanation box: the judging line now names the install minutes among the candidates
rat("h4f7758df5ea63f9f_0_279", "움직임, 호흡이 가장 작은 5분의 중앙값을 빼고, 학습한 방들의 MAD로 나눔", "움직임, 호흡이 가장 작은 5분(설치 직후 빈방 분도 후보)의 중앙값을 빼고, 학습한 방들의 MAD로 나눔")
note("h4f7758df5ea63f9f_0_297", "[11-28 수정 2] 판정할 때 보정 설명에 설치 직후 빈방 분도 기준 5분 후보라는 내용을 넣음.\n")
s = json.dumps(R, ensure_ascii=False, separators=(",", ":")); open("b5.json", "w").write(s); print(len(R), len(s))
