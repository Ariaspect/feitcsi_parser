"""Batch 2 (11-28): floor training reference with the install minutes among the candidates (user via lg_csi_general).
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

p2 = "h7701e02d4fbee395_1_19"; rat(p2, "88.8%", "89.0%"); rat(p2, "7.9%p", "9.4%p")
B19, K19 = 4412689.0, (4412689.0 - 1452589.0) / 40
for b, tx, v, lab, ltx, old in (("vbar24bar0_1", 1361899.555, 81.3, "vbar24value0_1", 1236007.38, "81.9%"), ("vbar24bar1_1", 3191324.555, 97.6, "vbar24value1_1", 3059732.78, "95.2%"),
                                 ("vbar24bar2_1", 5020749.555, 90.0, "vbar24value2_1", 4889157.68, "90.6%"), ("vbar24bar4_1", 6850174.555, 89.0, "vbar24value4_1", 6730843.48, "88.8%")):
    bar(b, 0.0944, tx, v, B19, K19, 60, lab, 0.2132, 0.1072, ltx, 321600, old)
for b, tx, v, lab, ltx, old in (("p24_bar0_0", 596392.595, 88.7, "p24_val0_0", 425847.5, "89.1%"), ("p24_bar1_0", 1715599.3425, 98.1, "p24_val1_0", 1545054.2475, "97.0%"),
                                 ("p24_bar2_0", 2834806.09, 93.6, "p24_val2_0", 2664260.995, "94.0%"), ("p24_bar4_0", 3953994.6, 93.5, "p24_val4_0", 3783449.5, "93.4%")):
    bar(b, 0.0994, tx, v, 4481995.0, 28779.3, 0, lab, 0.2132, 0.0853, ltx, 266476, old)
T20 = "h3935d6d5117594b7_15_100"
for r, c, o, n in ((1, 2, "81.9%", 81.3), (1, 3, "89.1%", 88.7), (2, 2, "95.2%", 97.6), (2, 3, "97.0%", 98.1), (3, 2, "90.6%", 90.0), (3, 3, "94.0%", 93.6), (4, 2, "88.8%", 89.0), (4, 3, "93.4%", 93.5)):
    cell(T20, r, c, o, P(n))
rat("h4f7758df5ea63f9f_0_187", "93.4% → 87.4%", "93.5% → 87.9%")
rat("lim_pg", "89.1~97.0%", "88.7~98.1%"); rat("lim_pg", "93.4%에서 87.4%로", "93.5%에서 87.9%로")
p34 = "h3935d6d5117594b7_15_84"
for o, n in (("88.8%", "89.0%"), ("81.9%, 95.2%, 90.6%", "81.3%, 97.6%, 90.0%"), ("7.9%p", "9.4%p"), ("89.1~97.0%", "88.7~98.1%")): rat(p34, o, n)
for r, o, n in ((1, "85.0%", 90.0), (2, "90.0%", 87.5), (3, "90.0%", 91.7), (5, "93.3%", 88.9), (6, "70.0%", 74.2), (7, "91.7%", 86.7), (12, "89.6%", 89.7)): cell("h36d3379fb85ca886_3_210", r, 3, o, P(n))
for r, o, n in ((1, "75.0", 85.0), (2, "80.0", 75.0), (3, "70.0", 75.0), (6, "85.0", 90.0), (7, "85.0", 70.0), (8, "95.0", 90.0), (9, "81.9", 81.3)): cell("h1dcc368025deaaba_0_579", r, 3, o, Q(n))
for r, o, n in ((5, "85.0", 95.0), (7, "95.0", 100), (8, "95.2", 97.6)): cell("h1dcc368025deaaba_0_331", r, 3, o, Q(n))
for r, o, n in ((1, "85.0", 90.0), (5, "90.0", 80.0), (9, "90.6", 90.0)): cell("h1c056d24b64585c7_8_39", r, 3, o, Q(n))
K44 = 11176.0
for b, tx, v, base, lab, lsx, ltx, old in (
        ("acc42chart_20", 3162300, 97.6, 2311400, "acc42chart_21", 0.1714, 3117918.5525, "97.2%"), ("acc42chart_25", 4762500, 100, 2311400, "acc42chart_26", 0.1714, 4635100.2275, "98.1%"),
        ("acc42chart_57", 1130300, 81.3, 4241800, "acc42chart_58", 0.1711, 1007751.76, "81.9%"), ("acc42chart_62", 2730500, 97.6, 4241800, "acc42chart_63", 0.1711, 2642602.6625, "95.2%"),
        ("acc42chart_64", 3162300, 78.4, 4241800, "acc42chart_65", 0.1711, 3003418.4075, "78.0%"), ("acc42chart_67", 4330700, 90.0, 4241800, "acc42chart_68", 0.1711, 4197523.4875, "90.6%"),
        ("acc42chart_69", 4762500, 81.9, 4241800, "acc42chart_70", 0.1711, 4644930.15, "81.6%")):
    bar(b, 0.0931, tx, v, base, K44, 0, lab, lsx, 0.0847, ltx, 228600, old)
for r, c, o, n in ((2, 4, "81.9%", 81.3), (2, 6, "89.1%", 88.7),
                   (3, 3, "97.2%", 97.6), (3, 4, "95.2%", 97.6), (3, 5, "78.0%", 78.4), (3, 6, "97.0%", 98.1), (3, 7, "88.3%", 88.7),
                   (4, 3, "98.1%", 100), (4, 4, "90.6%", 90.0), (4, 5, "81.6%", 81.9), (4, 6, "94.0%", 93.6), (4, 7, "88.1%", 89.1),
                   (5, 3, "98.3%", 99.0), (5, 4, "88.8%", 89.0), (5, 5, "78.8%", 79.0), (5, 6, "93.4%", 93.5), (5, 7, "87.4%", 87.9)):
    cell("s30_l1m", r, c, o, P(n))
for b, tx, v, lab, lsx, ltx, old in (("acc44chart_64", 1551950, 81.3, "acc44chart_65", 0.1763, 1425292.8, "81.9%"), ("acc44chart_69", 3157250, 97.6, "acc44chart_70", 0.1763, 3098382.3, "95.2%"),
                                      ("acc44chart_74", 4762550, 90.0, "acc44chart_75", 0.1771, 4669579.5, "90.6%")):
    bar(b, 0.0847, tx, v, 4241800, K44, 0, lab, lsx, 0.0847, ltx, 228600, old)
for r, c, o, n in ((1, 2, "81.9%", 81.3), (1, 3, "89.1%", 88.7), (2, 2, "95.2%", 97.6), (2, 3, "97.0%", 98.1), (3, 2, "90.6%", 90.0), (3, 3, "94.0%", 93.6), (4, 2, "88.8%", 89.0), (4, 3, "93.4%", 93.5)):
    cell("acc_r", r, c, o, P(n))
# notes: one line on top for the install-in change; two batch-1 sentences that are no longer true are rewritten
L2 = "[11-28 수정] 학습한 방의 기준 분(특징마다 가장 조용한 10%)을 고를 때 설치 직후 빈방 분도 후보에 넣는 방식으로 다시 계산해 수치를 바꿈.\n"
NEW = "새 보정 방식(학습한 방은 특징마다 가장 조용한 10%의 분, 판정할 방은 라벨 없이 고른 움직임, 호흡이 가장 작은 5분을 기준으로 잡고 학습한 방들의 MAD로 나눔)"
old19 = f"[11-27 수정] 환경별 정확도를 {NEW}으로 다시 계산해 막대와 수치를 바꿈. 작은 방은 그대로임."
renote("SLIDES_API50754834_1", old19, L2 + f"[11-27 수정] 환경별 정확도를 {NEW}으로 다시 계산해 막대와 수치를 바꿈.")
old41 = "[11-27 수정] KPI#2 조건별 정확도를 새 보정 방식 결과로 바꿈. KPI#1과 KPI#2 합계는 그대로임."
renote("h1dcc368025deaaba_0_582", old41, L2 + "[11-27 수정] KPI#2 조건별 정확도와 합계를 새 보정 방식 결과로 바꿈. KPI#1은 그대로임.")
for o in ("h7701e02d4fbee395_1_41", "h36d3379fb85ca886_3_324", "h4f7758df5ea63f9f_0_205", "SLIDES_API1493513083_0", "h3935d6d5117594b7_15_92", "h36d3379fb85ca886_3_207",
          "h1dcc368025deaaba_0_332", "h1c056d24b64585c7_8_42", "h36d3379fb85ca886_3_371", "SLIDES_API1887866361_1", "h36d3379fb85ca886_3_358", "SLIDES_API4785931_8"):
    note(o, L2)
s = json.dumps(R, ensure_ascii=False, separators=(",", ":")); open("b2.json", "w").write(s); print(len(R), len(s))
