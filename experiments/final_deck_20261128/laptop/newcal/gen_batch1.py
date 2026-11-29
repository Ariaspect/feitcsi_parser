"""Batch 1 for the new-calibration deck (1RRFsmpj...): numbers, bars, method text, speaker notes. Values from
newcal/deck_newcal_rows.csv (lg cy_deck_newcal.py) and newcal/bylabel_newcal.py. cyphy session 2026-11-27."""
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
    R.append({"updatePageElementTransform": {"objectId": o, "applyMode": "ABSOLUTE", "transform": {"scaleX": sx, "scaleY": sy, "shearX": 0, "shearY": 0, "translateX": tx, "translateY": ty, "unit": "EMU"}}})
def bar(o, sx, tx, v, base, k, lo, lab, lsx, lsy, ltx, off, old):
    h = (v - lo) * k; top = base - h; tf(o, sx, h / 3e6, tx, top); tf(lab, lsx, lsy, ltx, top - off)
    new = ("100%" if v == 100 else f"{v:.1f}%"); box(lab, old, new)
def rat(page, old, new): R.append({"replaceAllText": {"containsText": {"text": old, "matchCase": True}, "replaceText": new, "pageObjectIds": [page]}})
def note(o, text): R.append({"insertText": {"objectId": o, "text": text, "insertionIndex": 0}})
P = lambda v: "100%" if v == 100 else f"{v:.1f}%"

# p2 KPI table
p2 = "h7701e02d4fbee395_1_19"; rat(p2, "98.3%", "99.2%"); rat(p2, "86.1%", "88.8%"); rat(p2, "6.8%p", "7.9%p")
# p11 pipeline callout
rat("h4f7758df5ea63f9f_0_279", "재실 확률이 가장 낮은 5분", "움직임, 호흡이 가장 작은 5분")
# p19 bars, 60-100 % axis
B19, K19 = 4412689.0, (4412689.0 - 1452589.0) / 40
for b, tx, v, lab, ltx, old in (("vbar24bar1_0", 2849049.3875, 98.6, "vbar24value1_0", 2670853.3, "97.9%"), ("vbar24bar1_1", 3191324.555, 95.2, "vbar24value1_1", 3059732.78, "93.6%"),
                                 ("vbar24bar2_0", 4678474.3875, 99.0, "vbar24value2_0", 4521481.0, "97.1%"), ("vbar24bar2_1", 5020749.555, 90.6, "vbar24value2_1", 4889157.68, "84.4%"),
                                 ("vbar24bar4_0", 6507899.4, 99.2, "vbar24value4_0", 6329692.9, "98.3%"), ("vbar24bar4_1", 6850174.555, 88.8, "vbar24value4_1", 6730843.48, "86.1%")):
    bar(b, 0.0944, tx, v, B19, K19, 60, lab, 0.2132, 0.1072, ltx, 321600, old)
# p20 Ours bars (0-100) and the Ours table
for b, tx, v, lab, ltx, old in (("p24_bar1_0", 1715599.3425, 97.0, "p24_val1_0", 1545054.2475, "95.9%"), ("p24_bar2_0", 2834806.09, 94.0, "p24_val2_0", 2664260.995, "89.4%"),
                                 ("p24_bar4_0", 3953994.6, 93.4, "p24_val4_0", 3783449.5, "91.5%")):
    bar(b, 0.0994, tx, v, 4481995.0, 28779.3, 0, lab, 0.2132, 0.0853, ltx, 266476, old)
T20 = "h3935d6d5117594b7_15_100"
for r, olds, news in ((2, ("97.9%", "93.6%", "95.9%"), (98.6, 95.2, 97.0)), (3, ("97.1%", "84.4%", "89.4%"), (99.0, 90.6, 94.0)), (4, ("98.3%", "86.1%", "91.5%"), (99.2, 88.8, 93.4))):
    for c in range(3): cell(T20, r, c + 1, olds[c], P(news[c]))
# p27, p28 text
rat("h4f7758df5ea63f9f_0_187", "91.5% → 84.6%", "93.4% → 87.4%")
rat("lim_pg", "89.1~95.9%", "89.1~97.0%"); rat("lim_pg", "91.5%에서 84.6%로", "93.4%에서 87.4%로")
# p34 summary table
p34 = "h3935d6d5117594b7_15_84"
for o, n in (("98.3%", "99.2%"), ("97.9%, 97.1%", "98.6%, 99.0%"), ("86.1%", "88.8%"), ("93.6%, 84.4%", "95.2%, 90.6%"), ("6.8%p", "7.9%p"), ("89.1~95.9%", "89.1~97.0%"),
             ("재실 확률이 가장 낮게 판단된 5분으로 보정", "움직임과 호흡 신호가 가장 작은 5분으로 보정")): rat(p34, o, n)
# p40 pooled condition tables (env1-3 new + Day 1, 2 unchanged)
for r, o, n in ((1, "97.9%", 99.8), (2, "95.7%", 100), (3, "100%", 98.3), (4, "100%", 97.8), (6, "98.1%", 98.7)): cell("h36d3379fb85ca886_3_209", r, 2, o, P(n))
for r, o, n in ((1, "55.0%", 85.0), (2, "97.5%", 90.0), (3, "98.3%", 90.0), (4, "81.7%", 90.0), (5, "97.8%", 93.3), (6, "75.6%", 70.0), (7, "88.3%", 91.7), (8, "95.0%", 96.7), (12, "87.4%", 89.6)):
    cell("h36d3379fb85ca886_3_210", r, 2, o, P(n))
Q = lambda v: "100" if v == 100 else f"{v:.1f}"
# p41 env1 KPI#2
for r, o, n in ((1, "55.0", 75.0), (2, "95.0", 80.0), (3, "95.0", 70.0), (4, "45.0", 70.0), (6, "90.0", 85.0)): cell("h1dcc368025deaaba_0_579", r, 2, o, Q(n))
# p42 env2
for r, o, n in ((2, "90.0", 100), (4, "100", 96.0), (5, "97.9", 98.6)): cell("h1dcc368025deaaba_0_330", r, 2, o, Q(n))
for r, o, n in ((1, "85.0", 95.0), (5, "100", 85.0), (6, "85.0", 95.0), (7, "90.0", 95.0), (8, "93.6", 95.2)): cell("h1dcc368025deaaba_0_331", r, 2, o, Q(n))
# p43 env3
for r, o, n in ((1, "93.3", 100), (3, "100", 95.0), (5, "97.1", 99.0)): cell("h1c056d24b64585c7_8_38", r, 2, o, Q(n))
for r, o, n in ((1, "25.0", 85.0), (5, "100", 90.0), (9, "84.4", 90.6)): cell("h1c056d24b64585c7_8_39", r, 2, o, Q(n))
# p44 1 min vs 30 s bars (0-100, 100 % = 1117600)
K44 = 11176.0
for b, tx, v, base, lab, lsx, ltx, old in (
        ("acc42chart_15", 1562100, 100, 2311400, "acc42chart_16", 0.1714, 1474180.9175, "98.6%"), ("acc42chart_18", 2730500, 98.6, 2311400, "acc42chart_19", 0.1714, 2669671, "97.9%"),
        ("acc42chart_20", 3162300, 97.2, 2311400, "acc42chart_21", 0.1714, 3117918.5525, "82.4%"), ("acc42chart_23", 4330700, 99.0, 2311400, "acc42chart_24", 0.1714, 4186852.675, "97.1%"),
        ("acc42chart_25", 4762500, 98.1, 2311400, "acc42chart_26", 0.1714, 4635100.2275, "99.0%"),
        ("acc42chart_59", 1562100, 76.6, 4241800, "acc42chart_60", 0.1711, 1455158.42, "75.9%"), ("acc42chart_62", 2730500, 95.2, 4241800, "acc42chart_63", 0.1711, 2642602.6625, "93.6%"),
        ("acc42chart_64", 3162300, 78.0, 4241800, "acc42chart_65", 0.1711, 3003418.4075, "74.0%"), ("acc42chart_67", 4330700, 90.6, 4241800, "acc42chart_68", 0.1711, 4197523.4875, "84.4%"),
        ("acc42chart_69", 4762500, 81.6, 4241800, "acc42chart_70", 0.1711, 4644930.15, "85.0%")):
    bar(b, 0.0931, tx, v, base, K44, 0, lab, lsx, 0.0847, ltx, 228600, old)
# p45 1 min vs 30 s table
T45 = "s30_l1m"
for r, olds, news in ((2, ("100%", "98.6%", "81.9%", "75.9%", "89.1%", "84.9%"), (100, 100, 81.9, 76.6, 89.1, 85.8)),
                      (3, ("97.9%", "82.4%", "93.6%", "74.0%", "95.9%", "78.5%"), (98.6, 97.2, 95.2, 78.0, 97.0, 88.3)),
                      (4, ("97.1%", "99.0%", "84.4%", "85.0%", "89.4%", "90.6%"), (99.0, 98.1, 90.6, 81.6, 94.0, 88.1)),
                      (5, ("98.3%", "92.1%", "86.1%", "78.7%", "91.5%", "84.6%"), (99.2, 98.3, 88.8, 78.8, 93.4, 87.4))):
    for c in range(6): cell(T45, r, c + 2, olds[c], P(news[c]))
# p47 E2E vs Ours bars (Ours, env2 and env3)
for b, tx, v, base, lab, lsx, ltx, old in (("acc44chart_21", 3157250, 98.6, 2311400, "acc44chart_22", 0.1773, 3018300, "97.9%"), ("acc44chart_26", 4762550, 99.0, 2311400, "acc44chart_27", 0.1773, 4623600, "97.1%"),
                                            ("acc44chart_69", 3157250, 95.2, 4241800, "acc44chart_70", 0.1763, 3098382.3, "93.6%"), ("acc44chart_74", 4762550, 90.6, 4241800, "acc44chart_75", 0.1771, 4669579.5, "84.4%")):
    bar(b, 0.0847, tx, v, base, K44, 0, lab, lsx, 0.0847, ltx, 228600, old)
# p48 Feature table
for r, olds, news in ((2, ("97.9%", "93.6%", "95.9%"), (98.6, 95.2, 97.0)), (3, ("97.1%", "84.4%", "89.4%"), (99.0, 90.6, 94.0)), (4, ("98.3%", "86.1%", "91.5%"), (99.2, 88.8, 93.4))):
    for c in range(3): cell("acc_r", r, c + 1, olds[c], P(news[c]))
# p49 calibration summary
p49 = "calib_slide"
rat(p49, "라벨 없이 고른 재실 확률이 가장 낮은 5분", "라벨 없이 고른 움직임, 호흡이 가장 작은 5분")
rat(p49, "학습한 방: 설치 직후 빈방 5분", "학습한 방: 특징마다 가장 조용한 10%의 분 (라벨 없이)")
rat(p49, "÷ 빈방 MAD    E2E", "÷ 빈방 MAD (환경별 평가는 학습한 방들의 MAD)    E2E")
# speaker notes: what was changed (no numbers, user 11-27)
NEW = "새 보정 방식(학습한 방은 특징마다 가장 조용한 10%의 분, 판정할 방은 라벨 없이 고른 움직임, 호흡이 가장 작은 5분을 기준으로 잡고 학습한 방들의 MAD로 나눔)"
N = {"h7701e02d4fbee395_1_41": f"[11-27 수정] 환경별 평가를 {NEW}으로 다시 계산해 KPI#1, KPI#2 결과와 환경별 인식 편차를 바꿈.",
     "h4f7758df5ea63f9f_0_297": "[11-27 수정] 보정 기준 설명을 '재실 확률이 가장 낮은 5분'에서 '움직임, 호흡이 가장 작은 5분'으로 바꿈.",
     "SLIDES_API50754834_1": f"[11-27 수정] 환경별 정확도를 {NEW}으로 다시 계산해 막대와 수치를 바꿈. 작은 방은 그대로임.",
     "h36d3379fb85ca886_3_324": f"[11-27 수정] Ours 막대와 Ours 세부 성능 표를 {NEW}의 결과로 바꿈. PoC 수치는 그대로임.\n",
     "h4f7758df5ea63f9f_0_205": "[11-27 수정] '정확도 하락'의 1분, 30초 전체 정확도를 새 보정 방식 결과로 바꿈. 30초 모델도 같은 보정 방식으로 다시 학습함.",
     "SLIDES_API1493513083_0": "[11-27 수정] 학습 외 환경 정확도 범위와 30초 판정의 전체 정확도 비교를 새 보정 방식 결과로 바꿈.",
     "h3935d6d5117594b7_15_92": "[11-27 수정] KPI#1, KPI#2 결과와 근거의 환경별 수치, 환경별 인식 편차와 근거 범위를 새 보정 방식 결과로 바꿈. 학습 기간 근거 문구를 새 기준 선택 방식으로 바꿈. 실생활 시나리오 수치는 그대로임.",
     "h36d3379fb85ca886_3_207": "[11-27 수정] 세 환경(작은 방, 큰 방, 가정집) 부분을 새 보정 방식 결과로 바꿔 조건별 정확도와 전체를 다시 계산함. Day 1, Day 2 부분은 기존 보정 그대로라 일상 재실, 회전 선풍기 + 일상 재실, 실링팬 행은 그대로임.",
     "h1dcc368025deaaba_0_582": "[11-27 수정] KPI#2 조건별 정확도를 새 보정 방식 결과로 바꿈. KPI#1과 KPI#2 합계는 그대로임.",
     "h1dcc368025deaaba_0_332": "[11-27 수정] KPI#1, KPI#2 조건별 정확도와 합계를 새 보정 방식 결과로 바꿈.",
     "h1c056d24b64585c7_8_42": "[11-27 수정] KPI#1, KPI#2 조건별 정확도와 합계를 새 보정 방식 결과로 바꿈.",
     "h36d3379fb85ca886_3_371": "[11-27 수정] 세 환경의 1분, 30초 막대와 수치를 새 보정 방식 결과로 바꿈. 30초 모델도 같은 보정 방식으로 다시 학습함. Day 1, Day 2는 그대로임.",
     "SLIDES_API1887866361_1": "[11-27 수정] 환경별 행과 전체 행의 1분, 30초 수치를 새 보정 방식 결과로 바꿈. 30초 모델도 같은 보정 방식으로 다시 학습함. 시나리오 행은 그대로임.",
     "h36d3379fb85ca886_3_358": "[11-27 수정] Ours 막대 중 세 환경 부분을 새 보정 방식 결과로 바꿈. E2E와 Day 1, Day 2는 그대로임.",
     "SLIDES_API4785931_8": "[11-27 수정] Feature 모델 표의 환경별 행과 전체 행을 새 보정 방식 결과로 바꿈. E2E 표와 Day 1, Day 2 행은 그대로임.",
     "SLIDES_API1441129472_1": "[11-27 수정] Ours 환경별 행의 보정 기준을 새 방식으로 바꾸고, 아래 설명에 환경별 평가는 학습한 방들의 MAD로 나눈다는 내용을 넣음."}
for o, t in N.items(): note(o, t)
json.dump({"requests": R, "writeControl": {"requiredRevisionId": sys.argv[1]}}, open("newcal/batch1.json", "w"), ensure_ascii=False)
print(len(R), "requests")
