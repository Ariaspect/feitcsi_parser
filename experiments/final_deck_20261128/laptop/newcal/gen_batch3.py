"""Batch 3 (11-28): slide 9 step boxes, slide 11 calibration callout, speaker notes for slides 9-11, 13 and the GT-column
slides. `old` deck: only the slide-13 and GT notes (its numbers and method text stay as they were)."""
import json, sys
deck = sys.argv[1]; R = []
def setbox(o, lines, fs_title=13, fs_body=11.5):
    text = "\n".join(lines); R.append({"deleteText": {"objectId": o, "textRange": {"type": "ALL"}}})
    R.append({"insertText": {"objectId": o, "text": text, "insertionIndex": 0}})
    R.append({"updateTextStyle": {"objectId": o, "textRange": {"type": "ALL"}, "style": {"fontSize": {"magnitude": fs_body, "unit": "PT"}, "bold": False}, "fields": "fontSize,bold"}})
    R.append({"updateTextStyle": {"objectId": o, "textRange": {"type": "FIXED_RANGE", "startIndex": 0, "endIndex": len(lines[0])}, "style": {"fontSize": {"magnitude": fs_title, "unit": "PT"}, "bold": True}, "fields": "fontSize,bold"}})
def note(o, t): R.append({"insertText": {"objectId": o, "text": t, "insertionIndex": 0}})
GT = "[11-28 수정] 정확도 앞에 GT 열(부재 또는 재실)을 추가함."
GT_NOTES = ["h1dcc368025deaaba_0_412", "h4f7758df5ea63f9f_0_15", "h1dcc368025deaaba_0_398", "h4f7758df5ea63f9f_0_94", "h4f7758df5ea63f9f_0_112",
            "h4f7758df5ea63f9f_0_86", "h4f7758df5ea63f9f_0_103", "h3935d6d5117594b7_15_83", "h4f7758df5ea63f9f_0_73"]
COND_NOTES = ["h36d3379fb85ca886_3_207", "h1dcc368025deaaba_0_582", "h1dcc368025deaaba_0_332", "h1c056d24b64585c7_8_42"]   # already hold notes
if deck == "new":
    setbox("h3935d6d5117594b7_4_73", ["기준 5분 선택", "움직임, 호흡이 가장 작은 5분", "(라벨 없이 자동 선택)"])
    setbox("h3935d6d5117594b7_4_74", ["기준값 저장", "판정할 방: 특징별 중앙값", "학습한 방: 조용한 10% 분 기준"])
    setbox("h3935d6d5117594b7_4_75", ["환경 보정 정규화", "(값 − 중앙값) ÷ 학습한 방들의 MAD"])
    o = "h4f7758df5ea63f9f_0_292"; lines = ["판정할 방: 움직임, 호흡이 가장 작은 5분", "학습한 방: 특징마다 가장 조용한 10% 분"]
    R.append({"deleteText": {"objectId": o, "textRange": {"type": "ALL"}}}); R.append({"insertText": {"objectId": o, "text": "\n".join(lines), "insertionIndex": 0}})
    R.append({"updateTextStyle": {"objectId": o, "textRange": {"type": "ALL"}, "style": {"fontSize": {"magnitude": 10.5, "unit": "PT"}}, "fields": "fontSize"}})
    R.append({"updatePageElementTransform": {"objectId": o, "applyMode": "ABSOLUTE", "transform": {"scaleX": 1.0, "scaleY": 0.17, "shearX": 0, "shearY": 0, "translateX": 6049500, "translateY": 3247650, "unit": "EMU"}}})
    note("h3935d6d5117594b7_4_86", "[11-28 수정] 세 단계 상자의 설명을 새 보정 방식(판정할 방은 움직임, 호흡이 가장 작은 5분의 중앙값, 크기는 학습한 방들의 MAD)으로 바꾸고, 아래 보정 전후 그림을 새 보정 방식으로 다시 그림.")
    note("h1dcc368025deaaba_0_262", "[11-28 수정] 그림의 빈 방 보정 단계를 '− 기준 5분 중앙값, ÷ 학습 방 MAD'로, 기준 5분 설명을 '움직임, 호흡이 가장 작은 5분'으로 바꾼 그림으로 교체.")
    note("h4f7758df5ea63f9f_0_297", "[11-28 수정] 보정 설명에 학습한 방의 기준(특징마다 가장 조용한 10%의 분)을 추가함.\n")
note("SLIDES_API1101801329_7", "[11-28 수정] KPI#1, KPI#2 칸에 데이터셋의 조건 라벨을 모두 적음 (KPI#1에 일상 재실 추가, KPI#2에 재실 7개와 부재 4개 조건).")
for o in GT_NOTES: note(o, GT)
for o in COND_NOTES: note(o, GT + ("\n" if deck == "new" else ""))
s = json.dumps(R, ensure_ascii=False, separators=(",", ":")); open(f"b3_{deck}.json", "w").write(s); print(deck, len(R), len(s)); print(s)
