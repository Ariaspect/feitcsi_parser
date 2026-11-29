"""GT column (부재 / 재실) right before the accuracy column of every time-interval table and condition table (user 11-27),
plus slide 13 condition labels. Same object IDs in both decks. cyphy session 2026-11-27."""
import json, sys
G = (0.8156863, 0.8156863, 0.8156863); G40 = (0.8, 0.8, 0.8); W = (1, 1, 1); RED = (0.64705884, 0.015686275, 0.2)
# table, insert right of column c, GT per row (row 0 = header), new widths, header fill, vertical alignment, rows drawn red
T = [("h6809bff125179836_0_46", 2, "GT 재실 재실 부재 재실 재실 재실 부재 재실 -", [2382475, 701650, 539800, 600000, 868975], G, "TOP", ()),
     ("h4f7758df5ea63f9f_0_13", 2, "GT 부재 재실 재실 부재 재실 재실 부재 재실 -", [2382475, 701650, 539800, 600000, 868925], G, "TOP", ()),
     ("h1dcc368025deaaba_0_393", 2, "GT 부재 재실 부재", [1493225, 746400, 657575, 600000, 864925], G, "TOP", ()),
     ("h4f7758df5ea63f9f_0_90", 0, "GT 재실 재실 재실 재실 -", [1899950, 500000, 1000000], G, "MIDDLE", ()),
     ("h4f7758df5ea63f9f_0_107", 0, "GT 부재 부재 부재 부재 -", [1674350, 500000, 1000000], G, "MIDDLE", ()),
     ("h4f7758df5ea63f9f_0_82", 0, "GT 재실 재실 재실 재실 -", [2311200, 500000, 1000000], G, "MIDDLE", ()),
     ("h4f7758df5ea63f9f_0_98", 0, "GT 재실 재실 재실 재실 -", [2116950, 500000, 1000000], G, "MIDDLE", ()),
     ("p45_tab", 1, "GT 부재 부재 부재", [1000000, 2000000, 500000, 800000], G, "MIDDLE", (3,)),
     ("h4f7758df5ea63f9f_0_251", 2, "GT 부재 재실 재실 재실 재실 부재 -", [976725, 900000, 2164125, 500000, 1050000, 1050000], G, "TOP", ()),
     ("h36d3379fb85ca886_3_209", 1, "GT 부재 재실 재실 재실 재실 -", [677425, 1467150, 500000, 875100], G40, "TOP", ()),
     ("h36d3379fb85ca886_3_210", 1, "GT 부재 재실 부재 재실 재실 부재 재실 재실 재실 부재 재실 -", [583900, 2142650, 500000, 790575], G40, "TOP", ()),
     ("h1dcc368025deaaba_0_578", 1, "GT 부재 재실 재실 재실 -", [683875, 1124675, 500000, 929600], G, "TOP", ()),
     ("h1dcc368025deaaba_0_579", 1, "GT 부재 재실 부재 재실 재실 부재 재실 재실 -", [644375, 2152150, 500000, 793375], G, "TOP", ()),
     ("h1dcc368025deaaba_0_330", 1, "GT 부재 재실 재실 재실 -", [683875, 1094725, 500000, 791800], G, "TOP", ()),
     ("h1dcc368025deaaba_0_331", 1, "GT 부재 부재 재실 재실 부재 재실 재실 -", [644375, 2152150, 500000, 823300], G, "TOP", ()),
     ("h1c056d24b64585c7_8_38", 1, "GT 부재 재실 재실 재실 -", [683875, 1094725, 500000, 743875], G, "TOP", ()),
     ("h1c056d24b64585c7_8_39", 1, "GT 부재 재실 부재 재실 재실 부재 재실 재실 -", [644375, 2352150, 500000, 711325], G, "TOP", ())]
rgb = lambda c: {"red": c[0], "green": c[1], "blue": c[2]}
def gt_requests():
    R = []
    for t, c, vals, widths, hf, va, red in T:
        v = vals.split(); n = len(v); k = c + 1
        R.append({"insertTableColumns": {"tableObjectId": t, "cellLocation": {"rowIndex": 0, "columnIndex": c}, "insertRight": True, "number": 1}})
        for i, w in enumerate(widths):
            R.append({"updateTableColumnProperties": {"objectId": t, "columnIndices": [i], "tableColumnProperties": {"columnWidth": {"magnitude": w, "unit": "EMU"}}, "fields": "columnWidth"}})
        R.append({"updateTableCellProperties": {"objectId": t, "tableRange": {"location": {"rowIndex": 0, "columnIndex": k}, "rowSpan": 1, "columnSpan": 1},
                                                "tableCellProperties": {"tableCellBackgroundFill": {"solidFill": {"color": {"rgbColor": rgb(hf)}}}, "contentAlignment": va},
                                                "fields": "tableCellBackgroundFill.solidFill.color,contentAlignment"}})
        R.append({"updateTableCellProperties": {"objectId": t, "tableRange": {"location": {"rowIndex": 1, "columnIndex": k}, "rowSpan": n - 1, "columnSpan": 1},
                                                "tableCellProperties": {"tableCellBackgroundFill": {"solidFill": {"color": {"rgbColor": rgb(W)}}}, "contentAlignment": va},
                                                "fields": "tableCellBackgroundFill.solidFill.color,contentAlignment"}})
        for r, txt in enumerate(v):
            loc = {"rowIndex": r, "columnIndex": k}; bold = r == 0 or txt == "-" or r in red
            R.append({"insertText": {"objectId": t, "cellLocation": loc, "text": txt, "insertionIndex": 0}})
            R.append({"updateTextStyle": {"objectId": t, "cellLocation": loc, "textRange": {"type": "ALL"},
                                          "style": {"fontFamily": "Noto Sans KR", "fontSize": {"magnitude": 10, "unit": "PT"}, "bold": bold,
                                                    "foregroundColor": {"opaqueColor": {"rgbColor": rgb(RED if r in red else (0, 0, 0))}}},
                                          "fields": "fontFamily,fontSize,bold,foregroundColor"}})
            R.append({"updateParagraphStyle": {"objectId": t, "cellLocation": loc, "textRange": {"type": "ALL"}, "style": {"alignment": "CENTER" if r == 0 else "START"}, "fields": "alignment"}})
    return R

def p13_requests():
    R = []; P = "cto_extra4"; L, Rb = "cto_extra4_e1", "h1dcc368025deaaba_0_548"
    # left box: the scenario label, 빈 방 -> 빈방
    R.append({"insertText": {"objectId": L, "text": "\n일상 재실 (시나리오): 실생활 속 재실", "insertionIndex": 81}})
    R.append({"replaceAllText": {"containsText": {"text": "빈 방", "matchCase": True}, "replaceText": "빈방", "pageObjectIds": [P]}})
    # right box: every KPI#2 condition label, grouped by GT
    R.append({"deleteText": {"objectId": Rb, "textRange": {"type": "FIXED_RANGE", "startIndex": 27, "endIndex": 46}}})
    lines = ["실험 기기: 로봇청소기, 선풍기, 실링팬", "재실", "\t로봇청소기 + 사람", "\t고정 선풍기 + 정적 재실", "\t고정 선풍기 + 작은 움직임", "\t회전 선풍기 + 정적 재실",
             "\t회전 선풍기 + 작은 움직임", "\t회전 선풍기 + 일상 재실 (시나리오)", "\t실링팬 + 일상 재실 (시나리오)", "부재", "\t로봇청소기 (빈방)", "\t고정 선풍기 (빈방)",
             "\t회전 선풍기 (빈방)", "\t실링팬 (빈방)"]
    text = "\n".join(lines); s0 = 27
    R.append({"insertText": {"objectId": Rb, "text": text, "insertionIndex": s0}})
    R.append({"updateTextStyle": {"objectId": Rb, "textRange": {"type": "FIXED_RANGE", "startIndex": s0, "endIndex": s0 + len(text)},
                                  "style": {"fontSize": {"magnitude": 10.5, "unit": "PT"}, "bold": False, "foregroundColor": {"opaqueColor": {"rgbColor": rgb((0, 0, 0))}}},
                                  "fields": "fontSize,bold,foregroundColor"}})
    pos = s0
    for ln in lines:
        if ln in ("재실", "부재"):
            R.append({"updateTextStyle": {"objectId": Rb, "textRange": {"type": "FIXED_RANGE", "startIndex": pos, "endIndex": pos + len(ln)}, "style": {"bold": True}, "fields": "bold"}})
        pos += len(ln) + 1
    R.append({"updateParagraphStyle": {"objectId": Rb, "textRange": {"type": "FIXED_RANGE", "startIndex": s0, "endIndex": s0 + len(text)}, "style": {"alignment": "START"}, "fields": "alignment"}})
    R.append({"createParagraphBullets": {"objectId": Rb, "textRange": {"type": "FIXED_RANGE", "startIndex": s0, "endIndex": s0 + len(text)}, "bulletPreset": "BULLET_DISC_CIRCLE_SQUARE"}})
    # boxes a little taller, content from the top; device photos smaller, bottom right
    for o, sx, tx, ty in ((L, 1.4604, 190775, 971175), (Rb, 1.1871, 5210775, 970950)):
        R.append({"updatePageElementTransform": {"objectId": o, "applyMode": "ABSOLUTE", "transform": {"scaleX": sx, "scaleY": 1.0897, "shearX": 0, "shearY": 0, "translateX": tx, "translateY": ty, "unit": "EMU"}}})
    R.append({"updateShapeProperties": {"objectId": Rb, "shapeProperties": {"contentAlignment": "TOP"}, "fields": "contentAlignment"}})
    R.append({"updatePageElementTransform": {"objectId": "h4f7758df5ea63f9f_0_269", "applyMode": "ABSOLUTE", "transform": {"scaleX": 39.3195 * 0.58, "scaleY": 28.8122 * 0.58, "shearX": 0, "shearY": 0, "translateX": 7300000, "translateY": 3500000, "unit": "EMU"}}})
    R.append({"updatePageElementTransform": {"objectId": "h4f7758df5ea63f9f_0_270", "applyMode": "ABSOLUTE", "transform": {"scaleX": 35.0654 * 0.52, "scaleY": 35.0654 * 0.52, "shearX": 0, "shearY": 0, "translateX": 7980000, "translateY": 3450000, "unit": "EMU"}}})
    return R

if __name__ == "__main__":
    which = sys.argv[1]
    R = p13_requests() if which == "p13" else gt_requests()
    s = json.dumps(R, ensure_ascii=False, separators=(",", ":")); open(f"{which}.json", "w").write(s); print(which, len(R), len(s))
