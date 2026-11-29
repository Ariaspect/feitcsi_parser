"""Appendix page 'small room, home' dataset counts (user 11-26: fix the 270 to what training used): one column per room,
small room = every gt_tables env1 capture (340 = 270 Data picks + 70 leftovers), home = every env3 capture of
ml_heads_train (275). Counts by condition from those files (checked on lg 11-26)."""
import json
K1, K2 = "h1dcc368025deaaba_0_297", "h1dcc368025deaaba_0_299"
SMALL1 = ["작은 방", "70", "20", "20", "20", "130분"]; HOME1 = ["가정집", "54", "20", "20", "21", "115분"]
SMALL2 = ["작은 방", "20", "20", "40", "30", "20", "40", "20", "20", "210분"]; HOME2 = ["가정집"] + ["20"] * 8 + ["160분"]
OLD1 = ["측정 (분)", "50", "20", "20", "20", "110분"]; OLD2 = ["측정 (분)"] + ["20"] * 8 + ["160분"]
GREY = {"red": 0.8156863, "green": 0.8156863, "blue": 0.8156863}; WHITE = {"red": 1, "green": 1, "blue": 1}
R = []
base = "로봇청소기 작동 + 정적 재실 및 작은 움직임"
R.append({"deleteText": {"objectId": K2, "cellLocation": {"rowIndex": 2, "columnIndex": 0}, "textRange": {"type": "FIXED_RANGE", "startIndex": len(base), "endIndex": len(base) + 2}}})
def swap(t, r, c, old, new):
    if old == new: return []
    loc = {"rowIndex": r, "columnIndex": c}
    return [{"insertText": {"objectId": t, "cellLocation": loc, "insertionIndex": 0, "text": new}},
            {"deleteText": {"objectId": t, "cellLocation": loc, "textRange": {"type": "FIXED_RANGE", "startIndex": len(new), "endIndex": len(new) + len(old)}}}]
for t, old, new in ((K1, OLD1, SMALL1), (K2, OLD2, SMALL2)):
    for r, (o, n) in enumerate(zip(old, new)): R += swap(t, r, 1, o, n)
for t, vals, widths in ((K1, HOME1, (1650000, 700000, 700000)), (K2, HOME2, (3450000, 762000, 762000))):
    R.append({"insertTableColumns": {"tableObjectId": t, "cellLocation": {"rowIndex": 0, "columnIndex": 1}, "insertRight": True, "number": 1}})
    last = len(vals) - 1
    for r, v in enumerate(vals):
        loc = {"rowIndex": r, "columnIndex": 2}
        R.append({"insertText": {"objectId": t, "cellLocation": loc, "insertionIndex": 0, "text": v}})
        R.append({"updateTextStyle": {"objectId": t, "cellLocation": loc, "textRange": {"type": "ALL"}, "style": {
            "fontFamily": "Noto Sans KR", "fontSize": {"magnitude": 10, "unit": "PT"}, "bold": r in (0, last),
            "foregroundColor": {"opaqueColor": {"rgbColor": {"red": 0, "green": 0, "blue": 0}}}}, "fields": "fontFamily,fontSize,bold,foregroundColor"}})
        R.append({"updateParagraphStyle": {"objectId": t, "cellLocation": loc, "textRange": {"type": "ALL"}, "style": {"alignment": "CENTER" if r == 0 else "START"}, "fields": "alignment"}})
    R.append({"updateTableCellProperties": {"objectId": t, "tableRange": {"location": {"rowIndex": 0, "columnIndex": 2}, "rowSpan": 1, "columnSpan": 1},
              "tableCellProperties": {"tableCellBackgroundFill": {"solidFill": {"color": {"rgbColor": GREY}}}, "contentAlignment": "TOP"}, "fields": "tableCellBackgroundFill.solidFill.color,contentAlignment"}})
    R.append({"updateTableCellProperties": {"objectId": t, "tableRange": {"location": {"rowIndex": 1, "columnIndex": 2}, "rowSpan": last, "columnSpan": 1},
              "tableCellProperties": {"tableCellBackgroundFill": {"solidFill": {"color": {"rgbColor": WHITE}}}, "contentAlignment": "TOP"}, "fields": "tableCellBackgroundFill.solidFill.color,contentAlignment"}})
    for i, w in enumerate(widths):
        R.append({"updateTableColumnProperties": {"objectId": t, "columnIndices": [i], "tableColumnProperties": {"columnWidth": {"magnitude": w, "unit": "EMU"}}, "fields": "columnWidth"}})
json.dump(R, open("p36_counts.json", "w"), ensure_ascii=False); print(len(R))
