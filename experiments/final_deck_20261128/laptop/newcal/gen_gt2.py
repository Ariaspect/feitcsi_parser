"""Compact GT-column batch: the inserted column inherits the reference column's cell and text style (checked on p24), so
only insert + every column width + text, and a white fill for summary-row GT cells that would inherit a grey label cell."""
import json, sys
from gen_gt import T
SUMMARY_WHITE = {"h4f7758df5ea63f9f_0_90": [5], "h4f7758df5ea63f9f_0_107": [5], "h4f7758df5ea63f9f_0_82": [5], "h4f7758df5ea63f9f_0_98": [5],
                 "h4f7758df5ea63f9f_0_251": [7], "h36d3379fb85ca886_3_209": [6], "h36d3379fb85ca886_3_210": [12], "h1dcc368025deaaba_0_578": [5],
                 "h1dcc368025deaaba_0_579": [9], "h1dcc368025deaaba_0_330": [5], "h1dcc368025deaaba_0_331": [8], "h1c056d24b64585c7_8_38": [5], "h1c056d24b64585c7_8_39": [9]}
skip_insert = set(sys.argv[2:])          # tables already holding the GT column (widths and text are still set)
R = []
for t, c, vals, widths, hf, va, red in T:
    v = vals.split(); k = c + 1; done = t in skip_insert
    if not done: R.append({"insertTableColumns": {"tableObjectId": t, "cellLocation": {"rowIndex": 0, "columnIndex": c}, "insertRight": True, "number": 1}})
    for i, w in enumerate(widths):
        R.append({"updateTableColumnProperties": {"objectId": t, "columnIndices": [i], "tableColumnProperties": {"columnWidth": {"magnitude": w, "unit": "EMU"}}, "fields": "columnWidth"}})
    if done: continue
    for r, txt in enumerate(v): R.append({"insertText": {"objectId": t, "cellLocation": {"rowIndex": r, "columnIndex": k}, "text": txt}})
    for r in SUMMARY_WHITE.get(t, []):
        R.append({"updateTableCellProperties": {"objectId": t, "tableRange": {"location": {"rowIndex": r, "columnIndex": k}, "rowSpan": 1, "columnSpan": 1},
                                                "tableCellProperties": {"tableCellBackgroundFill": {"solidFill": {"color": {"rgbColor": {"red": 1, "green": 1, "blue": 1}}}}},
                                                "fields": "tableCellBackgroundFill.solidFill.color"}})
s = json.dumps(R, ensure_ascii=False, separators=(",", ":")); open(f"gt_{sys.argv[1]}.json", "w").write(s); print(sys.argv[1], len(R), len(s))
