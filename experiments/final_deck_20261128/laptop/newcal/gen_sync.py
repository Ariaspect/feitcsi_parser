"""Port the non-calibration edits of the newcal deck (fullx_new.json) into the final deck (fullx_old.json) -> sync_old.json."""
import json, difflib, sys
N = json.load(open("fullx_new.json"))["content"]["slides"]; O = json.load(open("fullx_old.json"))["content"]["slides"]
def idx(slides):
    m = {}
    def rec(els, sid):
        for e in els:
            m[e["objectId"]] = (e, sid)
            if "elementGroup" in e: rec(e["elementGroup"].get("children", []), sid)
    for s in slides:
        rec(s.get("pageElements", []), s["objectId"])
        for e in s.get("slideProperties", {}).get("notesPage", {}).get("pageElements", []): m[e["objectId"]] = (e, "notes")
    return m
MN, MO = idx(N), idx(O); R = []
TS = lambda tes: "".join(t["textRun"]["content"] for t in tes if "textRun" in t)
def tes_of(e, cell=None):
    if cell is None: return e["shape"].get("text", {}).get("textElements", [])
    c = [x for x in e["table"]["tableRows"][cell[0]]["tableCells"] if x["location"].get("columnIndex", 0) == cell[1]][0]
    return c.get("text", {}).get("textElements", [])
def text_sync(oid, a, b, cell=None, styles=True):
    new, old = TS(a), TS(b); assert all(ord(ch) < 0x10000 for ch in new + old)
    loc = {"cellLocation": {"rowIndex": cell[0], "columnIndex": cell[1]}} if cell else {}
    if new != old:
        for tag, i1, i2, j1, j2 in reversed(difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes()):
            if tag in ("replace", "delete") and i2 == len(old):     # the final newline cannot be deleted: delete the same text one place left
                assert tag == "delete" and i1 > 0 and old[i1 - 1] == old[i2 - 1], (oid, tag)
                i1 -= 1; i2 -= 1
            if tag in ("replace", "delete"): R.append({"deleteText": {"objectId": oid, **loc, "textRange": {"type": "FIXED_RANGE", "startIndex": i1, "endIndex": i2}}})
            if tag in ("replace", "insert"): R.append({"insertText": {"objectId": oid, **loc, "insertionIndex": i1, "text": new[j1:j2]}})
    if not styles or not new: return
    same = new == old
    ra = [json.dumps(t["textRun"]["style"], sort_keys=True) for t in a if "textRun" in t]; rb = [json.dumps(t["textRun"]["style"], sort_keys=True) for t in b if "textRun" in t]
    pa = [json.dumps(t["paragraphMarker"].get("style"), sort_keys=True) for t in a if "paragraphMarker" in t]; pb = [json.dumps(t["paragraphMarker"].get("style"), sort_keys=True) for t in b if "paragraphMarker" in t]
    if not same and len(set(ra)) == 1 and set(ra) == set(rb) and len(set(pa)) == 1 and set(pa) == set(pb): return
    ob = {(t.get("startIndex", 0), t.get("endIndex"), json.dumps(t.get("textRun", {}).get("style") or t.get("paragraphMarker", {}).get("style"), sort_keys=True)) for t in b}
    pa_new = [json.dumps(t["paragraphMarker"].get("style"), sort_keys=True) for t in a if "paragraphMarker" in t]
    pa_old = [json.dumps(t["paragraphMarker"].get("style"), sort_keys=True) for t in b if "paragraphMarker" in t]
    for t in a:
        key = (t.get("startIndex", 0), t.get("endIndex"), json.dumps(t.get("textRun", {}).get("style") or t.get("paragraphMarker", {}).get("style"), sort_keys=True))
        if same and key in ob: continue
        if not same and "paragraphMarker" in t and len(set(pa_new)) == 1 and set(pa_new) == set(pa_old): continue
        if "textRun" in t:
            st = t["textRun"]["style"]; s0 = t.get("startIndex", 0)
            R.append({"updateTextStyle": {"objectId": oid, **loc, "textRange": {"type": "FIXED_RANGE", "startIndex": s0, "endIndex": t["endIndex"]}, "style": st, "fields": ",".join(st)}})
        elif "paragraphMarker" in t:
            st = {k: v for k, v in t["paragraphMarker"].get("style", {}).items()}; s0 = t.get("startIndex", 0)
            if st: R.append({"updateParagraphStyle": {"objectId": oid, **loc, "textRange": {"type": "FIXED_RANGE", "startIndex": s0, "endIndex": t["endIndex"]}, "style": st, "fields": ",".join(st)}})
def geom(oid):
    a, b = MN[oid][0], MO[oid][0]
    if a["transform"] == b["transform"] and a["size"] == b["size"]: return
    assert a["size"] == b["size"], oid
    R.append({"updatePageElementTransform": {"objectId": oid, "applyMode": "ABSOLUTE", "transform": a["transform"]}})
def outline_w(oid, kind="shape"):
    a = MN[oid][0]; w = (a["shape"]["shapeProperties"] if kind == "shape" else a["image"]["imageProperties"])["outline"]["weight"]
    R.append({("updateShapeProperties" if kind == "shape" else "updateImageProperties"): {"objectId": oid, ("shapeProperties" if kind == "shape" else "imageProperties"): {"outline": {"weight": w}}, "fields": "outline.weight"}})
def shape(oid, g=False): text_sync(oid, tes_of(MN[oid][0]), tes_of(MO[oid][0])); g and geom(oid)
# p12, p13 text
for k in ["rt_pro_b", "rt_con_b", "cto_extra4_e1", "h1dcc368025deaaba_0_548"]: shape(k)
# p20 legend
for k in ["p24_leg_sw0", "p24_leg_t0", "p24_leg_sw1", "p24_leg_t1"]: geom(k)
# p22-24 tables: drop the old GT column (3), the former 실제 상태 column 1 takes the new GT texts
for t in ["h6809bff125179836_0_46", "h4f7758df5ea63f9f_0_13", "h1dcc368025deaaba_0_393"]:
    a, b = MN[t][0], MO[t][0]
    R.append({"deleteTableColumn": {"tableObjectId": t, "cellLocation": {"rowIndex": 0, "columnIndex": 3}}})
    for i, row in enumerate(a["table"]["tableRows"]):
        for c in row["tableCells"]:
            j = c["location"].get("columnIndex", 0); jo = j if j < 3 else j + 1
            ta, tb = tes_of(a, (i, j)), tes_of(b, (i, jo))
            if TS(ta) != TS(tb) or [x.get("textRun", {}).get("style") for x in ta] != [x.get("textRun", {}).get("style") for x in tb]: text_sync(t, ta, tb, (i, j))
            cb = [x for x in b["table"]["tableRows"][i]["tableCells"] if x["location"].get("columnIndex", 0) == jo][0]
            pa, pb = c.get("tableCellProperties", {}), cb.get("tableCellProperties", {})
            if pa != pb:
                f = [k for k in ("tableCellBackgroundFill", "contentAlignment") if pa.get(k) != pb.get(k)]
                R.append({"updateTableCellProperties": {"objectId": t, "tableRange": {"location": {"rowIndex": i, "columnIndex": j}, "rowSpan": 1, "columnSpan": 1},
                                                        "tableCellProperties": {k: pa[k] for k in f}, "fields": ",".join(f)}})
    for j, col in enumerate(a["table"]["tableColumns"]):
        R.append({"updateTableColumnProperties": {"objectId": t, "columnIndices": [j], "tableColumnProperties": {"columnWidth": col["columnWidth"]}, "fields": "columnWidth"}})
# p23, p24, p25, p26, p29-31, p34, p36 shapes
for k in ["h4f7758df5ea63f9f_0_4", "h1dcc368025deaaba_0_394", "h36d3379fb85ca886_3_330", "p47_sit", "p45_sit", "h3935d6d5117594b7_15_88"]: shape(k)
for k in ["h1dcc368025deaaba_0_392", "h1dcc368025deaaba_0_397", "h1c056d24b64585c7_30_18", "h1c056d24b64585c7_30_19", "h1c056d24b64585c7_30_20",
          "h3935d6d5117594b7_15_104", "hs2_sub", "p48_sit", "s34_note"]: shape(k, True)
for k in ["h1dcc368025deaaba_0_393", "h4f7758df5ea63f9f_0_107", "p45_why"]: geom(k)
for k in ["h1dcc368025deaaba_0_396", "h1c056d24b64585c7_30_17", "h3935d6d5117594b7_15_103"]: geom(k); outline_w(k)
geom("h1dcc368025deaaba_0_395"); outline_w("h1dcc368025deaaba_0_395", "image")
# p31 table cells
for i in (1, 2, 3): text_sync("p45_tab", tes_of(MN["p45_tab"][0], (i, 1)), tes_of(MO["p45_tab"][0], (i, 1)), (i, 1))
# p43 widths
for t in ["h1c056d24b64585c7_8_38", "h1c056d24b64585c7_8_39"]:
    for j, col in enumerate(MN[t][0]["table"]["tableColumns"]):
        if col != MO[t][0]["table"]["tableColumns"][j]:
            R.append({"updateTableColumnProperties": {"objectId": t, "columnIndices": [j], "tableColumnProperties": {"columnWidth": col["columnWidth"]}, "fields": "columnWidth"}})
# new text boxes (p25, p26, p29, p30, p31)
for k in ["h64b202d6b2755d0f_0_3", "h64b202d6b2755d0f_0_4", "h64b202d6b2755d0f_0_5", "h64b202d6b2755d0f_0_6", "h64b202d6b2755d0f_0_7"]:
    a, sid = MN[k]; sp = a["shape"]["shapeProperties"]
    R.append({"createShape": {"objectId": k, "shapeType": a["shape"]["shapeType"], "elementProperties": {"pageObjectId": sid, "size": a["size"], "transform": a["transform"]}}})
    R.append({"updateShapeProperties": {"objectId": k, "shapeProperties": {"contentAlignment": sp["contentAlignment"], "autofit": {"autofitType": "NONE"}}, "fields": "contentAlignment,autofit.autofitType"}})
    text_sync(k, tes_of(a), [])
# notes: p13 note text, p20 note cleared
text_sync("SLIDES_API1101801329_7", tes_of(MN["SLIDES_API1101801329_7"][0]), tes_of(MO["SLIDES_API1101801329_7"][0]), styles=False)
assert TS(tes_of(MN["h36d3379fb85ca886_3_324"][0])) == "" and TS(tes_of(MO["h36d3379fb85ca886_3_324"][0]))
R.append({"deleteText": {"objectId": "h36d3379fb85ca886_3_324", "textRange": {"type": "ALL"}}})
json.dump(R, open("sync_old.json", "w"), ensure_ascii=False); print(len(R), "requests")
from collections import Counter; print(Counter(next(iter(r)) for r in R))
