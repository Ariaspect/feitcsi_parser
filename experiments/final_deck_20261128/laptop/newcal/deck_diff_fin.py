"""Structural diff of the two decks (new = 보정수정후, old = 최종발표): slide order, elements added / removed, text, transforms,
styles, table cells, images, notes. Prints one line per difference, grouped by slide."""
import json, sys
def load(f):
    d = json.load(open(f))["content"]; return d["revisionId"], d["slides"]
rn, N = load("fin_new.json"); ro, O = load("fin_old.json"); print("rev new", rn, "old", ro, "slides", len(N), len(O))
def flat(els, out=None, parent=None):
    out = {} if out is None else out
    for e in els:
        out[e["objectId"]] = (e, parent)
        if "elementGroup" in e: flat(e["elementGroup"].get("children", []), out, e["objectId"])
    return out
def text_of(e):
    if "shape" in e: return "".join(t.get("textRun", {}).get("content", "") for t in e["shape"].get("text", {}).get("textElements", []))
    return None
def runs(e):
    if "shape" not in e: return None
    return [(t["textRun"]["content"], json.dumps(t["textRun"].get("style", {}), sort_keys=True)) for t in e["shape"].get("text", {}).get("textElements", []) if "textRun" in t]
def paras(e):
    if "shape" not in e: return None
    return [json.dumps(t["paragraphMarker"], sort_keys=True) for t in e["shape"].get("text", {}).get("textElements", []) if "paragraphMarker" in t]
def cells(e):
    if "table" not in e: return None
    t = e["table"]; out = {"cols": [c["columnWidth"]["magnitude"] for c in t["tableColumns"]], "rows": t["rows"], "columns": t["columns"]}
    out["cells"] = [[("".join(x["textRun"]["content"] for x in c.get("text", {}).get("textElements", []) if "textRun" in x),
                      json.dumps([x["textRun"].get("style", {}) for x in c.get("text", {}).get("textElements", []) if "textRun" in x], sort_keys=True),
                      json.dumps(c.get("tableCellProperties", {}), sort_keys=True), c.get("columnSpan"), c.get("rowSpan")) for c in r["tableCells"]] for r in t["tableRows"]]
    return out
def notes(s): return {e["objectId"]: text_of(e) for e in s.get("slideProperties", {}).get("notesPage", {}).get("pageElements", [])}
no = [s["objectId"] for s in O]; nn = [s["objectId"] for s in N]
print("slide order same:", no == nn); print("slides only new:", [x for x in nn if x not in no]); print("slides only old:", [x for x in no if x not in nn])
Om = {s["objectId"]: s for s in O}
for i, s in enumerate(N, 1):
    if s["objectId"] not in Om: continue
    so = Om[s["objectId"]]; fn = flat(s.get("pageElements", [])); fo = flat(so.get("pageElements", [])); diffs = []
    for k in fn:
        if k not in fo: diffs.append(f"  + only new: {k} {next(iter(set(fn[k][0]) - {'objectId','size','transform'}), '')} text={str(text_of(fn[k][0]))[:60]!r}"); continue
        a, b = fn[k][0], fo[k][0]
        if a.get("transform") != b.get("transform") or a.get("size") != b.get("size"): diffs.append(f"  ~ geom {k}: new {a.get('transform')} old {b.get('transform')}")
        if text_of(a) != text_of(b): diffs.append(f"  ~ text {k}: new {text_of(a)[:150]!r} | old {str(text_of(b))[:150]!r}")
        elif runs(a) != runs(b): diffs.append(f"  ~ style {k}")
        if paras(a) != paras(b) and text_of(a) == text_of(b): diffs.append(f"  ~ para {k}")
        if "shape" in a and json.dumps(a["shape"].get("shapeProperties"), sort_keys=True) != json.dumps(b.get("shape", {}).get("shapeProperties"), sort_keys=True): diffs.append(f"  ~ shapeprops {k}")
        ca, cb = cells(a), cells(b)
        if ca != cb:
            if ca and cb and ca["cols"] != cb["cols"]: diffs.append(f"  ~ table cols {k}: new {ca['cols']} old {cb['cols']}")
            if ca and cb and len(ca["cells"]) == len(cb["cells"]):
                for r, (ra, rb) in enumerate(zip(ca["cells"], cb["cells"])):
                    for c, (xa, xb) in enumerate(zip(ra, rb)):
                        if xa[0] != xb[0]: diffs.append(f"  ~ cell {k} r{r} c{c}: new {xa[0]!r} old {xb[0]!r}")
                        elif xa != xb: diffs.append(f"  ~ cellstyle {k} r{r} c{c}")
            elif ca and cb: diffs.append(f"  ~ table shape {k}: rows {len(ca['cells'])} vs {len(cb['cells'])}")
        if "image" in a and a["image"].get("sourceUrl") != b.get("image", {}).get("sourceUrl"): diffs.append(f"  ~ image src {k}")
        if "image" in a and a["image"].get("imageProperties") != b.get("image", {}).get("imageProperties"): diffs.append(f"  ~ image props {k}")
        if "line" in a and a.get("line") != b.get("line"): diffs.append(f"  ~ line {k}")
    for k in fo:
        if k not in fn: diffs.append(f"  - only old: {k} text={str(text_of(fo[k][0]))[:60]!r}")
    na, nb = notes(s), notes(so)
    for k in set(na) | set(nb):
        if (na.get(k) or "") != (nb.get(k) or ""): diffs.append(f"  ~ notes {k}: new {str(na.get(k))[:120]!r} | old {str(nb.get(k))[:120]!r}")
    if diffs: print(f"## slide {i} {s['objectId']}"); print("\n".join(diffs))
