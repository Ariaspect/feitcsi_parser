"""Flat view of a deck read (read_presentation with text + geometry): {key: dict(page, where, text, size, transform)},
key = objectId, or (objectId, r, c) for a table cell. Text keeps its trailing newline stripped."""
import json


def txt(t):
    return "".join(e.get("textRun", {}).get("content", "") for e in (t or {}).get("textElements", []))


def load(path):
    d = json.load(open(path)); d = d.get("content", d); F = {}; order = []

    def el(e, pg, where, pid):
        base = dict(page=pg, pid=pid, where=where, size=e.get("size"), transform=e.get("transform"))
        if "shape" in e:
            F[e["objectId"]] = dict(base, text=txt(e["shape"].get("text")).rstrip("\n"), raw=txt(e["shape"].get("text")), kind=e["shape"].get("shapeType")); order.append(e["objectId"])
        elif "table" in e:
            F[e["objectId"]] = dict(base, text="", raw="", kind="TABLE")
            for r, row in enumerate(e["table"].get("tableRows", [])):
                for c, cell in enumerate(row.get("tableCells", [])):
                    k = (e["objectId"], r, c); lc = cell.get("location"); F[k] = dict(base, text=txt(cell.get("text")).rstrip("\n"), raw=txt(cell.get("text")), kind="CELL", loc=None if lc is None else (lc.get("rowIndex", 0), lc.get("columnIndex", 0))); order.append(k)
        elif "elementGroup" in e:
            for ch in e["elementGroup"].get("children", []): el(ch, pg, where, pid)
        else:
            F[e["objectId"]] = dict(base, text="", raw="", kind="OTHER")
    for i, s in enumerate(d["slides"], 1):
        for e in s.get("pageElements", []): el(e, i, "body", s["objectId"])
        for e in s.get("slideProperties", {}).get("notesPage", {}).get("pageElements", []): el(e, i, "notes", s["objectId"])
    return d["revisionId"], F, order
