"""Final-round features (the deployed code, breathing lines every 1 s, 61-s windows) of the 11-30 comparison for Day 2 / hard runs / demo and the live install reference (as round 1's
v2_extract_d.py: the deck's window ends, each stream's wall offset from the live rows), in parallel over window chunks:
each worker rebuilds the ring from the frames its chunk needs. Out: scratchpad v3/feat3/{scnD,refD}.npz."""
import sys, glob, json, collections
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "/home/cyphy/feitcsi_parser-wt-ml")
from backend import mtk, stream_phys as SP, tfm_phys as TP, tfm_phys_fast as TF, tfm_series as TS
TS.BS_HOP = 1.0
CH1 = TP.META["models"]["seq13pw"]["channels"]

SPD = Path("/tmp/claude-1000/-home-cyphy-feitcsi-parser-wt-ml/fa963124-939d-4e6f-93f8-1515da3c59dc/scratchpad")
OUT = SPD / "v5" / "feat5"; OUT.mkdir(parents=True, exist_ok=True); CAT = SPD / "v2" / "cat"
BREATHS = {"bs1": None}
ends_all = pd.read_csv(SPD / "cropmin" / "scn_D.csv").t.to_numpy()
live = [r for r in json.load(open(SPD / "rtp" / "status_1546.json"))["presence"]["rows"] if "seq15pwu" in r]
ref = np.load("/home/cyphy/.cache/csi-realtime/reference.npz")


def job(a):
    cat, off, items = a
    i = mtk.MTKIndex(cat); st = np.asarray(i._stamps, np.int64); out = []
    lo = int((items[0][0] - 62 - off) * 1000); j0 = int(np.searchsorted(st, lo, "left"))
    ring = SP.FrameRing(keep_s=10_000); j = j0
    for e, kind in items:
        k = int(np.searchsorted(st, int((e - off + 2) * 1000), "right"))
        if k > j: ring.ingest(cat, i, np.arange(j, k)); j = k
        e1 = e if kind == "w" else e + 1.0                       # the reference minute: [first, first + 61) as live
        G = ring.window(int((e1 - off) * 1000), 61.0)
        if not (G and G["complete"]):
            continue
        s = TF.series_grid(G, CH1)
        if s is not None:
            tt = G["tt"]; out.append(dict(t=e, kind=kind, rate=(len(tt) - 1) / float(tt[-1] - tt[0]), X5_bs1=TP.matrix(s["S"], "seq13pw")))
    return out


if __name__ == "__main__":
    jobs = []
    for cat in sorted(CAT.glob("cat_*.bin")):
        if cat.stat().st_size == 0: continue
        sid = cat.stem.split("_stream_")[-1]
        i = mtk.MTKIndex(cat); st = np.asarray(i._stamps, np.int64)
        if not len(st): continue
        inside = [r["t"] - r["first_stamp"] / 1e3 - 61 for r in live if st[0] <= r["first_stamp"] <= st[-1]]
        if sid.endswith("1795413023149") and not inside: inside = [1795399377.6660001]
        if not inside: continue
        off = float(np.median(inside)); w0, w1 = st[0] / 1e3 + off, st[-1] / 1e3 + off
        items = sorted([(float(e), "w") for e in ends_all if w0 + 61 <= e <= w1] + [(float(f) + 60.0, "r") for f in ref["first_wall"] if w0 <= f and f + 61 <= w1])
        for c in range(0, len(items), 30):
            jobs.append((str(cat), off, items[c:c + 30]))
    with Pool(10) as pl:
        rows = [x for r in pl.map(job, jobs) for x in r]
    for kind, name in (("w", "scnD"), ("r", "refD")):
        rr = sorted({r["t"]: r for r in rows if r["kind"] == kind}.values(), key=lambda r: r["t"])
        d = {"t": np.array([r["t"] for r in rr]), "rate": np.array([r["rate"] for r in rr])}
        d["X5_bs1"] = np.stack([r["X5_bs1"] for r in rr])
        np.savez_compressed(OUT / f"{name}.npz", **d); print(name, len(rr), flush=True)
