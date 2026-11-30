"""Day 2 / hard runs / demo (the 11-23 stream) for the 11-30 pipeline comparison: the deck's window ends
(cropmin/scn_D.csv t), replayed from the raw stream segments as rtp/all_replay.py does (each stream's wall clock = stamp +
the median offset of the live rows inside it), v1 on the 61-s ring window and v2 (backend/phys_v2, four breathing
variants) on the 60-s window ending at the same time; and the live install reference: the five minutes the Realtime
tab took at 14:15-14:20 (reference.npz first_wall), v1 on [first, first + 61) -- checked equal to the stored reference
-- and v2 on [first, first + 60). Out: scratchpad v2/feat/{scnD,refD}.npz (copied to lg /home/lg_csi/ml_lab/v2/feat)."""
import sys, glob, json, time, collections
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "/home/cyphy/feitcsi_parser-wt-ml")
from backend import af8, mtk, stream_phys as SP, tfm_phys as TP, tfm_phys_fast as TF, tfm_series as TS, phys_v2 as V
from backend.tfm_phys import sync_average

SPD = Path("/tmp/claude-1000/-home-cyphy-feitcsi-parser-wt-ml/fa963124-939d-4e6f-93f8-1515da3c59dc/scratchpad")
OUT = SPD / "v2" / "feat"; OUT.mkdir(parents=True, exist_ok=True); CAT = SPD / "v2" / "cat"; CAT.mkdir(exist_ok=True)
CH1 = TP.META["models"]["seq13pw"]["channels"]
VARIANTS = {"main": (20.0, True), "f15": (15.0, True), "f30": (30.0, True), "raw": (20.0, False)}
ends_all = pd.read_csv(SPD / "cropmin" / "scn_D.csv").t.to_numpy()
live = [r for r in json.load(open(SPD / "rtp" / "status_1546.json"))["presence"]["rows"] if "seq15pwu" in r]
ref = np.load("/home/cyphy/.cache/csi-realtime/reference.npz"); rch = [str(c) for c in ref["channels"]]
DIRS = ["/home/cyphy/csi_stream/20261123/scn"] + [f"/home/cyphy/csi_stream/20261123/hard/{n}" for n in
        ("1_lying_ceiling", "2_lying_side", "3_ceilingfan_still", "4_ceilingfan_empty", "demo")]


def v2_all(G):
    out = V.series_grid(G, V.Config())
    if out is None:
        return None, None
    X = {"main": V.matrix(out["S"])}
    g, fab, _ = V.resample40(G["h1"] / G["h0"], G["tt"])
    T = int(round(out["T"] * V.FS)); w = out["w"]
    Ag = sync_average(g, T) if w != 0 else None
    for k, (fr, rm) in VARIANTS.items():
        if k != "main":
            gb = g - w * Ag if (rm and w != 0) else g
            S = dict(out["S"]); S.update(V.breathing(gb, fab, V.FS, V.WINDOW_S, fr)); X[k] = V.matrix(S)
    gb = g - w * Ag if w != 0 else g
    S = dict(out["S"]); S.update(V.breathing(gb, fab, V.FS, V.WINDOW_S, 20.0, edges="clip")); X["edge"] = V.matrix(S)
    return X, out


_ORIG = af8.resample


def _r40(r, tt):
    """af8.resample's signature on the 40 Hz band-limited grid (phys_v2.resample40 uses the original inside)."""
    af8.resample = _ORIG
    try:
        y, fab, _ = V.resample40(r, tt)
    finally:
        af8.resample = _r40
    return y, fab, V.FS


def v1r(G):
    """The deployed seq13pw channels, unchanged code, on the 40 Hz grid and a 60-token window (attribution step)."""
    TS.N = TF.N = 60; af8.resample = _r40
    try:
        s = TF.series_grid(G, CH1)
    finally:
        af8.resample = _ORIG; TS.N = TF.N = 61
    return None if s is None else TP.matrix(s["S"], "seq13pw")


segs = collections.defaultdict(set)
for d in DIRS:
    for f in glob.glob(d + "/stream_*_seg_*.bin"):
        b = f.rsplit("/", 1)[1]; segs[(d.rsplit("/", 1)[1], b.split("_seg_")[0])].add((b, f))
rows, refrows = [], []
for (dname, sid), files in sorted(segs.items()):
    nums = sorted(int(b.split("_seg_")[1][:5]) for b, _ in files); assert nums == list(range(nums[0], nums[-1] + 1)), (dname, sid)
    cat = CAT / f"cat_{dname}_{sid}.bin"
    if not cat.exists():
        with open(cat, "wb") as o:
            for _, f in sorted(files): o.write(open(f, "rb").read())
    i = mtk.MTKIndex(cat); st = np.asarray(i._stamps, np.int64)
    if not len(st): continue
    inside = [r["t"] - r["first_stamp"] / 1e3 - 61 for r in live if st[0] <= r["first_stamp"] <= st[-1]]
    if sid.endswith("1795413023149") and not inside: inside = [1795399377.6660001]
    if not inside: print(dname, sid, "no live rows inside, skipped", len(st)); continue
    off = float(np.median(inside)); w0, w1 = st[0] / 1e3 + off, st[-1] / 1e3 + off
    ends = sorted(e for e in ends_all if w0 + 61 <= e <= w1)
    refs = [float(f) for f in ref["first_wall"] if w0 <= f and f + 61 <= w1]
    print(dname, sid, time.strftime("%T", time.localtime(w0)), "-", time.strftime("%T", time.localtime(w1)), "windows", len(ends), "ref minutes", len(refs), flush=True)
    jobs = sorted([(e, "w") for e in ends] + [(f + 61.0, "r") for f in refs])
    ring = SP.FrameRing(); j = 0
    for e, kind in jobs:
        k = int(np.searchsorted(st, int((e - off + 2) * 1000), "right"))
        if k > j: ring.ingest(cat, i, np.arange(j, k)); j = k
        G1 = ring.window(int((e - off) * 1000), 61.0)
        e2 = e if kind == "w" else e - 1.0                       # v2 reference minute = [first, first + 60)
        G2 = ring.window(int((e2 - off) * 1000), 60.0)
        if not (G1 and G1["complete"] and G2 and G2["complete"]):
            print("incomplete", kind, e); continue
        s = TF.series_grid(G1, CH1); X2, o = v2_all(G2)
        if s is None or X2 is None:
            print("not finite", kind, e); continue
        r = dict(t=e2, X1=TP.matrix(s["S"], "seq13pw"), X1r=v1r(G2), rate=o["rate"], T=o["T"], w=o["w"], **{f"X2_{k_}": v for k_, v in X2.items()})
        (rows if kind == "w" else refrows).append(r)


def pack(rr, name):
    d = {k: np.array([r[k] for r in rr]) for k in ("t", "rate", "T", "w")}
    d["X1"] = np.stack([r["X1"] for r in rr]); d["X1r"] = np.stack([r["X1r"] for r in rr])
    for k in list(VARIANTS) + ["edge"]:
        d[f"X2_{k}"] = np.stack([r[f"X2_{k}"] for r in rr])
    np.savez_compressed(OUT / f"{name}.npz", **d); print(name, len(rr), flush=True)


rows = sorted({r["t"]: r for r in rows}.values(), key=lambda r: r["t"]); pack(rows, "scnD")
refrows = sorted(refrows, key=lambda r: r["t"]); pack(refrows, "refD")
# v1 reference minutes vs the stored live reference (seq13pw rows of reference.npz)
stored = np.stack([m[[rch.index(c) for c in CH1]] for m in ref["minutes"]])
mine = np.stack([r["X1"] for r in refrows])
print("refD v1 vs stored reference: max |d|", float(np.nanmax(np.abs(mine - stored))), "NaN match", bool((np.isnan(mine) == np.isnan(stored)).all()))
