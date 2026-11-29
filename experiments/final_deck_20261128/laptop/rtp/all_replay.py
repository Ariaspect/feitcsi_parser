"""Every 11-23 recording (2 h scenario, the four hard runs, the demo) replayed every 5 s on the last 61 s (the Realtime
tab's window and series), judged by the deployed 13F (scnC fold) and the extra folds of tfm_phys_extra.npz (env2data:
env2 only, Data counts; scnCb: the same training code on env1 + env2). Reference = the live run's install minutes.
Each stream's wall clock = stamp + its own offset (median over the live rows inside it). Out: all_replay.csv."""
import sys, glob, json, time, collections
import numpy as np, pandas as pd
sys.path.insert(0, "/home/cyphy/feitcsi_parser-wt-ml")
from backend import mtk, stream_phys as SP, tfm_phys as TP, tfm_phys_fast as TF, realtime_presence as RP
OUT = "/tmp/claude-1000/-home-cyphy-feitcsi-parser-wt-ml/fa963124-939d-4e6f-93f8-1515da3c59dc/scratchpad/rtp"
MODELS = ["seq13pw", "seq15pwu"]; FOLDS = ["scnC", "all12"]      # 11-24 second pass: both models, deployed vs all data
for M in MODELS:
    E = np.load(f"{OUT}/tfm_phys_all12_{M}.npz")
    TP.FOLD[M]["all12"] = {k: E[f"{M}_all12_{k}"].astype(float) for k in ("mu", "sd", "pool")}
    TP.NETS[M]["all12"] = [{k: E[f"{M}_all12_s{s}_{k}"].astype(float) for k in TP._PARAMS} for s in range(TP.SEEDS)]
z = np.load("/home/cyphy/.cache/csi-realtime/reference.npz"); ch = [str(c) for c in z["channels"]]
refs = {M: SP.Reference(M, [X[[ch.index(c) for c in TP.META["models"][M]["channels"]]] for X in z["minutes"]]) for M in MODELS}
ts = lambda s: time.mktime(time.strptime("2026-11-23 " + s, "%Y-%m-%d %H:%M:%S"))
live = [r for r in json.load(open(OUT + "/status_1546.json"))["presence"]["rows"] if "seq15pwu" in r]
DIRS = ["/home/cyphy/csi_stream/20261123/scn"] + [f"/home/cyphy/csi_stream/20261123/hard/{n}" for n in
        ("1_lying_ceiling", "2_lying_side", "3_ceilingfan_still", "4_ceilingfan_empty", "demo")]
SPANS = [(ts("14:21:00"), ts("15:45:29"))] + [(ts(s), ts(s) + 300) for s in ("15:55:00", "16:36:00", "16:44:00", "16:52:00")] + [(ts("17:04:59"), ts("17:14:00"))]      # demo: window ends from 17:06:00
segs = collections.defaultdict(set)
for d in DIRS:
    for f in glob.glob(d + "/stream_*_seg_*.bin"):
        b = f.rsplit("/", 1)[1]; segs[(d.rsplit("/", 1)[1], b.split("_seg_")[0])].add((b, f))   # contiguous per folder
res, XS = [], []
for (dname, sid), files in sorted(segs.items()):
    nums = sorted(int(b.split("_seg_")[1][:5]) for b, _ in files); assert nums == list(range(nums[0], nums[-1] + 1)), (dname, sid)
    cat = f"{OUT}/cat_{dname}_{sid}.bin"
    with open(cat, "wb") as o:
        for _, f in sorted(files): o.write(open(f, "rb").read())
    i = mtk.MTKIndex(cat); st = np.asarray(i._stamps, np.int64)
    if not len(st): continue
    inside = [r["t"] - r["first_stamp"] / 1e3 - 61 for r in live if st[0] <= r["first_stamp"] <= st[-1]]
    if sid.endswith("1795413023149") and not inside: inside = [1795399377.6660001]
    if not inside: print(dname, sid, "no live rows inside, skipped", len(st)); continue
    off = float(np.median(inside)); w0, w1 = st[0] / 1e3 + off, st[-1] / 1e3 + off
    ends = [e for a, b in SPANS for e in np.arange(np.ceil((a + 61) / 5) * 5, b + 0.1, 5.0) if w0 + 61 <= e <= w1]
    ends = sorted(set(ends)); print(dname, sid, f"{time.strftime('%T', time.localtime(w0))}-{time.strftime('%T', time.localtime(w1))}", "windows", len(ends), flush=True)
    ring = SP.FrameRing(); j = 0
    for e in ends:
        k = int(np.searchsorted(st, int((e - off + 2) * 1000), "right"))
        if k > j: ring.ingest(cat, i, np.arange(j, k)); j = k
        G = ring.window(int((e - off) * 1000))
        if not (G and G["complete"]): continue
        s = TF.series_grid(G, RP.CHANNELS); X = {M: TP.matrix(s["S"], M) for M in MODELS}
        res.append(dict(t=e, sid=sid, **{f"{M[3:5]}_{f}": SP.judge(X[M], refs[M], f)["p"] for M in MODELS for f in FOLDS})); XS.append(X["seq15pwu"])
np.savez(OUT + "/all_replay2_X.npz", t=np.array([r["t"] for r in res]), X=np.stack(XS))      # raw 15F series per window (13F = first 13)
df = pd.DataFrame(res).sort_values("t").drop_duplicates("t"); df.to_csv(OUT + "/all_replay2.csv", index=False); print(len(df), "windows")
