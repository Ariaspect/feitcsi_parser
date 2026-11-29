"""(11-26 copy: seed 3 of the all-data 13F, fold all12, user "데모영상 판정영상 다시 만들기" after the deck moved to single models)
Demo 17:06-17:14 (11-23): 13F / 15F P every 5 s, replayed from the recorded stream with the saved reference
(the live run's reference), same windows as the Realtime tab (61 s ending 0.5 s before the newest frame)."""
import sys, glob, json, time
import numpy as np, pandas as pd
sys.path.insert(0, "/home/cyphy/feitcsi_parser-wt-ml")
from backend import mtk, stream_phys as SP, tfm_phys as TP, tfm_phys_fast as TF, realtime_presence as RP
OUT = "/tmp/claude-1000/-home-cyphy-feitcsi-parser-wt-ml/fa963124-939d-4e6f-93f8-1515da3c59dc/scratchpad/rtp"
E = np.load(f"{OUT}/tfm_phys_all12_seq13pw.npz"); M = "seq13pw"
TP.FOLD[M]["all12"] = {k: E[f"{M}_all12_{k}"].astype(float) for k in ("mu", "sd", "pool")}
NETS = [{k: E[f"{M}_all12_s{s}_{k}"].astype(float) for k in TP._PARAMS} for s in range(TP.SEEDS)]
cat = OUT + "/demo.bin"
with open(cat, "wb") as o:
    for f in sorted(glob.glob("/home/cyphy/csi_stream/20261123/hard/demo/stream_*_seg_*.bin")): o.write(open(f, "rb").read())
s0 = mtk.MTKIndex(OUT + "/s1450.bin"); st0 = np.asarray(s0._stamps, np.int64)
rows = [r for r in json.load(open(OUT + "/status_1546.json"))["presence"]["rows"] if "seq15pwu" in r and st0[0] <= r["first_stamp"] <= st0[-1]]
off = np.median([r["t"] - r["first_stamp"] / 1e3 - 61 for r in rows])          # same stream (1795413023149)
z = np.load("/home/cyphy/.cache/csi-realtime/reference.npz"); ch = [str(c) for c in z["channels"]]
refs = {m: SP.Reference(m, [X[[ch.index(c) for c in TP.META["models"][m]["channels"]]] for X in z["minutes"]]) for m in RP.MODELS}
i = mtk.MTKIndex(cat); st = np.asarray(i._stamps, np.int64)
ring = SP.FrameRing(keep_s=1000); ring.ingest(cat, i, np.arange(i.count))
ts = lambda s: time.mktime(time.strptime("2026-11-23 " + s, "%Y-%m-%d %H:%M:%S"))
res = []
end = ts("17:06:00")
while end <= ts("17:14:05"):
    G = ring.window(int((end - off) * 1000))
    if G and G["complete"]:
        s = TF.series_grid(G, RP.CHANNELS)
        X = np.array([s["S"][c] for c in RP.CHANNELS], float)
        X13 = X[[RP.CHANNELS.index(c) for c in TP.META["models"][M]["channels"]]]
        TP.NETS[M]["all12"] = NETS; pm = SP.judge(X13, refs[M], "all12")["p"]
        TP.NETS[M]["all12"] = [NETS[3]]; p3 = SP.judge(X13, refs[M], "all12")["p"]
        res.append(dict(t=end, p13=p3, p13_mean5=pm, frames=G["frames"]))
    end += 5
df = pd.DataFrame(res); df.to_csv(OUT + "/demo_replay_s3.csv", index=False)
print(len(df), time.strftime("%T", time.localtime(df.t.iloc[0])), time.strftime("%T", time.localtime(df.t.iloc[-1])))
