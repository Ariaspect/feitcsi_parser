"""Scenarios A, B, C judged every 5 s on the last 61 s (user 11-24: same as scenario D) by the 13F trained on all env1 +
env2 data (env2data13/tfm_phys_all12_seq13pw.npz, fold all12), through backend.stream_phys.judge. Series by
backend.tfm_phys.series on [t0, t0 + 61) of the capture file. References as the 1-min scores: A = env3's five install
empties, C = env3-1's, B = its own minutes 0-4 (a window never uses a reference minute it overlaps). Check: 60 s pieces at
the minute starts must reproduce the 1-min P of all12_seq13pw_abc.pkl. Out: data/env2data13/scn5s_<A|B|C>.csv."""
import sys; sys.path.insert(0, "/home/lg_csi/feitcsi_parser-ml"); sys.path.insert(0, "/home/lg_csi/ml_lab/scripts")
import os; os.environ["OMP_NUM_THREADS"] = "1"; sys.argv = ["x"]
import warnings; warnings.simplefilter("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from pathlib import Path
from backend import mtk, tfm_phys as TP, stream_phys as SP
M = "seq13pw"; OUT = "/home/lg_csi/ml_lab/data/env2data13"; CAP = "/home/lg_csi/lg_csi_captures"
E = np.load(f"{OUT}/tfm_phys_all12_{M}.npz")
TP.FOLD[M]["all12"] = {k: E[f"{M}_all12_{k}"].astype(float) for k in ("mu", "sd", "pool")}
TP.NETS[M]["all12"] = [{k: E[f"{M}_all12_s{s}_{k}"].astype(float) for k in TP._PARAMS} for s in range(TP.SEEDS)]
SCN = {"A": (f"{CAP}/20261022/20261022_172809.bin", 2220, "env3"), "B": (f"{CAP}/20261022/20261022_183500.bin", 900, None),
       "C": (f"{CAP}/20261023/20261023_132301.bin", 9442, "env3-1")}
_IDX = {}


def series(a):
    path, t0, t1 = a
    if path not in _IDX: _IDX.clear(); _IDX[path] = mtk.MTKIndex(Path(path))
    s = TP.series(path, t0, t1, _IDX[path], channels=TP.META["models"][M]["channels"])
    return a, TP.matrix(s["S"], M)


def run(jobs):
    jobs = sorted(jobs)
    with Pool(6) as pl: return dict(pl.map(series, jobs, chunksize=8))


if __name__ == "__main__":
    import pickle
    abc = pd.read_pickle(f"{OUT}/all12_{M}_abc.pkl")
    refs = {}
    for name, (path, dur, room) in SCN.items():
        if room:
            keys = TP.META["ref_keys"][room]
            R = run([(f"{CAP}/{k[:8]}/{k}.bin", 0.0, 61.0) for k in keys]); refs[name] = SP.Reference(M, list(R.values()))
    Bref = run([(SCN["B"][0], 60.0 * i, 60.0 * i + 60) for i in range(5)])
    # check: 60 s pieces at minute starts vs the 1-min P (A: minutes WA, B: 0-14 with leave-same-minute-out)
    import cy_short_eval as S
    PA = np.mean([abc[s]["A"] for s in abc], 0); PB = np.mean([abc[s]["B"] for s in abc], 0)
    chkA = run([(SCN["A"][0], 60.0 * w, 60.0 * w + 60) for w in S.WA])
    pA = [SP.judge(chkA[(SCN["A"][0], 60.0 * w, 60.0 * w + 60)], refs["A"], "all12")["p"] for w in S.WA]
    chkB = run([(SCN["B"][0], 60.0 * w, 60.0 * w + 60) for w in range(15)])
    pB = []
    for w in range(15):
        mins = [Bref[(SCN["B"][0], 60.0 * i, 60.0 * i + 60)] for i in range(5) if i != w]
        pB.append(SP.judge(chkB[(SCN["B"][0], 60.0 * w, 60.0 * w + 60)], SP.Reference(M, mins), "all12")["p"])
    print("check A max|dP| vs 1-min", float(np.abs(np.array(pA) - PA).max()), " B", float(np.abs(np.array(pB) - PB).max()), flush=True)
    for name, (path, dur, room) in SCN.items():
        t0s = np.arange(0.0, dur - 61 + 1e-6, 5.0)
        X = run([(path, t0, t0 + 61.0) for t0 in t0s]); rows = []
        for t0 in t0s:
            x = X[(path, t0, t0 + 61.0)]
            if room: ref = refs[name]
            else:
                mins = [Bref[(path, 60.0 * i, 60.0 * i + 60)] for i in range(5) if not (60.0 * i < t0 + 61 and t0 < 60.0 * i + 60)]
                ref = SP.Reference(M, mins)
            rows.append(dict(t0=t0, t1=t0 + 61.0, p=SP.judge(x, ref, "all12")["p"]))
        pd.DataFrame(rows).to_csv(f"{OUT}/scn5s_{name}.csv", index=False); print(name, len(rows), "windows", flush=True)
