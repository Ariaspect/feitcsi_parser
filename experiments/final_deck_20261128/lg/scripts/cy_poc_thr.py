"""LG PoC threshold from the env1 + env2 data set, as our model is trained (user 11-25: "우리 모델처럼 환경 1,2 데이터셋으로
threshold 찾은다음에 그걸로 데모영상 판정"). Rows = the 13F all-data training set (e2e meta_40: bench rows of env1 / env2, sets loeo +
env2_later + unused, install references out = 882 captures). Per capture: the PoC's per-record statistic (poc_fast.stats =
poc_stats.py value for value) and its max over the minute; the PoC calls movement when it exceeds the threshold, so a capture is
judged occupied when it does at least once. Threshold = the 0.1 dB grid value with the best balanced accuracy over env1 + env2.
Out: data/env2data13/poc_thr.csv (per capture max) and poc_thr.json. cyphy session 2026-11-25."""
import sys, json
sys.path.insert(0, "/home/lg_csi/ml_lab/scripts"); sys.path.insert(0, "/home/lg_csi/ml_lab/data/e2e")
import numpy as np, pandas as pd
from multiprocessing import Pool
import poc_fast as F


def job(a):
    i, path = a
    try:
        t, s = F.stats(path); return i, float(np.nanmax(s)) if np.isfinite(s).any() else np.nan, len(s)
    except Exception as e:
        return i, np.nan, -1


if __name__ == "__main__":
    M = pd.read_csv("/home/lg_csi/ml_lab/data/e2e/out/meta_40.csv", dtype={"row_id": str, "key": str})
    M["reference"] = M.reference.astype(str).eq("True")
    D = M[(M.part == "bench") & M.room.isin(["env1", "env2"]) & M.set.isin(["loeo", "env2_later", "unused"]) & ~M.reference].reset_index(drop=True)
    print(len(D), D.groupby(["room", "set"]).size().to_dict(), flush=True)
    with Pool(6) as p: R = sorted(p.map(job, list(enumerate(D.path)), chunksize=4))
    D["smax"] = [r[1] for r in R]; D["nrec"] = [r[2] for r in R]
    print("failed", int((D.nrec < 0).sum()), "nan", int(D.smax.isna().sum()), flush=True)
    D.to_csv("/home/lg_csi/ml_lab/data/env2data13/poc_thr.csv", index=False)
    q = D[D.smax.notna()]; y = q.y.to_numpy() == 1
    grid = np.round(np.arange(5.0, 45.01, 0.1), 1); res = []
    for thr in grid:
        occ = q.smax.to_numpy() > thr; tpr = (occ & y).sum() / y.sum(); tnr = (~occ & ~y).sum() / (~y).sum()
        res.append((thr, 0.5 * (tpr + tnr), (occ == y).mean(), tpr, tnr))
    R = pd.DataFrame(res, columns=["thr", "bal", "acc", "occ_acc", "empty_acc"]); b = R.loc[R.bal.idxmax()]
    print(R.iloc[::20].round(3).to_string(index=False)); print("best", b.round(4).to_dict())
    ok = (q.smax > b.thr) == (q.y == 1)
    per = {r: {"KPI1": round(100 * ok[(q.room == r) & (q.obj == 0)].mean(), 1), "KPI2": round(100 * ok[(q.room == r) & (q.obj == 1)].mean(), 1),
               "all": round(100 * ok[q.room == r].mean(), 1), "n": int((q.room == r).sum())} for r in ("env1", "env2")}
    print(per)
    json.dump({"thr": float(b.thr), "balanced": float(b.bal), "acc": float(b.acc), "per_room": per, "n": int(len(q))}, open("/home/lg_csi/ml_lab/data/env2data13/poc_thr.json", "w"))
