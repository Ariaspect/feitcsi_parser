"""The 11-23 demo judged by the 30 s 13F trained on EVERY env1 + env2 capture (user 11-24): cy_demo30's scnC nets plus
env2's 110 later captures (cy_env2_extra_series[30], both 30 s grid pieces) and env1's 70 leftovers (gt_tables rows outside
the Data pick; series with cy_short_phys_extract at 30 s, offsets 0 / 30), each calibrated with its room's install
reference as the other training pieces. Windows, reference and test calibration as cy_demo30.
Out: data/demo1123/cy_demo30_all.csv. cyphy session 2026-11-24."""
import sys; sys.path.insert(0, "/tmp"); sys.path.insert(0, "/home/lg_csi/ml_lab/scripts")
import os; os.environ["OMP_NUM_THREADS"] = "1"; sys.argv = ["x"]
import numpy as np, pandas as pd
from multiprocessing import Pool
import cy_demo30 as D30
import cy_short_phys_extract as PX
import cy_env2_extra as EX
P, S = D30.P, D30.S
FS = "seq13pw"; CAP = "/home/lg_csi/lg_csi_captures"
SER30 = pd.read_pickle(f"{S.LAB}/cy_env2_extra_series.pkl")[30]


def series30(a):
    stem, y, off = a; r = PX.run((("train", stem, f"{CAP}/{stem[:8]}/{stem}.bin", off, float(off), float(off + 30)), 30, "std")); return stem, y, r


def net_job(a):
    seed, L1, REF, TEST = a; s = P.data(30, FS, "f5", "std"); name, trr = S.OUTER[D30.OI]
    tr = np.flatnonzero(np.isin(S.ds[s.row], trr) & s.grid); Z = [s.pieces(tr, trr, False)]; y = [S.y[s.row[tr]]]
    for rm, rows, yy in (("env2", SER30, np.ones(len(SER30), int)), ("env1", [r for _, _, r in L1], np.array([v for _, v, _ in L1], int))):
        e = np.flatnonzero(S.ds == rm)[0]; X = EX.model_x(rows, FS, 30); n, K = X.shape[:2]
        Z.append(s.calib(X, np.broadcast_to(s.MED[e], (n, K)), np.broadcast_to(s.MAD[e], (n, K)))); y.append(yy)
    Ztr, ytr = np.concatenate(Z), np.concatenate(y); f = S.transform(Ztr); net = S.train(f(Ztr), ytr, seed, 25, D30.CROP)
    R = np.stack([D30.model_x(x, T, FS) for x, T in REF]); med, mad = S.stats(R)
    sd = np.exp(0.5 * np.log(mad) + 0.5 * np.log(s.pool(trr)))
    X = np.stack([D30.model_x(x, T, FS) for x, T in TEST]); n, K = X.shape[:2]
    return seed, len(ytr), S.pred(net, f(s.calib(X, np.broadcast_to(med, (n, K)), np.broadcast_to(sd, (n, K)))))


if __name__ == "__main__":
    GT = pd.read_csv("/home/lg_csi/feitcsi_parser-ml/data/gt_tables.csv"); G1 = GT[(GT.env == "env1") & ~GT.stem.isin(set(S.D.key))]
    with Pool(6) as pl: L1 = pl.map(series30, [(st, int(y), o) for st, y in zip(G1.stem, G1.y) for o in (0, 30)])
    assert not [st for st, _, r in L1 if "err" in r] and len(L1) == 140
    d0, i0 = D30.first_s(D30.DEMO), D30.first_s(D30.INST)
    ends = np.arange(D30.T_FIRST, D30.T_LAST + 0.1, 5.0)
    J = [(f"t{int(t)}", D30.DEMO, t - 30 - D30.OFF_DEMO - d0, t - D30.OFF_DEMO - d0) for t in ends]
    J += [(f"ref{k}_{o}", D30.INST, fw - D30.OFF_INST - i0 + o, fw - D30.OFF_INST - i0 + o + 30) for k, fw in enumerate(D30.FIRST_WALL) for o in (0, 30)]
    with Pool(6, maxtasksperchild=20) as pl: Rp = dict(pl.map(D30.piece, J, chunksize=2))
    assert not [k for k, r in Rp.items() if "err" in r]
    REF = [(Rp[f"ref{k}_{o}"]["X"], Rp[f"ref{k}_{o}"]["T"]) for k in range(len(D30.FIRST_WALL)) for o in (0, 30)]
    TEST = [(Rp[f"t{int(t)}"]["X"], Rp[f"t{int(t)}"]["T"]) for t in ends]
    with Pool(5, maxtasksperchild=1) as pl: Rn = pl.map(net_job, [(sd, L1, REF, TEST) for sd in S.SEEDS])
    out = {"t": ends}
    for sd, n, p in sorted(Rn, key=lambda r: r[0]): out[f"s{sd}"] = p; print(f"seed {sd}: trained on {n} pieces", flush=True)
    df = pd.DataFrame(out); df["seq13pw"] = df[[f"s{sd}" for sd in S.SEEDS]].mean(1)
    df.to_csv(f"{D30.DIR}/cy_demo30_all.csv", index=False); print("saved", len(df), flush=True)
