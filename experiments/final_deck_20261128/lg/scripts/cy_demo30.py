"""The 11-23 8-minute demo (17:06-17:14) judged by the 30 s 13F / 15F: cy_short_phys_eval std f5 nets of the scnC fold
(trained on env1 + env2), 15F with pk_u / bs_u missing when the piece holds < 2 swing cycles (cy_short_phys_u30 "nan"),
5 seeds each, retrained exactly as there (each net's scnC predictions are checked against the stored ones).
Reference = the live run's five install windows (14:15:03-14:20:24, reference.npz first_wall) cut into their two 30 s grid
pieces; test calibration as the bench (MAD shrunk w0.5 toward the env1 / env2 install pool). Every 5 s the window
[t - 30, t) of the recorded stream only (cy_short_phys_extract series, N = 31).
Out: data/demo1123/cy_demo30.csv. cyphy session 2026-11-24."""
import sys; sys.path.insert(0, "/tmp"); sys.path.insert(0, "/home/lg_csi/ml_lab/scripts")
import os; os.environ["OMP_NUM_THREADS"] = "1"; sys.argv = ["x"]
import numpy as np, pandas as pd
from multiprocessing import Pool
import cy_short_phys_u30 as U
import cy_short_phys_extract as PX
from backend import mtk
P, S = U.P, U.S
DIR = "/home/lg_csi/ml_lab/data/demo1123"; DEMO, INST = f"{DIR}/demo.bin", f"{DIR}/install.bin"
OFF_DEMO, OFF_INST = 1795399377.6660001, 1795399149.099       # wall - board stamp (s), per stream (checked on replays)
T_FIRST, T_LAST = 1795421160.0, 1795421645.0                   # 17:06:00 .. 17:14:05 window ends
HOP = float(os.environ.get("DEMO_HOP", "5")); FSETS_RUN = os.environ.get("DEMO_FSETS", "seq13pw,seq15pwu").split(",")
FIRST_WALL = [float(v) for v in np.load(f"{DIR}/reference.npz")["first_wall"]]
FSETS = ["seq13pw", "seq15pwu"]; OI = 4; CROP = int(round(31 * 40 / 61))


def first_s(path): return float(np.asarray(mtk.MTKIndex(path)._stamps, np.int64)[0]) / 1e3


def piece(a):
    tag, path, t0, t1 = a; r = PX.run((("demo", tag, path, 0, t0, t1), 30, "std")); return tag, r


def model_x(raw, T, fset):
    """(15, 31) physics series -> the model's channels, log as the bench's Data.X; 15F u-nan rule."""
    x = np.asarray(raw, np.float32).astype(float)
    if fset == "seq15pwu" and T > 15.0: x[U.IU] = np.nan
    m = P.META["models"][fset]; ch = m["channels"]; x = x[[P.PHYS.index(c) for c in ch]]
    logc = [i for i, c in enumerate(ch) if c in m["log_channels"]]
    with np.errstate(invalid="ignore"): x[logc] = np.log(np.clip(x[logc], 1e-6, None))
    return x


def net_job(a):
    fset, seed, REF, TEST = a; U.MODE[0] = "nan"; s = P.data(30, fset, "f5", "std"); name, trr = S.OUTER[OI]
    tr = np.flatnonzero(np.isin(S.ds[s.row], trr) & s.grid)
    te = np.flatnonzero(s.grid & (S.ds[s.row] == "scnC") & ~P.ISREF[s.row])
    Ztr = s.pieces(tr, trr, False); f = S.transform(Ztr); net = S.train(f(Ztr), S.y[s.row[tr]], seed, 25, CROP)
    p_scn = S.pred(net, f(s.pieces(te, trr, True)))
    R = np.stack([model_x(x, T, fset) for x, T in REF]); med, mad = S.stats(R)
    sd = np.exp(0.5 * np.log(mad) + 0.5 * np.log(s.pool(trr)))
    X = np.stack([model_x(x, T, fset) for x, T in TEST]); n, K = X.shape[:2]
    Z = s.calib(X, np.broadcast_to(med, (n, K)), np.broadcast_to(sd, (n, K)))
    return fset, seed, p_scn, S.pred(net, f(Z))


if __name__ == "__main__":
    d0, i0 = first_s(DEMO), first_s(INST)
    ends = np.arange(T_FIRST, T_LAST + 0.1, HOP)
    J = [(f"t{int(t)}", DEMO, t - 30 - OFF_DEMO - d0, t - OFF_DEMO - d0) for t in ends]
    J += [(f"ref{k}_{o}", INST, fw - OFF_INST - i0 + o, fw - OFF_INST - i0 + o + 30) for k, fw in enumerate(FIRST_WALL) for o in (0, 30)]
    with Pool(6, maxtasksperchild=20) as pl: Rp = dict(pl.map(piece, J, chunksize=2))
    err = {k: r["err"] for k, r in Rp.items() if "err" in r}; print("piece errors", err, flush=True); assert not err
    REF = [(Rp[f"ref{k}_{o}"]["X"], Rp[f"ref{k}_{o}"]["T"]) for k in range(len(FIRST_WALL)) for o in (0, 30)]
    TEST = [(Rp[f"t{int(t)}"]["X"], Rp[f"t{int(t)}"]["T"]) for t in ends]
    with Pool(5, maxtasksperchild=1) as pl: Rn = pl.map(net_job, [(fs, sd, REF, TEST) for fs in FSETS_RUN for sd in S.SEEDS])
    old = {}
    for (Dd, fs, rg, arm, oi, sd), o in pd.read_pickle(f"{S.LAB}/cy_short_phys_eval.pkl"):
        if (Dd, fs, rg, arm, oi) == (30, "seq13pw", "f5", "std", OI): old[(fs, sd)] = o["p"]
    for (m, oi, sd), o in U._rp(f"{S.LAB}/cy_short_phys_u30.pkl"):
        if (m, oi) == ("nan", OI): old[("seq15pwu", sd)] = o["p"]
    out = {"t": ends, "T": [T for _, T in TEST]}
    for fs, sd, p_scn, p in Rn:
        print(f"{fs} seed {sd}: scnC max |dP| vs stored {np.abs(p_scn - old[(fs, sd)]).max():.2e}", flush=True)
        out[f"{fs}_s{sd}"] = p
    df = pd.DataFrame(out)
    for fs in FSETS_RUN: df[fs] = df[[f"{fs}_s{sd}" for sd in S.SEEDS]].mean(1)
    df.to_csv(f"{DIR}/cy_demo30" + ("" if HOP == 5 else f"_hop{HOP:g}") + ".csv", index=False); print(df[["t", "T"] + FSETS_RUN].round(3).to_string(), flush=True)
