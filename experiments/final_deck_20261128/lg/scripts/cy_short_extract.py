"""Shorter captures (user 11-13: "1분 캡처를 30초 또는 15초로 줄인다면"). The deployed Transformer's 17 channels
(backend.tfm_series, values identical to the training arrays) computed on a window of D seconds ONLY -- nothing outside
the short capture is read, as a real D-second capture would be.
  variant "std"    backend.tfm_series as deployed (FarSense 10 s windows every 2 s; bs_* 20 s windows every 4 s;
                   swing period from the 10..30 s lags that fit; N = D + 1 seconds; a FarSense series too short for one
                   window, pk_diff on g(t) - g(t - T) with T ~ 10-14 s in a 15 s capture, is NaN)
  variant "adapt"  windows scaled to the capture: FarSense every 1 s (held 1 s); bs_* window min(20, 2D/3) s every 2 s
                   (15 s -> 10 s windows, 30 s -> 20 s); everything else as std
Windows: one-minute captures (env1 / env2 / env3 / env3-1, ml_heads_train) at offsets k*HOP inside [0, 60]; the
scenario C session (20261023_132301) minutes, scenario A (20261022_172809, lgg_scnA_41 w) and B (20261022_183500, 15
minutes): the minute's non-overlapping D-second pieces only. D = 60 (std only; checks the pipeline against the stored
series), 30 (HOP 10), 15 (HOP 5); test pieces = offsets multiple of D.
Out: data/cy_short_series_<variant>_<D>.pkl = list of dict(part, key, off, X (17, D+1), T). cyphy session 2026-11-13."""
import sys, os, warnings
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, "/home/lg_csi/feitcsi_parser-ml"); sys.path.insert(0, "/home/lg_csi/ml_lab/scripts")
ARG = sys.argv[1:]; sys.argv = ["x"]
import numpy as np, pandas as pd
from multiprocessing import Pool
from pathlib import Path
from backend import af8, af8_env1 as E, breath_components as BC, farsense, mtk
from backend import tfm_series as TS
CAP = Path("/home/lg_csi/lg_csi_captures"); LAB = "/home/lg_csi/ml_lab/data"
SCN = CAP / "20261023/20261023_132301.bin"; A_ = CAP / "20261022/20261022_172809.bin"; B_ = CAP / "20261022/20261022_183500.bin"
CH = TS.CH


def series(path, t0, t1, idx, D, var):
    N = int(D) + 1; TS.N = N
    fs_hop = 1.0 if var == "adapt" else 2.0
    bs_w = min(20.0, 2 * D / 3) if var == "adapt" else 20.0; bs_hop = 2.0 if var == "adapt" else 4.0
    TS.FS_HOP = fs_hop; TS.BS_HOP = bs_hop; BC.WINDOW_SECONDS = bs_w

    def fs_windows(g, fab, fs, t_off):
        try:
            return _fs(g, fab, fs, t_off)
        except ValueError:                       # too short for one 10 s window (pk_diff on a 15 s capture): no value
            return np.full(N, np.nan), np.full(N, np.nan)

    def _fs(g, fab, fs, t_off):
        prep = farsense.prepare(g, fs, fabricated=fab, window_seconds=10.0, hop_seconds=fs_hop, band_rpm=(10.0, 30.0),
                                savgol_seconds=1.0, savgol_order=3, highpass_hz=0.0)
        z = farsense._run(prep, dict(n_theta=200, fft_size=8192, keep_fraction=0.65, motion_frac_hi=1e9,
                                     max_gap_fraction=0.5, min_peak=-1.0, positive_only=True), None)
        n = len(z["time_s"]); h = int(round(fs_hop)); m = h * n - (h - 1)
        unknown = np.repeat(np.asarray(z["unknown"]), h)[:m]; acf = np.repeat(np.asarray(z["acf_peak_norm"]), h)[:m]
        rpm = np.repeat(np.asarray(z["rpm"], float), h)[:m]; pk = np.where(unknown, np.nan, acf).astype(float)
        c = (t_off + np.arange(len(pk)) + 5).astype(int); a, b = np.full(N, np.nan), np.full(N, np.nan); ok = c < N
        a[c[ok]] = pk[ok]; b[c[ok]] = rpm[ok]; return a, b
    TS._fs_windows = fs_windows
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); out = TS.series(path, t0, t1, idx)
    return out


def jobs(D):
    hop = {60: 60, 30: 10, 15: 5}[D]
    Dm = pd.read_csv("/home/lg_csi/feitcsi_parser-ml/data/ml_heads_train.csv")[["key", "ds"]]
    WA = pd.read_csv(f"{LAB}/lgg_scnA_41.csv").w.astype(int).tolist(); J = []
    def path(key):
        p = CAP / key[:8] / f"{key}.bin"
        return p if p.exists() else next(CAP.rglob(f"{key}.bin"))
    for k, d in zip(Dm.key, Dm.ds):
        if d == "scnC":
            w = int(k[1:]); J += [("train", k, str(SCN), o, 60.0 * w + o, 60.0 * w + o + D) for o in range(0, 60, D)]
        else:
            p = str(path(k)); J += [("train", k, p, o, float(o), o + (61.0 if D == 60 else D)) for o in range(0, 60 - D + 1 if D < 60 else 1, hop)]
    J += [("A", f"C{w}", str(A_), o, 60.0 * w + o, 60.0 * w + o + D) for w in WA for o in range(0, 60, D)]
    J += [("B", f"C{w}", str(B_), o, 60.0 * w + o, 60.0 * w + o + D) for w in range(15) for o in range(0, 60, D)]
    return J


def run(a):
    (part, key, p, off, t0, t1), D, var = a
    try:
        s = series(Path(p), t0, t1, mtk.MTKIndex(Path(p)), D, var)
        return dict(part=part, key=key, off=off, X=s["X"].astype(np.float32), T=s["T"])
    except Exception as e:
        return dict(part=part, key=key, off=off, err=repr(e))


if __name__ == "__main__":
    var, D = ARG[0], int(ARG[1]); J = jobs(D)
    if len(ARG) > 2: J = J[:int(ARG[2])]
    print("jobs", len(J), flush=True)
    with Pool(6, maxtasksperchild=50) as pl:
        R = pl.map(run, [(j, D, var) for j in J], chunksize=4)
    err = [r for r in R if "err" in r]; print("errors", len(err), err[:3], flush=True)
    pd.to_pickle(R, f"{LAB}/cy_short_series_{var}_{D}.pkl" if len(ARG) == 2 else f"/tmp/cy_short_test_{var}_{D}.pkl")
