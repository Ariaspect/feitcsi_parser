"""Shorter captures with the Physics tab's channels (user 11-14: "general 세션에서 받은 두개 모델 feature로 각각").
backend.tfm_phys.series (all 15 physics channels: seq13pw = the first 13, seq15pwu = all) on each D-second piece
only, the pieces of cy_short_extract. Variants as there: "std" (as exported) and "adapt" (FarSense every 1 s; bs_*
window min(20, 2D/3) s every 2 s). Note: swing_alpha needs two swing cycles (returns 0 when the 6 s-trimmed signal is
shorter than 2T), so in 30 s / 15 s pieces w = 0 nearly always and pk_w / bs_w / u_g15v equal plain pk / bs_all /
g15_res -- by the channels' definition. A FarSense series too short for one window is NaN.
Out: data/cy_short_phys_<variant>_<D>.pkl = list of dict(part, key, off, X (15, D+1), T, w). cyphy session 2026-11-14."""
import sys, os, warnings
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, "/home/lg_csi/feitcsi_parser-ml"); sys.path.insert(0, "/home/lg_csi/ml_lab/scripts")
ARG = sys.argv[1:]; sys.argv = ["x"]
import numpy as np, pandas as pd
from multiprocessing import Pool
from pathlib import Path
from backend import breath_components as BC, farsense, mtk, tfm_series as TS, tfm_phys as TP
import cy_short_extract as X0
LAB = "/home/lg_csi/ml_lab/data"; CH = TP.PHYS_CHANNELS


def patch(Dsec, var):
    N = int(Dsec) + 1; TS.N = N; TP.N = N
    fs_hop = 1.0 if var == "adapt" else 2.0
    TS.FS_HOP = fs_hop; TS.BS_HOP = 2.0 if var == "adapt" else 4.0; BC.WINDOW_SECONDS = min(20.0, 2 * Dsec / 3) if var == "adapt" else 20.0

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

    def fs_windows(g, fab, fs, t_off):
        try:
            return _fs(g, fab, fs, t_off)
        except ValueError:
            return np.full(N, np.nan), np.full(N, np.nan)
    TS._fs_windows = fs_windows


def run(a):
    (part, key, p, off, t0, t1), Dsec, var = a
    try:
        patch(Dsec, var)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); s = TP.series(Path(p), t0, t1, mtk.MTKIndex(Path(p)))
        return dict(part=part, key=key, off=off, X=np.array([s["S"][c] for c in CH], np.float32), T=s["T"], w=s["w"])
    except Exception as e:
        return dict(part=part, key=key, off=off, err=repr(e))


if __name__ == "__main__":
    var, Dsec = ARG[0], int(ARG[1]); J = X0.jobs(Dsec)
    if len(ARG) > 2: J = J[:int(ARG[2])]
    print("jobs", len(J), flush=True)
    with Pool(6, maxtasksperchild=50) as pl:
        R = pl.map(run, [(j, Dsec, var) for j in J], chunksize=4)
    err = [r for r in R if "err" in r]; print("errors", len(err), err[:3], flush=True)
    pd.to_pickle(R, f"{LAB}/cy_short_phys_{var}_{Dsec}.pkl" if len(ARG) == 2 else f"/tmp/cy_short_phys_t_{var}_{Dsec}.pkl")
