"""Per-second feature series for every minute of cy_proto (ml_heads_train.csv 1,246 + env2 10/30-11/02 70), 61 slots,
NaN where a channel has no value. The ten channels of ts_extract.py (10-19, env1 only) plus five breathing-component
channels from backend.breath_components on 20 s windows every 2 s (its own 5 s hop, finer):
  s025 s2 s5 pk rpm pk_diff pk_res drift ret g15 | bs_all bs_r1 bs_r2 bs_tap bs_f
Window = the one the 41 columns were computed on: a one-minute capture [0, 61) s, a scenario C minute [60w, 60w + 60).
Writes ml_lab/data/cy_ts2.pkl: key, X (15 x 61) or err."""
import sys, warnings
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd

warnings.filterwarnings("ignore")
WT = "/home/lg_csi/feitcsi_parser-ml"; sys.path.insert(0, WT)
from backend import af8, af8_env1 as E, mtk, farsense, breath_components as BC

N = 61
CH = ["s025", "s2", "s5", "pk", "rpm", "pk_diff", "pk_res", "drift", "ret", "g15", "bs_all", "bs_r1", "bs_r2", "bs_tap", "bs_f"]
CAP = Path("/home/lg_csi/lg_csi_captures")
SCN = CAP / "20261023/20261023_132301.bin"
_IDX = {}


def per_sec(v, t0, fs):
    sec = ((np.arange(len(v)) + t0) / fs).astype(int); ok = np.isfinite(v) & (sec < N) & (sec >= 0)
    s = np.bincount(sec[ok], v[ok], N); c = np.bincount(sec[ok], minlength=N)
    out = np.full(N, np.nan); out[c > 0] = s[c > 0] / c[c > 0]; return out


def step_n(num, den, L):
    return np.nanmedian(np.abs(num[L:] - num[:-L]) / (np.abs(den[L:]) + np.abs(den[:-L])), axis=1)


def fs_windows(g, fab, fs, t_off):
    prep = farsense.prepare(g, fs, fabricated=fab, window_seconds=10.0, hop_seconds=1.0, band_rpm=(10.0, 30.0),
                            savgol_seconds=1.0, savgol_order=3, highpass_hz=0.0)
    fz = farsense._run(prep, dict(n_theta=200, fft_size=8192, keep_fraction=0.65, motion_frac_hi=1e9,
                                  max_gap_fraction=0.5, min_peak=-1.0, positive_only=True), None)
    pk = np.where(fz["unknown"], np.nan, fz["acf_peak_norm"]).astype(float); rpm = np.asarray(fz["rpm"], float)
    c = (t_off + np.arange(len(pk)) + 5).astype(int); a, b = np.full(N, np.nan), np.full(N, np.nan); ok = c < N
    a[c[ok]] = pk[ok]; b[c[ok]] = rpm[ok]; return a, b


def bs_series(gf, fs, hop=2.0):
    gf = gf[:, np.isfinite(gf).all(axis=0)]
    W = int(round(BC.WINDOW_SECONDS * fs)); st = int(round(hop * fs)); n = len(gf)
    out = {k: np.full(N, np.nan) for k in ("bs_all", "bs_r1", "bs_r2", "bs_tap", "bs_f")}
    if n < W or gf.shape[1] < BC.N_COMPONENTS:
        return out
    cir = np.fft.ifft(gf / (np.abs(gf).mean(axis=0) + 1e-12), axis=1)[:, :BC.N_TAPS]
    for s0 in range(0, n - W + 1, st):
        x = gf[s0:s0 + W]
        Xc = np.c_[x.real - x.real.mean(axis=0), x.imag - x.imag.mean(axis=0)]
        _, V = np.linalg.eigh(Xc.T @ Xc)
        comps = Xc @ V[:, ::-1][:, :BC.N_COMPONENTS]
        pr = [BC.prominence(comps[:, j], fs) for j in range(BC.N_COMPONENTS)]
        v = np.array([p[0] for p in pr]); c = int(round((s0 + W / 2) / fs))
        if c >= N:
            continue
        out["bs_all"][c], out["bs_r1"][c], out["bs_r2"][c] = v.max(), v[1:].max(), v[2:].max()
        out["bs_f"][c] = pr[int(np.argmax(v))][1]
        out["bs_tap"][c] = max(BC.prominence(BC._leading(cir[s0:s0 + W, t]), fs)[0] for t in range(cir.shape[1]))
    return out


def one(a):
    key, ds = a
    try:
        if ds == "scnC":
            p = SCN; w = int(key[1:]); t0, t1 = 60.0 * w, 60.0 * w + 60.0
        else:
            p = CAP / key[:8] / f"{key}.bin"
            if not p.exists():
                p = next(CAP.rglob(f"{key}.bin"))
            t0, t1 = 0.0, af8.WINDOW_SECONDS
        if str(p) not in _IDX:
            _IDX.clear(); _IDX[str(p)] = mtk.MTKIndex(p)
        H, tt, live, nb = E.load_chains(p, _IDX[str(p)], t0, t1)
        r = H[:, 1] / H[:, 0]
        g, fab, fs = af8.resample(r[:, ::af8.STRIDE], tt)
        S = {}
        for nm, lag in (("s025", 0.25), ("s2", 2.0), ("s5", 5.0)):
            L = max(1, int(round(lag * fs))); S[nm] = per_sec(af8._step(g, L), L, fs)
        S["pk"], S["rpm"] = fs_windows(g, fab, fs, 0)
        T = af8.swing_period(g, fs); S["pk_diff"], _ = fs_windows(g[T:] - g[:-T], fab[T:] | fab[:-T], fs, T / fs)
        gz = np.nan_to_num(g); mu = gz.mean(0); z = gz - mu; k = max(1, int(round(E.HIGHPASS * fs)))
        hp = z - np.apply_along_axis(lambda c: np.convolve(c, np.ones(k) / k, "same"), 0, z)
        V = np.linalg.eigh(hp.conj().T @ hp / len(hp))[1][:, -E.FAN_DIRECTIONS:]
        S["pk_res"], _ = fs_windows(z - (z @ V) @ V.conj().T + mu, fab, fs, 0)
        nbk = int(round(E.DRIFT_BLOCK * fs)); Am = np.c_[np.ones(nbk), np.arange(nbk)]; vecs = []
        for s in range(0, len(gz) - nbk, nbk):
            zz = gz[s:s + nbk]; zz = zz - Am @ np.linalg.lstsq(Am, zz, rcond=None)[0]; vecs.append(np.linalg.eigh(zz.conj().T @ zz / nbk)[1][:, -1])
        dr = np.full(N, np.nan)
        for i, (x, y) in enumerate(zip(vecs[:-1], vecs[1:])):
            c = int(round((i + 1) * nbk / fs))
            if c < N: dr[c] = 1 - abs(np.vdot(x, y))
        S["drift"] = dr
        sT = per_sec(af8._step(g, T), T, fs); sH = per_sec(af8._step(g, max(1, T // 2)), max(1, T // 2), fs); S["ret"] = sT / sH
        rg = E.direct_path_gated(H, live, nb) / H[:, 0]; gg, _, _ = af8.resample(rg[:, ::af8.STRIDE], tt)
        L = int(round(af8.P90_LAG * fs)); S["g15"] = per_sec(step_n(gg, gg, L), L, fs)
        gf, _, fsf = af8.resample(r, tt)
        S.update(bs_series(gf, fsf))
        return dict(key=key, X=np.array([S[c] for c in CH], dtype=np.float32), fs=fs)
    except Exception as e:
        return dict(key=key, err=repr(e))


if __name__ == "__main__":
    sys.path.insert(0, "/home/lg_csi/ml_lab/scripts")
    import cy_proto as C
    items = list(zip(C.A.key, C.A.ds))
    items = [i for i in items if i[1] != "scnC"] + sorted([i for i in items if i[1] == "scnC"])   # scnC last, one index
    with Pool(20, maxtasksperchild=40) as pool:
        R = pd.DataFrame(pool.map(one, items, chunksize=4))
    print("errors:", int(R["err"].notna().sum()) if "err" in R else 0)
    if "err" in R and R.err.notna().any():
        print(R[R.err.notna()][["key", "err"]].head(20).to_string())
    R.to_pickle("/home/lg_csi/ml_lab/data/cy_ts2.pkl"); print(R.shape)
    Xs = np.stack([x for x in R.X if isinstance(x, np.ndarray)])
    print("valid slots per channel (median):", dict(zip(CH, np.median(np.isfinite(Xs).sum(2), 0))))
