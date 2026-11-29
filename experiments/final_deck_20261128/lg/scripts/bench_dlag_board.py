"""Board time of one 30 s judgment of add_c31 (user 11-16): 13F series (tfm_phys_fast, N = 31) + the five lag-difference
channels of cy_dlag_extract (sw_dip, pk_d, bs_d, ud_g15v, sw_d; same arithmetic, self-contained here: numpy +
backend only) + calibration-sized arithmetic + the 5-seed forward of an 18-channel d16 L1 net on 31 tokens (random
weights of the trained shape; the cost does not depend on the values). Window [0, 30] s of each capture, REPS
repetitions, median per capture. The extras' decode is timed apart (in deployment it is shared with the series).
Usage: python3 bench_dlag_board.py CODE REPS OUT.json cap1.bin [...]. cyphy session 2026-11-16."""
import json, os, platform, sys, time, warnings
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, sys.argv[1])
import numpy as np
from backend import af8, mtk, breath_components as BC, tfm_series as TS, tfm_phys as TP, tfm_phys_fast as TF
from backend.tfm_model import forward
REP = int(sys.argv[2]); OUT = Path(sys.argv[3]); D = 30; N = D + 1
TS.N = N; TP.N = N; TF.N = N
CH13 = TP.META["models"]["seq13pw"]["channels"]; pc = time.perf_counter
rng = np.random.default_rng(0)
NET = [{"inp_w": rng.normal(size=(16, 36)), "inp_b": rng.normal(size=16), "pos": rng.normal(size=(N, 16)), "cls": rng.normal(size=(1, 16)),
        "in_w": rng.normal(size=(48, 16)), "in_b": rng.normal(size=48), "out_w": rng.normal(size=(16, 16)), "out_b": rng.normal(size=16),
        "l1_w": rng.normal(size=(32, 16)), "l1_b": rng.normal(size=32), "l2_w": rng.normal(size=(16, 32)), "l2_b": rng.normal(size=16),
        "n1_g": np.ones(16), "n1_b": np.zeros(16), "n2_g": np.ones(16), "n2_b": np.zeros(16), "h_w": rng.normal(size=(1, 16)), "h_b": np.zeros(1)} for _ in range(5)]


def period_capped(g, A, fs, max_s):
    sub = max(1, int(round(fs / af8.REVISIT_HZ))); h, Ah = g[::sub], A[::sub]; f2 = fs / sub
    taus, Dv = [], []
    for tau in af8.REVISIT_LAGS:
        if tau > max_s: break
        taus.append(tau); Dv.append(float(np.nanmedian(TF._step(h, Ah, int(round(tau * f2))))))
    if len(taus) < 3: return None, np.nan
    taus, Dv = np.array(taus), np.array(Dv); peak = np.maximum.accumulate(Dv); sc = (peak - Dv) / peak
    i = int(np.nanargmax(sc)); t0 = float(taus[i])
    lo = max(1, int((t0 - af8.PERIOD_REFINE) * fs)); hi = min(int(max_s * fs), int((t0 + af8.PERIOD_REFINE) * fs))
    lags = list(range(lo, hi + 1)); v = [float(np.nanmedian(TF._step(g, A, L))) for L in lags]
    return lags[int(np.argmin(v))], float(sc[i])


def band(x, fs):
    ma = lambda w: np.apply_along_axis(lambda c: np.convolve(c, np.ones(w) / w, "same"), 0, np.nan_to_num(x))
    return ma(max(1, int(round(1.0 * fs)))) - ma(max(1, int(round(6.0 * fs))))


def extras(path, idx, t0, t1, tm):
    a = pc(); G = TF.load_grid(path, idx, t0, t1); g, fab, fs = af8.resample(G["h1"] / G["h0"], G["tt"]); tm["decode"] = pc() - a
    a = pc(); A = np.abs(g); n = len(g); out = {}
    L, dip = period_capped(g, A, fs, n / fs - 8.0); tm["period"] = pc() - a; a = pc()
    if L is None or n - L < 8.0 * fs: return out
    d = g[L:] - g[:-L]; fd = np.maximum(np.asarray(fab[L:], float), np.asarray(fab[:-L], float))
    out["pk_d"] = TF.farsense_pk(d, fd, fs, rpm=False)[0]; tm["farsense_d"] = pc() - a; a = pc()
    ws = BC.WINDOW_SECONDS; BC.WINDOW_SECONDS = min(20.0, (n - L) / fs - 0.5)
    if BC.WINDOW_SECONDS >= 6.0: out["bs_d"] = TF.bs_lines(d, fs)[0]
    BC.WINDOW_SECONDS = ws; tm["bs_d"] = pc() - a; a = pc()
    gg, _, _ = af8.resample(TF.gated8(G["full1"], G["live"]) / G["h0"], G["tt"])
    L2 = int(round(af8.P90_LAG * fs)); zg, Vg, mug = TF.fast_subspace(gg, fs); resg = zg - (zg @ Vg) @ Vg.conj().T + mug
    u = resg[L:] - resg[:-L]; Ar = 0.5 * (np.abs(resg[L:]) + np.abs(resg[:-L]))
    out["ud_g15v"] = TS.per_sec(TF._med(np.abs(u[L2:] - u[:-L2]) / (Ar[L2:] + Ar[:-L2])), L2, fs); tm["reflection_d"] = pc() - a; a = pc()
    ba, bb = band(g[L:], fs), band(g[:-L], fs); out["sw_d"] = 1 - float((np.abs(ba - bb) ** 2).sum()) / float((np.abs(ba) ** 2).sum() + (np.abs(bb) ** 2).sum())
    tm["sw_d"] = pc() - a
    return out


rows = []
for cap in sys.argv[4:]:
    p = Path(cap); reps = []
    for _ in range(REP):
        t = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a = pc(); idx = mtk.MTKIndex(p); t["index"] = pc() - a
            a = pc(); s = TF.series(p, 0.0, 30.0, idx, channels=CH13); t["series 13F"] = pc() - a
            te = {}; a = pc(); extras(p, idx, 0.0, 30.0, te); t["extras (incl. own decode)"] = pc() - a
            for k, v in te.items(): t["  extras: " + k] = v
            X = np.vstack([np.array([s["S"][c] for c in CH13]), np.zeros((5, N))])
            a = pc(); v = np.where(np.isfinite(X), X, 0.0); inp = np.concatenate([v, np.isfinite(X).astype(float)], 0)
            pr = [forward(Pm, inp) for Pm in NET]; t["calibrate + forward 18ch x5"] = pc() - a
        t["total 13F 30 s"] = t["index"] + t["series 13F"] + t["calibrate + forward 18ch x5"]
        t["total add_c31 30 s (decode shared)"] = t["total 13F 30 s"] + t["extras (incl. own decode)"] - te["decode"]
        reps.append(t)
    med = {k: float(np.median([r[k] for r in reps])) for k in reps[0]}
    rows.append({"stem": p.stem, "t": med})
    print(p.stem, f"13F {med['total 13F 30 s']:.2f} s | add_c31 {med['total add_c31 30 s (decode shared)']:.2f} s | extras {med['extras (incl. own decode)']:.2f} (decode {med['  extras: decode']:.2f})", flush=True)
keys = rows[0]["t"].keys()
print("MEDIAN over captures:", json.dumps({k: round(float(np.median([r["t"][k] for r in rows])), 3) for k in keys}, ensure_ascii=False), flush=True)
OUT.write_text(json.dumps({"info": {"python": platform.python_version(), "numpy": np.__version__, "machine": platform.machine(), "affinity": sorted(os.sched_getaffinity(0)), "reps": REP}, "rows": rows}))
