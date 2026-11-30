"""Features for the 11-30 pipeline comparison (user: "그럼 그렇게 바꾸고 결과 뽑아줘"), both versions from the raw captures:
  v1  the deployed seq13pw channels (tfm_phys_fast.series), window [t0, t0 + 61), 61 tokens, raw (not logged)
  v2  backend/phys_v2 (40 Hz band-limited grid, 60 tokens, one breathing STFT), window [t1 - 60, t1) ending where the
      v1 window ends; four breathing variants share everything else:
        main  20 s frames, swing-phase average removed as much as seen   f15 / f30  15 / 30 s frames   raw  not removed
Sets: every training / judged one-minute capture (cy_rate_survey's 1,277) and the scenario recordings A, B, C at the deck's
5-s window ends (cropmin/scn_{A,B,C}.csv), B's own reference minutes 0-4. The effective CSI rate of each window is kept
(phys_v2.usable: >= 30 Hz). Day 2 / demo (the 11-23 stream) is extracted on the laptop (v2_extract_d.py).
Out: /home/lg_csi/ml_lab/v2/feat/{caps,scnA,scnB,scnC,refB}.npz. cyphy session 2026-11-30."""
import sys; CODE = "/home/lg_csi/ml_lab/v2/code"; sys.path.insert(0, CODE)
import os; os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
from backend import af8, mtk, tfm_phys as TP, tfm_phys_fast as TF, tfm_series as TS, phys_v2 as V
from backend.tfm_phys import sync_average

CAP = Path("/home/lg_csi/lg_csi_captures"); OUT = Path("/home/lg_csi/ml_lab/v2/feat"); OUT.mkdir(parents=True, exist_ok=True)
E2 = "/home/lg_csi/ml_lab/data/env2data13"
CH1 = TP.META["models"]["seq13pw"]["channels"]
VARIANTS = {"main": (20.0, True), "f15": (15.0, True), "f30": (30.0, True), "raw": (20.0, False)}
REC = {"A": "20261022_172809", "B": "20261022_183500", "C": "20261023_132301"}


def path(stem):
    return CAP / stem[:8] / f"{stem}.bin"


def v2_all(G):
    """main series + the three other breathing variants (only the breathing part is recomputed)."""
    out = V.series_grid(G, V.Config())
    if out is None:
        return None, None
    X = {"main": V.matrix(out["S"])}
    g, fab, _ = V.resample40(G["h1"] / G["h0"], G["tt"])
    T = int(round(out["T"] * V.FS)); w = out["w"]
    Ag = sync_average(g, T) if w != 0 else None
    for k, (fr, rm) in VARIANTS.items():
        if k == "main":
            continue
        gb = g - w * Ag if (rm and w != 0) else g
        b = V.breathing(gb, fab, V.FS, V.WINDOW_S, fr)
        S = dict(out["S"]); S.update(b); X[k] = V.matrix(S)
    gb = g - w * Ag if w != 0 else g                              # "edge": main, edge tokens from the nearest whole frame
    S = dict(out["S"]); S.update(V.breathing(gb, fab, V.FS, V.WINDOW_S, 20.0, edges="clip")); X["edge"] = V.matrix(S)
    return X, out


_ORIG = af8.resample


def _r40(r, tt):
    """af8.resample's signature on the 40 Hz band-limited grid (phys_v2.resample40 uses the original inside)."""
    af8.resample = _ORIG
    try:
        y, fab, _ = V.resample40(r, tt)
    finally:
        af8.resample = _r40
    return y, fab, V.FS


def v1r(G):
    """The deployed seq13pw channels, unchanged code, on the 40 Hz grid and a 60-token window (attribution step)."""
    TS.N = TF.N = 60; af8.resample = _r40
    try:
        s = TF.series_grid(G, CH1)
    finally:
        af8.resample = _ORIG; TS.N = TF.N = 61
    return None if s is None else TP.matrix(s["S"], "seq13pw")


def job(a):
    """a = (stem, [(t0_v1, t1_end, v1_len)...]): v1 on [t0, t0 + v1_len) (61 s; B's reference minutes 60 s, NaN-padded
    to 61 tokens as the deck's), v2 on [t1 - 60, t1)."""
    stem, wins = a
    p = path(stem); idx = mtk.MTKIndex(p); res = []
    for t0, t1, l1 in wins:
        r = {"stem": stem, "t0": t0, "t1": t1}
        try:
            s = TF.series(p, t0, t0 + l1, idx, channels=CH1); r["X1"] = TP.matrix(s["S"], "seq13pw")
            G = TF.load_grid(p, idx, t1 - 60.0, t1)
            r["X1r"] = v1r(G)
            X, o = v2_all(G)
            if X is None:
                r["err"] = "ratio not finite"
            else:
                r.update({f"X2_{k}": v for k, v in X.items()}); r["rate"] = o["rate"]; r["T"] = o["T"]; r["w"] = o["w"]
        except Exception as e:
            r["err"] = f"{type(e).__name__}: {str(e)[:100]}"
        res.append(r)
    return res


def pack(rows, name):
    ok = [r for r in rows if "err" not in r]
    bad = [(r["stem"], r["t0"], r["err"]) for r in rows if "err" in r]
    d = {"stem": np.array([r["stem"] for r in ok]), "t0": np.array([r["t0"] for r in ok]), "t1": np.array([r["t1"] for r in ok]),
         "rate": np.array([r["rate"] for r in ok]), "T": np.array([r["T"] for r in ok]), "w": np.array([r["w"] for r in ok]),
         "X1": np.stack([r["X1"] for r in ok]), "X1r": np.stack([r["X1r"] for r in ok])}
    for k in list(VARIANTS) + ["edge"]:
        d[f"X2_{k}"] = np.stack([r[f"X2_{k}"] for r in ok])
    np.savez_compressed(OUT / f"{name}.npz", **d)
    print(name, len(ok), "windows", "errors", len(bad), bad[:3], flush=True)


if __name__ == "__main__":
    which = sys.argv[1:] or ["caps", "scnA", "scnB", "scnC", "refB"]
    with Pool(int(os.environ.get("NPROC", "16"))) as pl:
        if "caps" in which:
            R = pd.read_csv(f"{E2}/rate_survey.csv", dtype={"stem": str})
            rows = [x for r in pl.map(job, [(s, [(0.0, 60.0, 61.0)]) for s in R.stem], chunksize=4) for x in r]
            pack(rows, "caps")
        for nm in ("A", "B", "C"):
            if f"scn{nm}" in which:
                d = pd.read_csv(f"{E2}/cropmin/scn_{nm}.csv")
                wins = [(float(a), float(a) + 61.0, 61.0) for a in d.t0]
                chunks = [(REC[nm], wins[i:i + 40]) for i in range(0, len(wins), 40)]
                rows = [x for r in pl.map(job, chunks) for x in r]
                pack(rows, f"scn{nm}")
        if "refB" in which:
            rows = [x for r in pl.map(job, [(REC["B"], [(60.0 * i, 60.0 * i + 60.0, 60.0)]) for i in range(5)]) for x in r]
            pack(rows, "refB")
