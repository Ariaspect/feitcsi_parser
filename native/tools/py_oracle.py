"""The Python reference (the oracle) for the native port: for each window, ``tfm_phys_fast.series`` + ``tfm_phys.judge``
exactly as the backend runs them (scripts/verify_deck_model.py), with the raw and calibrated inputs, the swing period and
per-stage timings.

Usage (repo root): OPENBLAS_NUM_THREADS=1 .venv/bin/python native/tools/py_oracle.py JOBS.csv OUT.npz
JOBS.csv columns: stem, t0, fold, loo (1: the stem is judged without itself when it is a reference minute)."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backend import mtk, tfm_phys as TP, tfm_phys_fast as TF  # noqa: E402
from tests.captures import capture  # noqa: E402

M = TP.MODEL


def main() -> None:
    jobs = pd.read_csv(sys.argv[1], dtype={"stem": str})
    out = sys.argv[2]
    n = len(jobs)
    X = np.full((n, 13, 61), np.nan); Z = np.full((n, 13, 61), np.nan)
    p = np.full(n, np.nan); T = np.full(n, np.nan); sa = np.full(n, np.nan); sab = np.full(n, np.nan)
    rate = np.full(n, np.nan); t_index = np.zeros(n); t_series = np.zeros(n); t_judge = np.zeros(n)
    stages: dict[str, np.ndarray] = {}
    idx: dict[str, mtk.MTKIndex] = {}
    for i, r in enumerate(jobs.itertuples()):
        path = capture(r.stem)
        a = time.perf_counter()
        if r.stem not in idx:
            idx.clear()
            idx[r.stem] = mtk.MTKIndex(path)
            t_index[i] = time.perf_counter() - a
        tm: dict[str, float] = {}
        a = time.perf_counter()
        s = TF.series(path, float(r.t0), float(r.t0) + 61.0, idx[r.stem], channels=TP.PHYS_CHANNELS, timings=tm)
        t_series[i] = time.perf_counter() - a
        for k, v in tm.items():
            stages.setdefault(k, np.zeros(n))[i] = v
        x = TP.matrix(s["S"], M)
        a = time.perf_counter()
        z, v = TP.judge(x, M, {"fold": r.fold}, r.stem if int(r.loo) else None)
        t_judge[i] = time.perf_counter() - a
        X[i], Z[i], p[i] = x, z, v["p"]
        T[i], sa[i], sab[i], rate[i] = s["T"], s["swing_a"], s["swing_ab"], s["rate_hz"]
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{n}", flush=True)
    np.savez_compressed(out, X=X, Z=Z, p=p, T=T, swing_a=sa, swing_ab=sab, rate=rate, t_index=t_index,
                        t_series=t_series, t_judge=t_judge, **{"stage_" + k: v for k, v in stages.items()})


if __name__ == "__main__":
    main()
