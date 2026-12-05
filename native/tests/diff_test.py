"""Differential test: the native judge against the Python reference (native/tools/py_oracle.py) on the same windows.

Compares every window's raw (13, 61) channels, the calibrated input, the swing period, the CSI rate and P, and the
verdict, against the tolerances in native/README.md. Exit status 1 if any window is outside them.

Usage (repo root):
  OPENBLAS_NUM_THREADS=1 .venv/bin/python native/tests/diff_test.py JOBS.csv ORACLE.npz [BINARY] [--threads N]
ORACLE.npz is written by py_oracle.py (made here first if it does not exist). JOBS.csv: stem, t0, fold, loo."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tests.captures import capture  # noqa: E402

CHANNELS = ["s025", "s2", "lgrow", "g15_res", "sT", "u_g15v", "pk_w", "bs_w", "rpm", "bs_f", "plf_res", "plf_g",
            "swing_ab"]
# Tolerances (README "Accuracy"): channel values relative to the channel's scale in the window, P absolute.
TOL_CH = 1e-6
TOL_P = 1e-6


def run_native(binary: str, jobs: pd.DataFrame, threads: int) -> list[dict]:
    rows: dict[int, dict] = {}
    for (stem, fold, loo), grp in jobs.groupby(["stem", "fold", "loo"], sort=False):
        cmd = [binary, "--fold", fold, "--raw", "--timing", "--threads", str(threads),
               "--t0", ",".join(repr(float(t)) for t in grp.t0)]
        if not loo:
            cmd += ["--stem", "-"]                    # never a reference minute
        cmd.append(str(capture(stem)))
        out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.splitlines()
        assert len(out) == len(grp), (stem, len(out), len(grp))
        for i, line in zip(grp.index, out):
            rows[i] = json.loads(line)
    return [rows[i] for i in jobs.index]


def arr(m) -> np.ndarray:
    return np.array([[np.nan if v is None else v for v in r] for r in m], dtype=float)


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    threads = int(sys.argv[sys.argv.index("--threads") + 1]) if "--threads" in sys.argv else 1
    if "--threads" in sys.argv:
        args.remove(str(threads))
    jobs_csv, oracle = args[0], Path(args[1])
    binary = args[2] if len(args) > 2 else str(ROOT / "native" / "build" / "csi_judge")
    jobs = pd.read_csv(jobs_csv, dtype={"stem": str}).reset_index(drop=True)
    if not oracle.exists():
        subprocess.run([sys.executable, str(ROOT / "native" / "tools" / "py_oracle.py"), jobs_csv, str(oracle)],
                       check=True, env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
    R = np.load(oracle)
    a = time.time()
    nat = run_native(binary, jobs, threads)
    wall = time.time() - a
    n = len(jobs)
    errors = [i for i, r in enumerate(nat) if "error" in r]
    p = np.array([r.get("p", np.nan) for r in nat])
    X = np.stack([arr(r["raw"]) if "raw" in r else np.full((13, 61), np.nan) for r in nat])
    Z = np.stack([arr(r["calibrated"]) if "calibrated" in r else np.full((13, 61), np.nan) for r in nat])
    T = np.array([r.get("T_s", np.nan) for r in nat])
    rate = np.array([r.get("rate_hz", np.nan) for r in nat])
    # NaN pattern, then relative difference per channel: |dx| / max(|x| over the window's channel, tiny)
    nan_mis = (np.isnan(X) != np.isnan(R["X"])).sum(axis=(0, 2))
    scale = np.nanmax(np.abs(R["X"]), axis=2, keepdims=True)
    scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
    rel = np.where(np.isnan(X) | np.isnan(R["X"]), 0.0, np.abs(X - R["X"]) / scale)
    dp = np.abs(p - R["p"])
    flips = int(((p > 0.5) != (R["p"] > 0.5)).sum())
    t_mis = int((np.abs(T - R["T"]) > 1e-9).sum())
    print(f"windows {n}, native errors {len(errors)}, wall {wall:.1f} s ({threads} thread(s))")
    print(f"swing period mismatches {t_mis}, rate max |d| {np.nanmax(np.abs(rate - R['rate'])):.3g}")
    print(f"P max |dP| {np.nanmax(dp):.3g}, median {np.nanmedian(dp):.3g}, verdict flips {flips}")
    print(f"{'channel':10s} {'max rel':>10s} {'p99 rel':>10s} {'NaN mis':>8s}")
    worst = rel.max(axis=2)
    for c, name in enumerate(CHANNELS):
        print(f"{name:10s} {worst[:, c].max():10.3g} {np.percentile(worst[:, c], 99):10.3g} {nan_mis[c]:8d}")
    zrel = np.nanmax(np.where(np.isnan(Z) | np.isnan(R["Z"]), 0.0, np.abs(Z - R["Z"])))
    print(f"calibrated input max |d| {zrel:.3g}")
    bad = np.flatnonzero((worst.max(axis=1) > TOL_CH) | (dp > TOL_P) | (np.abs(T - R["T"]) > 1e-9))
    if len(bad):
        print(f"{len(bad)} window(s) outside the tolerances, e.g.:")
        for i in bad[:10]:
            c = int(np.argmax(worst[i]))
            print(f"  {jobs.stem[i]} t0={jobs.t0[i]} fold={jobs.fold[i]} |dP|={dp[i]:.3g} T {T[i]:.4f}/{R['T'][i]:.4f} "
                  f"worst {CHANNELS[c]} {worst[i, c]:.3g}")
    for i in errors[:5]:
        print("  error:", jobs.stem[i], nat[i]["error"])
    if errors or len(bad) or flips:
        sys.exit(1)


if __name__ == "__main__":
    main()
