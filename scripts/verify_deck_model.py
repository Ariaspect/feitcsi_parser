"""Check that the backend's final model (``backend.tfm_phys`` with ``tfm_deck.npz``: seq13pw, one net, seed 0, trained
on whole 61-s windows with SWA, one forward per window) gives the final deck's numbers from the raw captures, through the
same code the Physics and Realtime tabs run.

1. Environment rows (작은 방 env1, 큰 방 env2, 가정집 env3 / env3-1; 903 scored minutes, the two 18.4 Hz captures left
   out): window [0, 61] s of each capture, ``tfm_phys_fast.series`` + ``tfm_phys.judge`` (the room's low-P5 reference;
   a reference minute judged with the other four) vs the deck's P (experiments/final_window_swa_20261130/lg/results/final60/loeo_rows.csv).
2. Day 1 (LG 실생활룸, 2026-10-23 13:23 recording, scenario C fold = the env1 + env2 net with env3-1's install
   minutes): every 5-s window vs final60/scn_C.csv.
Then the accuracy of each room (KPI#1 = no object, KPI#2 = object) and of Day 1 from the backend's own P, and the CSI
rate of every window (all must pass ``tfm_phys.rate_ok``).

Usage (repo root; captures in ./captures, flat, or CSI_CAPTURES=DIR with DIR/<yyyymmdd>/<stem>.bin as on lg):
  OPENBLAS_NUM_THREADS=1 python scripts/verify_deck_model.py experiments/final_window_swa_20261130 [NPROC]
Writes OUT/verify/verify_deck_rows.csv.gz and OUT/verify/verify_deck_summary.json."""
from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backend import mtk, tfm_model, tfm_phys as TP, tfm_phys_fast as TF  # noqa: E402

M = "seq13pw"
CAP = Path(os.environ.get("CSI_CAPTURES", Path(__file__).resolve().parent.parent / "captures"))
DAY1 = "20261023_132301"


_INDEX: dict[Path, mtk.MTKIndex] = {}                 # per worker: the Day 1 capture is indexed once, not per window


def one(job: tuple) -> dict:
    kind, stem, t0 = job
    p = CAP / f"{stem}.bin"
    if not p.exists():
        p = CAP / stem[:8] / f"{stem}.bin"
    if p not in _INDEX:
        if kind == "env":
            _INDEX.clear()                             # one-minute captures: keep only the current one
        _INDEX[p] = mtk.MTKIndex(p)
    s = TF.series(p, t0, t0 + 61.0, _INDEX[p], channels=TP.META["models"][M]["channels"])
    X = TP.matrix(s["S"], M)
    room = tfm_model.room_for(stem)
    _, v = TP.judge(X, M, room, stem if kind == "env" else None)
    return {"kind": kind, "stem": stem, "t0": t0, "fold": room["fold"], "p": v["p"], "rate_hz": s["rate_hz"]}


def acc(ok: np.ndarray, obj: np.ndarray) -> dict:
    r = lambda m: round(100 * float(ok[m].mean()), 4) if m.any() else None      # 4 places: the slides round half up to 0.1
    return {"kpi1": r(obj == 0), "kpi2": r(obj == 1), "all": r(np.ones_like(ok, bool)), "n": int(len(ok))}


def main() -> None:
    assert not TP.LEGACY, "unset TFM_PHYS_MODELS: this checks the final model"
    out = Path(sys.argv[1]); nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    R = out / "lg" / "results" / "final60"
    A = pd.read_csv(R / "loeo_rows.csv", dtype={"stem": str}).reset_index(drop=True)
    C = pd.read_csv(R / "scn_C.csv")
    jobs = [("env", s, 0.0) for s in A.stem] + [("day1", DAY1, float(t)) for t in C.t0]
    a = time.time()
    with Pool(nproc) as pool:
        rows = pool.map(one, jobs, chunksize=4)
    V = pd.DataFrame(rows)
    E = V[V.kind == "env"].reset_index(drop=True); D = V[V.kind == "day1"].reset_index(drop=True)
    assert (E.stem.to_numpy() == A.stem.to_numpy()).all() and (E.fold.to_numpy() == A.room.to_numpy()).all()
    E = E.assign(room=A.room, y=A.y, obj=A.obj, deck_p=A.p_base)
    D = D.assign(deck_p=C.p_base)
    summ = {"windows": len(V), "wall_s": round(time.time() - a, 1), "model": {k: TP.DECK[k] for k in ("model", "seed", "training", "verdict")}}
    for name, d in (("environment_rows", E), ("day1_windows", D)):
        m = np.isfinite(d.deck_p)
        summ[name] = {"n": int(m.sum()), "max_abs_dp": float(np.abs(d.p - d.deck_p)[m].max()),
                      "verdict_flips": int(((d.p > .5) != (d.deck_p > .5))[m].sum()),
                      "min_rate_hz": float(d.rate_hz.min()), "rate_ok": bool(d.rate_hz.map(TP.rate_ok).all())}
    ok = (E.p > .5).to_numpy() == (E.y == 1).to_numpy(); ob = E.obj.to_numpy()
    summ["accuracy"] = {r: acc(ok[E.room == r], ob[E.room == r]) for r in ("env1", "env2", "env3", "env3-1")}
    e13 = E.room.isin(["env1", "env2", "env3"]).to_numpy()
    summ["accuracy"]["env1-3"] = acc(ok[e13], ob[e13])
    (out / "verify").mkdir(parents=True, exist_ok=True)
    pd.concat([E, D]).to_csv(out / "verify" / "verify_deck_rows.csv.gz", index=False)
    (out / "verify" / "verify_deck_summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False))
    print(json.dumps(summ, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
