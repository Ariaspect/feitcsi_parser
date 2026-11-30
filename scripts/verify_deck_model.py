"""Check that the backend's final model (``backend.tfm_phys`` with ``tfm_deck.npz``: seq13pw, one net, seed 3, crop-min
verdict) gives the final deck's numbers from the raw captures, through the same code the Physics and Realtime tabs run.

1. Environment rows (작은 방 env1, 큰 방 env2, 가정집 env3 / env3-1; 905 scored minutes): window [0, 61] s of each
   capture, ``tfm_phys_fast.series`` + ``tfm_phys.judge`` (the room's low-P5 reference; a reference minute judged with
   the other four) vs the deck's P (experiments/final_deck_20261130/lg/results/cropmin/lowp5_rows.csv, DD 60):
   ``p_cmin`` = the crop-min P the deck scores, ``p_base`` = the one full-window P of the same net.
2. Day 1 (LG 실생활룸, 2026-10-23 13:23 recording, scenario C fold = the env1 + env2 net with env3-1's install
   minutes): every 5-s window vs cropmin/scn_C.csv.
Then the accuracy of each room (KPI#1 = no object, KPI#2 = object) and of Day 1 from the backend's own P.

Usage (repo root; captures in ./captures, flat, or CSI_CAPTURES=DIR with DIR/<yyyymmdd>/<stem>.bin as on lg):
  OPENBLAS_NUM_THREADS=1 python scripts/verify_deck_model.py experiments/final_deck_20261130 [NPROC]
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
    Z, v = TP.judge(X, M, room, stem if kind == "env" else None)
    # the same net over the whole window (the deck's p_base), from the same calibrated input
    f = TP.FOLD[M][room["fold"]]
    u = (Z - f["mu"][:, None]) / f["sd"][:, None]
    inp = np.concatenate([np.where(np.isfinite(u), u, 0.0), np.isfinite(X).astype(float)], 0).astype(np.float32).astype(float)
    pb = float(1 / (1 + np.exp(-TP._forward(TP.NETS[M][room["fold"]][0], inp))))
    return {"kind": kind, "stem": stem, "t0": t0, "fold": room["fold"], "p": v["p"], "p_full": pb}


def acc(ok: np.ndarray, obj: np.ndarray) -> dict:
    r = lambda m: round(100 * float(ok[m].mean()), 4) if m.any() else None      # 4 places: the slides round half up to 0.1
    return {"kpi1": r(obj == 0), "kpi2": r(obj == 1), "all": r(np.ones_like(ok, bool)), "n": int(len(ok))}


def main() -> None:
    assert not TP.LEGACY, "unset TFM_PHYS_MODELS: this checks the final model"
    out = Path(sys.argv[1]); nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    R = out / "lg" / "results" / "cropmin"
    A = pd.read_csv(R / "lowp5_rows.csv", dtype={"stem": str}); A = A[A.DD == 60].reset_index(drop=True)
    C = pd.read_csv(R / "scn_C.csv")
    jobs = [("env", s, 0.0) for s in A.stem] + [("day1", DAY1, float(t)) for t in C.t0]
    a = time.time()
    with Pool(nproc) as pool:
        rows = pool.map(one, jobs, chunksize=4)
    V = pd.DataFrame(rows)
    E = V[V.kind == "env"].reset_index(drop=True); D = V[V.kind == "day1"].reset_index(drop=True)
    assert (E.stem.to_numpy() == A.stem.to_numpy()).all() and (E.fold.to_numpy() == A.room.to_numpy()).all()
    E = E.assign(room=A.room, y=A.y, obj=A.obj, deck_p_cmin=A.p_cmin, deck_p_base=A.p_base)
    D = D.assign(deck_p_cmin=C.p_cmin, deck_p_base=C.p_base)
    summ = {"windows": len(V), "wall_s": round(time.time() - a, 1), "model": {k: TP.DECK[k] for k in ("model", "seed", "verdict")}}
    for name, d in (("environment_rows", E), ("day1_windows", D)):
        m = np.isfinite(d.deck_p_cmin)
        summ[name] = {"n": int(m.sum()),
                      "max_abs_dp_crop_min": float(np.abs(d.p - d.deck_p_cmin)[m].max()),
                      "max_abs_dp_full_window": float(np.abs(d.p_full - d.deck_p_base)[m].max()),
                      "verdict_flips": int(((d.p > .5) != (d.deck_p_cmin > .5))[m].sum())}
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
