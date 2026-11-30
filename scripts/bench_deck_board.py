"""Board time of one judgment of the final model (seq13pw, one net, crop-min) through the backend code as committed:
``mtk.MTKIndex`` + ``tfm_phys_fast.series`` + ``tfm_phys.judge``. Each window is also judged with one full-window
forward of the same net (the verdict before 2026-11-29), so the cost of the four crops shows on the same run.
Windows [0, 61] s (1 min, 61 tokens) and [0, 30] s (30 s, 31 tokens as in bench_phys30_board.py; crops of 20 s at
0 / 4 / 7 / 11, as the 30-s model was trained; the 1-min net stands in, same size), one core, median over repetitions,
then median over the windows. The first repetition also computes the room's reference statistics (cached after).

Usage on the board (CODE = a copy of this repo's backend/; captures copied beside it):
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 3 python3 bench_deck_board.py CODE REPS OUT.json cap1.bin [...]
Merge with: python scripts/tfm_phys_results.py --final-board OUT.json --final-board-note TEXT"""
import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, sys.argv[1])
import numpy as np  # noqa: E402

from backend import mtk, tfm_model, tfm_phys as TP, tfm_phys_fast as TF, tfm_series as TS  # noqa: E402

REP, OUT, M = int(sys.argv[2]), Path(sys.argv[3]), "seq13pw"
CH = TP.META["models"][M]["channels"]
assert not TP.LEGACY and M in TP.VERDICT, "the final model is not active (TFM_PHYS_MODELS=legacy?)"
pc = time.perf_counter


def set_n(n: int) -> None:
    TS.N = n; TP.N = n; TF.N = n


def full_window(X: np.ndarray, room: dict, stem: str) -> float:
    """The same net, one forward over the whole window (the crop rule switched off for this call)."""
    vd = TP.VERDICT.pop(M)
    try:
        return TP.judge(X, M, room, stem)[1]["p"]
    finally:
        TP.VERDICT[M] = vd


rows = []
for cap in sys.argv[4:]:
    p = Path(cap); room = tfm_model.room_for(p.stem); reps = []; info = {}
    for r in range(REP):
        t = {}
        a = pc(); idx = mtk.MTKIndex(p); t["index"] = pc() - a
        for D, t1, n in (("", 61.0, 61), ("30 s ", 30.0, 31)):
            set_n(n)
            a = pc(); s = TF.series(p, 0.0, t1, idx, channels=CH); t[f"{D}series"] = pc() - a
            X = TP.matrix(s["S"], M)
            a = pc(); _, v = TP.judge(X, M, room, p.stem); t[f"{D}calibrate + forward"] = pc() - a
            a = pc(); pf = full_window(X, room, p.stem); t[f"{D}calibrate + forward full window"] = pc() - a
            t[f"{D}total"] = t["index"] + t[f"{D}series"] + t[f"{D}calibrate + forward"]
            t[f"{D}total full window"] = t["index"] + t[f"{D}series"] + t[f"{D}calibrate + forward full window"]
            if r == 0:
                info[D or "60 s"] = {"p": v["p"], "p_crops": v["p_crops"], "p_full_window": pf, "tokens": int(X.shape[1])}
        set_n(61); reps.append(t)
    med = {k: float(np.median([q[k] for q in reps])) for k in reps[0]}
    rows.append({"stem": p.stem, "room": room["room"] if room else None, "t": med, "p": info})
    print(p.stem, f"total {med['total']:.3f} s (full window {med['total full window']:.3f}), forward {1e3 * med['calibrate + forward']:.1f} ms "
          f"vs {1e3 * med['calibrate + forward full window']:.1f} | 30 s total {med['30 s total']:.3f} s", flush=True)
summ = {k: float(np.median([r["t"][k] for r in rows])) for k in rows[0]["t"]}
env = {"python": platform.python_version(), "numpy": np.__version__, "machine": platform.machine(), "node": platform.node(),
       "affinity": sorted(os.sched_getaffinity(0)), "reps": REP}
OUT.write_text(json.dumps({"info": env, "rows": rows, "median": summ}, indent=1))
print("MEDIAN", json.dumps({k: round(v, 4) for k, v in summ.items()}), flush=True)
