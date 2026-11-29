"""Board time of one seq13pw / seq15pwu judgment on a 30 s capture vs a 1-min one (user 11-16), the fast series
(backend.tfm_phys_fast) with the cy_short_phys_extract "std" settings: N = D + 1 per-second columns, FarSense hop 2 s,
bs window 20 s hop 4 s (the 60 s defaults); window [0, 30] s for 30 s, [0, 61] s for 1 min (the bench's). Per capture
and repetition: frame index, series of the model's channels, calibration + 5-seed forward (the 1-min weights; a 30 s
net has the same size, d16 L1, so the same cost). First repetition also runs the reference arithmetic (tfm_phys.series)
and asserts the same series and P. Usage: python3 bench_phys30_board.py CODE REPS OUT.json cap1.bin [...]"""
import json, os, platform, sys, time
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, sys.argv[1])
import numpy as np
from backend import mtk, tfm_model, tfm_phys as TP, tfm_phys_fast as TF, tfm_series as TS
REP = int(sys.argv[2]); OUT = Path(sys.argv[3])
CH = {m: TP.META["models"][m]["channels"] for m in ("seq13pw", "seq15pwu")}
pc = time.perf_counter


def setN(n):
    TS.N = n; TP.N = n; TF.N = n


rows = []
for cap in sys.argv[4:]:
    p = Path(cap); stem = p.stem; room = tfm_model.room_for(stem); reps = []; info = {}
    for r in range(REP):
        t = {}
        a = pc(); idx = mtk.MTKIndex(p); t["index"] = pc() - a
        for D, t1 in ((60, 61.0), (30, 30.0)):
            setN(int(D) + 1)
            for m in CH:
                tm = {}
                a = pc(); s = TF.series(p, 0.0, t1, idx, channels=CH[m], timings=tm); t[f"{D} series {m}"] = pc() - a
                X = TP.matrix(s["S"], m); assert X.shape[1] == D + 1, X.shape
                a = pc(); _, v = TP.judge(X, m, room); t[f"{D} fwd {m}"] = pc() - a
                t[f"{D} total {m}"] = t["index"] + t[f"{D} series {m}"] + t[f"{D} fwd {m}"]
                for k, x in tm.items(): t[f"{D} {m} stage {k}"] = x
                if r == 0:
                    ref = TP.series(p, 0.0, t1, idx, channels=CH[m]); Xr = TP.matrix(ref["S"], m)
                    fn = np.isfinite(X) & np.isfinite(Xr); bad = [CH[m][i] for i in range(len(X)) if not np.array_equal(np.isfinite(X[i]), np.isfinite(Xr[i]))]
                    rel = float(np.max(np.abs(X[fn] - Xr[fn]) / np.maximum(np.abs(Xr[fn]), 1e-12))) if fn.any() else 0.0
                    pr = TP.judge(Xr, m, room)[1]["p"]
                    if bad or abs(pr - v["p"]) > 1e-9: print(f"  MISMATCH {stem} {D}s {m}: nan-pattern {bad} P fast {v['p']:.6f} ref {pr:.6f} T {s['T']:.2f}", flush=True)
                    f = fn
                    info[f"{D} {m}"] = dict(p=v["p"], p_ref=pr, bad=bad, T=s["T"], w=s["w"], rel=rel, nan=int((~f).sum()), X=X.tolist())
        setN(61)
        reps.append(t)
    med = {k: float(np.median([q[k] for q in reps])) for k in reps[0]}
    rows.append({"stem": stem, "room": room["room"] if room else None, "t": med, "info": info})
    print(stem, " | ".join(f"{D}s {m} {med[f'{D} total {m}']:.2f} s (series {med[f'{D} series {m}']:.2f}) rel {info[f'{D} {m}']['rel']:.1e} w {info[f'{D} {m}']['w']:.2f}"
                           for D in (60, 30) for m in CH), flush=True)
env = {"python": platform.python_version(), "numpy": np.__version__, "machine": platform.machine(), "node": platform.node(),
       "affinity": sorted(os.sched_getaffinity(0)), "reps": REP}
OUT.write_text(json.dumps({"info": env, "rows": rows}))
print("wrote", OUT, json.dumps(env), flush=True)
