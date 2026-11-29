"""Board: per capture and rep, the reference series (tfm_phys.series) and the fast one (tfm_phys_fast.series, both
gram modes) for seq15pwu's channels and seq13pw's, stage times, and P agreement."""
import json, os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, ".")
import numpy as np
from pathlib import Path
from backend import mtk, tfm_model, tfm_phys as TP, tfm_phys_fast as TF
REP = int(sys.argv[1]); MODES = sys.argv[2].split(","); caps = sys.argv[3:]
pc = time.perf_counter
CH = {m: TP.META["models"][m]["channels"] for m in TP.NEW_MODELS}
rows = []
for cap in caps:
    p = Path(cap); room = tfm_model.room_for(p.stem)
    reps = []
    for _ in range(REP):
        t = {}; P = {}
        a = pc(); idx = mtk.MTKIndex(p); t["index"] = pc() - a
        for mode in MODES:
            for m in TP.NEW_MODELS:
                tm = {}
                a = pc()
                s = TP.series(p, 0, 61, idx, channels=CH[m], timings=tm) if mode == "ref" else TF.series(p, 0, 61, idx, channels=CH[m], timings=tm, gram=mode)
                t[f"{mode} series {m}"] = pc() - a
                a = pc(); P[(mode, m)] = TP.judge(TP.matrix(s["S"], m), m, room)[1]["p"]; t[f"{mode} judge {m}"] = pc() - a
                if m == "seq15pwu":
                    for k, x in tm.items(): t[f"{mode} stage {k}"] = x
                    w = s["w"]
        reps.append(t)
    med = {k: float(np.median([r[k] for r in reps])) for k in reps[0]}
    rows.append({"stem": p.stem, "w": w, "t": med, "p": {f"{a}|{b}": v for (a, b), v in P.items()}})
    print(p.stem, f"w {w:.2f}", " | ".join(f"{mode} 13 {med['index']+med[f'{mode} series seq13pw']+med[f'{mode} judge seq13pw']:.2f} 15 {med['index']+med[f'{mode} series seq15pwu']+med[f'{mode} judge seq15pwu']:.2f}" for mode in MODES),
          " dP", max(abs(P[(mo, m)] - P[(MODES[0], m)]) for mo in MODES for m in TP.NEW_MODELS), flush=True)
Path("bench_fast.json").write_text(json.dumps(rows, indent=1))
print("stages (median over captures, seq15pwu):")
for k in rows[0]["t"]:
    if "stage" in k:
        print(f"  {k:48s} {np.median([r['t'][k] for r in rows]):.3f}")
