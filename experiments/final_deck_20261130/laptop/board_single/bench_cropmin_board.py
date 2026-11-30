"""Board time of one seq13pw judgment on the crop-min verdict vs one full window (user 11-30: "보드 접근 가능하면 보드
시간 재줘", after the deck moved to the crop-min verdict). Same protocol as bench_single_board.py (fast series, window
[0, 61] s for 1 min and [0, 30] s for 30 s, the 1-min seed-3 weights for both since a 30 s net has the same size, one
core, median over repetitions). Base = calibrate + one forward over all tokens (TP.judge with the single seed).
Crop-min = calibrate + the four crops of the training length (60: 40 tokens at 0/7/14/21; 30: 20 at 0/4/7/11), each
forward with the position rows of its offset, P = min. Check: a crop at offset 0 over all tokens equals TP.judge's P.
Usage: python3 bench_cropmin_board.py CODE REPS OUT.json cap1.bin [...]"""
import json, os, platform, sys, time
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, sys.argv[1])
import numpy as np
from backend import mtk, tfm_model, tfm_phys as TP, tfm_phys_fast as TF, tfm_series as TS
from backend.tfm_model import _ln
REP = int(sys.argv[2]); OUT = Path(sys.argv[3]); M = "seq13pw"; CH = TP.META["models"][M]["channels"]; SEED = 3
CROP = {60: (40, (0, 7, 14, 21)), 30: (20, (0, 4, 7, 11))}
pc = time.perf_counter
ALL = {f: list(v) for f, v in TP.NETS[M].items()}
TP.NETS[M] = {f: [v[SEED]] for f, v in ALL.items()}
if os.environ.get("DECK_NPZ"):   # the deck's seed-3 nets (lg vaccal_inst_nets.pkl, DD 60) and their fold mu / sd / pool
    W = np.load(os.environ["DECK_NPZ"])
    for f in TP.NETS[M]:
        TP.NETS[M][f] = [{k: W[f"{f}_{k}"] for k in TP.NETS[M][f][0]}]
        TP.FOLD[M][f] = {k: W[f"{f}_f_{k}"] for k in ("mu", "sd", "pool")}


def setN(n): TS.N = n; TP.N = n; TF.N = n


def forward_off(P, x, s0):
    """tfm_model.forward with the position rows s0 .. s0 + T (the crop's place in the window)."""
    z = x.T @ P["inp_w"].T + P["inp_b"] + P["pos"][s0:s0 + x.shape[1]]
    z = np.vstack([P["cls"], z])
    d = z.shape[1]; hh = 2; dh = d // hh
    qkv = z @ P["in_w"].T + P["in_b"]
    q, k, v = qkv[:, :d], qkv[:, d:2 * d], qkv[:, 2 * d:]
    heads = []
    for i in range(hh):
        sl = slice(i * dh, (i + 1) * dh)
        a = q[:, sl] @ k[:, sl].T / np.sqrt(dh)
        a = np.exp(a - a.max(1, keepdims=True)); a /= a.sum(1, keepdims=True)
        heads.append(a @ v[:, sl])
    z = _ln(z + np.hstack(heads) @ P["out_w"].T + P["out_b"], P["n1_g"], P["n1_b"])
    z = _ln(z + np.maximum(z @ P["l1_w"].T + P["l1_b"], 0) @ P["l2_w"].T + P["l2_b"], P["n2_g"], P["n2_b"])
    return float(z[0] @ P["h_w"][0] + P["h_b"][0])


def cropmin(X, room, L, offs, full=False):
    Z = TP.calibrate(X, M, room); f = TP.FOLD[M][room["fold"]]
    v = (Z - f["mu"][:, None]) / f["sd"][:, None]
    inp = np.concatenate([np.where(np.isfinite(v), v, 0.0), np.isfinite(X).astype(float)], 0).astype(np.float32).astype(float)
    P = TP.NETS[M][room["fold"]][0]
    if full: return 1 / (1 + np.exp(-forward_off(P, inp, 0)))
    return min(1 / (1 + np.exp(-forward_off(P, inp[:, s0:s0 + L], s0))) for s0 in offs)


rows = []
for cap in sys.argv[4:]:
    p = Path(cap); stem = p.stem; room = tfm_model.room_for(stem); reps = []; info = {}
    for r in range(REP):
        t = {}
        a = pc(); idx = mtk.MTKIndex(p); t["index"] = pc() - a
        for D, t1 in ((60, 61.0), (30, 30.0)):
            setN(int(D) + 1); L, offs = CROP[D]
            a = pc(); s = TF.series(p, 0.0, t1, idx, channels=CH); t[f"{D} series"] = pc() - a
            X = TP.matrix(s["S"], M); assert X.shape[1] == D + 1, X.shape
            a = pc(); _, v1 = TP.judge(X, M, room); t[f"{D} fwd base"] = pc() - a
            a = pc(); pcm = cropmin(X, room, L, offs); t[f"{D} fwd cropmin"] = pc() - a
            t[f"{D} total base"] = t["index"] + t[f"{D} series"] + t[f"{D} fwd base"]
            t[f"{D} total cropmin"] = t["index"] + t[f"{D} series"] + t[f"{D} fwd cropmin"]
            if r == 0:
                pf = cropmin(X, room, L, offs, full=True)
                assert abs(pf - v1["p"]) < 1e-12, (stem, D, pf, v1["p"])
                info[f"{D}"] = dict(p_base=v1["p"], p_cropmin=float(pcm))
        setN(61); reps.append(t)
    med = {k: float(np.median([q[k] for q in reps])) for k in reps[0]}
    rows.append({"stem": stem, "t": med, "info": info})
    print(stem, " | ".join(f"{D}s total base {med[f'{D} total base']:.3f} cropmin {med[f'{D} total cropmin']:.3f} "
                           f"(fwd {med[f'{D} fwd base']*1e3:.1f} vs {med[f'{D} fwd cropmin']*1e3:.1f} ms)" for D in (60, 30)), flush=True)
summ = {k: float(np.median([r["t"][k] for r in rows])) for k in rows[0]["t"]}
env = {"python": platform.python_version(), "numpy": np.__version__, "machine": platform.machine(), "node": platform.node(),
       "affinity": sorted(os.sched_getaffinity(0)), "reps": REP, "loadavg_end": open("/proc/loadavg").read().split()[:3]}
OUT.write_text(json.dumps({"info": env, "rows": rows, "median": summ}))
print("MEDIAN", json.dumps({k: round(v, 4) for k, v in summ.items()}), flush=True)
