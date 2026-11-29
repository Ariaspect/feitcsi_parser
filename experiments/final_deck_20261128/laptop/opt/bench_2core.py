"""Board: tfm_phys_fast.series on one core vs the same arithmetic split over two processes (fork): the child takes
what does not need the swing period (FarSense on g, bs on g, the gated reflection) and then pk_u / bs_u once the
parent sends g - sync + mean; the parent takes steps, swing period, plf, swing share, pk_w / bs_w, u_g15v."""
import os, pickle, sys, time
sys.path.insert(0, ".")
import numpy as np
from pathlib import Path
from backend import af8, mtk, tfm_model, tfm_phys as TP, tfm_phys_fast as TF, tfm_series as TS
pc = time.perf_counter
N = TS.N

def _send(fd, obj):
    b = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    os.write(fd, len(b).to_bytes(8, "little"))
    v = memoryview(b)
    while v:
        n = os.write(fd, v); v = v[n:]

def _recv(fd):
    def rd(k):
        out = bytearray()
        while len(out) < k:
            c = os.read(fd, k - len(out))
            if not c: raise EOFError
            out += c
        return bytes(out)
    return pickle.loads(rd(int.from_bytes(rd(8), "little")))

def series2(path, t0, t1, idx, want):
    G = TF.load_grid(path, idx, t0, t1); tt = G["tt"]
    g, fab, fs = af8.resample(G["h1"] / G["h0"], tt)
    r1, w1 = os.pipe(); r2, w2 = os.pipe()
    pid = os.fork()
    if pid == 0:                                            # child
        os.close(r1); os.close(w2)
        pk, rpm = TF.farsense_pk(g, fab, fs, rpm=True)
        bs_all, bs_f = TF.bs_lines(g, fs)
        gg, _, _ = af8.resample(TF.gated8(G["full1"], G["live"]) / G["h0"], tt)
        L2 = int(round(af8.P90_LAG * fs)); zg, Vg, mug = TF.fast_subspace(gg, fs)
        resg = zg - (zg @ Vg) @ Vg.conj().T + mug; Ar = np.abs(resg)
        g15 = TS.per_sec(TF._step(resg, Ar, L2), L2, fs)
        out = {"pk": pk, "rpm": rpm, "bs_all": bs_all, "bs_f": bs_f, "resg": resg, "g15_res": g15}
        if want & {"pk_u", "bs_u"}:
            gu = _recv(r2)
            if "pk_u" in want: out["pk_u"] = TF.farsense_pk(gu, fab, fs, rpm=False)[0]
            if "bs_u" in want: out["bs_u"] = TF.bs_lines(gu, fs)[0]
        _send(w1, out); os._exit(0)
    os.close(w1); os.close(r2)
    A = np.abs(g); S = {}
    for nm, lag in (("s025", 0.25), ("s2", 2.0), ("s5", 5.0)):
        L = max(1, int(round(lag * fs))); S[nm] = TS.per_sec(TF._step(g, A, L), L, fs)
    with np.errstate(divide="ignore", invalid="ignore"):
        S["lgrow"] = np.where((S["s5"] > 0) & (S["s025"] > 0), np.log(S["s5"] / S["s025"]), np.nan)
    T = TF.swing_period(g, A, fs); S["sT"] = TS.per_sec(TF._step(g, A, T), T, fs)
    z, V, mu = TF.fast_subspace(g, fs); res = z - (z @ V) @ V.conj().T + mu
    S["plf_res"] = TF._plf(res, T, fs); S["plf_g"] = TF._plf(g, T, fs, A)
    a = TF.swing_alpha(g, T, fs); ab = TF.swing_alpha(g, T, fs, band=True); w = max(a, ab); S["swing_ab"] = np.full(N, ab)
    Ag = TP.sync_average(g, T)
    if want & {"pk_u", "bs_u"}:
        _send(w2, g - Ag + np.nanmean(g, 0))
    if w != 0:
        gw = g - w * Ag
        S["pk_w"] = TF.farsense_pk(gw, fab, fs, rpm=False)[0]
        S["bs_w"] = TF.bs_lines(gw, fs)[0]
    C = _recv(r1); os.waitpid(pid, 0); os.close(r1); os.close(w2)
    S["rpm"] = C["rpm"]; S["bs_f"] = C["bs_f"]; S["g15_res"] = C["g15_res"]
    if w == 0:
        S["pk_w"] = C["pk"]; S["bs_w"] = C["bs_all"]
    for k in ("pk_u", "bs_u"):
        if k in C: S[k] = C[k]
    resg = C["resg"]; Ar = np.abs(resg); L2 = int(round(af8.P90_LAG * fs)); u = resg - a * TP.sync_average(resg, T)
    S["u_g15v"] = TS.per_sec(TF._med(np.abs(u[L2:] - u[:-L2]) / (Ar[L2:] + Ar[:-L2])), L2, fs)
    return {"S": S, "w": w}

REP = int(sys.argv[1]); cores = sys.argv[2]; caps = sys.argv[3:]
os.sched_setaffinity(0, {int(c) for c in cores.split(",")})
CH = {m: TP.META["models"][m]["channels"] for m in TP.NEW_MODELS}
res = []
for cap in caps:
    p = Path(cap); room = tfm_model.room_for(p.stem); t = {}
    for _ in range(REP):
        a = pc(); idx = mtk.MTKIndex(p); ti = pc() - a
        for m in TP.NEW_MODELS:
            a = pc(); s1 = TF.series(p, 0, 61, idx, channels=CH[m]); p1 = TP.judge(TP.matrix(s1["S"], m), m, room)[1]["p"]
            t.setdefault(f"1core {m}", []).append(ti + pc() - a)
            a = pc(); s2 = series2(p, 0, 61, idx, set(CH[m])); p2 = TP.judge(TP.matrix(s2["S"], m), m, room)[1]["p"]
            t.setdefault(f"2proc {m}", []).append(ti + pc() - a)
            assert abs(p1 - p2) == 0.0, (p.stem, m, p1, p2)
    med = {k: float(np.median(v)) for k, v in t.items()}; res.append(med)
    print(p.stem, f"w {s1['w']:.2f}", " | ".join(f"{k} {v:.2f}" for k, v in med.items()), flush=True)
print("median over captures:", " | ".join(f"{k} {np.median([r[k] for r in res]):.2f}" for k in res[0]))
