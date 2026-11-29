"""Scenarios A, B, C, D judged every 5 s on the last 30 s (user 11-25: "5초마다 최근 30초 창 판정한 결과로 30쪽") by the
30 s 13F trained on all env1 + env2 data (cy_all12_30's abc nets, retrained: same code and seeds). Series: the 30 s
std path of cy_short_phys_extract.run on [t0, t0 + 30) of the file (index cached per file, otherwise the same call).
References as the 61 s 5-s runs: A = env3's five install empties, C = env3-1's (their 30 s grid pieces = the 1-min
calA stats), B = its own minutes 0-4 as ten 30 s pieces (a window never uses a piece it overlaps), D = the 11-23 install
windows cut in two (cy_demo30 REF). D: window ends every 5 s inside 14:21:00-15:45:29 as all_replay.py, each stream's
wall offset as there, windows not inside one stream skipped. Check: A pieces at t0 = 60 w / 60 w + 30 must reproduce
the capture-level 30 s A predictions of all12_30_seq13pw.pkl.
Out: data/env2data13/scn5s30_<A|B|C|D>.csv. cyphy session 2026-11-25.
11-26 copy (cy_scn5s30_seed.py): each seed's P kept as p_s0..p_s4 -> scn5s30_seed_<X>.csv (user: 30 s numbers from seed 1)."""
import sys; sys.path.insert(0, "/tmp"); sys.path.insert(0, "/home/lg_csi/ml_lab/scripts"); sys.path.insert(0, "/home/lg_csi/feitcsi_parser-ml")
import os; os.environ["OMP_NUM_THREADS"] = "1"; sys.argv = ["x"]
import warnings
import numpy as np, pandas as pd
from multiprocessing import Pool
from pathlib import Path
import cy_all12_30 as A30
import cy_demo30 as D30
import cy_short_phys_extract as PX
from backend import mtk
P, S, FS = A30.P, A30.S, A30.FS
OUT = A30.E2.OUT; CAP = "/home/lg_csi/lg_csi_captures"; W = 30.0
SCN = {"A": (f"{CAP}/20261022/20261022_172809.bin", 2220, "env3"), "B": (f"{CAP}/20261022/20261022_183500.bin", 900, None),
       "C": (f"{CAP}/20261023/20261023_132301.bin", 9442, "env3-1")}
DST = [(D30.INST, 1795399149.087), (f"{S.LAB}/scnD1123/cat_scn_stream_1795411939929.bin", 1795399301.7220001),
       (f"{S.LAB}/scnD1123/cat_scn_stream_1795413023149.bin", 1795399377.6660001)]
D_SPAN = (1795411260.0, 1795416329.0)          # 14:21:00 .. 15:45:29 (KST)
_IDX = {}


def piece(a):
    tag, p, t0, t1 = a
    try:
        PX.patch(30, "std")
        if p not in _IDX: _IDX.clear(); _IDX[p] = mtk.MTKIndex(Path(p))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); s = PX.TP.series(Path(p), t0, t1, _IDX[p])
        return tag, dict(X=np.array([s["S"][c] for c in PX.CH], np.float32), T=s["T"])
    except Exception as e:
        return tag, dict(err=repr(e))


def net_job(a):
    seed, L1, SETS = a; s = P.data(30, FS, "f5", "std"); _, trr = S.OUTER[4]
    f, net, n = A30.train(s, trr, L1, seed); pool = s.pool(trr); out = {}
    mix = lambda mad: np.exp(0.5 * np.log(mad) + 0.5 * np.log(pool))
    for name, (X, refs) in SETS.items():
        n_, K = X.shape[:2]
        if name in ("A", "C"):
            r = "env3" if name == "A" else "env3-1"; med = np.broadcast_to(s.RMED[r], (n_, K)); sd = np.broadcast_to(mix(s.RM[r]), (n_, K))
        else:
            med, sd = np.empty((n_, K)), np.empty((n_, K)); cache = {}
            for i, rk in enumerate(refs):
                if rk not in cache: m_, d_ = S.stats(np.stack([R_PIECES[name][j] for j in rk])); cache[rk] = (m_, mix(d_))
                med[i], sd[i] = cache[rk]
        out[name] = S.pred(net, f(s.calib(X, med, sd)))
    return seed, out


if __name__ == "__main__":
    GT = A30.L.GT; G1 = GT[(GT.env == "env1") & ~GT.stem.isin(set(S.D.key))]
    with Pool(6) as pl: L1 = pl.map(A30.series30, [(st, int(yv), o) for st, yv in zip(G1.stem, G1.y) for o in (0, 30)])
    assert not [st for st, _, r in L1 if "err" in r] and len(L1) == 140
    J, WIN = [], {}
    for name, (path, dur, _) in SCN.items():
        t0s = np.arange(0.0, dur - W + 1e-6, 5.0); WIN[name] = t0s; J += [(f"{name}{t0:g}", path, t0, t0 + W) for t0 in t0s]
    J += [(f"Bref{k}", SCN["B"][0], 30.0 * k, 30.0 * k + 30) for k in range(10)]
    i0 = D30.first_s(D30.INST)
    J += [(f"Dref{k}_{o}", D30.INST, fw - D30.OFF_INST - i0 + o, fw - D30.OFF_INST - i0 + o + 30) for k, fw in enumerate(D30.FIRST_WALL) for o in (0, 30)]
    ends = np.arange(np.ceil((D_SPAN[0] + W) / 5) * 5, D_SPAN[1] + 0.1, 5.0); dwin = []
    for path, off in DST:
        st = np.asarray(mtk.MTKIndex(Path(path))._stamps, np.int64); f0 = st[0] / 1e3; w0, w1 = f0 + off, st[-1] / 1e3 + off
        for e in ends:
            if w0 + W <= e <= w1: dwin.append(e); J.append((f"D{e:.0f}", path, e - W - off - f0, e - off - f0))
    WIN["D"] = np.array(sorted(set(dwin))); assert len(WIN["D"]) == len(dwin)
    J.sort(key=lambda j: (j[1], j[2])); print("pieces", len(J), {k: len(v) for k, v in WIN.items()}, flush=True)
    with Pool(6, maxtasksperchild=200) as pl: Rp = dict(pl.map(piece, J, chunksize=8))
    err = {k: r["err"] for k, r in Rp.items() if "err" in r}; print("piece errors", len(err), list(err.items())[:3], flush=True); assert not err
    mx = lambda r: D30.model_x(r["X"], r["T"], FS)
    R_PIECES = {"B": [mx(Rp[f"Bref{k}"]) for k in range(10)], "D": [mx(Rp[f"Dref{k}_{o}"]) for k in range(len(D30.FIRST_WALL)) for o in (0, 30)]}
    SETS = {}
    for name in ("A", "B", "C", "D"):
        key = (lambda t: f"{name}{t:g}") if name != "D" else (lambda t: f"D{t:.0f}")
        X = np.stack([mx(Rp[key(t)]) for t in WIN[name]])
        if name == "B": refs = [tuple(k for k in range(10) if not (30.0 * k < t + W and t < 30.0 * k + 30)) for t in WIN["B"]]
        elif name == "D": refs = [tuple(range(len(R_PIECES["D"])))] * len(X)
        else: refs = None
        SETS[name] = (X, refs)
    with Pool(5, maxtasksperchild=1) as pl: Rn = pl.map(net_job, [(sd, L1, SETS) for sd in S.SEEDS])
    Pm = {name: np.mean([o[name] for _, o in Rn], 0) for name in SETS}
    old = pd.read_pickle(A30.OUT); PA = np.mean([o["A"] for _, o in old["abc"]], 0)
    idx = {t: i for i, t in enumerate(WIN["A"])}; mine = np.array([Pm["A"][idx[60.0 * w + o]] for w in S.WA for o in (0.0, 30.0)])
    print("check A max|dP| vs capture-level 30 s", float(np.abs(mine - PA).max()), flush=True)
    for name in SETS:
        t = WIN[name]
        df = pd.DataFrame({"t": t, "p": Pm[name]}) if name == "D" else pd.DataFrame({"t0": t, "t1": t + W, "p": Pm[name]})
        for sd, o in Rn: df[f"p_s{sd}"] = o[name]
        old = pd.read_csv(f"{OUT}/scn5s30_{name}.csv"); print(name, len(df), "windows; max|mean - stored|", float(np.abs(df.p.to_numpy() - old.p.to_numpy()).max()), flush=True)
        df.to_csv(f"{OUT}/scn5s30_seed_{name}.csv", index=False)
