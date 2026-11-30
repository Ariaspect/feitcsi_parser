"""The 30 s model on the crop-min verdict (user 11-30: "4번 반영해" -- the deck's 30 s numbers on the same verdict as the
1 min ones, cy_deck_cropmin.py). Same rule as 1 min: four crops of the training crop length spread evenly over the
window, P = min, 재실 iff P > .5. 1 min: 61 tokens, crop 40, offsets 0/7/14/21. 30 s: 31 tokens, crop 20
(cy_all12_30.CROP), offsets round(11 k / 3) = 0/4/7/11. Nets, training and calibration are the final deck's 30 s (seed 1).
  LOEO       cy_lowp5 DD 30 nets (C.OUT), seed SINGLE[30], low-P5 own two passes, w .5
             (check: P_cur of the DD 30 rows of embed/deck_newcal_inst_rows.csv)
  scenarios  A, B, C, D as cy_scn5s30_seed.py, seed 1 only (net retrained in-process, deterministic), plus the demo
             (17:06:00-17:14:05 window ends of data/demo1123/demo.bin, cy_demo30_all's pieces and reference)
             (checks: p_s1 of scn5s30_seed_<X>.csv; the demo against data/demo1123/cy_demo30_all.csv s1)
Usage: python cy_deck_cropmin30.py [loeo] [A B C D DEMO]   (no argument: everything)
Every window / piece gets p_base (one full-window pass, must equal the stored P) and p_cmin.
Out: data/env2data13/cropmin/loeo30_rows.csv, scn30_<A|B|C|D|DEMO>.csv. cyphy session 2026-11-30."""
import sys; sys.path.insert(0, "/tmp"); sys.path.insert(0, "/home/lg_csi/ml_lab/scripts"); sys.path.insert(0, "/home/lg_csi/feitcsi_parser-ml")
import os; os.environ["OMP_NUM_THREADS"] = "1"; ARG = sys.argv[1:]; sys.argv = ["x"]
import numpy as np, pandas as pd
from multiprocessing import Pool
from pathlib import Path
import cy_vac_posthoc as VP
import cy_scn5s30_seed as B30
from backend import mtk
V, sig, logit = VP.V, VP.sig, VP.logit
A30, D30, P, S, FS, W = B30.A30, B30.D30, B30.P, B30.S, B30.FS, B30.W
CROP = A30.CROP; OFFS = tuple(int(round((31 - CROP) * k / 3)) for k in range(4)); SEED = 1
OUT = f"{VP.E}/cropmin"
assert CROP == 20 and OFFS == (0, 4, 7, 11)


def pred2(net, x):
    import torch
    t = torch.tensor(x)
    with torch.no_grad():
        pb = torch.sigmoid(net(t, 0)).numpy()
        pc = np.min([torch.sigmoid(net(t[:, :, s0:s0 + CROP], s0)).numpy() for s0 in OFFS], 0)
    return pb, pc


def loeo30():
    D = V.L.test_sets(); cur = pd.read_pickle(V.C.OUT); s = P.data(30, V.FS, "f5", "std"); rows = []
    A = pd.read_csv(f"{VP.E}/embed/deck_newcal_inst_rows.csv"); A = A[A.DD == 30]
    for r in V.ROOMS:
        o = sorted([q for q in cur if q["DD"] == 30 and q["room"] == r], key=lambda q: q["seed"])[V.SINGLE[30]]
        T = D[D.room == r]; X, st = V.eval_cands(s, 30, r, T.stem.tolist()); keep = list(dict.fromkeys(st))
        pk, _ = V.lowp_pick([o], X, st, keep)
        med, mad = S.stats(X[np.isin(st, pk)]); MED = np.tile(med, (len(st), 1)); MAD = np.tile(mad, (len(st), 1))
        for c in pk:
            mi, ma = S.stats(X[np.isin(st, [q for q in pk if q != c])]); MED[st == c] = mi; MAD[st == c] = ma
        Z = np.stack([V.calib(o, X[i:i + 1], MED[i], MAD[i], 0.5)[0] for i in range(len(st))])
        pb = sig(logit(o, Z)); pc = np.min([sig(logit(o, Z, s0, CROP)) for s0 in OFFS], 0)
        ref = V.judge_pick([o], X, st, pk, 0.5)
        print(f"LOEO30 {r}: n {len(pb)}, max |p_base - judge_pick| {np.abs(pb - ref).max():.1e}", flush=True)
        t = T.drop_duplicates("stem").set_index("stem").loc[st]
        rows.append(pd.DataFrame(dict(room=r, stem=st, cond=t.cond.to_numpy(), y=t.y.to_numpy(), obj=t.obj.to_numpy(), p_base=pb, p_cmin=pc)))
    R = pd.concat(rows, ignore_index=True)
    # check against the stored rows: a stem's two pieces keep their order on both sides (deck_newcal_inst.score builds st the same way)
    R["stem"] = R.stem.astype(str); A["stem"] = A.stem.astype(str)
    R["k"] = R.groupby(["room", "stem"]).cumcount(); A["k"] = A.groupby(["room", "stem"]).cumcount()
    M = R.merge(A[["room", "stem", "k", "P_cur"]], on=["room", "stem", "k"], how="outer", indicator=True)
    print("LOEO30 all: rows", len(R), "stored", len(A), "unmatched", int((M._merge != "both").sum()),
          "max |p_base - P_cur|", float(np.abs(M.p_base - M.P_cur).max()), "flips", int(((M.p_base > .5) != (M.P_cur > .5)).sum()), flush=True)
    R.drop(columns="k").to_csv(f"{OUT}/loeo30_rows.csv", index=False)


def net_job(a):
    seed, L1, SETS, R_PIECES = a; s = P.data(30, FS, "f5", "std"); _, trr = S.OUTER[4]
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
        out[name] = pred2(net, f(s.calib(X, med, sd)))
    return out


def scenarios30(names):
    GT = A30.L.GT; G1 = GT[(GT.env == "env1") & ~GT.stem.isin(set(S.D.key))]
    with Pool(6) as pl: L1 = pl.map(A30.series30, [(st, int(yv), o) for st, yv in zip(G1.stem, G1.y) for o in (0, 30)])
    assert not [st for st, _, r in L1 if "err" in r] and len(L1) == 140
    J, JM, WIN = [], [], {}
    for name, (path, dur, _) in B30.SCN.items():
        if name not in names: continue
        t0s = np.arange(0.0, dur - W + 1e-6, 5.0); WIN[name] = t0s; J += [(f"{name}{t0:g}", path, t0, t0 + W) for t0 in t0s]
    if "B" in names: J += [(f"Bref{k}", B30.SCN["B"][0], 30.0 * k, 30.0 * k + 30) for k in range(10)]
    i0 = D30.first_s(D30.INST)
    if "D" in names:
        J += [(f"Dref{k}_{o}", D30.INST, fw - D30.OFF_INST - i0 + o, fw - D30.OFF_INST - i0 + o + 30) for k, fw in enumerate(D30.FIRST_WALL) for o in (0, 30)]
        ends = np.arange(np.ceil((B30.D_SPAN[0] + W) / 5) * 5, B30.D_SPAN[1] + 0.1, 5.0); dwin = []
        for path, off in B30.DST:
            st = np.asarray(mtk.MTKIndex(Path(path))._stamps, np.int64); f0 = st[0] / 1e3; w0, w1 = f0 + off, st[-1] / 1e3 + off
            for e in ends:
                if w0 + W <= e <= w1: dwin.append(e); J.append((f"D{e:.0f}", path, e - W - off - f0, e - off - f0))
        WIN["D"] = np.array(sorted(set(dwin))); assert len(WIN["D"]) == len(dwin)
    if "DEMO" in names:            # exactly cy_demo30_all: D30.piece on demo.bin, reference = the install pieces cut the same way
        d0 = D30.first_s(D30.DEMO); WIN["DEMO"] = np.arange(D30.T_FIRST, D30.T_LAST + 0.1, 5.0)
        JM = [(f"t{int(t)}", D30.DEMO, t - 30 - D30.OFF_DEMO - d0, t - D30.OFF_DEMO - d0) for t in WIN["DEMO"]]
        JM += [(f"ref{k}_{o}", D30.INST, fw - D30.OFF_INST - i0 + o, fw - D30.OFF_INST - i0 + o + 30) for k, fw in enumerate(D30.FIRST_WALL) for o in (0, 30)]
    J.sort(key=lambda j: (j[1], j[2])); print("pieces", len(J) + len(JM), {k: len(v) for k, v in WIN.items()}, flush=True)
    Rp = {}
    if J:
        with Pool(6, maxtasksperchild=200) as pl: Rp.update(pl.map(B30.piece, J, chunksize=8))
    if JM:
        with Pool(6, maxtasksperchild=20) as pl: Rp.update(pl.map(D30.piece, JM, chunksize=2))
    err = {k: r["err"] for k, r in Rp.items() if "err" in r}; print("piece errors", len(err), list(err.items())[:3], flush=True); assert not err
    mx = lambda r: D30.model_x(r["X"], r["T"], FS)
    R_PIECES = {}
    if "B" in names: R_PIECES["B"] = [mx(Rp[f"Bref{k}"]) for k in range(10)]
    if "D" in names: R_PIECES["D"] = [mx(Rp[f"Dref{k}_{o}"]) for k in range(len(D30.FIRST_WALL)) for o in (0, 30)]
    if "DEMO" in names: R_PIECES["DEMO"] = [mx(Rp[f"ref{k}_{o}"]) for k in range(len(D30.FIRST_WALL)) for o in (0, 30)]
    SETS = {}
    for name in [n for n in ("A", "B", "C", "D", "DEMO") if n in names]:
        key = {"D": lambda t: f"D{t:.0f}", "DEMO": lambda t: f"t{int(t)}"}.get(name, lambda t: f"{name}{t:g}")
        X = np.stack([mx(Rp[key(t)]) for t in WIN[name]])
        if name == "B": refs = [tuple(k for k in range(10) if not (30.0 * k < t + W and t < 30.0 * k + 30)) for t in WIN["B"]]
        elif name in ("D", "DEMO"): refs = [tuple(range(len(R_PIECES[name])))] * len(X)
        else: refs = None
        SETS[name] = (X, refs)
    with Pool(1) as pl: o = pl.map(net_job, [(SEED, L1, SETS, R_PIECES)])[0]
    for name in SETS:
        t = WIN[name]; pb, pc = o[name]
        df = pd.DataFrame({"t": t, "p_base": pb, "p_cmin": pc}) if name in ("D", "DEMO") else pd.DataFrame({"t0": t, "t1": t + W, "p_base": pb, "p_cmin": pc})
        if name == "DEMO":
            dm = pd.read_csv("/home/lg_csi/ml_lab/data/demo1123/cy_demo30_all.csv"); assert np.allclose(dm.t, df.t)
            print(f"DEMO: {len(df)} windows; max|p_base - cy_demo30_all s1| {np.abs(df.p_base.to_numpy() - dm.s1.to_numpy()).max():.1e}", flush=True)
        elif name == "D":
            old = pd.read_csv(f"{B30.OUT}/scn5s30_seed_D.csv"); assert np.allclose(old.t, df.t)
            print(f"D: {len(df)} windows; max|p_base - p_s1| {np.abs(df.p_base.to_numpy() - old.p_s1.to_numpy()).max():.1e}", flush=True)
        else:
            old = pd.read_csv(f"{B30.OUT}/scn5s30_seed_{name}.csv")
            assert np.allclose(old.t0, df.t0)
            print(f"{name}: {len(df)} windows; max|p_base - p_s1| {np.abs(df.p_base.to_numpy() - old.p_s1.to_numpy()).max():.1e}", flush=True)
        df.to_csv(f"{OUT}/scn30_{name}.csv", index=False)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); todo = ARG or ["loeo", "A", "B", "C", "D", "DEMO"]
    if "loeo" in todo: loeo30()
    if set(todo) - {"loeo"}: scenarios30(set(todo) - {"loeo"})
