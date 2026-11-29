"""User 11-25 (deck p39, E2E on 13F's data): the same run with the fold-scnC nets refit on the all-data training set
(lg ml_lab/data/e2e out/weights/sbo.B.lfhftl.st16.att.noaug.xt/env1+env2__s0-2.pt -> rtp/e2e_xt_bundle/scnC__s*.npz; glob,
room scales and everything else from the deployed bundle, which do not depend on the training rows). Out: e2e5s_xt_<A|B|C|D>.csv.

Original: the deployed e2e model (wt-e2e backend/e2e_deploy, fold scnC = trained on env1 + env2, the model of the deck's E2E
column) judged every 5 s on the last 61 s of scenarios A, B, C and D (user 11-25: E2E도 실시간 판정값으로). Window input
= e2e_np.prep_cols on [t0, t0 + 61) of the file (the training's capture prep; the frame selection computed once per
file, otherwise the same arithmetic), logit = stream_e2e.Model("scnC").logit, person if > 0. Scale (fixed5): A = the
bundle's env3 room scale, C = env3-1's, B = its own minutes 0-4 (a window never uses a minute it overlaps), D = the 11-23
install windows (reference.npz first_wall). Windows as the 13F 5-s runs (cy_scn5s / all_replay.py).
Out: e2e5s_<A|B|C|D>.csv. cyphy session 2026-11-25."""
import os, sys
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, "/home/cyphy/feitcsi_parser-wt-e2e")
import numpy as np, pandas as pd
from multiprocessing import Pool
from pathlib import Path
from backend import af8, framediff, mtk, e2e_np as N, stream_e2e as SE, tfm_phys_fast as TF
SE.BUNDLE = Path("/tmp/claude-1000/-home-cyphy-feitcsi-parser-wt-ml/fa963124-939d-4e6f-93f8-1515da3c59dc/scratchpad/rtp/e2e_xt_bundle")
OUT = "/tmp/claude-1000/-home-cyphy-feitcsi-parser-wt-ml/fa963124-939d-4e6f-93f8-1515da3c59dc/scratchpad/rtp"
CAP = "/home/cyphy/feitcsi_parser-wt-ml/captures"; W = 61.0
SCN = {"A": (f"{CAP}/20261022_172809.bin", 2220, "env3"), "B": (f"{CAP}/20261022_183500.bin", 900, None),
       "C": (f"{CAP}/20261023_132301.bin", 9442, "env3-1")}
INST = f"{OUT}/cat_scn_stream_1795410490783.bin"; OFF_INST = 1795399149.099
DST = [(INST, 1795399149.087), (f"{OUT}/cat_scn_stream_1795411939929.bin", 1795399301.7220001),
       (f"{OUT}/cat_scn_stream_1795413023149.bin", 1795399377.6660001)]
D_SPAN = (1795411260.0, 1795416329.0)          # 14:21:00 .. 15:45:29 (KST)
_F, _M = {}, []


def _file(path):
    if path not in _F:
        _F.clear(); idx = mtk.MTKIndex(Path(path)); t = np.asarray(idx.times, dtype=float)
        _F[path] = (idx, t, np.asarray(framediff._uniform_selection(idx, None, None)["mask"], bool))
    return _F[path]


def prep(path, t0, t1, need=SE.NEED):
    """e2e_np.prep_cols with the file's frame selection cached."""
    idx, t, sel = _file(path); tr = t - t[0]
    ids = np.flatnonzero(sel & (tr >= t0) & (tr < t1))
    D = TF.decode2(Path(path), idx, ids)
    fin = np.isfinite(D); live = fin.all(axis=1).mean(axis=0) > af8.LIVE_FRACTION
    rows = np.flatnonzero(fin[:, :, live].all(axis=(1, 2)) & (D[:, 0, :] != 0)[:, live].all(axis=1))
    lv = np.flatnonzero(live); nl = lv.size; need = np.asarray(need)
    if nl == N.N_BINS: src_cols = need
    else:
        src = np.linspace(0, 1, nl); dst = np.linspace(0, 1, N.N_BINS)[need]
        j = np.clip(np.searchsorted(src, dst, side="right") - 1, 0, nl - 2); src_cols = np.unique(np.concatenate([j, j + 1]))
    cols = lv[src_cols]; r = D[rows, 1][:, cols] / D[rows, 0][:, cols]
    g, fab, fs = af8.resample(r, t[ids][rows]); y = N.to_rate(g, fs); T = int(round(60.0 * N.RATE))
    if len(y) < T: y = np.concatenate([y, np.repeat(y[-1:], T - len(y), axis=0)])
    y = y[:T]; z = y / y.mean(axis=0) - 1.0
    if nl != N.N_BINS:
        full = np.zeros((T, nl), z.dtype); full[:, src_cols] = z
        src = np.linspace(0, 1, nl); dst = np.linspace(0, 1, N.N_BINS)
        z = np.stack([np.interp(dst, src, q.real) + 1j * np.interp(dst, src, q.imag) for q in full])[:, need]
    out = np.zeros((T, N.N_BINS, 2), np.float16); out[:, need] = np.stack([z.real, z.imag], axis=-1).astype(np.float16)
    return out


def init():
    _M.append(SE.Model("scnC"))


def job(a):
    tag, path, t0, scale = a
    return tag, _M[0].logit(prep(path, t0, t0 + W), scale)


def prep_job(a):
    tag, path, t0 = a
    return tag, prep(path, t0, t0 + W)


if __name__ == "__main__":
    room = {k: np.asarray(v, np.float32) for k, v in SE.META["room_scale"].items()}
    first = lambda p: float(np.asarray(mtk.MTKIndex(Path(p))._stamps, np.int64)[0]) / 1e3
    fw = np.load("/home/cyphy/.cache/csi-realtime/reference.npz")["first_wall"]; i0 = first(INST)
    RJ = [(f"Bm{i}", SCN["B"][0], 60.0 * i) for i in range(5)] + [(f"Dr{k}", INST, float(w) - OFF_INST - i0) for k, w in enumerate(fw)]
    with Pool(6) as pl: RP = dict(pl.map(prep_job, RJ))
    dscale = SE.scale_from([RP[f"Dr{k}"] for k in range(len(fw))]); bsc = {}
    J, WIN = [], {}
    for name, (path, dur, rm) in SCN.items():
        t0s = np.arange(0.0, dur - W + 1e-6, 5.0); WIN[name] = t0s
        for t0 in t0s:
            if rm: sc = room[rm]
            else:
                keep = tuple(i for i in range(5) if not (60.0 * i < t0 + W and t0 < 60.0 * i + 60))
                if keep not in bsc: bsc[keep] = SE.scale_from([RP[f"Bm{i}"] for i in keep])
                sc = bsc[keep]
            J.append((f"{name}{t0:g}", path, t0, sc))
    ends = np.arange(np.ceil((D_SPAN[0] + W) / 5) * 5, D_SPAN[1] + 0.1, 5.0); dw = []
    for path, off in DST:
        st = np.asarray(mtk.MTKIndex(Path(path))._stamps, np.int64); f0 = st[0] / 1e3; w0, w1 = f0 + off, st[-1] / 1e3 + off
        for e in ends:
            if w0 + W <= e <= w1: dw.append(e); J.append((f"D{e:.0f}", path, e - W - off - f0, dscale))
    WIN["D"] = np.array(sorted(dw)); J.sort(key=lambda j: (j[1], j[2]))
    print("windows", {k: len(v) for k, v in WIN.items()}, flush=True)
    with Pool(10, initializer=init) as pl: L = dict(pl.imap_unordered(job, J, chunksize=6))
    for name, t in WIN.items():
        key = (lambda v: f"D{v:.0f}") if name == "D" else (lambda v: f"{name}{v:g}")
        df = pd.DataFrame({"t": t, "logit": [L[key(v)] for v in t]}) if name == "D" else pd.DataFrame({"t0": t, "t1": t + W, "logit": [L[key(v)] for v in t]})
        df.to_csv(f"{OUT}/e2e5s_xt_{name}.csv", index=False); print(name, len(df), flush=True)
