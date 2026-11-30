"""The final recipe on the 30 s model (user 11-30: "그래 이 방식으로 갱신하자"): trained on the whole 30-s window (31 tokens,
no 20-s crop) with SWA (epochs 13-25 averaged, cy_v2_eval.train_swa), judged by one forward over the window, seed 0,
windows under 30 Hz left out (the two 18.4 Hz env2 captures). Everything else is the deck's 30 s path:
  LOEO       each room's net trained by cy_all12_30.train on the other rooms (+ env2 later, env1 leftovers), judged on
             the room's 30-s pieces (Data-count set + install minutes as candidates, as cy_deck_cropmin_lowp5), the
             label-free low-P5 reference in two passes, w 0.5
  scenarios  cy_deck_cropmin30.scenarios30 (A, B, C, D, DEMO pieces and references, the env1 + env2 net)
Out: /home/lg_csi/ml_lab/data/env2data13/final30/{lowp5_rows30.csv, scn30_<A|B|C|D|DEMO>.csv} (p_base = the verdict P).
cyphy session 2026-11-30."""
import sys; sys.path.insert(0, "/home/lg_csi/ml_lab/v2"); sys.path.insert(0, "/home/lg_csi/ml_lab/scripts")
import os; os.environ["OMP_NUM_THREADS"] = "1"; ARG = sys.argv[1:]
import numpy as np, pandas as pd
from multiprocessing import Pool
import cy_deck_cropmin30 as K
import cy_lowp5 as C
import cy_env2data13 as E2
from cy_v2_eval import train_swa
A30, P, S, FS, VP = K.A30, K.P, K.S, K.FS, K.VP
sig, logit = VP.sig, VP.logit
LOW = {"20261005_153224", "20261005_153101"}                     # effective CSI rate 18.4 Hz (rate_survey.csv)
OUT = f"{VP.E}/final30"; os.makedirs(OUT, exist_ok=True)
_orig_train = S.train
S.train = lambda xs, yy, seed, ep, crop: train_swa(xs, yy, seed, ep, xs.shape[2])   # the whole window + SWA
_data = P.data


def data_filtered(*a):
    s = _data(*a)
    if not getattr(s, "_rate_filtered", False):
        s.grid = s.grid & ~np.isin(np.asarray(S.D.key)[s.row], list(LOW)); s._rate_filtered = True
    return s


if not os.environ.get("NOFILTER"): P.data = data_filtered
else: LOW = set()
K.SEED = 0; K.OUT = OUT


def loeo30():
    R = pd.read_pickle(C.OUT); D = C.L.test_sets(); Dk = D.drop_duplicates(["room", "stem"]).set_index(["room", "stem"])
    s = P.data(30, FS, "f5", "std"); GT = A30.L.GT; G1 = GT[(GT.env == "env1") & ~GT.stem.isin(set(S.D.key))]
    with Pool(6) as pl: L1 = pl.map(A30.series30, [(st, int(yv), o) for st, yv in zip(G1.stem, G1.y) for o in (0, 30)])
    assert not [st for st, _, r in L1 if "err" in r] and len(L1) == 140
    rows = []
    for room in C.ROOMS:
        trr = [r for r in C.ROOMS if r != room]
        f, net, n = A30.train(s, trr, L1, 0)
        fv = dict(zip(f.__code__.co_freevars, (c.cell_contents for c in f.__closure__)))
        o = dict(W=E2.params(net), mu=fv["mu"], sd=fv["sd"], pool=s.pool(trr), cal=list(s.cal))
        O = sorted([q for q in R if q["DD"] == 30 and q["room"] == room], key=lambda q: q["seed"])
        X = O[0]["X"]; st = np.array([k for k, _ in O[0]["pk"]]); keep = ~np.isin(st, list(LOW)); X, st = X[keep], st[keep]
        sc = np.isin(st, list(set(D[D.room == room].stem)))
        med1, mad1 = S.stats(X); P1 = C.ens([o], X, med1, mad1)
        pick = list(pd.Series(P1).groupby(st).mean().sort_values().index[:5])
        med, mad = S.stats(X[np.isin(st, pick)]); MED = np.tile(med, (len(st), 1)); MAD = np.tile(mad, (len(st), 1))
        for c in pick:
            mi, ma = S.stats(X[np.isin(st, [q for q in pick if q != c])]); MED[st == c] = mi; MAD[st == c] = ma
        Z = np.stack([C.calib(o, X[i:i + 1], MED[i], MAD[i])[0] for i in range(len(st))])
        pb = sig(logit(o, Z))
        k = [(room, s_) for s_ in st[sc]]
        rows.append(pd.DataFrame(dict(DD=30, room=room, stem=st[sc], cond=Dk.loc[k, "cond"].to_numpy(), y=Dk.loc[k, "y"].to_numpy(),
                                      obj=Dk.loc[k, "obj"].to_numpy(), p_base=pb[sc], pick=np.isin(st[sc], pick))))
        print(f"LOEO30 {room}: trained on {n} pieces, candidates {len(dict.fromkeys(st))} stems, scored {int(sc.sum())} pieces, pick {pick}", flush=True)
    A = pd.concat(rows, ignore_index=True); A.to_csv(f"{OUT}/lowp5_rows30.csv", index=False)
    g = A.assign(ok=(A.p_base > .5) == (A.y == 1))
    for room, h in list(g.groupby("room")) + [("env1-3", g[g.room != "env3-1"])]:
        print(room, f"KPI1 {100 * h[h.obj == 0].ok.mean():.1f} KPI2 {100 * h[h.obj == 1].ok.mean():.1f} all {100 * h.ok.mean():.1f} n {len(h)}", flush=True)


if __name__ == "__main__":
    todo = ARG or ["loeo", "A", "B", "C", "D", "DEMO"]
    if "loeo" in todo: loeo30()
    names = [n for n in todo if n != "loeo"]
    if names: K.scenarios30(names)
