"""13F (seq13pw) LOEO as cy_all12_loeo (1 min) and cy_all12_30 (30 s), with the held-out room calibrated WITHOUT labels
(user 11-26: 정답 라벨을 못 본다는 가정하에 P 낮은 5개로 calibration). Training unchanged: the other three rooms, every
capture, their own f5 references, same code / seeds. Held-out room:
  pass 1  reference = median / MAD over every candidate minute of the room (no labels) -> 5-seed mean P
  pass 2  reference = the 5 candidate minutes with the lowest pass-1 P (30 s: a minute's P = mean of its two pieces, its
          two pieces enter the reference); a picked minute is judged with the other four (as backend tfm_phys calibrate)
Candidates: (a) the room's Data-count set + its 5 install minutes, (b) the Data-count set only.
Scored: the same 905 rows as loeo_seq13pw.pkl (30 s: their 1810 pieces). The nets are evaluated in numpy
(backend.tfm_model.forward, cy_env2data13.params); checks: numpy vs torch, and the rebuilt f5 reference vs the stored
loeo_seq13pw.pkl / all12_30_seq13pw.pkl P.
    cy_lowp5.py          train + score -> data/env2data13/lowp5_seq13pw.pkl
    cy_lowp5.py score    score the stored run
lg_csi_general session 2026-11-26."""
import sys; sys.path.insert(0, "/tmp"); sys.path.insert(0, "/home/lg_csi/ml_lab/scripts"); sys.path.insert(0, "/home/lg_csi/feitcsi_parser-ml")
import os; os.environ["OMP_NUM_THREADS"] = "1"; ARG = sys.argv[1:]; sys.argv = ["x"]
import numpy as np, pandas as pd
from multiprocessing import Pool
import cy_env2data13 as E2
import cy_all12 as A12
import cy_all12_loeo as L
import cy_all12_30 as M30
from backend.tfm_model import forward as np_forward
P, S, EX = E2.P, E2.S, E2.EX
FS = "seq13pw"; ROOMS = L.ROOMS; REF = P.META["ref_keys"]; OUT = f"{E2.OUT}/lowp5_{FS}.pkl"


def job(a):
    DD, room, seed, L1, TEST = a; s = P.data(DD, FS, "f5", "std"); trr = [r for r in ROOMS if r != room]
    if DD == 30:
        f, net, n = M30.train(s, trr, L1, seed)
    else:                                                        # cy_all12_loeo.job's training, verbatim
        tr = np.flatnonzero(np.isin(S.ds[s.row], trr) & s.grid); Z = [s.pieces(tr, trr, False)]; y = [S.y[s.row[tr]]]
        extra = ([("env2", E2.SER, np.ones(len(E2.SER), int))] if "env2" in trr else []) + \
                ([("env1", [r for _, _, r in L1], np.array([v for _, v, _ in L1], int))] if "env1" in trr else [])
        for rm, rows, yy in extra:
            e = np.flatnonzero(S.ds == rm)[0]; X = EX.model_x(rows, FS, 60); n, K = X.shape[:2]
            Z.append(s.calib(X, np.broadcast_to(s.MED[e], (n, K)), np.broadcast_to(s.MAD[e], (n, K)))); y.append(yy)
        Ztr, ytr = np.concatenate(Z), np.concatenate(y); f = S.transform(Ztr); net = S.train(f(Ztr), ytr, seed, 25, 40); n = len(ytr)
    keys = list(TEST) + [k for k in REF[room] if k not in set(TEST)]
    oldk = {S.ROW[k]: k for k in keys if k in S.ROW}
    io = [i for i in range(len(s.row)) if s.grid[i] and s.row[i] in oldk]
    pk = [(oldk[s.row[i]], int(s.off[i])) for i in io]; Xs = [s.X[io]]
    ser = E2.SER if DD == 60 else M30.SER30
    new = [r for r in ser if r["stem"] in set(keys) and r["stem"] not in S.ROW]
    if new: Xs.append(EX.model_x(new, FS, DD)); pk += [(r["stem"], int(r.get("off", 0)) if DD == 30 else 0) for r in new]
    X = np.concatenate(Xs); m, K = X.shape[:2]
    e = np.flatnonzero(S.ds == room)[0]; sd = np.exp(0.5 * np.log(s.MAD[e]) + 0.5 * np.log(s.pool(trr)))
    p_cur = S.pred(net, f(s.calib(X, np.broadcast_to(s.MED[e], (m, K)), np.broadcast_to(sd, (m, K)))))
    fv = dict(zip(f.__code__.co_freevars, (c.cell_contents for c in f.__closure__)))
    return dict(DD=DD, room=room, seed=seed, n=n, pk=pk, X=X, W=E2.params(net), mu=fv["mu"], sd=fv["sd"], cal=list(s.cal),
                pool=s.pool(trr), med_e=s.MED[e], mad_e=s.MAD[e], p_cur=p_cur)


def fwd(o, Z):
    x = np.concatenate([np.nan_to_num((Z - o["mu"][None, :, None]) / o["sd"][None, :, None]), np.isfinite(Z).astype(float)], 1).astype(np.float32)
    return 1 / (1 + np.exp(-np.array([np_forward(o["W"], xi.astype(float)) for xi in x])))


def calib(o, X, med, mad):
    sd = np.exp(0.5 * np.log(mad) + 0.5 * np.log(o["pool"])); c = o["cal"]; out = X.copy()
    out[:, c] = (X[:, c] - med[c, None]) / sd[c, None]; return out


def ens(O, X, med, mad): return np.mean([fwd(o, calib(o, X, med, mad)) for o in O], 0)


def acc(ok, ob):
    k = lambda m: 100 * ok[m].mean() if m.any() else np.nan
    return k(ob == 0), k(ob == 1), 100 * ok.mean(), len(ok)


def score(R):
    D = L.test_sets(); Dk = D.set_index(["room", "stem"])
    Lo = pd.read_pickle(f"{E2.OUT}/loeo_{FS}.pkl").set_index(["room", "stem"])
    R30 = {(rm, sd): p for rm, sd, p, _ in pd.read_pickle(f"{E2.OUT}/all12_30_{FS}.pkl")["loeo"]}
    tabs, picks = {}, []
    for DD in (60, 30):
        res = {k: {} for k in ("f5", "low5 a", "low5 b")}
        for room in ROOMS:
            O = sorted([o for o in R if o["DD"] == DD and o["room"] == room], key=lambda o: o["seed"]); assert len(O) == len(S.SEEDS)
            pk = O[0]["pk"]; assert all(o["pk"] == pk for o in O[1:])
            X = O[0]["X"]; st = np.array([k for k, _ in pk]); test = set(D[D.room == room].stem)
            # checks: numpy == torch, rebuilt f5 == stored run, f5 stats == the stats of the 5 install minutes
            for o in O:
                pn = fwd(o, calib(o, X, o["med_e"], o["mad_e"])); dn = np.abs(pn - o["p_cur"]).max()
                if DD == 60: ref = Lo.loc[[(room, k) for k in st if k in test], f"p{o['seed']}"].to_numpy(); mine = o["p_cur"][np.isin(st, list(test))]
                else: ref = np.array([R30[(room, o["seed"])][kk] for kk in pk if kk[0] in test]); mine = o["p_cur"][np.isin(st, list(test))]
                ds_ = np.abs(ref - mine).max()
                if dn > 1e-4 or ds_ > 1e-4: print(f"  CHECK {DD}s {room} seed {o['seed']}: numpy-torch {dn:.2g}, vs stored {ds_:.2g}", flush=True)
            med5, mad5 = S.stats(X[np.isin(st, REF[room])]); assert np.allclose(med5, O[0]["med_e"]) and np.allclose(mad5, O[0]["mad_e"]), (DD, room)
            Pf5 = ens(O, X, O[0]["med_e"], O[0]["mad_e"])
            out = {"f5": Pf5}
            for var, cand in (("low5 a", np.ones(len(st), bool)), ("low5 b", np.isin(st, list(test)))):
                med1, mad1 = S.stats(X[cand]); P1 = ens(O, X, med1, mad1)
                pm = pd.Series(P1[cand]).groupby(st[cand]).mean().sort_values(); pick = list(pm.index[:5])
                med2, mad2 = S.stats(X[np.isin(st, pick)]); P2 = ens(O, X, med2, mad2)
                for c in pick:                                     # a picked minute: the other four as reference
                    mi, ma = S.stats(X[np.isin(st, [q for q in pick if q != c])]); w = st == c; P2[w] = ens(O, X[w], mi, ma)
                out[var] = P2
                for c in pick:
                    lab = ("install" if c in REF[room] and c not in test else "") + (" " + Dk.loc[(room, c), "cond"] if c in test else "")
                    picks.append(dict(DD=DD, room=room, var=var, stem=c, P1=round(float(pm[c]), 4), what=lab.strip(),
                                      y=int(Dk.loc[(room, c), "y"]) if c in test else 0))
            sc = np.isin(st, list(test)); yy = Dk.loc[[(room, k) for k in st[sc]], "y"].to_numpy(); ob = Dk.loc[[(room, k) for k in st[sc]], "obj"].to_numpy()
            for k, Pv in out.items(): res[k][room] = ((Pv[sc] > .5) == (yy == 1), ob)
        for k, r in res.items():
            rows = {rm: acc(*r[rm]) for rm in ROOMS}
            rows["Total"] = acc(np.concatenate([r[rm][0] for rm in ROOMS]), np.concatenate([r[rm][1] for rm in ROOMS]))
            tabs[(f"{DD}s", k)] = pd.DataFrame(rows, index=["KPI1", "KPI2", "all", "n"]).T
    T = pd.concat(tabs).round(1); pd.set_option("display.width", 200); print(T.to_string())
    print(pd.DataFrame(picks).to_string(), flush=True); return T


if __name__ == "__main__":
    if ARG and ARG[0] == "score": score(pd.read_pickle(OUT)); sys.exit()
    D = L.test_sets(); GT = L.GT; G1 = GT[(GT.env == "env1") & ~GT.stem.isin(set(S.D.key))]; assert len(G1) == 70
    with Pool(6) as pl:
        L60 = pl.map(A12.series, list(zip(G1.stem, G1.y)))
        L30 = pl.map(M30.series30, [(st, int(yv), o) for st, yv in zip(G1.stem, G1.y) for o in (0, 30)])
    assert not [st for st, _, r in L60 + L30 if "err" in r] and len(L30) == 140
    print("env1 leftovers ready", flush=True)
    J = [(DD, rm, sd, L60 if DD == 60 else L30, D[D.room == rm].stem.tolist()) for DD in (60, 30) for rm in ROOMS for sd in S.SEEDS]
    R = []
    with Pool(5, maxtasksperchild=1) as pl:
        for i, o in enumerate(pl.imap_unordered(job, J)):
            R.append(o); print(f"{i + 1}/{len(J)} {o['DD']}s {o['room']} seed {o['seed']} trained on {o['n']}", flush=True)
    pd.to_pickle(R, OUT); score(R)
