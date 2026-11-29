"""30 s 13F judged as the deck's 1-min all-data numbers (user 11-25: 30초 판정 모델의 환경별·시나리오별 정확도, 1분과 비교):
(1) LOEO as cy_all12_loeo: train on every capture of the other rooms (env2's 110 later, env1's 70 leftovers included),
    judge each room's Data-count set without its five install refs;
(2) the env1 + env2 all-data model (scnC fold + the same extras) on scenario C minutes, A (env3's install reference) and
    B (its own first five minutes, cy_short_b5), as cy_all12.
Each minute = its two 30 s grid pieces (offsets 0 / 30), each judged; f5 calibration, crop 20, 25 epochs, 5 seeds, the
recipe of cy_demo30_all. The 1-min rows are re-scored from loeo_seq13pw.pkl / all12_seq13pw_abc.pkl with the same code.
Out: data/env2data13/all12_30_seq13pw.pkl. cyphy session 2026-11-25."""
import sys; sys.path.insert(0, "/tmp"); sys.path.insert(0, "/home/lg_csi/ml_lab/scripts"); sys.path.insert(0, "/home/lg_csi/feitcsi_parser-ml")
import os; os.environ["OMP_NUM_THREADS"] = "1"; ARG = sys.argv[1:]; sys.argv = ["x"]
import numpy as np, pandas as pd
from multiprocessing import Pool
import cy_env2data13 as E2
import cy_all12_loeo as L
import cy_short_phys_extract as PX
import cy_short_b5 as B5
P, S, EX = E2.P, E2.S, E2.EX
FS = "seq13pw"; DD = 30; CROP = int(round(31 * 40 / 61)); CAP = "/home/lg_csi/lg_csi_captures"; ROOMS = L.ROOMS
SER30 = pd.read_pickle(f"{S.LAB}/cy_env2_extra_series.pkl")[30]
OUT = f"{E2.OUT}/all12_30_{FS}.pkl"


def series30(a):
    stem, yv, off = a
    r = PX.run((("train", stem, f"{CAP}/{stem[:8]}/{stem}.bin", off, float(off), float(off + 30)), 30, "std")); return stem, yv, r


def train(s, trr, L1, seed):
    tr = np.flatnonzero(np.isin(S.ds[s.row], trr) & s.grid); Z = [s.pieces(tr, trr, False)]; y = [S.y[s.row[tr]]]
    extra = ([("env2", SER30, np.ones(len(SER30), int))] if "env2" in trr else []) + \
            ([("env1", [r for _, _, r in L1], np.array([v for _, v, _ in L1], int))] if "env1" in trr else [])
    for rm, rows, yy in extra:
        e = np.flatnonzero(S.ds == rm)[0]; X = EX.model_x(rows, FS, DD); n, K = X.shape[:2]
        Z.append(s.calib(X, np.broadcast_to(s.MED[e], (n, K)), np.broadcast_to(s.MAD[e], (n, K)))); y.append(yy)
    Ztr, ytr = np.concatenate(Z), np.concatenate(y); f = S.transform(Ztr)
    return f, S.train(f(Ztr), ytr, seed, 25, CROP), len(ytr)


def loeo(a):
    room, seed, L1, TEST = a; s = P.data(DD, FS, "f5", "std"); trr = [r for r in ROOMS if r != room]
    f, net, n = train(s, trr, L1, seed)
    e = np.flatnonzero(S.ds == room)[0]; sd = np.exp(0.5 * np.log(s.MAD[e]) + 0.5 * np.log(s.pool(trr)))
    old = {S.ROW[k]: k for k in TEST if k in S.ROW}
    io = [i for i in range(len(s.row)) if s.grid[i] and s.row[i] in old]
    keys = [(old[s.row[i]], int(s.off[i])) for i in io]; Xs = [s.X[io]]
    new = [r for r in SER30 if r["stem"] in set(TEST) and r["stem"] not in S.ROW]
    if new: Xs.append(EX.model_x(new, FS, DD)); keys += [(r["stem"], int(r["off"])) for r in new]
    X = np.concatenate(Xs); m, K = X.shape[:2]
    p = S.pred(net, f(s.calib(X, np.broadcast_to(s.MED[e], (m, K)), np.broadcast_to(sd, (m, K)))))
    return room, seed, dict(zip(keys, p)), n


def abc(a):
    seed, L1 = a; s = P.data(DD, FS, "f5", "std"); s.calB = B5.calB5.__get__(s); _, trr = S.OUTER[4]
    f, net, n = train(s, trr, L1, seed)
    te = np.flatnonzero(s.grid & (S.ds[s.row] == "scnC") & ~P.ISREF[s.row])
    return seed, dict(row=s.row[te], p=S.pred(net, f(s.pieces(te, trr, True))), A=S.pred(net, f(s.calA(trr))),
                      B=S.pred(net, f(s.calB(trr))), n=n)


def acc(ok, ob):
    k = lambda m: 100 * ok[m].mean() if m.any() else np.nan
    return k(ob == 0), k(ob == 1), 100 * ok.mean(), len(ok)


def score(R):
    D = R["D"].set_index("stem"); rows = {}
    for tag, src in (("1 min", None), ("30 s", R)):
        if src is None:
            Lo = pd.read_pickle(f"{E2.OUT}/loeo_{FS}.pkl"); ok = ((Lo.P > .5) == (Lo.y == 1)).to_numpy(); room, ob = Lo.room.to_numpy(), Lo.obj.to_numpy()
            A0 = pd.read_pickle(f"{E2.OUT}/all12_{FS}_abc.pkl"); rep = 1
        else:
            Pk = {}
            for rm, sd, p, _ in src["loeo"]:
                for k, v in p.items(): Pk.setdefault(k, []).append(v)
            assert all(len(v) == len(S.SEEDS) for v in Pk.values())
            ks = sorted(Pk); st = [k[0] for k in ks]; Pm = np.array([np.mean(Pk[k]) for k in ks])
            ok = (Pm > .5) == (D.loc[st, "y"].to_numpy() == 1); room, ob = D.loc[st, "room"].to_numpy(), D.loc[st, "obj"].to_numpy()
            A0 = {sd: o for sd, o in src["abc"]}; rep = 2
        for rm in ROOMS: rows[(tag, rm)] = acc(ok[room == rm], ob[room == rm])
        rows[(tag, "Total")] = acc(ok, ob)
        mean = lambda k: np.mean([o[k] for o in A0.values()], 0); row = next(iter(A0.values()))["row"]
        objA = pd.read_csv(f"{S.LAB}/lgg_scnA_41.csv").obj.to_numpy(int)
        rows[(tag, "Scenario A")] = acc((mean("A") > .5) == np.repeat(S.yA, rep), np.repeat(objA, rep))
        rows[(tag, "Scenario B")] = acc((mean("B") > .5) == np.repeat(S.yB, rep), np.zeros(15 * rep, int))
        rows[(tag, "Scenario C")] = acc((mean("p") > .5) == S.y[row], S.obj[row])
    T = pd.DataFrame(rows, index=["KPI1", "KPI2", "all", "n"]).T.round(1); print(T.to_string(), flush=True); return T


if __name__ == "__main__":
    if ARG and ARG[0] == "score": score(pd.read_pickle(OUT)); sys.exit()
    D = L.test_sets(); GT = L.GT; G1 = GT[(GT.env == "env1") & ~GT.stem.isin(set(S.D.key))]; assert len(G1) == 70
    with Pool(6) as pl: L1 = pl.map(series30, [(st, int(yv), o) for st, yv in zip(G1.stem, G1.y) for o in (0, 30)])
    assert not [st for st, _, r in L1 if "err" in r] and len(L1) == 140
    J = [(rm, sd, L1, D[D.room == rm].stem.tolist()) for rm in ROOMS for sd in S.SEEDS]
    with Pool(5, maxtasksperchild=1) as pl: RL = pl.map(loeo, J)
    for rm, sd, p, n in RL:
        if sd == S.SEEDS[0]: print(rm, "trained on", n, "pieces, judged", len(p), flush=True)
    with Pool(5, maxtasksperchild=1) as pl: RA = pl.map(abc, [(sd, L1) for sd in S.SEEDS])
    print("abc trained on", RA[0][1]["n"], flush=True)
    R = dict(D=D, loeo=RL, abc=RA); pd.to_pickle(R, OUT); score(R)
