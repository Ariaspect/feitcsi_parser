"""Train as you deploy (user 11-27: "2번 진행해봐"): the training rooms get the same label-free reference the deployed
room gets -- its 5 lowest-P minutes -- instead of their five install empties. 13F (seq13pw), 1 min and 30 s, LOEO as
cy_all12_loeo / cy_all12_30 (every capture of the other three rooms, 5 seeds, same recipe).
  pickers   for every pair of rooms, nets trained on that pair (f5, as before) judge each of the two other rooms: pass-1
            reference = median / MAD over all that room's training minutes (Data rows + install + extras), 5-seed mean P,
            the 5 lowest minutes (30 s: a minute's P = the mean of its pieces) -> that room's reference
  fold r    each training room t takes the picks of the pair model that saw neither r nor t (never the held-out room);
            the training rooms are calibrated with those references (no labels); the test shrink pool = their MADs
  test      held-out room: low-P5 exactly as cy_lowp5 (and f5 for reference), 5-seed mean and the deck singles
            (1 min seed 3, 30 s seed 1)
Variant trainf5 (install references, the current training) must reproduce cy_lowp5 / the deck numbers.
Out: data/env2data13/traindeploy_seq13pw.pkl. lg_csi_general session 2026-11-27."""
import sys; sys.path.insert(0, "/tmp"); sys.path.insert(0, "/home/lg_csi/ml_lab/scripts"); sys.path.insert(0, "/home/lg_csi/feitcsi_parser-ml")
import os; os.environ["OMP_NUM_THREADS"] = "1"; ARG = sys.argv[1:]; sys.argv = ["x"]
import itertools
import numpy as np, pandas as pd
from multiprocessing import Pool
import cy_lowp5 as C
import cy_lowp5_seed as SD
E2, A12, L, M30, P, S, EX = C.E2, C.A12, C.L, C.M30, C.P, C.S, C.EX
FS = C.FS; ROOMS = C.ROOMS; OUT = f"{E2.OUT}/traindeploy_{FS}.pkl"; KEY = S.D.key.to_numpy()
PAIRS = list(itertools.combinations(ROOMS, 2)); SINGLE = {60: 3, 30: 1}
bc = lambda v, n: np.broadcast_to(v, (n, len(v)))


def extras(DD, rooms, L1):
    """As cy_all12_loeo / cy_all12_30: env2's 110 later captures (y 1), env1's 70 leftovers; same order (env2 first)."""
    out = []
    if "env2" in rooms:
        ser = E2.SER if DD == 60 else M30.SER30; out.append(("env2", ser, np.ones(len(ser), int), [r["stem"] for r in ser]))
    if "env1" in rooms: out.append(("env1", [r for _, _, r in L1], np.array([v for _, v, _ in L1], int), [st for st, _, _ in L1]))
    return out


def build(s, DD, rooms, L1, refs):
    """Training set of `rooms`, room t calibrated with refs[t] = (med, mad) (no shrink, as the training always was)."""
    tr = np.flatnonzero(np.isin(S.ds[s.row], rooms) & s.grid); rm = S.ds[s.row[tr]]
    Z = [s.calib(s.X[tr], np.stack([refs[r][0] for r in rm]), np.stack([refs[r][1] for r in rm]))]; y = [S.y[s.row[tr]]]
    for room, rows, yy, _ in extras(DD, rooms, L1):
        X = EX.model_x(rows, FS, DD); Z.append(s.calib(X, bc(refs[room][0], len(X)), bc(refs[room][1], len(X)))); y.append(yy)
    return np.concatenate(Z), np.concatenate(y)


def train(s, DD, rooms, L1, refs, seed):
    Ztr, ytr = build(s, DD, rooms, L1, refs); f = S.transform(Ztr)
    return f, S.train(f(Ztr), ytr, seed, 25, 40 if DD == 60 else M30.CROP), len(ytr)


def f5refs(s, rooms):
    return {r: (s.MED[np.flatnonzero(S.ds == r)[0]], s.MAD[np.flatnonzero(S.ds == r)[0]]) for r in rooms}


def pool(refs, rooms): return np.exp(np.median(np.log(np.stack([refs[r][1] for r in rooms])), 0))


def cands(s, DD, room, L1):
    """Every training minute of `room` (its grid pieces, install minutes included, plus its extras) and their stems."""
    i = np.flatnonzero((S.ds[s.row] == room) & s.grid); X = [s.X[i]]; st = [KEY[s.row[i]]]
    for _, rows, _, ks in extras(DD, [room], L1): X.append(EX.model_x(rows, FS, DD)); st.append(np.array(ks))
    return np.concatenate(X), np.concatenate(st)


def pair_job(a):
    DD, pair, seed, L1 = a; s = P.data(DD, FS, "f5", "std"); refs = f5refs(s, pair); f, net, n = train(s, DD, list(pair), L1, refs, seed)
    out = {}
    for t in [r for r in ROOMS if r not in pair]:
        X, st = cands(s, DD, t, L1); med, mad = S.stats(X); sd = np.exp(0.5 * np.log(mad) + 0.5 * np.log(pool(refs, pair)))
        out[t] = (st, S.pred(net, f(s.calib(X, bc(med, len(X)), bc(sd, len(X))))))
    return DD, pair, seed, out


def final_job(a):
    DD, var, room, seed, L1, TEST, refs = a; s = P.data(DD, FS, "f5", "std"); trr = [r for r in ROOMS if r != room]
    f, net, n = train(s, DD, trr, L1, refs, seed)
    keys = list(TEST) + [k for k in C.REF[room] if k not in set(TEST)]           # test candidates, as cy_lowp5.job
    oldk = {S.ROW[k]: k for k in keys if k in S.ROW}
    io = [i for i in range(len(s.row)) if s.grid[i] and s.row[i] in oldk]
    pk = [(oldk[s.row[i]], int(s.off[i])) for i in io]; Xs = [s.X[io]]
    ser = E2.SER if DD == 60 else M30.SER30
    new = [r for r in ser if r["stem"] in set(keys) and r["stem"] not in S.ROW]
    if new: Xs.append(EX.model_x(new, FS, DD)); pk += [(r["stem"], int(r.get("off", 0)) if DD == 30 else 0) for r in new]
    e = np.flatnonzero(S.ds == room)[0]; fv = dict(zip(f.__code__.co_freevars, (c.cell_contents for c in f.__closure__)))
    return dict(DD=DD, var=var, room=room, seed=seed, n=n, pk=pk, X=np.concatenate(Xs), W=E2.params(net), mu=fv["mu"], sd=fv["sd"],
                cal=list(s.cal), pool=pool(refs, trr), med_e=s.MED[e], mad_e=s.MAD[e])


def labels():
    lab = {k: (c, int(y)) for k, c, y in zip(S.D.key, S.D.cond, S.D.y)}
    for r in L.GT.itertuples(): lab.setdefault(r.stem, (r.cond, int(r.y)))
    return lab


def acc(ok, ob):
    k = lambda m: 100 * ok[m].mean() if m.any() else np.nan
    return k(ob == 0), k(ob == 1), 100 * ok.mean()


def score(B):
    R, PK = B["final"], B["picks"]; D = L.test_sets(); Dk = D.set_index(["room", "stem"]); lab = labels(); rows = []
    print("== training-room references picked without labels (pair model that saw neither room)")
    pr = []
    for (DD, pair, t), pick in sorted(PK.items()):
        c = [lab.get(k, ("?", -1)) for k in pick]; pr += [dict(DD=DD, room=t, empty=str(x[0]).lower() == "empty", noperson=x[1] == 0) for x in c]
        print(f"  {DD}s {t:6s} by {'+'.join(pair):12s}: " + ", ".join(f"{x[0]}" for x in c))
    pr = pd.DataFrame(pr); print("  truly empty / no person (%):\n" + (100 * pr.groupby("DD")[["empty", "noperson"]].mean()).round(0).to_string())
    for DD in (60, 30):
        for var in ("trainf5", "trainlow5"):
            res = {}
            for room in ROOMS:
                O = sorted([o for o in R if o["DD"] == DD and o["var"] == var and o["room"] == room], key=lambda o: o["seed"]); assert len(O) == 5
                X = O[0]["X"]; st = np.array([k for k, _ in O[0]["pk"]]); sc = np.isin(st, D[D.room == room].stem)
                yy = Dk.loc[[(room, k) for k in st[sc]], "y"].to_numpy(); ob = Dk.loc[[(room, k) for k in st[sc]], "obj"].to_numpy()
                one = [O[SINGLE[DD]]]
                Pv = {"test f5 mean5": C.ens(O, X, O[0]["med_e"], O[0]["mad_e"]), f"test f5 seed{SINGLE[DD]}": C.ens(one, X, O[0]["med_e"], O[0]["mad_e"]),
                      "test low5 mean5": SD.low5(O, X, st, DD), f"test low5 seed{SINGLE[DD]}": SD.low5(one, X, st, DD)}
                for k, p in Pv.items(): res.setdefault(k, {})[room] = ((p[sc] > .5) == (yy == 1), ob)
            for k, r in res.items():
                for rm in ROOMS + ["Total"]:
                    a = acc(np.concatenate([r[x][0] for x in ROOMS]), np.concatenate([r[x][1] for x in ROOMS])) if rm == "Total" else acc(*r[rm])
                    rows.append(dict(DD=DD, train=var, test=k, room=rm, KPI1=a[0], KPI2=a[1], all=a[2]))
    T = pd.DataFrame(rows); T.to_csv(f"{E2.OUT}/traindeploy_{FS}.csv", index=False); pd.set_option("display.width", 250)
    print(T.pivot_table(index=["DD", "test", "train"], columns="room", values="all").round(1).to_string())
    print(T[T.room == "Total"].round(1).to_string(index=False)); return T


if __name__ == "__main__":
    if ARG and ARG[0] == "score": score(pd.read_pickle(OUT)); sys.exit()
    D = L.test_sets(); GT = L.GT; G1 = GT[(GT.env == "env1") & ~GT.stem.isin(set(S.D.key))]; assert len(G1) == 70
    with Pool(6) as pl:
        LL = {60: pl.map(A12.series, list(zip(G1.stem, G1.y))),
              30: pl.map(M30.series30, [(st, int(yv), o) for st, yv in zip(G1.stem, G1.y) for o in (0, 30)])}
    assert not [st for st, _, r in LL[60] + LL[30] if "err" in r]
    J = [(DD, p, sd, LL[DD]) for DD in (60, 30) for p in PAIRS for sd in S.SEEDS]; RP = []
    with Pool(5, maxtasksperchild=1) as pl:
        for i, o in enumerate(pl.imap_unordered(pair_job, J)): RP.append(o); print(f"pickers {i + 1}/{len(J)}", flush=True)
    PK = {}
    for DD in (60, 30):
        for p in PAIRS:
            for t in [r for r in ROOMS if r not in p]:
                outs = [o[3][t] for o in RP if o[0] == DD and o[1] == p]; st = outs[0][0]; assert all((x[0] == st).all() for x in outs)
                PK[(DD, p, t)] = list(pd.Series(np.mean([x[1] for x in outs], 0)).groupby(st).mean().sort_values().index[:5])
    J2 = []
    for DD in (60, 30):
        s = P.data(DD, FS, "f5", "std")
        for r in ROOMS:
            trr = [x for x in ROOMS if x != r]; low = {}
            for t in trr:
                X, st = cands(s, DD, t, LL[DD]); low[t] = S.stats(X[np.isin(st, PK[(DD, tuple(x for x in ROOMS if x not in (r, t)), t)])])
            for var, refs in (("trainf5", f5refs(s, trr)), ("trainlow5", low)):
                J2 += [(DD, var, r, sd, LL[DD], D[D.room == r].stem.tolist(), refs) for sd in S.SEEDS]
    R2 = []
    with Pool(5, maxtasksperchild=1) as pl:
        for i, o in enumerate(pl.imap_unordered(final_job, J2)): R2.append(o); print(f"final {i + 1}/{len(J2)} {o['DD']}s {o['var']} {o['room']} seed {o['seed']} n {o['n']}", flush=True)
    B = dict(final=R2, picks=PK); pd.to_pickle(B, OUT); score(B)
