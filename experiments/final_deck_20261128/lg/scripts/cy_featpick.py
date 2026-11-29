"""Pick the reference by the smallest feature value instead of model P (user 11-27: 특정 feature(움직임)가 가장 작은 빈방
을 뽑는 방식은 어때). 13F seq13pw, 1 min and 30 s, LOEO as cy_all12_loeo / cy_all12_30.
A minute's feature = median over its seconds of the raw (log) channel (30 s: mean of its two pieces). Rules, 5 minutes:
  one channel   the 5 smallest of s025 / s2 / sT / g15_res / u_g15v
  motion        the 5 smallest mean rank over those five
  motion+breath motion among minutes whose breathing rank (pk_w + bs_w level) is below the room median
Pools: "with install" (the room's minutes + its 5 install minutes) and "no install".
 A  test only: the current nets (cy_lowp5, training rooms on their install empties); the held-out room by the rule
 B  train as deploy: the training rooms' references picked by the SAME rule from their own training minutes (same pool
    definition), retrained; the held-out room by the rule. No model is involved in picking.
A reference minute is judged with the other four. Labels only score. Out: data/env2data13/featpick.{pkl,csv,out}."""
import sys; sys.path.insert(0, "/tmp"); sys.path.insert(0, "/home/lg_csi/ml_lab/scripts"); sys.path.insert(0, "/home/lg_csi/feitcsi_parser-ml")
import os; os.environ["OMP_NUM_THREADS"] = "1"; ARG = sys.argv[1:]; sys.argv = ["x"]
import numpy as np, pandas as pd
from multiprocessing import Pool
import cy_traindeploy as TD
C, E2, A12, L, M30, P, S, EX = TD.C, TD.E2, TD.A12, TD.L, TD.M30, TD.P, TD.S, TD.EX
FS = TD.FS; ROOMS = TD.ROOMS; OUT = f"{E2.OUT}/featpick_{FS}"; CH = P.META["models"][FS]["channels"]
MOT = ["s025", "s2", "sT", "g15_res", "u_g15v"]; BR = ["pk_w", "bs_w"]
RULES_A = MOT + ["motion", "motion+breath"]; RULES_B = ["motion", "motion+breath"]; POOLS = ["with install", "no install"]


def pick(X, st, rule, keep=None):
    """5 minutes by the rule among the stems in `keep` (all when None)."""
    lv = pd.DataFrame(np.nanmedian(X, 2), columns=CH).groupby(st).mean()
    if keep is not None: lv = lv.loc[[k for k in lv.index if k in keep]]
    if rule in MOT: sc = lv[rule]
    else:
        sc = lv[MOT].rank().mean(1)
        if rule == "motion+breath": br = lv[BR].rank().mean(1); sc = sc[br < br.median()]
    return list(sc.sort_values(kind="stable").index[:5])


def judge(OO, X, st, pk):
    med, mad = S.stats(X[np.isin(st, pk)]); Pv = C.ens(OO, X, med, mad)
    for c in pk:
        mi, ma = S.stats(X[np.isin(st, [q for q in pk if q != c])]); w = st == c; Pv[w] = C.ens(OO, X[w], mi, ma)
    return Pv


def job(a):
    DD, rule, pool_, room, seed, L1, TEST, refs = a; o = TD.final_job((DD, f"{rule}|{pool_}", room, seed, L1, TEST, refs)); o["rule"], o["pool_"] = rule, pool_
    return o


def score(nets, tag, rules, lab, D, Dk, rows, picks):
    for DD in (60, 30):
        single = TD.SINGLE[DD]
        for rule in rules:
            for pool_ in POOLS:
                res = {}
                for room in ROOMS:
                    O = nets(DD, rule, pool_, room); X = O[0]["X"]; st = np.array([k for k, _ in O[0]["pk"]]); test = set(D[D.room == room].stem)
                    sc = np.isin(st, list(test)); yy = Dk.loc[[(room, k) for k in st[sc]], "y"].to_numpy(); ob = Dk.loc[[(room, k) for k in st[sc]], "obj"].to_numpy()
                    pk = pick(X, st, rule, None if pool_ == "with install" else test)
                    for k in pk: picks.append(dict(part=tag, DD=DD, rule=rule, pool=pool_, room=room, stem=k, cond=lab.get(k, ("install", 0))[0] if k in test else "install",
                                                   y=lab.get(k, ("install", 0))[1] if k in test else 0))
                    for mname, OO in ((f"seed{single}", [O[single]]), ("mean5", O)):
                        res.setdefault(mname, {})[room] = ((judge(OO, X, st, pk)[sc] > .5) == (yy == 1), ob)
                for mname, r in res.items():
                    for rm in ROOMS + ["Total"]:
                        a = TD.acc(np.concatenate([r[x][0] for x in ROOMS]), np.concatenate([r[x][1] for x in ROOMS])) if rm == "Total" else TD.acc(*r[rm])
                        rows.append(dict(part=tag, DD=DD, rule=rule, pool=pool_, model=mname, room=rm, KPI1=a[0], KPI2=a[1], all=a[2]))
            print(tag, DD, rule, "scored", flush=True)


def report(rows, picks):
    T = pd.DataFrame(rows); Pk = pd.DataFrame(picks); T.to_csv(OUT + ".csv", index=False); Pk.to_csv(OUT + "_picks.csv", index=False)
    Pk["empty"] = Pk.cond.astype(str).str.lower().isin(["empty", "install"]); Pk["noperson"] = Pk.y == 0
    pur = (100 * Pk.groupby(["part", "DD", "pool", "rule"])[["empty", "noperson"]].mean()).round(0)
    tot = T[T.room == "Total"].pivot_table(index=["part", "DD", "pool", "rule"], columns="model", values="all").round(1)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400)
    print(pur.join(tot).to_string())
    print(T[(T.room == "Total")].round(1).to_string(index=False))
    print(Pk[~Pk.noperson].to_string(index=False), flush=True)


if __name__ == "__main__":
    D = L.test_sets(); Dk = D.set_index(["room", "stem"]); lab = TD.labels(); rows, picks = [], []
    R0 = pd.read_pickle(C.OUT)                                              # part A: the current nets
    netsA = lambda DD, rule, pool_, room: sorted([o for o in R0 if o["DD"] == DD and o["room"] == room], key=lambda o: o["seed"])
    score(netsA, "A test only", RULES_A, lab, D, Dk, rows, picks)
    if ARG and ARG[0] == "A": report(rows, picks); sys.exit()
    GT = L.GT; G1 = GT[(GT.env == "env1") & ~GT.stem.isin(set(S.D.key))]; assert len(G1) == 70
    with Pool(6) as pl:
        LL = {60: pl.map(A12.series, list(zip(G1.stem, G1.y))),
              30: pl.map(M30.series30, [(st, int(yv), o) for st, yv in zip(G1.stem, G1.y) for o in (0, 30)])}
    J = []; trpick = []
    for DD in (60, 30):
        s = P.data(DD, FS, "f5", "std"); CA = {t: TD.cands(s, DD, t, LL[DD]) for t in ROOMS}
        for rule in RULES_B:
            for pool_ in POOLS:
                refs = {}
                for t in ROOMS:
                    X, st = CA[t]; keep = None if pool_ == "with install" else set(st) - set(C.REF[t]); pk = pick(X, st, rule, keep)
                    refs[t] = S.stats(X[np.isin(st, pk)]); trpick += [dict(DD=DD, rule=rule, pool=pool_, room=t, cond=lab.get(k, ("?", -1))[0], y=lab.get(k, ("?", -1))[1],
                                                                          install=k in C.REF[t]) for k in pk]
                for r in ROOMS:
                    trr = [x for x in ROOMS if x != r]
                    J += [(DD, rule, pool_, r, sd, LL[DD], D[D.room == r].stem.tolist(), {t: refs[t] for t in trr}) for sd in S.SEEDS]
    tp = pd.DataFrame(trpick); tp["empty"] = tp.cond.astype(str).str.lower() == "empty"
    print("training-room picks (truly empty incl. install, no person %):\n" + (100 * tp.groupby(["DD", "pool", "rule"])[["empty"]].mean()).join(
          100 * (tp.y == 0).groupby([tp.DD, tp.pool, tp.rule]).mean().rename("noperson")).round(0).to_string(), flush=True)
    print(tp[tp.y != 0].to_string(index=False), flush=True)
    R = []
    with Pool(5, maxtasksperchild=1) as pl:
        for i, o in enumerate(pl.imap_unordered(job, J)): R.append(o); print(f"B {i + 1}/{len(J)}", flush=True)
    pd.to_pickle(dict(R=R, trpick=tp), OUT + ".pkl")
    netsB = lambda DD, rule, pool_, room: sorted([o for o in R if o["DD"] == DD and o["rule"] == rule and o["pool_"] == pool_ and o["room"] == room], key=lambda o: o["seed"])
    score(netsB, "B train as deploy", RULES_B, lab, D, Dk, rows, picks)
    report(rows, picks)
