"""Floor training WITH the install minutes (user 11-27: 학습 방 보정할 때 왜 설치빈방은 후보에서 빼? -> 다시 해).
Training-room reference "floor_in": per channel the quietest 10 % of ALL the room's training minutes, its install minutes
included (cy_vaccal / cy_vaccal_dual / cy_vaccal_demo left them out). Everything else unchanged:
  1-min LOEO: triples x 5 seeds, held-out room label-free (mb pick from its scored minutes without install, w 0), as
              vaccal_dual's floor/mb/0; compared with the current (f5 + low-P5 own, w .5) and the old floor nets (FM).
  Day 1 / Day 2 / demo: all12 (env1 + env2) x 5 seeds, deck references (install empties), w 0, as cy_vaccal_scn.
Out: data/env2data13/vaccal_inst.{pkl,out}"""
import sys; sys.path.insert(0, "/home/lg_csi/ml_lab/scripts")
import os; os.environ["OMP_NUM_THREADS"] = "1"
import itertools
import numpy as np, pandas as pd
from multiprocessing import Pool
import cy_vaccal_demo as Dm
import cy_scn5s as B
V, S, D2, ts, to_x = Dm.V, Dm.S, Dm.D2, Dm.ts, Dm.to_x
TD, FP, C, L, P, A12 = V.TD, V.FP, V.C, V.L, V.P, V.A12
ROOMS = V.ROOMS; DD = 60; SEED1 = Dm.SEED1; RS = ("env1", "env2"); OUT = f"{D2}/vaccal_inst"
by_seed = lambda OO: sorted(OO, key=lambda o: o["seed"])


def scenarios(MET):
    """MET: name -> (nets, w). Day 1, Day 2, demo windows with the deck references; rows of accuracy."""
    rows = []

    def add(scn, X, mi, ai, ok_fn, masks):
        for mt in ("single", "mean5"):
            for name, (OO, w) in MET.items():
                p = V.ens([OO[SEED1]] if mt == "single" else OO, X, mi, ai, w); ok = ok_fn(p)
                rows.extend(dict(scn=scn, model=mt, method=name, col=k, acc=100 * ok[m].mean() if m.any() else np.nan) for k, m in masks.items())
    H = lambda h, m: h * 3600 + m * 60
    Z = np.load(f"{B.OUT}/scn5s_X_C.npz"); T0, XC = Z["t0"], to_x(Z["X"])
    R1 = to_x(np.stack(list(B.run([(f"{B.CAP}/{k[:8]}/{k}.bin", 0.0, 61.0) for k in B.TP.META["ref_keys"]["env3-1"]]).values())))
    a, b = H(13, 23) + 1 + T0, H(13, 23) + 1 + T0 + 61.0
    ov = lambda iv: np.array([any(x < hi and y > lo for lo, hi in iv) for x, y in zip(a, b)])
    y1, f1 = ov([(H(13, 23), H(14, 8)), (H(14, 21), H(14, 50) + 40), (H(14, 56) + 45, H(16, 1))]), ov([(H(14, 46), H(16, 1))])
    hm = lambda s: H(int(s[:2]), int(s[3:]))
    SEG1 = [("13:23", "14:02", "13:23~14:02 2명"), ("14:02", "14:08", "14:02~14:08 1명 (누움)"), ("14:08", "14:21", "14:08~14:21 빈방"),
            ("14:21", "14:36", "14:21~14:36 1명"), ("14:36", "14:46", "14:36~14:46 2명"), ("14:46", "14:51", "14:46~14:51 2명 + 실링팬"),
            ("14:51", "14:57", "14:51~14:57 빈방 + 실링팬"), ("14:57", "16:01", "14:57~16:01 2명 + 실링팬")]
    add("Day 1", XC, *S.stats(R1), lambda p: (p > .5) == y1,
        {"KPI#1": ~f1, "KPI#2": f1, "전체": np.ones(len(a), bool), **{lab: (a >= hm(x)) & (b <= hm(y)) for x, y, lab in SEG1}})
    z = np.load(f"{D2}/day2_all_replay2_X.npz"); o = np.argsort(z["t"]); t = z["t"][o]; X = to_x(z["X"][o][:, :13])
    ref = np.load(f"{D2}/day2_install_reference.npz"); rch = [str(c) for c in ref["channels"]]
    mi, ai = S.stats(to_x(ref["minutes"][:, [rch.index(c) for c in Dm.CH13]]))
    a, b = t - 61, t
    ovd = lambda iv: np.array([any(x < ts(hi) and y > ts(lo) for lo, hi in iv) for x, y in zip(a, b)])
    y2, f2 = ovd(Dm.OCC[:3]), ovd([("15:00:00", "15:40:00")]); inD = (a >= ts("14:21:00")) & (b <= ts("15:45:29"))
    SEG2 = [("14:21:00", "14:35:00", "14:21~14:35 1명, 걸어다님"), ("14:35:00", "14:50:00", "14:35~14:50 1명, TV 시청"), ("14:50:00", "15:00:00", "14:50~15:00 빈방"),
            ("15:00:00", "15:15:00", "15:00~15:15 1명 앉음 + 회전 선풍기"), ("15:15:00", "15:27:00", "15:15~15:27 1명 걸음 + 회전 선풍기"),
            ("15:27:00", "15:40:00", "15:27~15:40 빈방 + 회전 선풍기"), ("15:40:00", "15:45:29", "15:40~15:45 1명, TV 시청")]
    add("Day 2", X, mi, ai, lambda p: (p > .5) == y2, {"KPI#1": inD & ~f2, "KPI#2": inD & f2, "전체": inD, **{lab: (a >= ts(x)) & (b <= ts(y)) for x, y, lab in SEG2}})
    dm = (t >= ts("17:06:00")) & (t <= ts("17:14:00")); assert dm.sum() == 97
    yd = ((a < ts("17:11:40")) & (b > ts("17:07:30"))) | (a < ts("17:05:20")); SB = [ts(x) for x, _ in Dm.SEG] + [ts("17:14:00") + 1]
    add("demo", X, mi, ai, lambda p: (p > .5) == yd, {"KPI#1": dm & (b <= ts("17:10:00")), "KPI#2": dm & (b > ts("17:10:00")), "전체": dm,
                                                       **{lab: dm & (b >= SB[i]) & (b < SB[i + 1]) for i, (_, lab) in enumerate(Dm.SEG)}})
    return rows


if __name__ == "__main__":
    D = L.test_sets(); GT = L.GT; G1 = GT[(GT.env == "env1") & ~GT.stem.isin(set(S.D.key))]
    with Pool(6) as pl: L1 = pl.map(A12.series, list(zip(G1.stem, G1.y)))
    s = P.data(DD, V.FS, "f5", "std"); CA = {t: TD.cands(s, DD, t, L1) for t in ROOMS}
    fl = {t: V.floor_stats(*CA[t], list(dict.fromkeys(CA[t][1]))) for t in ROOMS}
    # how many install minutes would the old floor have missed: per channel, install minutes inside the 10 % floor
    for t in ROOMS:
        lv = V.levels(*CA[t]); ref = [k for k in C.REF[t] if k in lv.index]; n_in = {V.CH[c]: int((lv.loc[ref, c] <= lv[c].quantile(V.Q)).sum()) for c in s.cal}
        print(f"{t}: minutes {len(lv)}, install {len(ref)}, install minutes in the 10 % floor per channel {n_in}", flush=True)
    if os.path.exists(OUT + "_nets.pkl"): NETS = pd.read_pickle(OUT + "_nets.pkl")
    else:
        J = [(DD, "floor_in", rs, sd, L1, {t: fl[t] for t in rs}) for rs in itertools.combinations(ROOMS, 3) for sd in S.SEEDS]
        J += [(DD, "floor_in", RS, sd, L1, {t: fl[t] for t in RS}) for sd in S.SEEDS]
        with Pool(5, maxtasksperchild=1) as pl: NETS = []; [NETS.append(o) or print(f"trained {len(NETS)}/{len(J)}", flush=True) for o in pl.imap_unordered(V.train_job, J)]
        pd.to_pickle(NETS, OUT + "_nets.pkl")
    FM = pd.read_pickle(f"{D2}/vaccal_dual.pkl")["FM"]; cur = pd.read_pickle(C.OUT)
    # ---- 1-min LOEO ----
    rows = []
    for r in ROOMS:
        rs = tuple(x for x in ROOMS if x != r)
        Oi = by_seed([o for o in NETS if o["rooms"] == rs]); Of = by_seed([o for o in FM if o["rooms"] == rs])
        Oc = by_seed([o for o in cur if o["DD"] == 60 and o["room"] == r])
        T = D[D.room == r]; X, st = V.eval_cands(s, DD, r, T.stem.tolist()); t = T.set_index("stem").loc[st]
        vac = t.cond.str.contains("vacuum|Robot", case=False).to_numpy(); y = t.y.to_numpy() == 1; ob = t.obj.to_numpy() == 1
        grp = np.select([vac & ~y, vac & y, ~ob & ~y, ~ob & y, ob & ~y], ["vacuum only", "vacuum + person", "empty", "person", "machine only"], "machine + person")
        keep = list(dict.fromkeys(st)); mb = FP.pick(X, st, "motion+breath", set(keep))
        for mt in ("single", "mean5"):
            sel = (lambda OO: [OO[SEED1]]) if mt == "single" else (lambda OO: OO)
            M = {"current": V.judge_pick(sel(Oc), X, st, V.lowp_pick(sel(Oc), X, st, keep)[0], 0.5),
                 "old floor (install out)": V.judge_pick(sel(Of), X, st, mb, 0.0), "new floor (install in)": V.judge_pick(sel(Oi), X, st, mb, 0.0)}
            for name, p in M.items():
                ok = (p > .5) == y
                rows += [dict(model=mt, method=name, room=r, grp=g, n=int((grp == g).sum()), hits=int(ok[grp == g].sum())) for g in np.unique(grp)]
    T = pd.DataFrame(rows); T["kpi"] = np.where(T.grp.isin(["empty", "person"]), "KPI#1", "KPI#2")
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400)
    for mt in ("single", "mean5"):
        q = T[T.model == mt]; out = []
        for (meth, room), g in list(q.groupby(["method", "room"], sort=False)) + [((m, "전체"), g) for m, g in q.groupby("method", sort=False)]:
            k = g.groupby("kpi")[["hits", "n"]].sum(); a = g[["hits", "n"]].sum()
            out.append(dict(method=meth, room=room, **{kk: 100 * k.hits.get(kk, np.nan) / k.n.get(kk, np.nan) for kk in ("KPI#1", "KPI#2")}, 전체=100 * a.hits / a.n))
        print(f"\n== 1-min LOEO, {mt}\n" + pd.DataFrame(out).pivot_table(index="room", columns="method", values=["KPI#1", "KPI#2", "전체"], sort=False).round(1).to_string())
        gg = q.groupby(["method", "grp"], sort=False)[["hits", "n"]].sum(); print((100 * gg.hits / gg.n).unstack("method").round(1).to_string())
    # ---- scenarios ----
    A0 = pd.read_pickle(Dm.OUT + "_nets.pkl")
    MET = {"current": (by_seed([o for o in A0 if o["rule"] == "f5"]), 0.5), "old floor (install out)": (by_seed([o for o in A0 if o["rule"] == "floor"]), 0.0),
           "new floor (install in)": (by_seed([o for o in NETS if o["rooms"] == RS]), 0.0)}
    SR = pd.DataFrame(scenarios(MET)); pd.to_pickle(dict(loeo=T, scn=SR), OUT + ".pkl")
    for scn in ("Day 1", "Day 2", "demo"):
        q = SR[SR.scn == scn]; cols = list(dict.fromkeys(q.col))
        print(f"\n== {scn}\n" + q.pivot_table(index="col", columns=["model", "method"], values="acc", sort=False).loc[cols].round(1).to_string())
