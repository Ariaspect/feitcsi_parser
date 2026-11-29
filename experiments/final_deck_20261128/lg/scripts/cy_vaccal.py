"""Calibration for the robot vacuum (user 11-27: 다른 라벨 정확도가 5 %p 정도까진 떨어져도 되니까 로봇청소기 빈방을 최대한
올릴 수 있는 보정 방식; 시간 오래 걸려도 됨; 테스트까지). 13F seq13pw, 1 min only (user: 30초 판정은 고려하지마), LOEO, label-free at the deployed room.
Candidate pool of a room = its minutes WITHOUT the install minutes (no guaranteed install recording).

Training-reference rules (how each training room is calibrated when the model is trained):
  f5     its install empties (the current training; labels of training rooms are allowed)
  lowP   its 5 lowest-P minutes by an f5 model that never saw it (singles pick for pairs, pairs pick for triples)
  mb     its 5 quietest minutes by motion rank among minutes with below-median breathing rank (model-free)
  floor  per channel, the quietest 10 % of its minutes on that channel (model-free)
Test-reference rules (the held-out room), each with the test scale sd = mad^w * pool^(1-w), w in 0 / 0.5 / 1
(0.5 is the current; pool = the training rooms' reference MADs):
  lowP-own   two passes with the judging model (the current rule)
  lowP-f5    the 5 lowest-P minutes by the f5 model trained on the same rooms (picker and judge are different nets)
  mb, floor  as above
  consensus  the 5 lowest mean rank of (pass-1 P of the judging model, motion rank)
  ens-mean / ens-min   mean / min of P over the lowP-own, mb and floor references
Picked minutes are judged with the other four. Models: the 5-seed mean and the deck single (1 min seed 3).

Objective: vacuum-only accuracy, subject to KPI#1 and KPI#2-without-vacuum-only each >= the current method - 5 %p.
Honest choice: for each held-out room r, the method is chosen on the other rooms only (pair models trained without r and
without the validation room v, judged on v, pooled over v), then applied to r. All methods' outer numbers are reported too
(the best of those is optimistic).
Out: data/env2data13/vaccal_seq13pw.{pkl,out}. lg_csi_general session 2026-11-27."""
import sys; sys.path.insert(0, "/tmp"); sys.path.insert(0, "/home/lg_csi/ml_lab/scripts"); sys.path.insert(0, "/home/lg_csi/feitcsi_parser-ml")
import os; os.environ["OMP_NUM_THREADS"] = "1"; ARG = sys.argv[1:]; sys.argv = ["x"]
import itertools
import numpy as np, pandas as pd
from multiprocessing import Pool
import cy_featpick as FP
TD = FP.TD; C, E2, A12, L, M30, P, S, EX = TD.C, TD.E2, TD.A12, TD.L, TD.M30, TD.P, TD.S, TD.EX
FS = TD.FS; ROOMS = TD.ROOMS; CH = FP.CH; OUT = f"{E2.OUT}/vaccal_{FS}"; SINGLE = TD.SINGLE; DDS = (60,)
TRS = ["f5", "lowP", "mb", "floor"]; TRULES = ["lowP-own", "lowP-f5", "mb", "floor", "consensus", "ens-mean", "ens-min"]; WS = [0.0, 0.5, 1.0]
MOT = [CH.index(c) for c in FP.MOT]; Q = 0.1


# ---------- numpy forward, batched (checked against backend.tfm_model.forward) ----------
def ln(z, g, b): return (z - z.mean(-1, keepdims=True)) / np.sqrt(z.var(-1, keepdims=True) + 1e-5) * g + b


def fwd_logit(W, x):
    n, _, T = x.shape; z = np.einsum("nct,dc->ntd", x, W["inp_w"]) + W["inp_b"] + W["pos"][:T]
    z = np.concatenate([np.broadcast_to(W["cls"], (n, 1, z.shape[2])), z], 1); d = z.shape[2]; dh = d // 2
    qkv = z @ W["in_w"].T + W["in_b"]; q, k, v = qkv[..., :d], qkv[..., d:2 * d], qkv[..., 2 * d:]; hs = []
    for i in range(2):
        sl = slice(i * dh, (i + 1) * dh); a = q[..., sl] @ np.swapaxes(k[..., sl], 1, 2) / np.sqrt(dh)
        a = np.exp(a - a.max(-1, keepdims=True)); a /= a.sum(-1, keepdims=True); hs.append(a @ v[..., sl])
    z = ln(z + np.concatenate(hs, -1) @ W["out_w"].T + W["out_b"], W["n1_g"], W["n1_b"])
    z = ln(z + np.maximum(z @ W["l1_w"].T + W["l1_b"], 0) @ W["l2_w"].T + W["l2_b"], W["n2_g"], W["n2_b"])
    return z[:, 0] @ W["h_w"][0] + W["h_b"][0]


def prob(o, Z):
    x = np.concatenate([np.nan_to_num((Z - o["mu"][None, :, None]) / o["sd"][None, :, None]), np.isfinite(Z).astype(float)], 1).astype(np.float32)
    return 1 / (1 + np.exp(-fwd_logit(o["W"], x.astype(float))))


def calib(o, X, med, mad, w):
    sd = np.exp(w * np.log(mad) + (1 - w) * np.log(o["pool"])); c = o["cal"]; out = X.copy()
    out[:, c] = (X[:, c] - med[c, None]) / sd[c, None]; return out


def ens(OO, X, med, mad, w): return np.mean([prob(o, calib(o, X, med, mad, w)) for o in OO], 0)


# ---------- reference rules on raw X ----------
def levels(X, st):
    return pd.DataFrame(np.nanmedian(X, 2)).groupby(st).mean()


def floor_stats(X, st, keep):
    lv = levels(X, st).loc[keep]; K = X.shape[1]; med = np.zeros(K); mad = np.ones(K)
    for c in range(K):
        m = lv.index[lv[c] <= lv[c].quantile(Q)]; mm, aa = S.stats(X[np.isin(st, m)][:, [c]]); med[c], mad[c] = mm[0], aa[0]
    return med, mad


def lowp_pick(OO, X, st, keep, w=0.5):
    cm = np.isin(st, keep); med, mad = S.stats(X[cm]); p = pd.Series(ens(OO, X[cm], med, mad, w)).groupby(st[cm]).mean()
    return list(p.sort_values().index[:5]), p


def judge_pick(OO, X, st, pk, w):
    med, mad = S.stats(X[np.isin(st, pk)]); p = ens(OO, X, med, mad, w)
    for c in pk:
        mi, ma = S.stats(X[np.isin(st, [q for q in pk if q != c])]); m = st == c; p[m] = ens(OO, X[m], mi, ma, w)
    return p


# ---------- training ----------
def params(f, net, refs, rooms):
    fv = dict(zip(f.__code__.co_freevars, (c.cell_contents for c in f.__closure__)))
    return dict(W=E2.params(net), mu=fv["mu"], sd=fv["sd"], pool=TD.pool(refs, rooms))


def train_job(a):
    DD, rule, rooms, seed, L1, refs = a; s = P.data(DD, FS, "f5", "std")
    f, net, n = TD.train(s, DD, list(rooms), L1, refs, seed); o = params(f, net, refs, list(rooms)); o.update(DD=DD, rule=rule, rooms=rooms, seed=seed, n=n, cal=list(s.cal))
    return o


def eval_cands(s, DD, room, TEST):
    """The held-out / validation room's scored minutes (its Data-count set), as cy_lowp5.job, WITHOUT install minutes."""
    oldk = {S.ROW[k]: k for k in TEST if k in S.ROW}
    io = [i for i in range(len(s.row)) if s.grid[i] and s.row[i] in oldk]; st = [oldk[s.row[i]] for i in io]; Xs = [s.X[io]]
    ser = E2.SER if DD == 60 else M30.SER30; new = [r for r in ser if r["stem"] in set(TEST) and r["stem"] not in S.ROW]
    if new: Xs.append(EX.model_x(new, FS, DD)); st += [r["stem"] for r in new]
    return np.concatenate(Xs), np.array(st)


# ---------- scoring one context ----------
def score_ctx(a):
    """Every method on one (models trained on `rooms`, evaluated on room v). Returns per method / model type the per-piece
    correctness and groups."""
    DD, rooms, v, MODS, X, st, grp, y = a; keep = list(dict.fromkeys(st)); out = {}
    lv = levels(X, st); mrank = lv[MOT].rank().mean(1)
    mb = FP.pick(X, st, "motion+breath", set(keep)); fl = floor_stats(X, st, keep)
    for tr in TRS:
        Ofull = MODS[(tr, rooms)]; Of5 = MODS[("f5", rooms)]
        for mt, OO, OF in (("mean5", Ofull, Of5), ("single", [Ofull[SINGLE[DD]]], [Of5[SINGLE[DD]]])):
            pk_own, p1 = lowp_pick(OO, X, st, keep); pk_f5, _ = lowp_pick(OF, X, st, keep)
            cons = list(((p1.rank() + mrank.loc[p1.index]) / 2).sort_values().index[:5])
            for w in WS:
                Pr = {"lowP-own": judge_pick(OO, X, st, pk_own, w), "mb": judge_pick(OO, X, st, mb, w), "floor": ens(OO, X, *fl, w),
                      "consensus": judge_pick(OO, X, st, cons, w)}
                if tr != "f5": Pr["lowP-f5"] = judge_pick(OO, X, st, pk_f5, w)
                Pr["ens-mean"] = np.mean([Pr["lowP-own"], Pr["mb"], Pr["floor"]], 0); Pr["ens-min"] = np.min([Pr["lowP-own"], Pr["mb"], Pr["floor"]], 0)
                for k, p in Pr.items(): out[(tr, k, w, mt)] = (p > .5) == y
    return DD, rooms, v, out, grp


def metrics(ok, grp):
    k = lambda m: 100 * ok[m].mean() if m.any() else np.nan
    return dict(vac=k(grp == "vacuum only"), k1=k(np.isin(grp, ["empty", "person"])), k2o=k(np.isin(grp, ["machine only", "vacuum + person", "machine + person"])),
                vacp=k(grp == "vacuum + person"), all=100 * ok.mean(), n_vac=int((grp == "vacuum only").sum()))


if __name__ == "__main__":
    if not (ARG and ARG[0] == "score"):
        D = L.test_sets(); GT = L.GT; G1 = GT[(GT.env == "env1") & ~GT.stem.isin(set(S.D.key))]; assert len(G1) == 70
        with Pool(6) as pl:
            LL = {60: pl.map(A12.series, list(zip(G1.stem, G1.y)))}
        # check the batched forward against backend.tfm_model.forward on the stored cy_lowp5 nets
        from backend.tfm_model import forward as npf
        o = pd.read_pickle(C.OUT)[0]; Z = calib(o, o["X"][:20], o["med_e"], o["mad_e"], 0.5)
        x = np.concatenate([np.nan_to_num((Z - o["mu"][None, :, None]) / o["sd"][None, :, None]), np.isfinite(Z).astype(float)], 1).astype(np.float32)
        ref = np.array([npf(o["W"], xi.astype(float)) for xi in x]); assert np.abs(ref - fwd_logit(o["W"], x.astype(float))).max() < 1e-8; print("batched forward ok", flush=True)
        SETS = {1: [(r,) for r in ROOMS], 2: list(itertools.combinations(ROOMS, 2)), 3: list(itertools.combinations(ROOMS, 3))}
        MODS, REFS, TRP = {}, {}, []
        lab = TD.labels()
        for DD in DDS:
            s = P.data(DD, FS, "f5", "std"); CA = {t: TD.cands(s, DD, t, LL[DD]) for t in ROOMS}
            KEEP = {t: [k for k in dict.fromkeys(CA[t][1]) if k not in set(C.REF[t])] for t in ROOMS}
            f5r = TD.f5refs(s, ROOMS)
            free = {}
            for t in ROOMS:
                X, st = CA[t]; mb = FP.pick(X, st, "motion+breath", set(KEEP[t])); free[("mb", t)] = S.stats(X[np.isin(st, mb)])
                free[("floor", t)] = floor_stats(X, st, KEEP[t]); TRP += [dict(DD=DD, rule="mb", room=t, picker="-", stem=k) for k in mb]
            # stage A: f5 models on every room set
            J = [(DD, "f5", rs, sd, LL[DD], {t: f5r[t] for t in rs}) for n in (1, 2, 3) for rs in SETS[n] for sd in S.SEEDS]
            with Pool(5, maxtasksperchild=1) as pl:
                for i, o in enumerate(pl.imap_unordered(train_job, J)): MODS.setdefault((DD, "f5", o["rooms"]), []).append(o); print(f"{DD}s f5 {i + 1}/{len(J)}", flush=True)
            for k in MODS: MODS[k].sort(key=lambda o: o["seed"])
            # lowP training references: picked by the f5 model on the other rooms of the set
            J = []
            for n in (2, 3):
                for rs in SETS[n]:
                    refs = {}
                    for rule in ("lowP", "mb", "floor"):
                        for t in rs:
                            if rule == "lowP":
                                picker = tuple(x for x in rs if x != t); X, st = CA[t]; pk, _ = lowp_pick(MODS[(DD, "f5", picker)], X, st, KEEP[t])
                                refs.setdefault(rule, {})[t] = S.stats(X[np.isin(st, pk)]); TRP += [dict(DD=DD, rule="lowP", room=t, picker="+".join(picker), stem=k) for k in pk]
                            else: refs.setdefault(rule, {})[t] = free[(rule, t)]
                        J += [(DD, rule, rs, sd, LL[DD], refs[rule]) for sd in S.SEEDS]
                        REFS[(DD, rule, rs)] = refs[rule]
            with Pool(5, maxtasksperchild=1) as pl:
                for i, o in enumerate(pl.imap_unordered(train_job, J)): MODS.setdefault((DD, o["rule"], o["rooms"]), []).append(o); print(f"{DD}s B {i + 1}/{len(J)}", flush=True)
            for k in MODS: MODS[k].sort(key=lambda o: o["seed"])
        # contexts: outer (triple without r, judged on r) and inner (pair without r and v, judged on v)
        CTX = []
        for DD in DDS:
            s = P.data(DD, FS, "f5", "std")
            EC = {}
            for v in ROOMS:
                T = D[D.room == v]; X, st = eval_cands(s, DD, v, T.stem.tolist()); t = T.set_index("stem").loc[st]
                vac = t.cond.str.contains("vacuum|Robot", case=False).to_numpy(); yv = t.y.to_numpy() == 1; ob = t.obj.to_numpy() == 1
                grp = np.select([vac & ~yv, vac & yv, ~ob & ~yv, ~ob & yv, ob & ~yv], ["vacuum only", "vacuum + person", "empty", "person", "machine only"], "machine + person")
                EC[v] = (X, st, grp, yv)
            for rs in itertools.combinations(ROOMS, 3):
                v = [x for x in ROOMS if x not in rs][0]; CTX.append((DD, rs, v, {(tr, rs): MODS[(DD, tr, rs)] for tr in TRS}, *EC[v]))
            for rs in itertools.combinations(ROOMS, 2):
                for v in [x for x in ROOMS if x not in rs]: CTX.append((DD, rs, v, {(tr, rs): MODS[(DD, tr, rs)] for tr in TRS}, *EC[v]))
        print("contexts", len(CTX), flush=True)
        with Pool(5) as pl: RES = []; [RES.append(r) or print(f"scored {len(RES)}/{len(CTX)}", flush=True) for r in pl.imap_unordered(score_ctx, CTX)]
        tp = pd.DataFrame(TRP); tp["cond"] = tp.stem.map(lambda k: lab.get(k, ("?", -1))[0]); tp["y"] = tp.stem.map(lambda k: lab.get(k, ("?", -1))[1])
        pd.to_pickle(dict(RES=RES, TRP=tp, REFS=REFS), OUT + ".pkl")
    B = pd.read_pickle(OUT + ".pkl"); RES, tp = B["RES"], B["TRP"]
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    tp["empty"] = tp.cond.astype(str).str.lower() == "empty"
    print("training-room references (truly empty, no person %):\n" + (100 * tp.groupby(["DD", "rule"]).agg(empty=("empty", "mean"), noperson=("y", lambda s: (s == 0).mean()))).round(0).to_string())
    rows = []
    for DD in DDS:
        for mt in ("mean5", "single"):
            outer = {r: x for x in RES for r in [x[2]] if x[0] == DD and len(x[1]) == 3}
            meths = [k[:3] for k in next(iter(outer.values()))[3] if k[3] == mt]
            base = ("f5", "lowP-own", 0.5)

            def pooled(ctxs, m):
                ok = np.concatenate([c[3][m + (mt,)] for c in ctxs]); g = np.concatenate([c[4] for c in ctxs]); return metrics(ok, g)
            O = {m: pooled(outer.values(), m) for m in meths}
            sel = {}
            for r in ROOMS:                                   # nested choice for held-out r: pair models without r, judged on v != r
                inner = [x for x in RES if x[0] == DD and len(x[1]) == 2 and r not in x[1] and x[2] != r]
                I = {m: pooled(inner, m) for m in meths}; b = I[base]
                ok = [m for m in meths if I[m]["k1"] >= b["k1"] - 5 and I[m]["k2o"] >= b["k2o"] - 5]
                sel[r] = max(ok, key=lambda m: (round(I[m]["vac"], 6), I[m]["all"]))
            okn = np.concatenate([outer[r][3][sel[r] + (mt,)] for r in ROOMS]); gn = np.concatenate([outer[r][4] for r in ROOMS])
            N = metrics(okn, gn)
            print(f"\n== {DD}s {mt}: nested choice per held-out room: " + ", ".join(f"{r}: {'/'.join(map(str, sel[r]))}" for r in ROOMS))
            rows.append(dict(DD=DD, model=mt, method="current (f5 train, lowP-own, w .5)", **O[base]))
            rows.append(dict(DD=DD, model=mt, method="NESTED CHOICE", **N))
            for m in sorted(meths, key=lambda m: -O[m]["vac"]):
                if m != base: rows.append(dict(DD=DD, model=mt, method="/".join(map(str, m)), **O[m]))
            print(pd.DataFrame([x for x in rows if x["DD"] == DD and x["model"] == mt]).drop(columns=["DD", "model"]).round(1).head(45).to_string(index=False), flush=True)
    pd.DataFrame(rows).to_csv(OUT + ".csv", index=False)
