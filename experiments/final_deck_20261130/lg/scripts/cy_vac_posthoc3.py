"""Phase 3 of cy_vac_posthoc (user 11-29, same request; current nets untouched): crop-min (4 crops of 40 s, offsets
0/7/14/21) combined with the reference ensemble -- min of P over three label-free test references of the held-out room
(the deck's low-P5 own two passes, mb, per-channel floor), at w .5 and w 0 -- and a crop-min low-P5 pick (both passes
judged with crop-min). LOEO env1-3 (800 min), seed 3, deck test pool (scored minutes, as the deck's P_cur).
Nested choice among the methods (other rooms only; KPI#1 and KPI#2-without-vacuum each >= deck - 5 %p).
Out: data/env2data13/vac_posthoc3.{pkl,out}. cyphy session 2026-11-29."""
import sys; sys.path.insert(0, "/home/lg_csi/ml_lab/scripts")
import os; os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, pandas as pd
import cy_vac_posthoc as VP
V, S, L, P, C, FP, sig, logit = VP.V, VP.S, VP.L, VP.P, VP.C, VP.FP, VP.sig, VP.logit
OFFS = (0, 7, 14, 21)


def rowstats(X, st, pk):
    med, mad = S.stats(X[np.isin(st, pk)]); MED = np.tile(med, (len(st), 1)); MAD = np.tile(mad, (len(st), 1))
    for c in pk:
        mi, ma = S.stats(X[np.isin(st, [q for q in pk if q != c])]); MED[st == c] = mi; MAD[st == c] = ma
    return MED, MAD


def zcal(o, X, MED, MAD, w):
    return np.stack([V.calib(o, X[i:i + 1], MED[i], MAD[i], w)[0] for i in range(len(X))])


def p_base(o, Z): return sig(logit(o, Z))
def p_cmin(o, Z): return np.min([sig(logit(o, Z, s0, 40)) for s0 in OFFS], 0)


if __name__ == "__main__":
    D = L.test_sets(); cur = pd.read_pickle(C.OUT); s = P.data(60, V.FS, "f5", "std"); RR = []
    for r in V.ROOMS:
        o = sorted([q for q in cur if q["DD"] == 60 and q["room"] == r], key=lambda q: q["seed"])[V.SINGLE[60]]
        T = D[D.room == r].drop_duplicates("stem"); X, st = V.eval_cands(s, 60, r, T.stem.tolist()); keep = list(dict.fromkeys(st))
        t = T.set_index("stem").loc[st]; d = dict(room=r, y=t.y.to_numpy(), obj=t.obj.to_numpy(), cat=np.array([VP.cat(c, y) for c, y in zip(t.cond, t.y)]))
        lp, _ = V.lowp_pick([o], X, st, keep); mb = FP.pick(X, st, "motion+breath", set(keep))
        fm, fa = V.floor_stats(X, st, keep)
        REF = {"lowP": rowstats(X, st, lp), "mb": rowstats(X, st, mb), "floor": (np.tile(fm, (len(st), 1)), np.tile(fa, (len(st), 1)))}
        Pd = {}
        for w in (0.5, 0.0):
            for rn, (MED, MAD) in REF.items():
                Z = zcal(o, X, MED, MAD, w); Pd[("base", rn, w)] = p_base(o, Z); Pd[("cmin", rn, w)] = p_cmin(o, Z)
        # crop-min low-P5: pass 1 on all minutes' stats, pick the 5 lowest crop-min P, pass 2 judged with crop-min
        med, mad = S.stats(X); Z1 = zcal(o, X, np.tile(med, (len(st), 1)), np.tile(mad, (len(st), 1)), 0.5)
        p1 = pd.Series(p_cmin(o, Z1)).groupby(st).mean(); lpc = list(p1.sort_values().index[:5])
        Pd[("cmin", "lowP-cmin", 0.5)] = p_cmin(o, zcal(o, X, *rowstats(X, st, lpc), 0.5))
        d["P"] = Pd; RR.append(d); print(r, "done", flush=True)

    M = {"deck": [("base", "lowP", 0.5)], "crop-min": [("cmin", "lowP", 0.5)], "crop-min, lowP by crop-min": [("cmin", "lowP-cmin", 0.5)],
         "ref-min w.5": [("base", x, 0.5) for x in ("lowP", "mb", "floor")], "ref-min w0": [("base", x, 0.0) for x in ("lowP", "mb", "floor")],
         "crop-min + ref-min w.5": [("cmin", x, 0.5) for x in ("lowP", "mb", "floor")], "crop-min + ref-min w0": [("cmin", x, 0.0) for x in ("lowP", "mb", "floor")],
         "crop-min + lowP,mb w.5": [("cmin", x, 0.5) for x in ("lowP", "mb")], "crop-min mb w.5": [("cmin", "mb", 0.5)], "crop-min mb w0": [("cmin", "mb", 0.0)],
         "crop-min lowP w0": [("cmin", "lowP", 0.0)]}
    PR = {m: {d["room"]: np.min([d["P"][k] for k in ks], 0) for d in RR} for m, ks in M.items()}
    CATS = ["empty", "person", "vac", "vac+p", "fan", "fan+p"]

    def score(Pd, rooms):
        ok = np.concatenate([(Pd[q["room"]] > .5) == q["y"] for q in RR if q["room"] in rooms])
        cc = np.concatenate([q["cat"] for q in RR if q["room"] in rooms]); ob = np.concatenate([q["obj"] for q in RR if q["room"] in rooms])
        out = {k: 100 * ok[cc == k].mean() if (cc == k).any() else np.nan for k in CATS}
        out.update(KPI1=100 * ok[ob == 0].mean(), KPI2=100 * ok[ob == 1].mean() if (ob == 1).any() else np.nan,
                   KPI2_novac=100 * ok[(ob == 1) & (cc != "vac")].mean() if ((ob == 1) & (cc != "vac")).any() else np.nan, all=100 * ok.mean())
        return out
    E13 = ["env1", "env2", "env3"]
    T = pd.DataFrame([dict(method=m, **score(PR[m], E13), env31=score(PR[m], ["env3-1"])["KPI1"], **{f"vac_{r}": score(PR[m], [r])["vac"] for r in E13}) for m in M])
    assert abs(T.set_index("method").loc["deck", "all"] - 91.5) < 0.1
    pd.set_option("display.width", 260)
    print("== outer, env1-3 800 min (every method; optimistic)\n" + T.round(1).to_string(index=False))
    ch, Pn = {}, {}
    for r in E13:
        oth = [q["room"] for q in RR if q["room"] != r]; b0 = score(PR["deck"], oth)
        feas = [(m, score(PR[m], oth)) for m in M if m != "deck"]
        feas = [(m, s_) for m, s_ in feas if s_["KPI1"] >= b0["KPI1"] - 5 and s_["KPI2_novac"] >= b0["KPI2_novac"] - 5]
        ch[r] = max(feas, key=lambda z: (z[1]["vac"], z[1]["all"]))[0]; Pn[r] = PR[ch[r]][r]
    print("\n== nested choice among the methods:", ch)
    print(pd.DataFrame([dict(method="deck", **score(PR["deck"], E13)), dict(method="NESTED", **score(Pn, E13))]).round(1).to_string(index=False))
    pd.to_pickle(dict(T=T, ch=ch), f"{VP.E}/vac_posthoc3.pkl")
