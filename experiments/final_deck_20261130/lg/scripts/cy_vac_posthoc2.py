"""Phase 2 of cy_vac_posthoc.py (user 11-29, same request): the crop-ensemble family in detail, with the current nets
untouched, plus its cost on the streamed scenarios.
LOEO (env1-3, 800 min, seed 3, deck calibration): crop length L in {30, 40, 50} s at every offset step 3 s (positions
offset), P aggregated by min / 10th / 25th percentile / mean; also the 4-crop min of phase 1 combined with the motion scale
k 1.25 / 1.5. Nested choice within the family (other rooms only, same constraint as phase 1). Per-room vacuum numbers.
Scenarios (never used for any choice): Day 1, Day 2 and the 8-min demo with the all12 f5 nets (env1 + env2, seed 3) and
the deck's install references (w .5), every 5 s on the last 61 s, GT any-part (as cy_vaccal_scn.py); entry and exit
delays = time from the event to the first window judged correctly and staying correct for the next window.
Out: data/env2data13/vac_posthoc2.{pkl,out}. cyphy session 2026-11-29."""
import sys; sys.path.insert(0, "/home/lg_csi/ml_lab/scripts")
import os; os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, pandas as pd
import cy_vac_posthoc as VP
import cy_vaccal_demo as Dm
import cy_scn5s as B
V, S, sig, logit = VP.V, VP.S, VP.sig, VP.logit


def crops(o, Z, L, step):
    offs = list(range(0, 61 - L + 1, step))
    if offs[-1] != 61 - L: offs.append(61 - L)
    return np.stack([sig(logit(o, Z, s0, L)) for s0 in offs])


AGG = {"min": lambda p: p.min(0), "q10": lambda p: np.quantile(p, .1, 0), "q25": lambda p: np.quantile(p, .25, 0), "mean": lambda p: p.mean(0)}
GRID = [(L, st, a) for L in (30, 40, 50) for st in (3, 7) for a in AGG]


def method_p(o, Z, m):
    if m == "base": return sig(logit(o, Z))
    if m.startswith("k"):                      # 4-crop min with the motion scale
        k = float(m[1:]); Z = Z.copy(); Z[:, VP.MOTC] /= k; return crops(o, Z, 40, 7).min(0)
    L, st, a = m.split("/"); return AGG[a](crops(o, Z, int(L), int(st)))


if __name__ == "__main__":
    RR = VP.build()
    for d in RR: d["cat"] = np.array([VP.cat(c, y) for c, y in zip(d["cond"], d["y"])])
    METH = ["base"] + [f"{L}/{st}/{a}" for L, st, a in GRID] + ["k1.25", "k1.5"]
    PR = {m: {d["room"]: method_p(d["o"], d["Z"], m) for d in RR} for m in METH}
    CATS = ["empty", "person", "vac", "vac+p", "fan", "fan+p"]

    def score(Pd, rooms):
        ok = np.concatenate([(Pd[q["room"]] > .5) == q["y"] for q in RR if q["room"] in rooms])
        cc = np.concatenate([q["cat"] for q in RR if q["room"] in rooms]); ob = np.concatenate([q["obj"] for q in RR if q["room"] in rooms])
        out = {k: 100 * ok[cc == k].mean() if (cc == k).any() else np.nan for k in CATS}
        out.update(KPI1=100 * ok[ob == 0].mean(), KPI2=100 * ok[ob == 1].mean() if (ob == 1).any() else np.nan,
                   KPI2_novac=100 * ok[(ob == 1) & (cc != "vac")].mean() if ((ob == 1) & (cc != "vac")).any() else np.nan, all=100 * ok.mean())
        return out
    E13 = ["env1", "env2", "env3"]
    T = pd.DataFrame([dict(method=m, **score(PR[m], E13), env31=score(PR[m], ["env3-1"])["KPI1"],
                           **{f"vac_{r}": score(PR[m], [r])["vac"] for r in E13}) for m in METH])
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 200)
    print("== outer, env1-3 800 min (every setting; optimistic)\n" + T.round(1).to_string(index=False), flush=True)
    fam = [m for m in METH if "/" in m]; ch = {}; Pn = {}
    for r in E13:
        oth = [q["room"] for q in RR if q["room"] != r]; b0 = score(PR["base"], oth)
        feas = [(m, score(PR[m], oth)) for m in fam]
        feas = [(m, s_) for m, s_ in feas if s_["KPI1"] >= b0["KPI1"] - 5 and s_["KPI2_novac"] >= b0["KPI2_novac"] - 5]
        ch[r] = max(feas, key=lambda z: (z[1]["vac"], z[1]["all"]))[0]; Pn[r] = PR[ch[r]][r]
    print("\n== nested choice within the crop family:", ch)
    print(pd.DataFrame([dict(method="base", **score(PR["base"], E13)), dict(method="crop NESTED", **score(Pn, E13)),
                        dict(method="40/7/min (phase 1)", **score(PR["40/7/min"], E13))]).round(1).to_string(index=False), flush=True)

    # ---------------- scenarios ----------------
    DN = pd.read_pickle(Dm.OUT + "_nets.pkl"); Oc = sorted([o for o in DN if o["rule"] == "f5"], key=lambda o: o["seed"])[Dm.SEED1]
    to_x, ts = Dm.to_x, Dm.ts
    SC = {}
    Z1 = np.load(f"{B.OUT}/scn5s_X_C.npz"); T0, XC = Z1["t0"], to_x(Z1["X"])
    R1 = to_x(np.stack(list(B.run([(f"{B.CAP}/{k[:8]}/{k}.bin", 0.0, 61.0) for k in B.TP.META["ref_keys"]["env3-1"]]).values())))
    H = lambda h, m: h * 3600 + m * 60
    a1 = H(13, 23) + 1 + T0; b1 = a1 + 61.0
    ov = lambda iv, a, b: np.array([any(x < hi and y_ > lo for lo, hi in iv) for x, y_ in zip(a, b)])
    OCC1 = [(H(13, 23), H(14, 8)), (H(14, 21), H(14, 50) + 40), (H(14, 56) + 45, H(16, 1))]
    SC["Day 1"] = dict(X=XC, R=R1, a=a1, b=b1, y=ov(OCC1, a1, b1), f=ov([(H(14, 46), H(16, 1))], a1, b1), m=np.ones(len(a1), bool),
                       ent=[H(14, 21), H(14, 56) + 45], ext=[H(14, 8), H(14, 50) + 40])
    z = np.load(f"{Dm.D2}/day2_all_replay2_X.npz"); o_ = np.argsort(z["t"]); t = z["t"][o_]; X2 = to_x(z["X"][o_][:, :13])
    ref = np.load(f"{Dm.D2}/day2_install_reference.npz"); rch = [str(c) for c in ref["channels"]]
    R2 = to_x(ref["minutes"][:, [rch.index(c) for c in Dm.CH13]]); a2, b2 = t - 61, t
    OCC2 = [(ts(x), ts(y_)) for x, y_ in Dm.OCC[:3]]
    SC["Day 2"] = dict(X=X2, R=R2, a=a2, b=b2, y=ov(OCC2, a2, b2), f=ov([(ts("15:00:00"), ts("15:40:00"))], a2, b2),
                       m=(a2 >= ts("14:21:00")) & (b2 <= ts("15:45:29")), ent=[ts("14:21:00"), ts("15:00:00"), ts("15:40:00")], ext=[ts("14:50:00"), ts("15:27:00")])
    yd = ((a2 < ts("17:11:40")) & (b2 > ts("17:07:30"))) | (a2 < ts("17:05:20"))
    SC["demo"] = dict(X=X2, R=R2, a=a2, b=b2, y=yd, f=b2 > ts("17:10:00"), m=(t >= ts("17:06:00")) & (t <= ts("17:14:00")),
                      ent=[ts("17:07:30")], ext=[ts("17:11:40")])
    SMETH = ["base", "40/7/min", "40/7/q25", "40/7/mean", "50/3/min", ch.get("env3", "40/7/min")]
    rows = []
    for name, c in SC.items():
        mi, ai = S.stats(c["R"]); Z = V.calib(Oc, c["X"], mi, ai, 0.5)
        for m in dict.fromkeys(SMETH):
            p = method_p(Oc, Z, m); ok = (p > .5) == c["y"]; mm = c["m"]
            def delay(evts, want):
                out = []
                for e in evts:
                    idx = np.flatnonzero(c["b"] >= e)
                    j = next((i for k_, i in enumerate(idx[:-1]) if ((p[i] > .5) == want) and ((p[idx[k_ + 1]] > .5) == want)), None)
                    out.append(None if j is None else round(float(c["b"][j] - e)))
                return out
            rows.append(dict(scn=name, method=m, KPI1=100 * ok[mm & ~c["f"]].mean(), KPI2=100 * ok[mm & c["f"]].mean() if (mm & c["f"]).any() else np.nan,
                             all=100 * ok[mm].mean(), occ=100 * ok[mm & c["y"]].mean(), emp=100 * ok[mm & ~c["y"]].mean(),
                             entry_s=delay(c["ent"], True), exit_s=delay(c["ext"], False)))
    print("\n== scenarios (all12 f5 nets, install reference; never used for choosing)\n" + pd.DataFrame(rows).round(1).to_string(index=False))
    pd.to_pickle(dict(T=T, ch=ch, scn=pd.DataFrame(rows)), f"{VP.E}/vac_posthoc2.pkl")
