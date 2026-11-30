"""Post-hoc only: raise robot-vacuum-only accuracy with the CURRENT nets untouched (user 11-29: "기존 모델이랑 학습 방법은
바꾸지 말고 후보정 방식을 바꿔서 로봇청소기 정확도 올리는 방법 ... 다른 조건 정확도는 좀 떨어져도 돼 ... 모델 자체는 유지").
13F 1 min LOEO, seed 3 (the deck single), current f5 nets (cy_lowp5) and the deck's test calibration (low-P5 own, two
passes, w .5; picked minutes judged with the other four). Every method below starts from the same calibrated input Z.
Families (all keep the Transformer weights):
  base         the deck (must reproduce P_cur of deck_newcal_inst_rows.csv)
  mot/k        calibrated motion channels (s025 s2 sT g15_res u_g15v) divided by k: trust breathing more than motion
  tta/agg      40-s crops at offsets 0, 7, 14, 21 (the training crop length; positions offset), P aggregated by mean/median/min
  thr/t        P > t instead of 0.5
  occ          motion channels given as missing (value 0, mask 0)
  stack        logistic regression on [logit, breath z, motion z, lgrow] fitted on the OTHER rooms' held-out rows
Honest choice per family: for each held-out room r, the family's parameter is chosen on the other rooms' held-out rows
only (env1, env2, env3, env3-1 minus r): maximise vacuum-only accuracy subject to KPI#1 and KPI#2-without-vacuum each
>= base - 5 %p on those rooms; then applied to r. Outer numbers of every parameter are printed too (optimistic).
Out: data/env2data13/vac_posthoc.{pkl,out}. cyphy session 2026-11-29."""
import sys; sys.path.insert(0, "/tmp"); sys.path.insert(0, "/home/lg_csi/ml_lab/scripts"); sys.path.insert(0, "/home/lg_csi/feitcsi_parser-ml")
import os; os.environ["OMP_NUM_THREADS"] = "1"; sys.argv = ["x"]
import numpy as np, pandas as pd
import cy_vaccal as V
FP, L, S, P, C = V.FP, V.L, V.S, V.P, V.C; ROOMS = V.ROOMS; SEED = V.SINGLE; CH = list(V.CH)
E = "/home/lg_csi/ml_lab/data/env2data13"
MOTC = [CH.index(c) for c in ("s025", "s2", "sT", "g15_res", "u_g15v")]; BRC = [CH.index(c) for c in ("pk_w", "bs_w")]; LG = CH.index("lgrow")


def cat(c, y):
    c = c.lower(); k = "vac" if ("vacuum" in c or "robot" in c) else ("fan" if "fan" in c else "")
    return (k + ("+p" if y else "")) if k else ("person" if y else "empty")


def fwd_logit_off(W, x, s0):
    """V.fwd_logit with the position embedding starting at s0 (crops)."""
    n, _, T = x.shape; z = np.einsum("nct,dc->ntd", x, W["inp_w"]) + W["inp_b"] + W["pos"][s0:s0 + T]
    z = np.concatenate([np.broadcast_to(W["cls"], (n, 1, z.shape[2])), z], 1); d = z.shape[2]; dh = d // 2
    qkv = z @ W["in_w"].T + W["in_b"]; q, k, v = qkv[..., :d], qkv[..., d:2 * d], qkv[..., 2 * d:]; hs = []
    for i in range(2):
        sl = slice(i * dh, (i + 1) * dh); a = q[..., sl] @ np.swapaxes(k[..., sl], 1, 2) / np.sqrt(dh)
        a = np.exp(a - a.max(-1, keepdims=True)); a /= a.sum(-1, keepdims=True); hs.append(a @ v[..., sl])
    z = V.ln(z + np.concatenate(hs, -1) @ W["out_w"].T + W["out_b"], W["n1_g"], W["n1_b"])
    z = V.ln(z + np.maximum(z @ W["l1_w"].T + W["l1_b"], 0) @ W["l2_w"].T + W["l2_b"], W["n2_g"], W["n2_b"])
    return z[:, 0] @ W["h_w"][0] + W["h_b"][0]


def net_in(o, Z):
    return np.concatenate([np.nan_to_num((Z - o["mu"][None, :, None]) / o["sd"][None, :, None]), np.isfinite(Z).astype(float)], 1)


def logit(o, Z, s0=0, T=None):
    x = net_in(o, Z); T = T or x.shape[2]
    return fwd_logit_off(o["W"], x[:, :, s0:s0 + T], s0)


sig = lambda a: 1 / (1 + np.exp(-a))


def build():
    D = L.test_sets(); cur = pd.read_pickle(C.OUT); s = P.data(60, V.FS, "f5", "std"); rows = []
    for r in ROOMS:
        o = sorted([q for q in cur if q["DD"] == 60 and q["room"] == r], key=lambda q: q["seed"])[SEED[60]]
        T = D[D.room == r].drop_duplicates("stem"); X, st = V.eval_cands(s, 60, r, T.stem.tolist()); keep = list(dict.fromkeys(st))
        pk, _ = V.lowp_pick([o], X, st, keep)
        med, mad = S.stats(X[np.isin(st, pk)]); MED = np.tile(med, (len(st), 1)); MAD = np.tile(mad, (len(st), 1))
        for c in pk:
            mi, ma = S.stats(X[np.isin(st, [q for q in pk if q != c])]); MED[st == c] = mi; MAD[st == c] = ma
        Z = np.stack([V.calib(o, X[i:i + 1], MED[i], MAD[i], 0.5)[0] for i in range(len(st))])
        t = T.set_index("stem").loc[st]
        rows.append(dict(room=r, o=o, Z=Z, st=st, y=t.y.to_numpy(), obj=t.obj.to_numpy(), cond=t.cond.to_numpy()))
    return rows


if __name__ == "__main__":
    RR = build()
    A = pd.read_csv(f"{E}/embed/deck_newcal_inst_rows.csv"); A = A[A.DD == 60].set_index(["room", "stem"])
    for d in RR:
        d["cat"] = np.array([cat(c, y) for c, y in zip(d["cond"], d["y"])])
        d["base_logit"] = logit(d["o"], d["Z"])
        dp = np.abs(sig(d["base_logit"]) - A.loc[[(d["room"], s_) for s_ in d["st"]], "P_cur"].to_numpy()).max()
        print(f"{d['room']}: n {len(d['st'])}, base vs deck P_cur max|dP| {dp:.1e}", flush=True)
        Zm = np.nanmedian(d["Z"], 2)
        d["feat"] = np.nan_to_num(np.c_[d["base_logit"], np.nanmean(Zm[:, BRC], 1), np.nanmean(Zm[:, MOTC], 1), Zm[:, LG]])

    # ---- per-family P for every room and parameter ----
    def fam_mot(d, k):
        Z = d["Z"].copy(); Z[:, MOTC] /= k; return sig(logit(d["o"], Z))

    def fam_tta(d, agg):
        ps = np.stack([sig(logit(d["o"], d["Z"], s0, 40)) for s0 in (0, 7, 14, 21)])
        return {"mean": ps.mean(0), "median": np.median(ps, 0), "min": ps.min(0)}[agg]

    def fam_occ(d, _):
        Z = d["Z"].copy(); Z[:, MOTC] = np.nan; return sig(logit(d["o"], Z))

    FAM = {"mot": (fam_mot, [1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0]), "tta": (fam_tta, ["mean", "median", "min"]),
           "thr": (lambda d, t: sig(d["base_logit"]) - (t - 0.5), [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98]), "occ": (fam_occ, [None])}
    PR = {}                                    # (family, param) -> {room: P}
    for f, (fn, grid) in FAM.items():
        for g in grid: PR[(f, g)] = {d["room"]: fn(d, g) for d in RR}

    # stacker: fit on the other rooms' held-out rows, class-balanced logistic regression (numpy IRLS, small ridge)
    def fit_lr(F, y, lam=1e-2):
        F1 = np.c_[np.ones(len(F)), F]; mu, sd = F1[:, 1:].mean(0), F1[:, 1:].std(0) + 1e-9; F1[:, 1:] = (F1[:, 1:] - mu) / sd
        w = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean())); b = np.zeros(F1.shape[1])
        for _ in range(50):
            p = sig(F1 @ b); Wt = w * p * (1 - p); H = F1.T @ (F1 * Wt[:, None]) + lam * np.eye(len(b)); g = F1.T @ (w * (p - y)) + lam * b
            b -= np.linalg.solve(H, g)
        return lambda G: sig(np.c_[np.ones(len(G)), (G - mu) / sd] @ b), b
    for cols, name in (([0, 1, 2, 3], "stack/all"), ([0, 1, 2], "stack/noLG"), ([0, 1], "stack/breath")):
        PR[("stack", name)] = {}
        for d in RR:
            oth = [q for q in RR if q["room"] != d["room"]]
            fn, b = fit_lr(np.concatenate([q["feat"][:, cols] for q in oth]), np.concatenate([q["y"] for q in oth]))
            PR[("stack", name)][d["room"]] = fn(d["feat"][:, cols])

    # ---- scoring ----
    CATS = ["empty", "person", "vac", "vac+p", "fan", "fan+p"]
    def score(Pd, rooms):
        ok = np.concatenate([(Pd[r] > .5) == q["y"] for q in RR for r in [q["room"]] if r in rooms])
        cc = np.concatenate([q["cat"] for q in RR if q["room"] in rooms]); ob = np.concatenate([q["obj"] for q in RR if q["room"] in rooms])
        out = {k: 100 * ok[cc == k].mean() if (cc == k).any() else np.nan for k in CATS}
        out.update(KPI1=100 * ok[ob == 0].mean(), KPI2=100 * ok[ob == 1].mean() if (ob == 1).any() else np.nan,
                   KPI2_novac=100 * ok[(ob == 1) & (cc != "vac")].mean() if ((ob == 1) & (cc != "vac")).any() else np.nan,
                   all=100 * ok.mean(), n=int(len(ok)))
        return out
    BASE = {d["room"]: sig(d["base_logit"]) for d in RR}
    E13 = ["env1", "env2", "env3"]
    T = pd.DataFrame([dict(fam=f, par=str(g), **score(PR[(f, g)], E13), env31=score(PR[(f, g)], ["env3-1"])["KPI1"]) for (f, g) in PR])
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    print("\n== outer (env1-3, 800 min; optimistic: every parameter shown)\n" + T.round(1).to_string(index=False))

    # nested choice per family
    rows = []
    for f, grid in [(f, [g for (ff, g) in PR if ff == f]) for f in dict.fromkeys(k[0] for k in PR)]:
        Pn = {}
        for r in E13:
            oth = [q["room"] for q in RR if q["room"] != r]; b0 = score(BASE, oth)
            ok = [(g, score(PR[(f, g)], oth)) for g in grid]
            feas = [(g, s_) for g, s_ in ok if s_["KPI1"] >= b0["KPI1"] - 5 and s_["KPI2_novac"] >= b0["KPI2_novac"] - 5]
            g = max(feas, key=lambda z: (z[1]["vac"], z[1]["all"]))[0] if feas else grid[0]
            Pn[r] = PR[(f, g)][r]; rows.append(dict(fam=f, room=r, chosen=str(g)))
        PR[(f, "NESTED")] = Pn
    CH_ = pd.DataFrame(rows).pivot(index="fam", columns="room", values="chosen")
    N = pd.DataFrame([dict(fam=f, **score(PR[(f, "NESTED")], E13)) for f in dict.fromkeys(k[0] for k in PR if k[1] != "NESTED")])
    print("\n== nested choice per held-out room (parameter chosen on the other rooms only)\n" + CH_.to_string())
    print("\n" + pd.concat([pd.DataFrame([dict(fam="base (deck)", **score(BASE, E13))]), N]).round(1).to_string(index=False))
    pd.to_pickle(dict(T=T, N=N, CH=CH_, PR={str(k): v for k, v in PR.items()}, rows=[{k: v for k, v in d.items() if k not in ("o", "Z")} for d in RR]),
                 f"{E}/vac_posthoc.pkl")
