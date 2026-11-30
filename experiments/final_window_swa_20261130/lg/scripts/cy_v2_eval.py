"""The 11-30 pipeline comparison (user: "그럼 그렇게 바꾸고 결과 뽑아줘"): the deck's protocol on the v1 (deployed) and v2
(backend/phys_v2) features, every variant trained and judged by the SAME code here, seeds 0-4.
  training   cy_short_eval.train (d16, 1 layer, 2 heads, FFN 32, CLS, balanced BCE, 25 epochs, a random crop of 40
             tokens per batch, or the whole window for *_full); each training capture calibrated by its room's five
             install empty minutes (median, MAD, no shrink); cy_short_eval.transform
  rooms      LOEO env1, env2, env3, env3-1 (each trained on the other three rooms, every capture they have); the judged
             room's Data-count set (cy_all12_loeo.test_sets) calibrated by the label-free low-P5 reference (pass 1 on
             all candidates = scored + install minutes, the 5 lowest full-window P as reference, a picked minute judged
             with the other four; sd = exp(0.5 log MAD + 0.5 log pool), pool = the training rooms' install MADs)
  scenarios  env1 + env2 net; C (Day 1) by env3-1's install minutes, A (Limitation 3) by env3's, B (Discussion 1) by
             its own minutes 0-4 (never one the window overlaps), D (Day 2, hard runs, demo) by the live install minutes;
             w 0.5 toward the env1 + env2 pool
  verdicts   p_base = one forward over the whole window, p_cmin = the smallest P of four 40-token crops (evenly from
             the start to the end: 0/7/14/21 of 61, 0/7/13/20 of 60)
  filter     windows under 30 Hz effective CSI rate dropped from training and judging (phys_v2.MIN_RATE), except v1_all
Out: /home/lg_csi/ml_lab/v2/out/<variant>/s<seed>/{loeo_rows,scn_A,scn_B,scn_C,scn_D}.csv. cyphy session 2026-11-30."""
import sys; sys.path.insert(0, "/home/lg_csi/ml_lab/scripts")
import os; os.environ["OMP_NUM_THREADS"] = "1"; ARG = sys.argv[1:]; sys.argv = ["x"]
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd, json
import cy_short_eval as S, cy_all12_loeo as L, cy_env2data13 as E2

FEAT = Path("/home/lg_csi/ml_lab/v2/feat"); FEAT3 = Path("/home/lg_csi/ml_lab/v2/feat3"); OUTD = Path("/home/lg_csi/ml_lab/v2/out")
META = json.load(open("/home/lg_csi/feitcsi_parser-ml/backend/tfm_phys.json")); REFK = META["ref_keys"]
ROOMS = ["env1", "env2", "env3", "env3-1"]
TRAINED_ON = {r: [q for q in ROOMS if q != r] for r in ROOMS}; TRAINED_ON["scnC"] = ["env1", "env2"]
V1CH = META["models"]["seq13pw"]["channels"]
V2CH = ["s025", "s2", "lgrow", "g15_res", "sT", "u_g15v", "br_pk", "br_com", "br_f", "plf_res", "plf_g", "swing_ab"]
LOGN = ["s025", "s2", "g15_res", "sT", "u_g15v"]
CAL1 = META["models"]["seq13pw"]["calibrated_channels"]; CAL2 = LOGN + ["br_pk", "br_com"]
VARIANTS = {
    "v1_all": dict(key="X1", ver=1, filt=False, crop=40),
    "v1": dict(key="X1", ver=1, filt=True, crop=40),
    "v2": dict(key="X2_main", ver=2, filt=True, crop=40),
    "v2_f15": dict(key="X2_f15", ver=2, filt=True, crop=40),
    "v2_f30": dict(key="X2_f30", ver=2, filt=True, crop=40),
    "v2_raw": dict(key="X2_raw", ver=2, filt=True, crop=40),
    "v2_full": dict(key="X2_main", ver=2, filt=True, crop=None),
    "v1r": dict(key="X1r", ver=1, filt=True, crop=40),          # attribution: v1's code on the 40 Hz grid, 60 tokens
    "v2_edge": dict(key="X2_edge", ver=2, filt=True, crop=40),  # v2 with the edge tokens' breathing from the nearest frame
    # round 2 (feat3, cy_v3_extract): the deployed 13 on 40 Hz / 60 tokens, breathing operations kept, run once each
    "v3_a": dict(key="X3_a", ver=3, filt=True, crop=40),        # deduplicated, windows as deployed
    "v3_w20": dict(key="X3_w20", ver=3, filt=True, crop=40),    # + FarSense and breathing lines on 20 s every 1 s
    "v3_w15": dict(key="X3_w15", ver=3, filt=True, crop=40),    # + both on 15 s every 1 s
    "v3_w20br": dict(key="X3_w20br", ver=4, filt=True, crop=40),  # w20 + the STFT br_pk, br_com, br_f
    # round 3 (feat4): windows unified (20 s every 1 s), rpm / bs_f on the raw ratio, pk_w / bs_w on the swing-removed one
    "v4_w20split": dict(key="X3_w20split", ver=5, filt=True, crop=40),
    # final round (feat5): the deployed code, native rate, 61 tokens, breathing lines every 1 s instead of 4 s
    "v5_bs1": dict(key="X5_bs1", ver=6, filt=True, crop=40),
    # SWA (user 11-30 "SWA 적용해봐"): v1 + rate filter, the weights averaged over epochs 13-25 (cy_embed5's rule)
    "v1_swa": dict(key="X1", ver=1, filt=True, crop=40, swa=True),
    # trained on the whole 61-s window (no 40-s crop), user 11-30 "60초로 학습해보고"
    "v1_full": dict(key="X1", ver=1, filt=True, crop=None),
    "v1_full_swa": dict(key="X1", ver=1, filt=True, crop=None, swa=True),
}
MIN_RATE = 30.0
_CACHE = {}


def labels():
    D = S.D; lab = {k: int(y) for k, y in zip(D.key, D.y)}
    GT = pd.read_csv("/home/lg_csi/feitcsi_parser-ml/data/gt_tables.csv", dtype={"stem": str})
    for s_, y in zip(GT[GT.env == "env1"].stem, GT[GT.env == "env1"].y):
        lab.setdefault(s_, int(y))
    for s_ in E2.SER_STEM:
        lab.setdefault(s_, 1)
    return lab


def data(v):
    """Logged feature arrays of a variant: captures (stem -> X, rate, room) and the scenario windows."""
    k = (v["key"], v["ver"])
    if k in _CACHE:
        return _CACHE[k]
    ch = {1: V1CH, 2: V2CH, 3: V1CH, 4: V1CH + ["br_pk", "br_com", "br_f"], 5: V1CH, 6: V1CH}[v["ver"]]
    caln = {1: CAL1, 2: CAL2, 3: CAL1, 4: CAL1 + ["br_pk", "br_com"], 5: CAL1, 6: CAL1}[v["ver"]]
    lg = [ch.index(c) for c in LOGN]; cal = [ch.index(c) for c in caln]
    fd = FEAT / "../feat5" if v["ver"] == 6 else FEAT / "../feat4" if v["ver"] == 5 else FEAT3 if v["ver"] >= 3 else FEAT

    def tox(X):
        X = np.asarray(X, float).copy()
        with np.errstate(invalid="ignore"): X[:, lg] = np.log(np.clip(X[:, lg], 1e-6, None))
        return X
    z = np.load(fd / "caps.npz"); R = pd.read_csv("/home/lg_csi/ml_lab/data/env2data13/rate_survey.csv", dtype={"stem": str})
    room = dict(zip(R.stem, R.room))
    caps = {"stem": z["stem"], "X": tox(z[v["key"]]), "rate": z["rate"], "room": np.array([room[s_] for s_ in z["stem"]])}
    scn = {}
    for nm in ("A", "B", "C", "D"):
        q = np.load(fd / f"scn{nm}.npz"); scn[nm] = {kk: q[kk] for kk in q.files if not kk.startswith("X")}; scn[nm]["X"] = tox(q[v["key"]])
    for nm in ("B", "D"):
        q = np.load(fd / f"ref{nm}.npz"); scn["ref" + nm] = {"X": tox(q[v["key"]]), "rate": q["rate"], **({"t0": q["t0"]} if "t0" in q.files else {})}
    _CACHE[k] = (caps, scn, cal)
    return _CACHE[k]


def calib(x, med, sd, cal):
    """One window (channels, tokens): the calibrated channels as (x - med) / sd."""
    out = x.copy(); out[cal] = (x[cal] - med[cal, None]) / sd[cal, None]; return out


def train_swa(xs, yy, seed, ep, crop, swa_from=12):
    """cy_short_eval.train (same network, optimiser and random stream) + stochastic weight averaging: the equal mean of
    the weights at the end of epochs swa_from + 1 .. ep (13-25 of 25, as cy_embed5 on 11-27). The network has
    LayerNorm only (no batch statistics to refresh)."""
    import torch, torch.nn as nn
    torch.set_num_threads(1); torch.manual_seed(seed); rng = np.random.default_rng(seed)
    cin, n = xs.shape[1], xs.shape[2]; d = 16

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.inp = nn.Sequential(nn.Linear(cin, d)); s.pos = nn.Parameter(0.02 * torch.randn(n, d)); s.cls = nn.Parameter(0.02 * torch.randn(1, 1, d))
            s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 2, 2 * d, 0.1, batch_first=True), 1, enable_nested_tensor=False)
            s.drop = nn.Dropout(0.5); s.h = nn.Sequential(nn.Linear(d, 1))

        def forward(s, x, s0=0):
            z = s.inp(x.permute(0, 2, 1)) + s.pos[s0:s0 + x.shape[2]]
            return s.h(s.drop(s.enc(torch.cat([s.cls.expand(len(x), 1, d), z], 1))[:, 0])).squeeze(-1)
    net = Net(); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.1)
    p = yy.mean(); w = torch.tensor(np.where(yy == 1, 0.5 / p, 0.5 / (1 - p)), dtype=torch.float32)
    yt = torch.tensor(yy, dtype=torch.float32); X = torch.tensor(xs); bce = nn.BCEWithLogitsLoss(reduction="none"); N = len(yy)
    avg, cnt = None, 0
    for epoch in range(ep):
        net.train()
        for b in np.array_split(rng.permutation(N), max(1, N // 64)):
            s0 = int(rng.integers(0, n - crop + 1))
            opt.zero_grad(); loss = (bce(net(X[b, :, s0:s0 + crop], s0), yt[b]) * w[b]).mean(); loss.backward(); opt.step()
        if epoch >= swa_from:
            sd = {k: v.detach().clone() for k, v in net.state_dict().items()}
            avg = sd if avg is None else {k: avg[k] + (sd[k] - avg[k]) / (cnt + 1) for k in avg}; cnt += 1
    net.load_state_dict(avg)
    net.eval(); return net


def crops(T, L=40, n=4):
    return [int(round((T - L) * i / (n - 1))) for i in range(n)]


def probs(net, x):
    import torch
    with torch.no_grad():
        xt = torch.tensor(x); T = x.shape[2]
        pb = torch.sigmoid(net(xt, 0)).numpy()
        C = np.stack([torch.sigmoid(net(xt[:, :, s0:s0 + 40], s0)).numpy() for s0 in crops(T)])
    return pb, C.min(0), C.mean(0)


def run(a):
    name, seed = a; v = VARIANTS[name]; caps, scn, cal = data(v); lab = labels(); TEST = L.test_sets()
    ok = np.isfinite(caps["rate"]) & (caps["rate"] >= MIN_RATE) if v["filt"] else np.ones(len(caps["stem"]), bool)
    stem = caps["stem"]; X = caps["X"]; rm = caps["room"]; T = X.shape[2]
    RM, RMED = {}, {}
    for r in ROOMS:
        ref = np.isin(stem, REFK[r]); RMED[r], RM[r] = S.stats(X[ref])
    out = OUTD / name / f"s{seed}"; out.mkdir(parents=True, exist_ok=True)
    SAVE = bool(os.environ.get("SAVE")); model, minfo = {}, {}         # SAVE=1: the nets in backend/tfm_deck.npz's layout
    for fold, trr in TRAINED_ON.items():
        tr = np.flatnonzero(np.isin(rm, trr) & ok & np.array([s_ in lab for s_ in stem]))
        Ztr = np.stack([calib(X[i], RMED[rm[i]], RM[rm[i]], cal) for i in tr]); ytr = np.array([lab[stem[i]] for i in tr])
        f = S.transform(Ztr); net = (train_swa if v.get("swa") else S.train)(f(Ztr), ytr, seed, 25, v["crop"] or T)
        pool = np.exp(np.median(np.log(np.stack([RM[r] for r in trr])), 0))
        sdw = lambda mad: np.exp(0.5 * np.log(mad) + 0.5 * np.log(pool))
        if SAVE:
            fv = dict(zip(f.__code__.co_freevars, (c.cell_contents for c in f.__closure__)))
            for k_, a_ in E2.params(net).items(): model[f"seq13pw_{fold}_{k_}"] = a_
            model[f"seq13pw_{fold}_mu"], model[f"seq13pw_{fold}_sd"], model[f"seq13pw_{fold}_pool"] = fv["mu"], fv["sd"], pool
            minfo[fold] = {"trained_on": list(trr), "n_train": int(len(ytr))}
        if fold in ROOMS:
            te = TEST[TEST.room == fold]
            cand = list(dict.fromkeys(list(te.stem) + list(REFK[fold])))
            ci = np.array([int(np.flatnonzero(stem == s_)[0]) for s_ in cand if (stem == s_).any()])
            ci = ci[ok[ci]]; cs = stem[ci]; Xc = X[ci]
            m1, a1 = S.stats(Xc); P1, _, _ = probs(net, f(np.stack([calib(x, m1, sdw(a1), cal) for x in Xc])))
            pick = list(pd.Series(P1).groupby(cs).mean().sort_values().index[:5])
            mp, ap = S.stats(Xc[np.isin(cs, pick)]); Z = []
            if SAVE:
                model[f"seq13pw_{fold}_ref"] = np.stack([Xc[np.flatnonzero(cs == k_)[0]] for k_ in pick])
                minfo[fold].update(kind="loeo, label-free low-P5 reference", ref_keys=[str(k_) for k_ in pick])
            for s_, x in zip(cs, Xc):
                if s_ in pick:
                    mi, ai = S.stats(Xc[np.isin(cs, [q for q in pick if q != s_])]); Z.append(calib(x, mi, sdw(ai), cal))
                else:
                    Z.append(calib(x, mp, sdw(ap), cal))
            pb, pc, pm = probs(net, f(np.stack(Z)))
            sc = np.isin(cs, list(te.stem)); t2 = te.set_index("stem").loc[cs[sc]]
            pd.DataFrame(dict(room=fold, stem=cs[sc], cond=t2.cond.to_numpy(), y=t2.y.to_numpy(), obj=t2.obj.to_numpy(),
                              p_base=pb[sc], p_cmin=pc[sc], p_cmean=pm[sc], pick=np.isin(cs[sc], pick))).to_csv(out / f"loeo_{fold}.csv", index=False)
        else:
            def judge(Xw, R):
                mi, ai = S.stats(R); return probs(net, f(np.stack([calib(x, mi, sdw(ai), cal) for x in Xw])))
            for nm, refroom in (("C", "env3-1"), ("A", "env3")):
                d = scn[nm]; okw = d["rate"] >= MIN_RATE if v["filt"] else np.ones(len(d["rate"]), bool)
                pb, pc, pm = judge(d["X"], X[np.isin(stem, REFK[refroom])])
                t0 = d["t1"] - T                                   # window start (61 s v1, 60 s v2), end as the deck
                pd.DataFrame(dict(t0=t0[okw], t1=d["t1"][okw], p_base=pb[okw], p_cmin=pc[okw], p_cmean=pm[okw])).to_csv(out / f"scn_{nm}.csv", index=False)
            d = scn["B"]; rb = scn["refB"]; rows = []
            for i in range(len(d["t1"])):
                t0w, t1w = d["t1"][i] - T, d["t1"][i]
                mins = [j for j in range(5) if not (60.0 * j < t1w and t0w < 60.0 * j + 60)]
                if not mins:
                    rows.append((t0w, t1w, np.nan, np.nan, np.nan)); continue
                pb, pc, pm = judge(d["X"][i:i + 1], rb["X"][mins]); rows.append((t0w, t1w, pb[0], pc[0], pm[0]))
            pd.DataFrame(rows, columns=["t0", "t1", "p_base", "p_cmin", "p_cmean"]).to_csv(out / "scn_B.csv", index=False)
            if SAVE:
                model["seq13pw_scnC_ref"] = X[[int(np.flatnonzero(stem == k_)[0]) for k_ in REFK["env3-1"]]]
                minfo["scnC"].update(kind="env1 + env2 (scenarios, realtime), install reference", ref_keys=list(REFK["env3-1"]))
            d = scn["D"]; pb, pc, pm = judge(d["X"], scn["refD"]["X"])
            pd.DataFrame(dict(t=d["t"], p_base=pb, p_cmin=pc, p_cmean=pm)).to_csv(out / "scn_D.csv", index=False)
    pd.concat([pd.read_csv(out / f"loeo_{r}.csv", dtype={"stem": str}) for r in ROOMS]).to_csv(out / "loeo_rows.csv", index=False)
    if SAVE:
        np.savez_compressed(out / "model.npz", **model); (out / "model.json").write_text(json.dumps(minfo, indent=1))
    return name, seed


if __name__ == "__main__":
    names = [a for a in ARG if a in VARIANTS] or list(VARIANTS)
    seeds = [int(x) for x in os.environ["SEEDS"].split(",")] if os.environ.get("SEEDS") else list(S.SEEDS)
    jobs = [(n, s) for n in names for s in seeds]
    with Pool(int(os.environ.get("NPROC", "12"))) as pl:
        for n, s in pl.imap_unordered(run, jobs):
            print("done", n, s, flush=True)
