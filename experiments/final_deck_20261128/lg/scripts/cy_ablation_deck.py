"""13F transformer ablation under the two deck protocols (user 11-28: 두 슬라이드 각각 마지막에 트랜스포머 ablation study 정리,
13F 만; 보정 등의 차이로 수치가 다르면 다시 계산). The size sweep of rs2_tfm_size.py (18 configs, one axis at a time from the
deployed d16 / L1 / h2 / FFN 32 / CLS) re-run on the deck's own LOEO instead of the challenger harness: cy_short_eval.train
recipe (AdamW 2e-3, wd 0.1, balanced BCE, 40 s crops), rooms env1 / env2 / env3 / env3-1 with the extras, scored on env1-3
(800 minutes), seeds 0-4, two calibrations:
  old  (final deck)    training rooms f5 (install empties), held-out room low-P5 own two passes, w 0.5   (cy_deck_newcal P_cur)
  new  (newcal deck)   training rooms floor_in, held-out room mb with its install minutes as candidates
                       (never scored), w 0                                                             (cy_deck_newcal_pool P_new)
Base trains 60 epochs with snapshots at 10/15/25/40/60 (the same RNG path, so ep 25 = the 25-epoch net); the others 25.
Gate: base seed 3 ep 25 reproduces both deck row files. Out: embed/ablation_deck.{pkl,csv}. cyphy session 2026-11-28."""
import sys; sys.path.insert(0, "/tmp"); sys.path.insert(0, "/home/lg_csi/ml_lab/scripts"); sys.path.insert(0, "/home/lg_csi/feitcsi_parser-ml")
import os; os.environ["OMP_NUM_THREADS"] = "1"; ARG = sys.argv[1:]; sys.argv = ["x"]
import copy, time
import numpy as np, pandas as pd
from multiprocessing import Pool
import cy_vaccal as V
TD, FP, C, L, S, P, A12 = V.TD, V.FP, V.C, V.L, V.S, V.P, V.A12
ROOMS = V.ROOMS; SCORED = ["env1", "env2", "env3"]; EMB = "/home/lg_csi/ml_lab/data/env2data13/embed"; OUT = f"{EMB}/ablation_deck"
EPOCHS = [10, 15, 25, 40, 60]; DECK_SEED = 3


def cfg(d=16, L=1, h=2, ff=32, pool="cls", pos=True, mask=True, att=True):
    return dict(d=d, L=L, h=h, ff=ff, pool=pool, pos=pos, mask=mask, att=att)


CONFIGS = {                                   # as rs2_tfm_size.CONFIGS
    "base": cfg(),
    "d4": cfg(d=4, ff=8), "d8": cfg(d=8, ff=16), "d12": cfg(d=12, ff=24), "d24": cfg(d=24, ff=48), "d32": cfg(d=32, ff=64),
    "L0": cfg(L=0, pool="mean"), "L2": cfg(L=2), "L3": cfg(L=3),
    "ffnone": cfg(ff=0), "ff16": cfg(ff=16), "ff64": cfg(ff=64),
    "h1": cfg(h=1), "h4": cfg(h=4),
    "noatt": cfg(att=False, pool="mean"), "nopos": cfg(pos=False), "nomask": cfg(mask=False), "mean": cfg(pool="mean"),
}


def make_net(cin, n, c):
    """cy_short_eval.train's Net for the base config (same module order, so the same seed draws the same weights)."""
    import torch, torch.nn as nn
    d, h, ff, Ln = c["d"], c["h"], c["ff"], c["L"]

    class Block(nn.Module):
        def __init__(s):
            super().__init__()
            s.att = nn.MultiheadAttention(d, h, dropout=0.1, batch_first=True) if c["att"] else None
            s.n1 = nn.LayerNorm(d) if c["att"] else None
            s.ff = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Dropout(0.1), nn.Linear(ff, d)) if ff else None
            s.n2 = nn.LayerNorm(d) if ff else None
            s.dr = nn.Dropout(0.1)

        def forward(s, z):
            if s.att is not None: z = s.n1(z + s.dr(s.att(z, z, z, need_weights=False)[0]))
            if s.ff is not None: z = s.n2(z + s.dr(s.ff(z)))
            return z

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.inp = nn.Sequential(nn.Linear(cin, d)); s.pos = nn.Parameter(0.02 * torch.randn(n, d)); s.cls = nn.Parameter(0.02 * torch.randn(1, 1, d))
            if Ln == 0: s.enc = None
            elif c["att"] and ff > 0: s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, h, ff, 0.1, batch_first=True), Ln, enable_nested_tensor=False)
            else: s.enc = nn.Sequential(*[Block() for _ in range(Ln)])
            s.drop = nn.Dropout(0.5); s.h = nn.Sequential(nn.Linear(d, 1))
            if not c["pos"]: s.pos.requires_grad_(False)

        def forward(s, x, s0=0):
            z = s.inp(x.permute(0, 2, 1))
            if c["pos"]: z = z + s.pos[s0:s0 + x.shape[2]]
            if c["pool"] == "cls": z = torch.cat([s.cls.expand(len(x), 1, d), z], 1)
            if s.enc is not None: z = s.enc(z)
            return s.h(s.drop(z[:, 0] if c["pool"] == "cls" else z.mean(1))).squeeze(-1)
    return Net()


def train_cfg(xs, yy, seed, c, eps, crop=40):
    """cy_short_eval.train with a configurable net and state snapshots after the epochs in eps."""
    import torch, torch.nn as nn
    torch.set_num_threads(1); torch.manual_seed(seed); rng = np.random.default_rng(seed)
    cin, n = xs.shape[1], xs.shape[2]; net = make_net(cin, n, c); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.1)
    p = yy.mean(); w = torch.tensor(np.where(yy == 1, 0.5 / p, 0.5 / (1 - p)), dtype=torch.float32)
    yt = torch.tensor(yy, dtype=torch.float32); X = torch.tensor(xs); bce = nn.BCEWithLogitsLoss(reduction="none"); N = len(yy); snaps = {}
    for e in range(1, max(eps) + 1):
        net.train()
        for b in np.array_split(rng.permutation(N), max(1, N // 64)):
            s0 = int(rng.integers(0, n - crop + 1))
            opt.zero_grad(); loss = (bce(net(X[b, :, s0:s0 + crop], s0), yt[b]) * w[b]).mean(); loss.backward(); opt.step()
        if e in eps: snaps[e] = copy.deepcopy(net.state_dict())
    net.eval(); return net, snaps


def n_params(c, cin=26):
    net = make_net(cin, 61, c)
    return int(sum(p.numel() for nm, p in net.named_parameters() if not (nm == "pos" and not c["pos"]) and not (nm == "cls" and c["pool"] != "cls")))


V.prob = lambda o, Z: o["fn"](Z)              # every V.ens / lowp_pick / judge_pick call goes through the job's torch net
G = {}


def job(a):
    kind, cn, r, seed = a; c = CONFIGS[cn]; import torch
    s = P.data(60, V.FS, "f5", "std"); trr = [x for x in ROOMS if x != r]
    refs = TD.f5refs(s, trr) if kind == "old" else {t: G["FL"][t] for t in trr}
    Ztr, ytr = TD.build(s, 60, trr, G["LL"], refs); f = S.transform(Ztr); xs = f(Ztr); half = xs.shape[1] // 2
    sl = (lambda x: x) if c["mask"] else (lambda x: np.ascontiguousarray(x[:, :half]))
    t0 = time.perf_counter(); net, snaps = train_cfg(sl(xs), ytr, seed, c, EPOCHS if cn == "base" else [25]); dt = time.perf_counter() - t0
    D = G["D"]; T = D[D.room == r].drop_duplicates("stem"); test = T.stem.tolist()
    if kind == "old": X, st = V.eval_cands(s, 60, r, test)
    else: X, st = V.eval_cands(s, 60, r, test + [k for k in C.REF[r] if k not in set(test)])
    o = dict(pool=TD.pool(refs, trr), cal=list(s.cal)); sc = np.isin(st, test); res = {}
    for e, sd in snaps.items():
        net.load_state_dict(sd); net.eval()

        def fn(Z):
            with torch.no_grad(): return torch.sigmoid(net(torch.tensor(sl(f(Z))), 0)).numpy().astype(float)
        o["fn"] = fn; cand = list(dict.fromkeys(st))
        if kind == "old": pk, _ = V.lowp_pick([o], X, st, cand); p = V.judge_pick([o], X, st, pk, 0.5)
        else: pk = FP.pick(X, st, "motion+breath", set(cand)); p = V.judge_pick([o], X, st, pk, 0.0)
        res[e] = (p[sc], list(pk))
        # training-room accuracy (for the train gap): the training rows as calibrated for training
        if e == 25:
            with torch.no_grad(): ptr = torch.sigmoid(net(torch.tensor(sl(xs)), 0)).numpy()
            tr_acc = float(((ptr > .5) == (ytr == 1)).mean() * 100)
    return dict(kind=kind, cn=cn, room=r, seed=seed, stems=st[sc], res=res, fit_s=dt, n=len(ytr), tr_acc=tr_acc)


def setup():
    D = L.test_sets(); GT = L.GT; G1 = GT[(GT.env == "env1") & ~GT.stem.isin(set(S.D.key))]; assert len(G1) == 70
    with Pool(6) as pl: LL = pl.map(A12.series, list(zip(G1.stem, G1.y)))
    assert not [st for st, _, r in LL if "err" in r]
    s = P.data(60, V.FS, "f5", "std"); CA = {t: TD.cands(s, 60, t, LL) for t in ROOMS}
    FL = {t: V.floor_stats(*CA[t], list(dict.fromkeys(CA[t][1]))) for t in ROOMS}          # floor_in, as cy_vaccal_inst
    G.update(D=D, LL=LL, FL=FL)


def gate(R):
    old = pd.read_csv(f"{EMB}/deck_newcal_rows.csv"); old = old[old.DD == 60]; new = pd.read_csv(f"{EMB}/deck_newcal_pool_rows.csv"); new = new[new.DD == 60]
    worst = {}
    for x in R:
        ref, col = (old, "P_cur") if x["kind"] == "old" else (new, "P_new")
        sv = ref[ref.room == x["room"]].drop_duplicates("stem").set_index("stem")[col].reindex(x["stems"]).to_numpy(float)
        p = x["res"][25][0]; worst[(x["kind"], x["room"])] = (float(np.nanmax(np.abs(p - sv))), int(((p > .5) != (sv > .5)).sum()), int(np.isnan(sv).sum()))
        print(f"gate {x['kind']} {x['room']}: max |P - deck| {worst[(x['kind'], x['room'])][0]:.1e}, flips {worst[(x['kind'], x['room'])][1]}, "
              f"missing {worst[(x['kind'], x['room'])][2]}, fit {x['fit_s']:.1f} s", flush=True)
    return all(v[0] < 1e-3 and v[1] == 0 and v[2] == 0 for v in worst.values())


if __name__ == "__main__":
    t0 = time.time(); setup(); print(f"setup {time.time() - t0:.0f} s", flush=True)
    if os.path.exists(OUT + ".pkl"): R = pd.read_pickle(OUT + ".pkl")
    else:
        with Pool(6) as pl: RG = pl.map(job, [(k, "base", r, DECK_SEED) for k in ("old", "new") for r in SCORED])
        if not gate(RG): print("GATE FAILED", flush=True); sys.exit(2)
        if ARG and ARG[0] == "gate": sys.exit()
        J = [(k, cn, r, sd) for cn in CONFIGS for k in ("old", "new") for r in SCORED for sd in S.SEEDS if not (cn == "base" and sd == DECK_SEED)]
        R = list(RG)
        with Pool(6) as pl:
            for x in pl.imap_unordered(job, J): R.append(x); print(f"{len(R)}/{len(J) + len(RG)} {x['kind']} {x['cn']} {x['room']} s{x['seed']} {x['fit_s']:.0f}s {time.time() - t0:.0f}s", flush=True)
        pd.to_pickle(R, OUT + ".pkl")
    D = G["D"].drop_duplicates(["room", "stem"]).set_index(["room", "stem"]); rows = []
    for x in R:
        y = D.loc[[(x["room"], k) for k in x["stems"]], "y"].to_numpy() == 1; ob = D.loc[[(x["room"], k) for k in x["stems"]], "obj"].to_numpy()
        for e, (p, pk) in x["res"].items():
            rows.append(pd.DataFrame(dict(kind=x["kind"], cn=x["cn"], epoch=e, seed=x["seed"], room=x["room"], stem=x["stems"], obj=ob, ok=(p > .5) == y, P=p)))
    A = pd.concat(rows, ignore_index=True); A.to_csv(OUT + "_rows.csv.gz", index=False)
    tr = pd.DataFrame([dict(kind=x["kind"], cn=x["cn"], room=x["room"], seed=x["seed"], tr_acc=x["tr_acc"]) for x in R])
    out = []
    rng = np.random.default_rng(0)
    for (kind, cn, e), g in A.groupby(["kind", "cn", "epoch"]):
        ps = g.groupby("seed").apply(lambda h: pd.Series(dict(all=100 * h.ok.mean(), k1=100 * h[h.obj == 0].ok.mean(), k2=100 * h[h.obj == 1].ok.mean())))
        b = A[(A.kind == kind) & (A.cn == "base") & (A.epoch == 25)]
        m1 = g.groupby(["room", "stem"]).ok.mean(); m0 = b.groupby(["room", "stem"]).ok.mean().reindex(m1.index); dlt = (m1 - m0).to_numpy()
        flips = np.abs(dlt.mean()) <= np.abs((dlt[None, :] * rng.choice([-1, 1], (10000, len(dlt)))).mean(1))
        t = tr[(tr.kind == kind) & (tr.cn == cn)].tr_acc.mean() if e == 25 else np.nan
        out.append(dict(kind=kind, cn=cn, epoch=e, params=n_params(CONFIGS[cn]) if CONFIGS[cn]["mask"] else n_params(CONFIGS[cn], 13),
                        all=ps["all"].mean(), k1=ps.k1.mean(), k2=ps.k2.mean(), sd_all=ps["all"].std(ddof=0),
                        s3_all=ps.loc[DECK_SEED, "all"] if DECK_SEED in ps.index else np.nan, s3_k1=ps.k1.get(DECK_SEED, np.nan), s3_k2=ps.k2.get(DECK_SEED, np.nan),
                        d_all=100 * dlt.mean(), p=flips.mean(), train=t, n=len(m1)))
    O = pd.DataFrame(out); O.to_csv(OUT + ".csv", index=False); pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    for kind in ("old", "new"):
        print(f"\n== {kind}"); print(O[O.kind == kind].drop(columns="kind").round(2).to_string(index=False))
    print(f"done {time.time() - t0:.0f} s", flush=True)
