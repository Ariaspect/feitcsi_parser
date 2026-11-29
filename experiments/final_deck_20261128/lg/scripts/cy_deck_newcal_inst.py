"""(install-in variant, user 11-27 via lg_csi_general: the training rooms' floor candidates include their install minutes, as cy_vaccal_inst.py) Deck numbers under the new calibration (user 11-27: "이 보정방식으로 수치값 다시 작성 ... 30초 모델 환경별 정확도도 같은
바뀐 보정방식 사용해"). The new calibration is the peer's floor/mb/w0 (cy_vaccal_dual): training rooms on their floor
reference (per channel, the quietest 10 % of the room's training minutes, install minutes excluded), the held-out room on
its mb pick (5 lowest motion rank among minutes with below-median breathing rank, scored minutes only), test scale w 0
(the training rooms' pool). 13F seq13pw LOEO, the deck singles (1 min seed 3, 30 s seed 1).
  1 min  the peer's floor nets (vaccal_dual.pkl FM), no retraining
  30 s   floor nets retrained exactly as cy_vaccal_dual does for 1 min (TD.train), seed 1, one per held-out room;
         one f5 net (env3 held out) retrained as the check against the stored cy_lowp5 net
Both: the current nets (cy_lowp5: f5 training, low-P5 own two passes, w 0.5) re-scored the same way as the check
against the deck. Labels only score. Out: embed/deck_newcal_inst_rows.csv (per scored piece: P_cur, P_new, mb pick flag).
cyphy session 2026-11-27."""
import sys; sys.path.insert(0, "/tmp"); sys.path.insert(0, "/home/lg_csi/ml_lab/scripts"); sys.path.insert(0, "/home/lg_csi/feitcsi_parser-ml")
import os; os.environ["OMP_NUM_THREADS"] = "1"; ARG = sys.argv[1:]; sys.argv = ["x"]
import itertools, time
import numpy as np, pandas as pd
from multiprocessing import Pool
import cy_vaccal as V
TD, FP, C, L, S, P, A12, M30 = V.TD, V.FP, V.C, V.L, V.S, V.P, V.A12, V.M30
ROOMS = V.ROOMS; OUT = "/home/lg_csi/ml_lab/data/env2data13/embed"; SEED = V.SINGLE
CHECK = "env3"


def score(DD, s, D, r, onew, ocur):
    T = D[D.room == r]; X, st = V.eval_cands(s, DD, r, T.stem.tolist()); keep = list(dict.fromkeys(st))
    mb = FP.pick(X, st, "motion+breath", set(keep)); p_new = V.judge_pick([onew], X, st, mb, 0.0)
    pk, _ = V.lowp_pick([ocur], X, st, keep); p_cur = V.judge_pick([ocur], X, st, pk, 0.5)
    t = T.drop_duplicates("stem").set_index("stem").loc[st]
    return pd.DataFrame(dict(DD=DD, room=r, stem=st, cond=t.cond.to_numpy(), y=t.y.to_numpy(), obj=t.obj.to_numpy(),
                             P_cur=p_cur, P_new=p_new, mb=np.isin(st, mb), lowp=np.isin(st, pk)))


if __name__ == "__main__":
    t0 = time.time(); D = L.test_sets(); GT = L.GT; G1 = GT[(GT.env == "env1") & ~GT.stem.isin(set(S.D.key))]; assert len(G1) == 70
    with Pool(6) as pl:
        LL = {60: pl.map(A12.series, list(zip(G1.stem, G1.y))),
              30: pl.map(M30.series30, [(st, int(yv), o) for st, yv in zip(G1.stem, G1.y) for o in (0, 30)])}
    assert not [st for st, _, r in LL[60] + LL[30] if "err" in r]
    cur = pd.read_pickle(C.OUT); FM = [o for o in pd.read_pickle(f"{V.E2.OUT}/vaccal_inst_nets.pkl") if o["DD"] == 60 and len(o["rooms"]) == 3]
    pick_cur = lambda DD, r: sorted([o for o in cur if o["DD"] == DD and o["room"] == r], key=lambda o: o["seed"])[SEED[DD]]
    rows = []
    s60 = P.data(60, V.FS, "f5", "std")
    for r in ROOMS:
        rs = tuple(x for x in ROOMS if x != r); of = sorted([o for o in FM if o["rooms"] == rs], key=lambda o: o["seed"])[SEED[60]]
        assert of["seed"] == SEED[60]; rows.append(score(60, s60, D, r, of, pick_cur(60, r))); print("60s", r, f"{time.time() - t0:.0f}s", flush=True)
    s30 = P.data(30, V.FS, "f5", "std"); CA = {t: TD.cands(s30, 30, t, LL[30]) for t in ROOMS}
    fl = {t: V.floor_stats(*CA[t], list(dict.fromkeys(CA[t][1]))) for t in ROOMS}
    f5r = TD.f5refs(s30, ROOMS); rc = tuple(x for x in ROOMS if x != CHECK)
    J = [(30, "floor", rs, SEED[30], LL[30], {t: fl[t] for t in rs}) for rs in itertools.combinations(ROOMS, 3)]
    J.append((30, "f5", rc, SEED[30], LL[30], {t: f5r[t] for t in rc}))
    with Pool(5, maxtasksperchild=1) as pl:
        N30 = []
        for o in pl.imap_unordered(V.train_job, J): N30.append(o); print(f"30s {o['rule']} {o['rooms']} n {o['n']} {time.time() - t0:.0f}s", flush=True)
    chk = [o for o in N30 if o["rule"] == "f5"][0]; oc = pick_cur(30, CHECK)
    X, _ = V.eval_cands(s30, 30, CHECK, D[D.room == CHECK].stem.tolist())
    dP = np.abs(V.ens([chk], X, oc["med_e"], oc["mad_e"], 0.5) - V.ens([oc], X, oc["med_e"], oc["mad_e"], 0.5)).max()
    print(f"30s f5 retrain check ({CHECK}, seed {SEED[30]}): max |dP| vs stored cy_lowp5 net = {dP:.2e}", flush=True)
    for r in ROOMS:
        rs = tuple(x for x in ROOMS if x != r); of = [o for o in N30 if o["rule"] == "floor" and o["rooms"] == rs][0]
        rows.append(score(30, s30, D, r, of, pick_cur(30, r))); print("30s", r, f"{time.time() - t0:.0f}s", flush=True)
    R = pd.concat(rows, ignore_index=True); R.to_csv(f"{OUT}/deck_newcal_inst_rows.csv", index=False)
    pd.to_pickle(dict(N30=N30, fl30=fl, dP_check=dP), f"{OUT}/deck_newcal_inst_nets30.pkl")
    R["ok_cur"] = (R.P_cur > .5) == (R.y == 1); R["ok_new"] = (R.P_new > .5) == (R.y == 1)
    for DD in (60, 30):
        g = R[R.DD == DD]; out = []
        for rm in ROOMS + ["env1-3", "all4"]:
            h = g[g.room.isin({"env1-3": ROOMS[:3], "all4": ROOMS}.get(rm, [rm]))]
            for k in ("cur", "new"):
                ok = h[f"ok_{k}"]; out.append(dict(room=rm, ref=k, KPI1=100 * ok[h.obj == 0].mean(), KPI2=100 * ok[h.obj == 1].mean() if (h.obj == 1).any() else np.nan,
                                                   all=100 * ok.mean(), n=len(h)))
        print(f"\n== {DD}s"); print(pd.DataFrame(out).round(1).to_string(index=False))
    print("saved", f"{time.time() - t0:.0f}s", flush=True)
