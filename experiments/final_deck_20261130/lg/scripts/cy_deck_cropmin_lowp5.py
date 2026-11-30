"""Environment rows on the crop-min verdict with the deck's exact low-P5 path (cy_lowp5_seed.low5: candidates = the
room's Data-count set + its install minutes, pass 1 on all candidates' stats, the 5 lowest mean-P stems as reference,
w .5, a picked stem judged with the other four). The final deck's 30 s rows come from this path (seed 1; the install
minutes are candidates there, which cy_vaccal.eval_cands leaves out), so cy_deck_cropmin30.loeo30 did not reproduce
them. Run for both models: 1 min seed 3 (check: cropmin/loeo_rows.csv p_base) and 30 s seed 1 (check: SD.low5 and
lowp5_seed.csv seed1). Crop-min as cy_deck_cropmin / cy_deck_cropmin30: crops of the training length (40 / 20),
offsets 0/7/14/21 and 0/4/7/11, P = min. Out: data/env2data13/cropmin/lowp5_rows.csv (DD, room, stem, scored rows only).
cyphy session 2026-11-30 (user: "4번 반영해")."""
import sys; sys.path.insert(0, "/tmp"); sys.path.insert(0, "/home/lg_csi/ml_lab/scripts"); sys.path.insert(0, "/home/lg_csi/feitcsi_parser-ml")
import os; os.environ["OMP_NUM_THREADS"] = "1"; sys.argv = ["x"]
import numpy as np, pandas as pd
import cy_lowp5 as C
import cy_lowp5_seed as SD
import cy_vac_posthoc as VP
S, sig, logit = C.S, VP.sig, VP.logit
OUT = f"{VP.E}/cropmin"; CFG = {60: (3, 40, (0, 7, 14, 21)), 30: (1, 20, (0, 4, 7, 11))}

if __name__ == "__main__":
    R = pd.read_pickle(C.OUT); D = C.L.test_sets(); Dk = D.drop_duplicates(["room", "stem"]).set_index(["room", "stem"]); rows = []
    for DD, (seed, L, OFFS) in CFG.items():
        for room in C.ROOMS:
            O = sorted([o for o in R if o["DD"] == DD and o["room"] == room], key=lambda o: o["seed"]); o = [q for q in O if q["seed"] == seed][0]
            X = O[0]["X"]; st = np.array([k for k, _ in O[0]["pk"]]); sc = np.isin(st, list(set(D[D.room == room].stem)))
            med1, mad1 = S.stats(X); P1 = C.ens([o], X, med1, mad1)
            pick = list(pd.Series(P1).groupby(st).mean().sort_values().index[:5])
            med, mad = S.stats(X[np.isin(st, pick)]); MED = np.tile(med, (len(st), 1)); MAD = np.tile(mad, (len(st), 1))
            for c in pick:
                mi, ma = S.stats(X[np.isin(st, [q for q in pick if q != c])]); MED[st == c] = mi; MAD[st == c] = ma
            Z = np.stack([C.calib(o, X[i:i + 1], MED[i], MAD[i])[0] for i in range(len(st))])
            pb = sig(logit(o, Z)); pc = np.min([sig(logit(o, Z, s0, L)) for s0 in OFFS], 0)
            ref = SD.low5([o], X, st, DD)
            inst = [k for k in pick if k not in set(st[sc])]
            print(f"{DD} {room}: candidates {len(dict.fromkeys(st))} stems, scored {int(sc.sum())} rows, pick {pick} (install {len(inst)}), "
                  f"max |p_base - SD.low5| {np.abs(pb - ref).max():.1e}", flush=True)
            k = [(room, s_) for s_ in st[sc]]
            rows.append(pd.DataFrame(dict(DD=DD, room=room, stem=st[sc], cond=Dk.loc[k, "cond"].to_numpy(), y=Dk.loc[k, "y"].to_numpy(),
                                          obj=Dk.loc[k, "obj"].to_numpy(), p_base=pb[sc], p_cmin=pc[sc], pick=np.isin(st[sc], pick))))
    A = pd.concat(rows, ignore_index=True); A.to_csv(f"{OUT}/lowp5_rows.csv", index=False)
    T = pd.read_csv(f"{C.E2.OUT}/lowp5_seed.csv")
    for DD, (seed, _, _) in CFG.items():
        for col in ("p_base", "p_cmin"):
            g = A[A.DD == DD].copy(); g["ok"] = (g[col] > .5) == (g.y == 1); s = []
            for room in C.ROOMS:
                h = g[g.room == room]; t = T[(T.DD == DD) & (T.model == f"seed{seed}") & (T.room == room)].iloc[0]
                s.append(f"{room} {100 * h[h.obj == 0].ok.mean():.2f}/{100 * h[h.obj == 1].ok.mean():.2f}/{100 * h.ok.mean():.2f}"
                         + (f" (stored {t['all']:.2f})" if col == "p_base" else ""))
            print(DD, col, " | ".join(s), flush=True)
    L = pd.read_csv(f"{OUT}/loeo_rows.csv", dtype={"stem": str}); a = A[A.DD == 60].astype({"stem": str}).merge(L, on=["room", "stem"], suffixes=("", "_v"))
    print("1 min vs loeo_rows.csv:", len(a), "rows, max |p_base - p_base_v|", float(np.abs(a.p_base - a.p_base_v).max()),
          "max |p_cmin - p_cmin_v|", float(np.abs(a.p_cmin - a.p_cmin_v).max()), flush=True)
