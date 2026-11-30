"""Export the final deck's 13F model into backend/tfm_deck.npz + backend/tfm_deck.json (user 11-30: "바뀐 모델 내용 main 에
올려줘", the realtime code switched to it). Run on lg from /home/lg_csi/ml_lab/scripts with the ml venv.

The deck (1RRFsmpj, 2026-11-30) judges with ONE net (seed 3) and the crop-min verdict (P = min over the four 40-s crops
at 0 / 7 / 14 / 21 s of the 61-s window, person iff P > 0.5). Two kinds of fold:
  env1, env2, env3, env3-1  environment rows (LOEO): the cy_lowp5 net trained on the other rooms (install-empty f5
                            training), the judged room calibrated by its label-free low-P5 reference -- the 5 minutes with
                            the lowest pass-1 P among its scored minutes plus its 5 install minutes; med / MAD of those 5,
                            sd = exp(0.5 log MAD + 0.5 log pool); a picked minute is judged with the other four.
  scnC                      scenarios and realtime (Day 1, Day 2, demo, ...): the env1 + env2 net (cy_vaccal_demo f5),
                            calibrated by the room's 5 install empty minutes, same sd rule (w 0.5).
Checks before writing: the picks equal cy_deck_cropmin_lowp5.out, and each fold's crop-min P recomputed from the exported
arrays equals data/env2data13/cropmin/lowp5_rows.csv (p_base and p_cmin) on every scored minute.
Usage: python export_deck_model.py OUT_DIR"""
import sys; sys.path.insert(0, "/home/lg_csi/ml_lab/scripts"); sys.path.insert(0, "/home/lg_csi/feitcsi_parser-ml")
import os; os.environ["OMP_NUM_THREADS"] = "1"; OUTD = sys.argv[1]; sys.argv = ["x"]
import hashlib, json
import numpy as np, pandas as pd
import cy_lowp5 as C
import cy_vac_posthoc as VP
import cy_vaccal_demo as Dm
from backend import tfm_phys as TP

S, sig, logit = C.S, VP.sig, VP.logit
M = "seq13pw"; SEED = 3; CROP, OFFS = 40, (0, 7, 14, 21)
PICKS = {"env1": ['20261012_221025', '20261012_221235', '20261012_222644', '20261012_222434', '20261014_125344'],
         "env2": ['20261005_210133', '20261007_155638', '20261002_032403', '20261001_200903', '20261002_021802'],
         "env3": ['20261021_184940', '20261021_183558', '20261021_184307', '20261021_184201', '20261022_115821'],
         "env3-1": ['20261023_115032', '20261023_115559', '20261023_120442', '20261023_121326', '20261023_120904']}
PARAMS = list(TP._PARAMS)
CH = TP.META["models"][M]["channels"]; CAL = [CH.index(c) for c in TP.META["models"][M]["calibrated_channels"]]
out, meta = {}, {"model": M, "seed": SEED, "verdict": {"crop_s": CROP, "offsets_s": list(OFFS), "rule": "min", "threshold": 0.5},
                 "channels": CH, "folds": {}, "created": "2026-11-30", "sources": {}}


def put(fold, o, ref, keys, kind):
    assert list(o["cal"]) == CAL, (fold, o["cal"], CAL)
    for k in PARAMS: out[f"{fold}_{k}"] = np.asarray(o["W"][k], float)
    for k in ("mu", "sd", "pool"): out[f"{fold}_{k}"] = np.asarray(o[k], float)
    out[f"{fold}_ref"] = np.asarray(ref, float)
    meta["folds"][fold] = {"kind": kind, "trained_on": list(TP.META["models"][M]["folds"][fold]["trained_on"]),
                           "n_train": int(o["n"]), "ref_keys": list(keys)}


R = pd.read_pickle(C.OUT); A = pd.read_csv(f"{VP.E}/cropmin/lowp5_rows.csv", dtype={"stem": str}); A = A[A.DD == 60]
for room in C.ROOMS:
    O = sorted([o for o in R if o["DD"] == 60 and o["room"] == room], key=lambda o: o["seed"]); o = [q for q in O if q["seed"] == SEED][0]
    X = O[0]["X"]; st = np.array([k for k, _ in O[0]["pk"]])
    med1, mad1 = S.stats(X); P1 = C.ens([o], X, med1, mad1)
    pick = list(pd.Series(P1).groupby(st).mean().sort_values().index[:5]); assert pick == PICKS[room], (room, pick)
    ref = np.stack([X[st == k][0] for k in pick])
    # recompute every scored minute from the exported arrays: pick minutes with the other four, the rest with all five
    a = A[A.room == room].set_index("stem")
    for s_, row in a.iterrows():
        keys = [k for k in pick if k != s_]; med, mad = S.stats(np.stack([ref[pick.index(k)] for k in keys]))
        Z = C.calib(o, X[st == s_][:1], med, mad)
        pb = float(sig(logit(o, Z))[0]); pc = float(np.min([sig(logit(o, Z, s0, CROP)) for s0 in OFFS]))
        assert abs(pb - row.p_base) < 1e-9 and abs(pc - row.p_cmin) < 1e-9, (room, s_, pb, row.p_base, pc, row.p_cmin)
    put(room, o, ref, pick, "loeo, label-free low-P5 reference")
    print(room, "picks ok, scored", len(a), "P equal", flush=True)

DN = pd.read_pickle(Dm.OUT + "_nets.pkl"); Oc = sorted([o for o in DN if o["rule"] == "f5"], key=lambda o: o["seed"])[Dm.SEED1]
assert Oc["seed"] == SEED and tuple(Oc["rooms"]) == ("env1", "env2")
ref_c = TP.REF[M][TP.META["models"][M]["folds"]["scnC"]["calibrated_with"]]       # env3-1's 5 install minutes (logged)
put("scnC", Oc, ref_c, TP.META["ref_keys"]["env3-1"], "env1 + env2 (scenarios, realtime), install reference")
# Day 1 windows (scenario C, the deck's p22) from the exported scnC arrays vs data/env2data13/cropmin/scn_C.csv
import cy_scn5s as B
Zc = np.load(f"{B.OUT}/scn5s_X_C.npz"); W5 = Dm.to_x(Zc["X"]); mi, ai = S.stats(ref_c); old = pd.read_csv(f"{VP.E}/cropmin/scn_C.csv")
Zw = C.calib(Oc, W5, mi, ai); pb = sig(logit(Oc, Zw)); pc = np.min([sig(logit(Oc, Zw, s0, CROP)) for s0 in OFFS], 0)
print("scnC Day 1 windows", len(pb), "max |dP| base", float(np.nanmax(np.abs(pb - old.p_base))), "crop-min", float(np.nanmax(np.abs(pc - old.p_cmin))), flush=True)
# the stored install reference (tfm_phys.npz, 11-12 reference series) vs the deck's fresh one: ~1e-6 in P, no flip
assert np.nanmax(np.abs(pb - old.p_base)) < 1e-5 and np.nanmax(np.abs(pc - old.p_cmin)) < 1e-5
assert ((pb > .5) == (old.p_base > .5)).all() and ((pc > .5) == (old.p_cmin > .5)).all()
os.makedirs(OUTD, exist_ok=True)
np.savez_compressed(f"{OUTD}/tfm_deck.npz", **{f"{M}_{k}": v for k, v in out.items()})
for p in (C.OUT, Dm.OUT + "_nets.pkl", f"{VP.E}/cropmin/lowp5_rows.csv"):
    meta["sources"][p] = hashlib.sha256(open(p, "rb").read()).hexdigest()
json.dump(meta, open(f"{OUTD}/tfm_deck.json", "w"), indent=1, ensure_ascii=False)
print("wrote", OUTD, len(out), "arrays", flush=True)
