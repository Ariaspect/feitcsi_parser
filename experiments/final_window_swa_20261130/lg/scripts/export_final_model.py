"""Export the final 13F model into backend/tfm_deck.npz + tfm_deck.json (user 11-30 "그래 이 방식으로 갱신하자": trained on the
whole 61-s window, SWA over epochs 13-25, seed 0 fixed in advance, judged by one forward over the window, windows under
30 Hz not judged). Source: lg /home/lg_csi/ml_lab/v2/out/v1_full_swa/s0/model.{npz,json} (cy_v2_eval.py v1_full_swa,
SAVE=1). Folds as before: env1, env2, env3, env3-1 (LOEO, the judged room's label-free low-P5 reference) and scnC (the
env1 + env2 net; scenarios, Realtime and the board, the room's own install minutes).
Check before writing: every P of the deck is recomputed from the exported arrays the way backend.tfm_phys.predict does
it (log, (x - med) / exp(.5 log MAD + .5 log pool), the fold's standardisation, availability rows, numpy forward) and must
equal the stored rows: loeo_rows.csv p_base (a picked minute judged with the other four) and scn_C.csv / scn_A.csv
p_base (env3-1 / env3 install references). Run on lg with the ml venv. Usage: python export_final_model.py OUT_DIR"""
import sys; sys.path.insert(0, "/home/lg_csi/feitcsi_parser-ml")
import hashlib, json, os
import numpy as np, pandas as pd
from backend.tfm_model import forward

OUTD = sys.argv[1]; SRC = "/home/lg_csi/ml_lab/v2/out/v1_full_swa/s0"; FEAT = "/home/lg_csi/ml_lab/v2/feat"
META = json.load(open("/home/lg_csi/feitcsi_parser-ml/backend/tfm_phys.json")); M = "seq13pw"; mm = META["models"][M]
CH = mm["channels"]; LG = [CH.index(c) for c in mm["log_channels"]]; CAL = [CH.index(c) for c in mm["calibrated_channels"]]
W = np.load(f"{SRC}/model.npz"); INFO = json.load(open(f"{SRC}/model.json"))
PARAMS = ["inp_w", "inp_b", "pos", "cls", "in_w", "in_b", "out_w", "out_b", "l1_w", "l1_b", "l2_w", "l2_b", "n1_g", "n1_b", "n2_g", "n2_b", "h_w", "h_b"]


def tolog(X):
    X = np.asarray(X, float).copy()
    with np.errstate(invalid="ignore"): X[..., LG, :] = np.log(np.clip(X[..., LG, :], 1e-6, None))
    return X


def stats(v):                                         # backend.tfm_phys._stats on (n, C, T) minutes
    K = v.shape[1]; flat = lambda c: v[:, c].ravel()
    med = np.array([np.nanmedian(flat(c)) for c in range(K)])
    mad = np.array([1.4826 * np.nanmedian(np.abs(flat(c) - med[c])) for c in range(K)])
    sd = np.array([np.nanstd(flat(c)) for c in range(K)])
    return med, np.where(mad > 1e-9, mad, np.where(sd > 1e-9, sd, 1.0))


def P(fold, x, med, mad):                             # backend.tfm_phys.calibrate + predict (one net, one window)
    g = lambda k: W[f"{M}_{fold}_{k}"].astype(float)
    z = x.copy(); sd = np.exp(0.5 * np.log(mad) + 0.5 * np.log(g("pool"))); z[CAL] = (x[CAL] - med[CAL, None]) / sd[CAL, None]
    v = (z - g("mu")[:, None]) / g("sd")[:, None]
    inp = np.concatenate([np.where(np.isfinite(v), v, 0.0), np.isfinite(x).astype(float)], 0).astype(np.float32).astype(float)
    return float(1 / (1 + np.exp(-forward({k: g(k) for k in PARAMS}, inp))))


z = np.load(f"{FEAT}/caps.npz"); stem = z["stem"]; X = tolog(z["X1"])
L = pd.read_csv(f"{SRC}/loeo_rows.csv", dtype={"stem": str}); worst = 0.0
for fold in ("env1", "env2", "env3", "env3-1"):
    keys = INFO[fold]["ref_keys"]; ref = W[f"{M}_{fold}_ref"].astype(float)
    assert np.allclose(ref, np.stack([X[np.flatnonzero(stem == k)[0]] for k in keys]), equal_nan=True)
    for _, r in L[L.room == fold].iterrows():
        x = X[np.flatnonzero(stem == r.stem)[0]]
        med, mad = stats(np.delete(ref, keys.index(r.stem), 0) if r.stem in keys else ref)
        p = P(fold, x, med, mad); worst = max(worst, abs(p - r.p_base))
        assert (p > .5) == (r.p_base > .5), (fold, r.stem, p, r.p_base)
    print(fold, "scored", int((L.room == fold).sum()), "picks", keys, flush=True)
refC = W[f"{M}_scnC_ref"].astype(float); assert list(INFO["scnC"]["ref_keys"]) == list(META["ref_keys"]["env3-1"])
for nm, room in (("C", "env3-1"), ("A", "env3")):
    q = np.load(f"{FEAT}/scn{nm}.npz"); Xw = tolog(q["X1"]); ok = q["rate"] >= 30.0; Xw = Xw[ok]
    R = np.stack([X[np.flatnonzero(stem == k)[0]] for k in META["ref_keys"][room]]); med, mad = stats(R)
    old = pd.read_csv(f"{SRC}/scn_{nm}.csv"); assert len(old) == len(Xw)
    p = np.array([P("scnC", x, med, mad) for x in Xw]); d = np.nanmax(np.abs(p - old.p_base.to_numpy())); worst = max(worst, d)
    assert ((p > .5) == (old.p_base.to_numpy() > .5)).all(), nm
    print(f"scenario {nm}: {len(p)} windows, max |dP| {d:.1e}", flush=True)
print("max |P(exported, backend arithmetic) - stored P|:", worst, flush=True); assert worst < 1e-5
meta = {"model": M, "seed": 0,
        "training": {"window_tokens": 61, "crop": None, "epochs": 25, "swa_epochs": [13, 25], "seed_rule": "seed 0, fixed before training",
                     "min_rate_hz": 30.0, "script": "experiments/final_deck_20261201/lg/scripts/cy_v2_eval.py v1_full_swa"},
        "verdict": {"rule": "window", "threshold": 0.5, "min_rate_hz": 30.0},
        "channels": CH, "folds": {}, "created": "2026-11-30", "sources": {}}
out = {}
for fold, info in INFO.items():
    for k in PARAMS + ["mu", "sd", "pool", "ref"]: out[f"{M}_{fold}_{k}"] = W[f"{M}_{fold}_{k}"].astype(float)
    meta["folds"][fold] = {"kind": info["kind"], "trained_on": info["trained_on"], "n_train": info["n_train"], "ref_keys": list(info["ref_keys"])}
os.makedirs(OUTD, exist_ok=True); np.savez_compressed(f"{OUTD}/tfm_deck.npz", **out)
for p in (f"{SRC}/model.npz", f"{SRC}/model.json", f"{SRC}/loeo_rows.csv"): meta["sources"][p] = hashlib.sha256(open(p, "rb").read()).hexdigest()
json.dump(meta, open(f"{OUTD}/tfm_deck.json", "w"), indent=1, ensure_ascii=False); print("wrote", OUTD, len(out), "arrays", flush=True)
