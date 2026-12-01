"""Weights of the final 30 s model for the deliverable (user 12-01: "30초 모델도 산출물에 넣어야됨"). cy_final30.py scored
the 30 s model (seed 0, whole 30-s window = 31 tokens + SWA over epochs 13-25, windows under 30 Hz left out) but kept no
nets. This re-runs it -- the same patches, data and seed, so the same nets -- into OUT_DIR/run, records every net it
trains (A30.train, also inside the scenarios' worker process) and checks:
  1. the re-run against the deck's stored rows: lowp5_rows30.csv and scn30_<A|B|C|D|DEMO>.csv, p_base equal;
  2. each recorded net through backend.tfm_model.forward (numpy, the board's arithmetic) against the torch net, on 64
     random inputs of the training shape.
Writes OUT_DIR/tfm_deck30.npz + tfm_deck30.json in backend/tfm_deck.npz's layout: folds env1, env2, env3, env3-1 (LOEO,
the judged room's label-free low-P5 reference picked at judge time) and scnC (the env1 + env2 net; scenarios, demo; the
room's own install minutes). Usage (lg, ml venv, from /home/lg_csi/ml_lab/scripts):
  python export_final30_model.py OUT_DIR [loeo] [scn] [pack]        (no step: all three, each in its own process -- the
  scenarios' net is trained in a forked worker, and torch refuses to fork a process that has already trained)
cyphy session 2026-12-01."""
import sys
OUTD = sys.argv[1]; STEPS = sys.argv[2:]; sys.argv = sys.argv[:1]
import hashlib, json, os, subprocess
import numpy as np, pandas as pd
import cy_final30 as F                      # its patches: whole-window SWA training, the 30 Hz filter, seed 0
from backend.tfm_model import forward

RUN = f"{OUTD}/run"; NETS = f"{OUTD}/nets"; os.makedirs(RUN, exist_ok=True); os.makedirs(NETS, exist_ok=True)
STORED = f"{F.VP.E}/final30"
M = "seq13pw"; ROOMS = list(F.C.ROOMS)
PARAMS = ["inp_w", "inp_b", "pos", "cls", "in_w", "in_b", "out_w", "out_b", "l1_w", "l1_b", "l2_w", "l2_b", "n1_g", "n1_b", "n2_g", "n2_b", "h_w", "h_b"]
_train = F.A30.train


def fold_of(trr):
    left = [r for r in ROOMS if r not in trr]
    return left[0] if len(trr) == 3 else "scnC"


def rec_train(s, trr, L1, seed):
    import torch
    f, net, n = _train(s, trr, L1, seed)
    fold = fold_of(list(trr)); W = F.E2.params(net)
    fv = dict(zip(f.__code__.co_freevars, (c.cell_contents for c in f.__closure__)))
    D, T = W["inp_w"].shape[1], 31; assert W["pos"].shape[0] >= T
    x = np.random.default_rng(0).normal(size=(64, D, T)).astype(np.float32)
    with torch.no_grad(): lt = net(torch.tensor(x), 0).numpy().ravel().astype(float)
    ln = np.array([forward(W, xi.astype(float)) for xi in x])
    arr = {f"{M}_{fold}_{k}": W[k] for k in PARAMS}
    arr.update({f"{M}_{fold}_mu": fv["mu"], f"{M}_{fold}_sd": fv["sd"], f"{M}_{fold}_pool": s.pool(list(trr))})
    np.savez(f"{NETS}/{fold}.npz", **arr)
    json.dump({"trained_on": list(trr), "n_train": int(n), "seed": int(seed), "cal": [str(c) for c in s.cal],
               "max_abs_logit_numpy_vs_torch": float(np.abs(lt - ln).max())}, open(f"{NETS}/{fold}.json", "w"))
    print(f"recorded {fold}: trained on {list(trr)}, {n} pieces, numpy vs torch max |dlogit| {np.abs(lt - ln).max():.1e}", flush=True)
    return f, net, n


F.A30.train = rec_train                    # A30 is the module object both loeo30 and the scenarios' net_job call through
F.OUT = RUN; F.K.OUT = RUN


def pack():
    worst = {}
    for name in ["lowp5_rows30"] + [f"scn30_{n}" for n in ("A", "B", "C", "D", "DEMO")]:
        a = pd.read_csv(f"{RUN}/{name}.csv", dtype={"stem": str}); b = pd.read_csv(f"{STORED}/{name}.csv", dtype={"stem": str})
        assert len(a) == len(b), (name, len(a), len(b))
        for c in [c for c in ("room", "stem", "t", "t0") if c in a]:
            assert np.allclose(a[c], b[c]) if pd.api.types.is_numeric_dtype(a[c]) else (a[c] == b[c]).all(), (name, c)
        d = float(np.nanmax(np.abs(a.p_base.to_numpy() - b.p_base.to_numpy()))); worst[name] = d
        flips = int(((a.p_base > .5) != (b.p_base > .5)).sum())
        print(f"{name}: {len(a)} rows, max |dP| vs stored {d:.1e}, verdict flips {flips}", flush=True); assert flips == 0
    assert max(worst.values()) < 1e-5, worst
    folds = ROOMS + ["scnC"]; out, meta_f, chk = {}, {}, {}
    for fold in folds:
        z = np.load(f"{NETS}/{fold}.npz"); info = json.load(open(f"{NETS}/{fold}.json"))
        out.update({k: z[k].astype(float) for k in z.files})
        meta_f[fold] = {"kind": "env1 + env2 (scenarios, demo), install reference" if fold == "scnC" else "loeo, label-free low-P5 reference",
                        "trained_on": info["trained_on"], "n_train": info["n_train"]}
        chk[fold] = info["max_abs_logit_numpy_vs_torch"]; assert chk[fold] < 1e-4, (fold, chk[fold])
    ch = json.load(open("/home/lg_csi/feitcsi_parser-ml/backend/tfm_phys.json"))["models"][M]
    meta = {"model": M, "seed": 0, "window_s": 30,
            "training": {"window_tokens": 31, "crop": None, "epochs": 25, "swa_epochs": [13, 25], "seed_rule": "seed 0, fixed before training",
                         "min_rate_hz": 30.0, "script": "experiments/final_window_swa_20261130/lg/scripts/cy_final30.py"},
            "verdict": {"rule": "window", "threshold": 0.5, "min_rate_hz": 30.0},
            "channels": ch["channels"], "calibrated_channels": [ch["channels"][int(c)] for c in json.load(open(f"{NETS}/scnC.json"))["cal"]], "folds": meta_f,
            "checks": {"max_abs_dP_rerun_vs_deck_rows": worst, "max_abs_logit_numpy_vs_torch": chk}, "created": "2026-12-01", "sources": {}}
    np.savez_compressed(f"{OUTD}/tfm_deck30.npz", **out)
    for p in sorted(os.listdir(STORED)):
        if p.endswith(".csv"): meta["sources"][f"final30/{p}"] = hashlib.sha256(open(f"{STORED}/{p}", "rb").read()).hexdigest()
    json.dump(meta, open(f"{OUTD}/tfm_deck30.json", "w"), indent=1, ensure_ascii=False)
    print("wrote", OUTD, len(out), "arrays", flush=True)


if __name__ == "__main__":
    steps = STEPS or ["loeo", "scn", "pack"]
    if len(steps) > 1:
        for st in steps: subprocess.run([sys.executable, __file__, OUTD, st], check=True)
    elif steps == ["loeo"]: F.loeo30()
    elif steps == ["scn"]: F.K.scenarios30(["A", "B", "C", "D", "DEMO"])
    else: pack()
