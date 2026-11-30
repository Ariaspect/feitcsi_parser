"""backend.stream_run with the deck's model (user 11-30: redo the report's board load tests on the changed model).
The deck's seed-3 nets and fold mu / sd / pool (DECK_NPZ, from lg vaccal_inst_nets.pkl) replace the deployed 5-seed
ensemble. CM_MODE=cropmin (default): P = min over the four crops of the training length (61 tokens: 40 at 0/7/14/21;
31 tokens: 20 at 0/4/7/11), each forward with the position rows of its offset. CM_MODE=base: one forward over all
tokens (the single seed-3 net). Everything else is the board's stream_run as deployed (same args).
Usage: DECK_NPZ=... CM_MODE=cropmin python3 cm_stream_run.py --out ... --model seq13pw --fold scnC --ref ... [...]"""
import os
import sys

sys.path.insert(0, os.environ.get("CM_CODE", "/var/csi/stream/code"))
import numpy as np
from backend import stream_run, tfm_phys as TP
from backend.tfm_model import _ln

MODE = os.environ.get("CM_MODE", "cropmin")
M = "seq13pw"
W = np.load(os.environ["DECK_NPZ"])
for f in TP.NETS[M]:
    TP.NETS[M][f] = [{k: W[f"{f}_{k}"] for k in TP.NETS[M][f][0]}]
    TP.FOLD[M][f] = {k: W[f"{f}_f_{k}"] for k in ("mu", "sd", "pool")}
CROP = {61: (40, (0, 7, 14, 21)), 31: (20, (0, 4, 7, 11))}


def forward_off(P, x, s0):
    """tfm_model.forward with the position rows s0 .. s0 + T (the crop's place in the window)."""
    z = x.T @ P["inp_w"].T + P["inp_b"] + P["pos"][s0:s0 + x.shape[1]]
    z = np.vstack([P["cls"], z])
    d = z.shape[1]; hh = 2; dh = d // hh
    qkv = z @ P["in_w"].T + P["in_b"]
    q, k, v = qkv[:, :d], qkv[:, d:2 * d], qkv[:, 2 * d:]
    heads = []
    for i in range(hh):
        sl = slice(i * dh, (i + 1) * dh)
        a = q[:, sl] @ k[:, sl].T / np.sqrt(dh)
        a = np.exp(a - a.max(1, keepdims=True)); a /= a.sum(1, keepdims=True)
        heads.append(a @ v[:, sl])
    z = _ln(z + np.hstack(heads) @ P["out_w"].T + P["out_b"], P["n1_g"], P["n1_b"])
    z = _ln(z + np.maximum(z @ P["l1_w"].T + P["l1_b"], 0) @ P["l2_w"].T + P["l2_b"], P["n2_g"], P["n2_b"])
    return float(z[0] @ P["h_w"][0] + P["h_b"][0])


def predict_cropmin(Z, avail, model, fold):
    f = TP.FOLD[model][fold]
    v = (Z - f["mu"][:, None]) / f["sd"][:, None]
    inp = np.concatenate([np.where(np.isfinite(v), v, 0.0), avail.astype(float)], 0).astype(np.float32).astype(float)
    P = TP.NETS[model][fold][0]
    L, offs = CROP[inp.shape[1]]
    ps = [1 / (1 + np.exp(-forward_off(P, inp[:, s0:s0 + L], s0))) for s0 in offs]
    p = float(min(ps))
    return {"p": p, "label": int(p > TP.THRESHOLD), "p_seeds": [float(q) for q in ps]}


if MODE == "cropmin":
    TP.predict = predict_cropmin            # stream_phys.judge calls TP.predict at call time
if __name__ == "__main__":
    sys.exit(stream_run.main())
