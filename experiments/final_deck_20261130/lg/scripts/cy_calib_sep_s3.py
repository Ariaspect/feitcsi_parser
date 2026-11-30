"""Report 6.1 (user 11-30: "6번 바꿔줘" -- the report on the current model + crop-min): how well one shared threshold
splits 빈방 / 재실 on the 355 KPI#1 minutes of env1-3, before and after the empty-room calibration, for 순간 변화량 (s025),
이동 변화량 (s2), 주기 차이 (sT). Calibration exactly as the deck's evaluation: the held-out room's reference = the 5
lowest-P minutes of the seed-3 net (cy_deck_cropmin_lowp5 picks; install minutes are candidates), MAD shrunk halfway
toward the training pool (w .5); per-minute value = median over the 61 s. Like cy_calib_viz.py, which used the 5-seed
picks. Balanced accuracy of the best single threshold. cyphy session 2026-11-30."""
import sys; sys.path.insert(0, "/home/lg_csi/ml_lab/scripts")
import numpy as np, pandas as pd
import cy_short_eval as S
D = "/home/lg_csi/ml_lab/data/env2data13"
R = pd.read_csv(f"{D}/cropmin/lowp5_rows.csv", dtype={"stem": str}); R = R[R.DD == 60]
O = pd.read_pickle(f"{D}/lowp5_seq13pw.pkl"); runs = O["runs"] if isinstance(O, dict) and "runs" in O else O
CH = ['s025', 's2', 'lgrow', 'g15_res', 'sT', 'u_g15v', 'pk_w', 'bs_w', 'rpm', 'bs_f', 'plf_res', 'plf_g', 'swing_ab']
PICK = {"env1": ["20261012_221025", "20261012_221235", "20261012_222644", "20261012_222434", "20261014_125344"],
        "env2": ["20261005_210133", "20261007_155638", "20261002_032403", "20261001_200903", "20261002_021802"],
        "env3": ["20261021_184940", "20261021_183558", "20261021_184307", "20261021_184201", "20261022_115821"]}


def best(x, y):
    bb = -1
    for t in np.unique(x):
        p = x > t; bb = max(bb, 0.5 * (p[y == 1].mean() + (~p[y == 0]).mean()))
    return 100 * bb


rows = []
for o in runs:
    if o["DD"] != 60 or o["seed"] != 3 or o["room"] not in PICK: continue
    X = o["X"]; c = o["cal"]; st = np.array([k for k, _ in o["pk"]]); r = o["room"]
    med, mad = S.stats(X[np.isin(st, PICK[r])]); sd = np.exp(0.5 * np.log(mad) + 0.5 * np.log(o["pool"]))
    Z = X.copy(); Z[:, c] = (X[:, c] - med[c, None]) / sd[c, None]
    raw, cal = np.nanmedian(X, 2), np.nanmedian(Z, 2)
    g = R[(R.room == r) & (R.obj == 0)].set_index("stem")
    for i, k in enumerate(st):
        if k in g.index: rows.append(dict(room=r, stem=k, y=int(g.loc[k, "y"]), **{f"raw_{ch}": raw[i, CH.index(ch)] for ch in ("s025", "s2", "sT")},
                                          **{f"cal_{ch}": cal[i, CH.index(ch)] for ch in ("s025", "s2", "sT")}))
A = pd.DataFrame(rows).drop_duplicates(["room", "stem"]); print("minutes", len(A), A.groupby("room").size().to_dict())
for ch in ("s025", "s2", "sT"):
    print(ch, "before %.1f after %.1f" % (best(A[f"raw_{ch}"].to_numpy(), A.y.to_numpy()), best(A[f"cal_{ch}"].to_numpy(), A.y.to_numpy())),
          "| empty medians before", {r: round(float(np.median(g[f"raw_{ch}"][g.y == 0])), 2) for r, g in A.groupby("room")},
          "after", {r: round(float(np.median(g[f"cal_{ch}"][g.y == 0])), 2) for r, g in A.groupby("room")})
