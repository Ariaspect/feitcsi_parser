"""Copy of rtp/bylabel_s3_no31.py for the new calibration (user 11-27): env rows take P_new (floor/mb/w0, seed 3) or P_cur (PCOL env), scenarios C and D only as on the deck page. cyphy session 2026-11-27."""
"""(env3-1 excluded, user 11-26) (seed 3 alone, label-free low-P5 LOEO reference; user 11-26) Per-label accuracy, Transformer 1-min: LOEO balanced sets (loeo_seq13pw.pkl) pooled over env1-3-1, plus scenario A-D
5-s windows labelled as in score5s.py (any-part occupancy, fan = window overlaps a fan period). cyphy session 2026-11-25."""
import os, pickle, numpy as np, pandas as pd
import score5s as SC
S = SC.S
NAME = {"empty": "빈방", "Empty": "빈방", "large move": "큰 움직임", "Big mov": "큰 움직임", "small move": "작은 움직임", "Small mov": "작은 움직임",
        "still": "정적 재실", "Static occupancy": "정적 재실", "vacuum": "로봇청소기 (빈방)", "Robot (empty)": "로봇청소기 (빈방)",
        "vacuum + still": "로봇청소기 + 사람", "Robot + static occ / small mov": "로봇청소기 + 사람",
        "static fan": "고정 선풍기 (빈방)", "Fan still (empty)": "고정 선풍기 (빈방)", "static fan + still": "고정 선풍기 + 정적 재실",
        "Fan still + static occ": "고정 선풍기 + 정적 재실", "static fan + small": "고정 선풍기 + 작은 움직임", "Fan still + small mov": "고정 선풍기 + 작은 움직임",
        "rot fan": "회전 선풍기 (빈방)", "Fan rot (empty)": "회전 선풍기 (빈방)", "rot fan + still": "회전 선풍기 + 정적 재실",
        "Fan rot + static occ": "회전 선풍기 + 정적 재실", "rot fan + small": "회전 선풍기 + 작은 움직임", "Fan rot + small mov": "회전 선풍기 + 작은 움직임"}
L = pd.read_pickle(f"{S}/loeo_seq13pw.pkl"); L = L[L.room != "env3-1"].reset_index(drop=True)  # user 11-26: 평균은 환경 3-1 빼고
R3 = pd.read_csv(f"{S}/../newcal/" + os.environ.get("ROWS", "deck_newcal_rows.csv")); R3 = R3[R3.DD == 60]; L = L.merge(R3[["room", "stem"] + [c for c in ("P_cur", "P_new") if c in R3]], on=["room", "stem"], how="left"); assert L.P_new.notna().all()
import os; L["P"] = L[os.environ.get("PCOL", "P_new")]
env = pd.DataFrame(dict(src="env", room=L.room, lab=L.cond.map(NAME), occ=L.y == 1, obj=L.obj == 1, ok=(L.P > .5) == (L.y == 1), w=1.0))
assert env.lab.notna().all()
FAN = {"A": "회전 선풍기", "C": "천장 선풍기", "D": "회전 선풍기"}
ov = lambda a, b, iv: np.array([any(x < hi and y > lo for lo, hi in iv) for x, y in zip(a, b)]) if iv else np.zeros(len(a), bool)
rows = []
for nm in "CD":
    if nm == "D":
        r2 = pd.read_csv(f"{S}/seed_replay.csv"); t = r2.t.to_numpy(); a, b = t - 61, t; p = r2["p_s3"].to_numpy()
        m = (a >= SC.ts("14:21:00")) & (b <= SC.ts("15:45:29")); occ_iv = [(SC.ts(x), SC.ts(y)) for x, y in SC.DOCC]; fan_iv = [(SC.ts(x), SC.ts(y)) for x, y in SC.DFAN]
    else:
        c = SC.CFG[nm]; d = pd.read_csv(f"{S}/scn5s_seed_{nm}.csv"); a = c["start"] + d.t0.to_numpy(); b = c["start"] + d.t1.to_numpy(); p = d.p_s3.to_numpy()
        m = a >= c["lo"] if c["lo"] else np.ones(len(a), bool); occ_iv, fan_iv = c["occ"], c["fan"]
    a, b, p = a[m], b[m], p[m]; occ, fan = ov(a, b, occ_iv), ov(a, b, fan_iv)
    lab = np.where(fan, np.where(occ, FAN.get(nm, "") + " + 일상 재실", FAN.get(nm, "") + " (빈방)"), np.where(occ, "일상 재실", "빈방"))
    rows.append(pd.DataFrame(dict(src="scn", room=nm, lab=lab, occ=occ, obj=fan, ok=(p > .5) == occ, w=1 / 12)))
scn = pd.concat(rows); D = pd.concat([env, scn], ignore_index=True)
for nm in "CD":
    g = scn[scn.room == nm]; print(nm, len(g), round(100 * g[~g.obj].ok.mean(), 1), round(100 * g[g.obj].ok.mean(), 1) if g.obj.any() else "-", round(100 * g.ok.mean(), 1))
ORDER = ["빈방", "큰 움직임", "작은 움직임", "정적 재실", "일상 재실", "로봇청소기 (빈방)", "로봇청소기 + 사람", "고정 선풍기 (빈방)", "고정 선풍기 + 정적 재실",
         "고정 선풍기 + 작은 움직임", "회전 선풍기 (빈방)", "회전 선풍기 + 정적 재실", "회전 선풍기 + 작은 움직임", "회전 선풍기 + 일상 재실", "천장 선풍기 (빈방)", "천장 선풍기 + 일상 재실"]
acc = lambda g, wt: (100 * np.average(g.ok, weights=g.w) if wt else 100 * g.ok.mean()) if len(g) else np.nan
out = []
def row(name, sel):
    e, s, a = D[sel & (D.src == "env")], D[sel & (D.src == "scn")], D[sel]
    out.append((name, acc(e, 0), len(e), acc(s, 0), len(s), acc(a, 1), round(a.w.sum(), 1)))
for lab in ORDER[:5]: row(lab, D.lab == lab)
row("KPI#1 합계", ~D.obj)
for lab in ORDER[5:]: row(lab, D.lab == lab)
row("KPI#2 합계", D.obj); row("전체", D.ok == D.ok)
for nm in ["env1", "env2", "env3", "env3-1"]:
    g = env[env.room == nm]; print(nm, {l: round(100 * x.ok.mean(), 1) for l, x in g.groupby("lab")})
T = pd.DataFrame(out, columns=["label", "env", "n_env", "scn", "n_scn", "all", "w_all"]).round(1); print(T.to_string())
