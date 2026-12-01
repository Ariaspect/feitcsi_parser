"""Page 18 condition minutes (user 11-26: "조건별 데이터셋 개수 환경별, 시나리오별 데이터 모두 합쳐서"): the 1,277 env minutes of the
dataset-size table (peer train_rows.csv: env1 340, env2 552, env3 275, env3-1 110; cond from gt_tables.csv for env1/2, from
loeo_testsets.csv + ml_heads_train.csv for env3/3-1) + the scenario minutes of the deck's A-D segment tables, labelled as the
pooled condition table (occupancy and fan only: 일상 재실 / 회전 선풍기 / 실링팬)."""
import os
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); PKG = os.path.dirname(os.path.dirname(HERE)); REPO = os.path.dirname(os.path.dirname(PKG))
P = f"{PKG}/laptop/poc"                       # 2026-12-01: inputs from this repo (were the session scratchpads)
d = pd.read_csv(f"{P}/train_rows.csv", dtype={"stem": str})
G = pd.read_csv(f"{REPO}/data/gt_tables.csv", dtype={"stem": str}); T = pd.read_csv(f"{PKG}/lg/results/loeo_testsets.csv", dtype={"stem": str})
H = pd.read_csv(f"{HERE}/ml_heads_keys.csv", dtype={"key": str})
c = dict(zip(H.key, H.cond)); c.update(dict(zip(T.stem, T.cond))); c.update(dict(zip(G.stem, G.cond)))
d["cond"] = d.stem.map(c); assert d.cond.notna().all(), d[d.cond.isna()]
N = {"empty": "빈방", "Empty": "빈방", "large move": "큰 움직임", "standing/walking": "큰 움직임", "Big mov": "큰 움직임",
     "small move": "작은 움직임", "Small mov": "작은 움직임", "still": "정적 재실", "Static occupancy": "정적 재실",
     "vacuum": "로봇 빈방", "Robot (empty)": "로봇 빈방", "vacuum + still": "로봇 사람", "Robot + static occ / small mov": "로봇 사람",
     "static fan": "고정 빈방", "Fan still (empty)": "고정 빈방", "static fan + still": "고정 정적", "Fan still + static occ": "고정 정적",
     "static fan + small": "고정 작은", "Fan still + small mov": "고정 작은", "rot fan": "회전 빈방", "Fan rot (empty)": "회전 빈방",
     "rot fan + still": "회전 정적", "Fan rot + static occ": "회전 정적", "rot fan + small": "회전 작은", "Fan rot + small mov": "회전 작은"}
d["lab"] = d.cond.map(N); assert d.lab.notna().all(), d[d.lab.isna()].cond.unique()
# y must agree with the label (KPI#1 empty / occupied)
occ = ~d.lab.isin(["빈방", "로봇 빈방", "고정 빈방", "회전 빈방"]); assert (occ == (d.y == 1)).all(), d[occ != (d.y == 1)]
E = d.groupby(["lab", "room"]).size().unstack(fill_value=0)
SCN = {"A": {"빈방": 2 + 3, "일상 재실": 10, "회전 일상": 7 + 7, "회전 빈방": 3 + 5},
       "B": {"빈방": 5 + 3, "일상 재실": 6 + 1},
       "C": {"빈방": 12, "일상 재실": 39 + 6 + 16 + 10, "실링팬 일상": 4 + 64, "실링팬 빈방": 6},
       "D": {"빈방": 6 + 10, "일상 재실": 14 + 15 + 5, "회전 일상": 15 + 12, "회전 빈방": 13}}
assert [sum(v.values()) for v in SCN.values()] == [37, 15, 157, 90]
S = pd.DataFrame(SCN).fillna(0).astype(int)
A = E.join(S, how="outer").fillna(0).astype(int); A["env"] = A[["env1", "env2", "env3", "env3-1"]].sum(1); A["scn"] = A[list("ABCD")].sum(1); A["all"] = A.env + A.scn
K1 = ["빈방", "큰 움직임", "작은 움직임", "정적 재실", "일상 재실"]
K2 = ["로봇 빈방", "로봇 사람", "고정 빈방", "고정 정적", "고정 작은", "회전 빈방", "회전 정적", "회전 작은", "회전 일상", "실링팬 빈방", "실링팬 일상"]
A = A.reindex(K1 + K2).fillna(0).astype(int)
print(A.to_string()); print("KPI1", A.loc[K1].sum().to_dict()); print("KPI2", A.loc[K2].sum().to_dict()); print("all", A.sum().to_dict())
A.to_csv(f"{HERE}/p18_counts.csv")
