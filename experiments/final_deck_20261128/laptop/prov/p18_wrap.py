import os, io, contextlib
LP5 = "/tmp/claude-1000/-home-cyphy-feitcsi-parser-wt-ml/fa963124-939d-4e6f-93f8-1515da3c59dc/scratchpad/lp5"
os.chdir(LP5); src = open("p18_counts.py").read().replace('A.to_csv("p18_counts.csv")', '')
g = {"__name__": "x"}
with contextlib.redirect_stdout(io.StringIO()): exec(compile(src, "p18_counts.py", "exec"), g)
A = g["A"]; K1, K2 = g["K1"], g["K2"]
A["deck"] = A[["env1", "env2", "env3", "C", "D"]].sum(1)
print(A[["env1", "env2", "env3", "env3-1", "A", "B", "C", "D", "deck"]].to_string())
print("KPI1", int(A.loc[K1, "deck"].sum()), "KPI2", int(A.loc[K2, "deck"].sum()), "rooms", {c: int(A[c].sum()) for c in ["env1", "env2", "env3", "C", "D"]})
