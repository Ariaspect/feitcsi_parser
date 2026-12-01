import os, io, contextlib
LP5 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lp5")      # 2026-12-01: was the scratchpad
src = open(f"{LP5}/p18_counts.py").read(); assert 'A.to_csv(f"{HERE}/p18_counts.csv")' in src
src = src.replace('A.to_csv(f"{HERE}/p18_counts.csv")', '')
g = {"__name__": "x", "__file__": f"{LP5}/p18_counts.py"}
with contextlib.redirect_stdout(io.StringIO()): exec(compile(src, "p18_counts.py", "exec"), g)
A = g["A"]; K1, K2 = g["K1"], g["K2"]
A["deck"] = A[["env1", "env2", "env3", "C", "D"]].sum(1)
print(A[["env1", "env2", "env3", "env3-1", "A", "B", "C", "D", "deck"]].to_string())
print("KPI1", int(A.loc[K1, "deck"].sum()), "KPI2", int(A.loc[K2, "deck"].sum()), "rooms", {c: int(A[c].sum()) for c in ["env1", "env2", "env3", "C", "D"]})
