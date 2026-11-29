import sys, io, contextlib
R = "/tmp/claude-1000/-home-cyphy-feitcsi-parser-wt-ml/fa963124-939d-4e6f-93f8-1515da3c59dc/scratchpad/rtp"
sys.path.insert(0, R)
import os; os.chdir(R)
with contextlib.redirect_stdout(io.StringIO()):
    import score5s as SC
import pandas as pd, numpy as np
for col in ["p", "p_s0", "p_s1", "p_s2", "p_s3", "p_s4"]:
    out = []
    for nm in "ABC":
        d = pd.read_csv(f"{R}/scn5s30_seed_{nm}.csv"); out.append((nm,) + tuple(round(x, 1) for x in SC.scn(nm, d, col)))
    d = pd.read_csv(f"{R}/scn5s30_seed_D.csv"); out.append(("D",) + tuple(round(x, 1) for x in SC.scnD(d.t.to_numpy(), d[col].to_numpy(), 30)))
    print(col, out)
