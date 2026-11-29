"""cy_scn5s.py (scenarios A, B, C every 5 s on the last 61 s, 13F all12 fold) with each seed's P kept (user 11-26: the
deck's 1-min numbers from seed 3 alone). Same series, references and windows; the 5-seed mean must equal the stored
scn5s_<X>.csv p. Out: data/env2data13/scn5s_seed_<A|B|C>.csv (t0, t1, p, p_s0..p_s4). cyphy session 2026-11-26."""
import sys; sys.path.insert(0, "/home/lg_csi/ml_lab/scripts")
import numpy as np, pandas as pd
import cy_scn5s as B
TP, SP, M, OUT, SCN = B.TP, B.SP, B.M, B.OUT, B.SCN
NETS = list(TP.NETS[M]["all12"])


def judge_all(x, ref):
    out = []
    for s in range(len(NETS)):
        TP.NETS[M]["all12"] = [NETS[s]]; out.append(SP.judge(x, ref, "all12")["p"])
    TP.NETS[M]["all12"] = NETS; return out


if __name__ == "__main__":
    refs = {}
    for name, (path, dur, room) in SCN.items():
        if room:
            keys = TP.META["ref_keys"][room]
            R = B.run([(f"{B.CAP}/{k[:8]}/{k}.bin", 0.0, 61.0) for k in keys]); refs[name] = SP.Reference(M, list(R.values()))
    Bref = B.run([(SCN["B"][0], 60.0 * i, 60.0 * i + 60) for i in range(5)])
    for name, (path, dur, room) in SCN.items():
        t0s = np.arange(0.0, dur - 61 + 1e-6, 5.0)
        X = B.run([(path, t0, t0 + 61.0) for t0 in t0s]); rows = []
        for t0 in t0s:
            x = X[(path, t0, t0 + 61.0)]
            if room: ref = refs[name]
            else:
                mins = [Bref[(path, 60.0 * i, 60.0 * i + 60)] for i in range(5) if not (60.0 * i < t0 + 61 and t0 < 60.0 * i + 60)]
                ref = SP.Reference(M, mins)
            ps = judge_all(x, ref); rows.append(dict(t0=t0, t1=t0 + 61.0, p=float(np.mean(ps)), **{f"p_s{s}": float(p) for s, p in enumerate(ps)}))
        df = pd.DataFrame(rows); old = pd.read_csv(f"{OUT}/scn5s_{name}.csv")
        print(name, len(df), "windows; max|mean - stored|", float(np.abs(df.p.to_numpy() - old.p.to_numpy()).max()), flush=True)
        df.to_csv(f"{OUT}/scn5s_seed_{name}.csv", index=False)
