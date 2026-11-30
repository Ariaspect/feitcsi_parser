"""Deck numbers for the crop-min verdict with the CURRENT nets (user 11-29: "이거 기준으로 보정후 슬라이드 수치 모두 바꿔줘.
꼼꼼하게 바꿔서 오류 없게 해"; "최종발표 슬라이드는 건드리지마"). Model, training and calibration are the final deck's:
13F seq13pw, seed 3, f5 training (install empties); LOEO test room = low-P5 own two passes, w .5; scenarios = env1 + env2
nets with the install references, w .5. Only the verdict changes: P = min over the four 40-s crops of the 61-s window
(offsets 0, 7, 14, 21; positions offset), person iff P > .5.
Every row / window gets both p_base (the full window, must equal the deck's stored P) and p_cmin.
  loeo_rows.csv   env1, env2, env3, env3-1 scored minutes            (check: P_cur of embed/deck_newcal_inst_rows.csv)
  scn_A.csv       10-22 17:28 recording (Limitation 3), env3 install reference     (check: scn5s_seed_A.csv p_s3)
  scn_B.csv       10-22 18:35 recording (Discussion 1), its own minutes 0-4        (check: scn5s_seed_B.csv p_s3)
  scn_C.csv       10-23 Day 1, env3-1 install reference                            (check: scn5s_seed_C.csv p_s3)
  scn_D.csv       11-23 stream (Day 2, hard runs, demo), live install reference    (check: day2_seed_replay.csv p_s3)
Out: data/env2data13/cropmin/. cyphy session 2026-11-29."""
import sys; sys.path.insert(0, "/home/lg_csi/ml_lab/scripts")
import os; os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, pandas as pd
import cy_vac_posthoc as VP
import cy_vaccal_demo as Dm
import cy_scn5s as B
V, S, sig, logit = VP.V, VP.S, VP.sig, VP.logit
OFFS = (0, 7, 14, 21); OUT = f"{VP.E}/cropmin"


def both(o, Z):
    return sig(logit(o, Z)), np.min([sig(logit(o, Z, s0, 40)) for s0 in OFFS], 0)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    # ---------------- LOEO ----------------
    RR = VP.build(); A = pd.read_csv(f"{VP.E}/embed/deck_newcal_inst_rows.csv"); A = A[A.DD == 60].set_index(["room", "stem"]); rows = []
    for d in RR:
        pb, pc = both(d["o"], d["Z"]); ref = A.loc[[(d["room"], s_) for s_ in d["st"]], "P_cur"].to_numpy()
        print(f"LOEO {d['room']}: n {len(pb)}, max |p_base - deck P_cur| {np.abs(pb - ref).max():.1e}, flips {int(((pb > .5) != (ref > .5)).sum())}", flush=True)
        rows.append(pd.DataFrame(dict(room=d["room"], stem=d["st"], cond=d["cond"], y=d["y"], obj=d["obj"], p_base=pb, p_cmin=pc)))
    pd.concat(rows).to_csv(f"{OUT}/loeo_rows.csv", index=False)

    # ---------------- scenarios, env1 + env2 nets ----------------
    DN = pd.read_pickle(Dm.OUT + "_nets.pkl"); Oc = sorted([o for o in DN if o["rule"] == "f5"], key=lambda o: o["seed"])[Dm.SEED1]
    assert Oc["seed"] == 3 and tuple(Oc["rooms"]) == ("env1", "env2")
    to_x = Dm.to_x

    def judge(X, R):
        mi, ai = S.stats(R); return both(Oc, V.calib(Oc, X, mi, ai, 0.5))
    refmin = lambda room: to_x(np.stack(list(B.run([(f"{B.CAP}/{k[:8]}/{k}.bin", 0.0, 61.0) for k in B.TP.META["ref_keys"][room]]).values())))
    for nm, room in (("C", "env3-1"), ("A", "env3")):
        Z = np.load(f"{B.OUT}/scn5s_X_{nm}.npz"); T0 = Z["t0"]; pb, pc = judge(to_x(Z["X"]), refmin(room))
        old = pd.read_csv(f"{B.OUT}/scn5s_seed_{nm}.csv"); assert np.allclose(old.t0, T0)
        print(f"scn {nm}: n {len(pb)}, max |p_base - deck p_s3| {np.abs(pb - old.p_s3.to_numpy()).max():.1e}", flush=True)
        pd.DataFrame(dict(t0=T0, t1=T0 + 61.0, p_base=pb, p_cmin=pc)).to_csv(f"{OUT}/scn_{nm}.csv", index=False)
    # B: its own minutes 0-4; a window never uses a reference minute it overlaps
    path, dur, _ = B.SCN["B"]; t0s = np.arange(0.0, dur - 61 + 1e-6, 5.0)
    Bref = B.run([(path, 60.0 * i, 60.0 * i + 60) for i in range(5)]); XB = B.run([(path, t0, t0 + 61.0) for t0 in t0s]); pb, pc = [], []
    for t0 in t0s:
        mins = [Bref[(path, 60.0 * i, 60.0 * i + 60)] for i in range(5) if not (60.0 * i < t0 + 61 and t0 < 60.0 * i + 60)]
        if not mins: pb.append(np.nan); pc.append(np.nan); continue
        R = np.stack([np.pad(m, ((0, 0), (0, 61 - m.shape[1])), constant_values=np.nan) for m in mins])
        a, b = judge(to_x(XB[(path, t0, t0 + 61.0)][None]), to_x(R)); pb.append(a[0]); pc.append(b[0])
    old = pd.read_csv(f"{B.OUT}/scn5s_seed_B.csv"); assert np.allclose(old.t0, t0s)
    m = np.isfinite(pb) & np.isfinite(old.p_s3.to_numpy())
    print(f"scn B: n {len(pb)}, compared {int(m.sum())}, max |p_base - deck p_s3| {np.abs(np.array(pb)[m] - old.p_s3.to_numpy()[m]).max():.1e}", flush=True)
    pd.DataFrame(dict(t0=t0s, t1=t0s + 61.0, p_base=pb, p_cmin=pc)).to_csv(f"{OUT}/scn_B.csv", index=False)
    # D: the 11-23 stream windows
    z = np.load(f"{Dm.D2}/day2_all_replay2_X.npz"); o_ = np.argsort(z["t"]); t = z["t"][o_]; X = to_x(z["X"][o_][:, :13])
    ref = np.load(f"{Dm.D2}/day2_install_reference.npz"); rch = [str(c) for c in ref["channels"]]
    pb, pc = judge(X, to_x(ref["minutes"][:, [rch.index(c) for c in Dm.CH13]]))
    sr = pd.read_csv(f"{Dm.D2}/day2_seed_replay.csv"); srt = sr.set_index("t").loc[t]
    print(f"scn D: windows {len(t)} of the deck's {len(sr)}, max |p_base - deck p_s3| {np.abs(pb - srt.p_s3.to_numpy()).max():.1e}", flush=True)
    pd.DataFrame(dict(t=t, p_base=pb, p_cmin=pc)).to_csv(f"{OUT}/scn_D.csv", index=False)
