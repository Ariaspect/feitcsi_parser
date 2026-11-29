"""E2E deploy candidate (sbo.B.lfhftl.st16.att.noaug) refit on the 13F all-data training set (user 11-25, deck p39:
"e2e 모델도 13F 모델이랑 데이터 동일하게 ... 환경2 데이터셋 전체 학습"): tag .xt = train_rows(extra=True), i.e. + env2_later
100 + unused (env1 70, env2 10) = 892 for env1+env2, the same captures as cy_all12_loeo / cy_all12. Room sets: the four LOEO
3-room sets + env1+env2 (scenario model); seeds 0-2 (the deployed 3x2x3). tta_study.task does the fit and saves weights +
per-input logits (out/weights, out/tta). cyphy session 2026-11-25."""
import sys, time, multiprocessing as mp
sys.path.insert(0, "/home/lg_csi/ml_lab/data/e2e")
import tta_study as T, e2e as E, run as R
CFG = "sbo.B.lfhftl.st16.att.noaug.xt"
if __name__ == "__main__":
    import configs as C
    assert C.get(CFG).xtrain and not C.get(CFG).aug_rev
    rs = [tuple(r for r in E.ROOMS if r != h) for h in E.ROOMS] + [("env1", "env2")]
    tasks = [(CFG, r, s) for s in range(3) for r in rs]
    t0 = time.time(); print(len(tasks), "tasks", flush=True)
    with mp.get_context("spawn").Pool(3, initializer=R._init) as pool:
        for i, (t, st, dt) in enumerate(pool.imap_unordered(T.task, tasks)):
            print(i + 1, E.rs_name(t[1]), "s%d" % t[2], st if st not in ("ok", "skip") else st, f"{dt:.0f} s [{time.time() - t0:.0f} s]", flush=True)
