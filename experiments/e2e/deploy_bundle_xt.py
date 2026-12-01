"""The deck's E2E model as the deployment bundle (user 12-01: "e2e ... 산출물에 넣어야됨"). The deck's E2E slides (p47, p48)
come from sbo.B.lfhftl.st16.att.noaug.xt -- the deploy candidate refit on the 13F all-data training set (xt_fit.py in
experiments/final_deck_20261128/lg/e2e) -- while backend/e2e_deploy held the earlier sbo.B.lfhftl.st16.att.noaug nets.
This runs deploy_bundle.main with CFG = the .xt config: the same conversion (torch state dicts -> npz, glob and room scales,
which do not depend on the training rows) and the same check (every window through e2e_np.judge_fast in float32 against
the evaluated torch logits).
  deploy_bundle_xt.py OUTDIR [N_PROC]          lg, /home/lg_csi/ml_lab/data/e2e
cyphy session 2026-12-01."""
import deploy_bundle as DB
import e2e as E

DB.CFG = "sbo.B.lfhftl.st16.att.noaug.xt"
_SETS = [tuple(r) for r in DB.FOLDS.values()]
E.room_sets = lambda: _SETS      # xt_fit.py trained only the five deployed room sets (no two-room sets for the check)

if __name__ == "__main__":
    DB.main()
