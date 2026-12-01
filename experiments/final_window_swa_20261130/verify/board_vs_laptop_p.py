"""The board runs of the final model (board_final_run{1,2}.json, scripts/bench_deck_board.py on the board, 2026-11-30)
against the laptop: the same captures, windows and code (``tfm_phys_fast.series`` + ``tfm_phys.judge``, seq13pw from
backend/tfm_deck.npz), max |dP| per window length. The 30 s column is the 1-min net on 31 tokens, as on the board.
  python board_vs_laptop_p.py REPO DIR        (DIR holds board_final_run{1,2}.json and caps/<stem>.bin)
cyphy session 2026-12-01."""
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from backend import mtk, tfm_model, tfm_phys as TP, tfm_phys_fast as TF, tfm_series as TS
B = Path(sys.argv[2]); M = "seq13pw"; CH = TP.META["models"][M]["channels"]
worst = {}
for f in ("board_final_run1.json", "board_final_run2.json"):
    for r in json.load(open(B / f))["rows"]:
        p = B / "caps" / f"{r['stem']}.bin"; idx = mtk.MTKIndex(p); room = tfm_model.room_for(p.stem)
        for D, t1, n in (("60 s", 61.0, 61), ("30 s ", 30.0, 31)):
            TS.N = TP.N = TF.N = n
            s = TF.series(p, 0.0, t1, idx, channels=CH); _, v = TP.judge(TP.matrix(s["S"], M), M, room, p.stem)
            d = abs(v["p"] - r["p"][D]["p"]); worst[D] = max(worst.get(D, 0), d)
        TS.N = TP.N = TF.N = 61
print("max |dP| board vs laptop:", worst)
