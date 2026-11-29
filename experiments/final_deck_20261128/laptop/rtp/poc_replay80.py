"""scripts/lg_detect_replay.py with page 23's 80 MHz variant: records that are not 256-subcarrier are dropped as if never
received (the PoC's state, previous record and timer untouched; the clock still follows the stream). Everything else is the
PoC as written. Runs under .venv-board (numpy 1.26.4).  poc_replay80.py CAPTURE THRESHOLD > out.json"""
import importlib.util, json, sys
from collections import Counter
spec = importlib.util.spec_from_file_location("r", "/home/cyphy/feitcsi_parser-wt-ml/scripts/lg_detect_replay.py")
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
_load = R.load_detector; BW = Counter()
def load80():
    mod = _load(); orig = mod.process_csi_data
    def pcd(frame, prev):
        try:
            sc = mod.mtk_read_bf_csi(frame)["subcarrier"]
        except Exception:
            return orig(frame, prev)
        BW[sc] += 1
        return (prev, False) if sc != 256 else orig(frame, prev)
    mod.process_csi_data = pcd; return mod
R.load_detector = load80
out = R.replay(sys.argv[1], float(sys.argv[2]), 10.0); out["subcarriers"] = dict(BW); out["variant"] = "80 MHz only"
json.dump(out, sys.stdout)
