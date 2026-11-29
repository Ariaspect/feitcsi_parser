"""VARIANT: only 80 MHz (256-subcarrier) records are compared; the rest are skipped.
Per capture, the LG PoC's critical threshold T*: the largest, over consecutive records, of the 2nd-largest
per-subcarrier |dB step|. In the absent state (where every capture starts) the PoC fires '+' on a record iff at
least 2 subcarriers step by more than T, so the capture has a '+' at threshold T  <=>  T < T*.
Same framing loop as scripts/lg_detect_replay.py (copied from the PoC's main), same mtk_read_bf_csi, same dB and
diff as process_csi_data; runs under .venv-board (NumPy 1.26.4).
    poc_tstar.py LIST OUT.jsonl [WORKERS]"""
import importlib.util
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

REPLAY = "/home/cyphy/feitcsi_parser-serve/scripts/lg_detect_replay.py"
spec = importlib.util.spec_from_file_location("lg_detect_replay", REPLAY)
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
MOD = R.load_detector()


def tstar(path):
    buf = open(path, "rb").read()
    data_buffer, prev, best, records, pairs = b"", None, -np.inf, 0, 0
    pos = 0
    while pos < len(buf):
        data_buffer += buf[pos:pos + 1024]
        pos += 1024
        data = np.frombuffer(data_buffer, dtype=np.uint8)
        frame_start = 0
        while frame_start < len(data):
            magic_pos = data[frame_start:].tobytes().find(b"\xac")
            if magic_pos == -1:
                data_buffer = data[frame_start:].tobytes(); break
            frame_start += magic_pos
            if frame_start + 2 >= len(data):
                data_buffer = data[frame_start:].tobytes(); break
            length = int.from_bytes(data[frame_start + 1:frame_start + 3], byteorder="little")
            if length == 0 or frame_start + length > len(data):
                data_buffer = data[frame_start:].tobytes(); break
            frame_data = data[frame_start + 3:frame_start + length]
            frame_start += length
            records += 1
            # process_csi_data, minus the state machine
            try:
                csi = MOD.mtk_read_bf_csi(frame_data)
            except Exception:
                continue
            if csi["subcarrier"] != 256:          # 80 MHz only: other records are dropped as if never received
                continue
            mag_db = 20 * np.log10(np.abs(csi["csi"]) + 1e-10)
            if prev is not None and mag_db.shape != prev.shape:
                prev = mag_db.copy(); continue
            if prev is not None:
                d = np.abs(mag_db - prev)
                if d.size >= 2:
                    best = max(best, float(np.partition(d, -2)[-2])); pairs += 1
            prev = mag_db.copy()
    return {"path": path, "tstar": best, "records": records, "pairs": pairs}


def one(path):
    try:
        return tstar(path)
    except Exception as e:
        return {"path": path, "error": repr(e)}


if __name__ == "__main__":
    paths = [s.strip() for s in open(sys.argv[1]) if s.strip()]
    out = sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    done = {json.loads(s)["path"] for s in open(out)} if os.path.exists(out) else set()
    todo = [p for p in paths if p not in done]
    print(f"{len(paths)} captures, {len(done)} done, {len(todo)} to run", flush=True)
    with Pool(workers, maxtasksperchild=50) as pool, open(out, "a") as f:
        for i, r in enumerate(pool.imap_unordered(one, todo), 1):
            f.write(json.dumps(r) + "\n"); f.flush()
            if i % 50 == 0:
                print(f"{i}/{len(todo)}", flush=True)
