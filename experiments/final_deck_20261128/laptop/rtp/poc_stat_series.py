"""Per-record LG PoC statistic over the demo stream (user 11-26: PoC threshold that catches the demo's big movement):
2nd-largest per-subcarrier |dB step| between consecutive 80 MHz records (the PoC fires '+' iff it exceeds T), stamped with
the capture clock as scripts/lg_detect_replay.py does. Runs under .venv-board. Out: poc_stat_series.csv (t_rel, stat)."""
import importlib.util, sys
import numpy as np
spec = importlib.util.spec_from_file_location("r", "/home/cyphy/feitcsi_parser-serve/scripts/lg_detect_replay.py")
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R); MOD = R.load_detector()
buf = open(sys.argv[1], "rb").read(); out = open(sys.argv[2], "w"); out.write("t_rel,stat\n")
data_buffer, prev, pos, t0, now = b"", None, 0, None, 0.0
while pos < len(buf):
    data_buffer += buf[pos:pos + 1024]; pos += 1024
    data = np.frombuffer(data_buffer, dtype=np.uint8); fs = 0
    while fs < len(data):
        mp = data[fs:].tobytes().find(b"\xac")
        if mp == -1: data_buffer = data[fs:].tobytes(); break
        fs += mp
        if fs + 2 >= len(data): data_buffer = data[fs:].tobytes(); break
        length = int.from_bytes(data[fs + 1:fs + 3], byteorder="little")
        if length == 0 or fs + length > len(data): data_buffer = data[fs:].tobytes(); break
        fd = data[fs + 3:fs + length]; fs += length
        try:
            csi = MOD.mtk_read_bf_csi(fd)
        except Exception:
            continue
        sec = float(csi["timestamp_low"]) / 1000.0
        if t0 is None: t0 = sec
        if sec >= t0: now = max(now, sec - t0)
        if csi["subcarrier"] != 256: continue
        mag = 20 * np.log10(np.abs(csi["csi"]) + 1e-10)
        if prev is not None and mag.shape == prev.shape:
            d = np.abs(mag - prev)
            if d.size >= 2: out.write(f"{now:.3f},{float(np.partition(d, -2)[-2]):.3f}\n")
        prev = mag.copy()
out.close()
