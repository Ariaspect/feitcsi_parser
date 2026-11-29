"""Fast equivalent of the LG PoC's per-record decision statistic (poc_stats.py runs the PoC's own pure-Python parser, ~3 ms a
record; this walks the same records with the same rules and decodes the CSI with numpy). Same record split as the PoC's main
loop, chunk by chunk (find 0xAC, read the length, take data[start+3 : start+length], advance by length -- three bytes short,
re-synced by the next 0xAC search; records ending exactly at a buffer end are re-read, as the PoC does), same TLV walk as mtk_read_bf_csi (tag 2 timestamp ms, tag 5 bandwidth -> 64/128/256 subcarriers and a fresh
zero array, tags 8/9 14-bit signed real/imag), a record whose parse raises is skipped (process_csi_data returns the previous
magnitude), the previous magnitude is replaced on every parsed record, and a shape change only resets it. s = the record's
2nd-largest |dB step| to the previous record (the PoC moves when >= 2 subcarriers step past the threshold). Must equal
poc_stats.py value for value (checked on install_empty.bin). Works under numpy 1 or 2."""
import numpy as np

_SC = {0: 64, 1: 128, 2: 256}


def _iq(b, idx, n):
    if idx + 2 * n > len(b): raise IndexError
    v = np.frombuffer(b, dtype="<u2", count=n, offset=idx).astype(np.int32) & 0x3FFF
    return np.where(v & 0x2000, v - 0x4000, v).astype(np.float64)


def records(buf):
    """The PoC main loop's split, chunk by chunk (1024-byte reads), including its quirk: when the last record ends exactly at the
    buffer end the loop exits without resetting data_buffer, so the next read re-processes those records."""
    data_buffer, pos, L = b"", 0, len(buf)
    while pos < L:
        data_buffer += buf[pos:pos + 1024]; pos += 1024
        data = data_buffer; fs = 0
        while fs < len(data):
            q = data.find(b"\xac", fs)
            if q == -1: data_buffer = data[fs:]; break
            fs = q
            if fs + 2 >= len(data): data_buffer = data[fs:]; break
            n = data[fs + 1] | (data[fs + 2] << 8)
            if n == 0 or fs + n > len(data): data_buffer = data[fs:]; break
            yield data[fs + 3:fs + n]; fs += n


def parse(fr, state):
    """One record as mtk_read_bf_csi: returns (timestamp_ms, csi) or raises."""
    i, ts, n = 0, 0, len(fr)
    csi = state.get("csi"); sc = state.get("sc", 256)
    while i < n - 1:
        tag = fr[i]; fl = fr[i + 1] | (fr[i + 2] << 8); i += 3
        if tag == 2: ts = fr[i] | (fr[i + 1] << 8) | (fr[i + 2] << 16) | (fr[i + 3] << 24)
        elif tag == 5:
            sc = _SC.get(fr[i], sc); csi = np.zeros(sc, np.complex128)
        elif tag == 8: csi.real[:] = _iq(fr, i, sc)
        elif tag == 9: csi.imag[:] = _iq(fr, i, sc)
        elif tag in (0, 3, 4, 6, 15, 16, 17, 19, 22): _ = fr[i]
        elif tag == 7: _ = fr[i + 5]
        elif tag in (10, 18, 23): _ = fr[i + 3]
        i += fl
    state["csi"], state["sc"] = csi, sc
    return ts, csi


def stats(path):
    buf = open(path, "rb").read(); st = {}; prev = None; t0 = None; T, S = [], []
    for fr in records(buf):
        try:
            ts, csi = parse(fr, st)
            db = 20 * np.log10(np.abs(csi) + 1e-10)
        except Exception:
            continue
        sec = ts / 1000.0
        if t0 is None: t0 = sec
        s = np.nan
        if prev is not None and db.shape == prev.shape:
            s = float(np.partition(np.abs(db - prev), -2)[-2])
        prev = db.copy(); T.append(sec - t0); S.append(s)
    return np.array(T), np.array(S)
