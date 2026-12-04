"""MTK TLV format: record framing, group assembly, and decode."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from backend.mtk import (
    CSD_MIN_FRAMES,
    MAGIC,
    RPI_PLANE,
    TAG_BANDWIDTH,
    TAG_CSI_IMAG,
    TAG_CSI_REAL,
    TAG_RPI,
    TAG_RSSI,
    TAG_SEQUENCE,
    TAG_SOURCE_MAC,
    TAG_TIMESTAMP,
    TAG_TPI,
    TAG_VERSION,
    MTKIndex,
    can_read,
    decode_frames,
)

CAPTURES = Path(__file__).resolve().parent.parent / "captures"
PING = CAPTURES / "csi_ping34_30s.bin"
BEACON = CAPTURES / "csi_beacon_30s.bin"

MAC = "08:bf:b8:95:80:04"
# A second transmitter, for the interleaved captures below.
MAC_B = "60:38:e0:bb:ee:02"


# ---------------------------------------------------------------------- #
#  Synthetic record builder                                               #
# ---------------------------------------------------------------------- #


def _tlv(tag: int, value: bytes) -> bytes:
    return bytes([tag]) + struct.pack("<H", len(value)) + value


def _csi_bytes(values: np.ndarray) -> bytes:
    """Encode as 14-bit two's complement in u16 LE, as the hardware does."""
    return (np.asarray(values).astype(np.int32) & 0x3FFF).astype("<u2").tobytes()


def record(
    *,
    group: int,
    idx: int,
    last: bool,
    tpi: int,
    rpi: int,
    csi: np.ndarray,
    bw_code: int = 2,
    ts: int = 1000,
    rssi: int = 200,
    mac: str = MAC,
) -> bytes:
    seq = (group << 16) | ((0x8000 if last else 0) | idx)
    body = b"".join([
        _tlv(TAG_VERSION, bytes([13])),
        _tlv(TAG_TIMESTAMP, struct.pack("<Q", ts)),
        _tlv(TAG_RSSI, bytes([rssi])),
        _tlv(TAG_BANDWIDTH, bytes([bw_code])),
        _tlv(TAG_SOURCE_MAC, bytes(int(x, 16) for x in mac.split(":"))),
        _tlv(TAG_CSI_REAL, _csi_bytes(np.real(csi))),
        _tlv(TAG_CSI_IMAG, _csi_bytes(np.imag(csi))),
        _tlv(TAG_TPI, bytes([tpi])),
        _tlv(TAG_RPI, bytes([rpi])),
        _tlv(TAG_SEQUENCE, struct.pack("<I", seq)),
    ])
    return bytes([MAGIC]) + struct.pack("<H", len(body)) + body


def group_records(
    group: int, cells: dict[tuple[int, int], np.ndarray], **kw
) -> bytes:
    """One group; ``cells`` maps (tpi, rpi) -> csi. Last record gets bit 15."""
    items = sorted(cells.items(), key=lambda kv: 2 * kv[0][1] + kv[0][0])
    return b"".join(
        record(group=group, idx=i, last=(i == len(items) - 1),
               tpi=tpi, rpi=rpi, csi=csi, **kw)
        for i, ((tpi, rpi), csi) in enumerate(items)
    )


def band(n: int = 256, seed: int = 0) -> np.ndarray:
    """A synthetic band with realistic structural nulls (guard, DC, pilots)."""
    rng = np.random.default_rng(seed)
    z = (rng.integers(-2000, 2000, n) + 1j * rng.integers(-2000, 2000, n)).astype(complex)
    k = np.fft.fftfreq(n, 1 / n).astype(int)  # raw FFT bin -> signed subcarrier
    z[np.abs(k) >= 123] = 0                   # guard
    z[np.abs(k) <= 1] = 0                     # DC null
    z[np.isin(np.abs(k), [11, 39, 75, 103])] = 0  # VHT80 pilots
    return z


def write(tmp_path: Path, blob: bytes, name: str = "cap.bin") -> Path:
    target = tmp_path / name
    target.write_bytes(blob)
    return target


def frame_groups(
    times_ms: list[int] | np.ndarray, macs: list[str] | None = None, *, two_stream: bool = True,
) -> list[bytes]:
    """One closed group per frame, at *times_ms* (the board's millisecond clock).

    Each frame carries fresh ``band`` draws -- two transmit chains, so a CSI ratio, unless
    *two_stream* is False. Returned per frame so a test can write a prefix and append the rest,
    the way a live capture grows.
    """
    macs = macs or [MAC] * len(times_ms)
    cells = (0, 1) if two_stream else (0,)
    return [
        group_records(g + 1, {(tpi, RPI_PLANE): band(seed=2 * g + tpi) for tpi in cells},
                      ts=1000 + int(t), mac=m)
        for g, (t, m) in enumerate(zip(times_ms, macs))
    ]


def board_like_times_ms(pairs: int = 550) -> np.ndarray:
    """Frame times shaped like a board capture's: bursts of two, 1 ms apart, every 400 ms.

    A lone frame at 0 and then *pairs* bursts, 1101 frames over 220 s by default. The timing is
    bimodal, so the median interval sits between the modes at 200 ms (5 Hz): a tile one column per
    frame leaves columns between bursts empty for the gap fill, and a 1 s slice can be all burst.
    """
    first = 400 * np.arange(1, pairs + 1)
    return np.concatenate([[0], np.column_stack([first, first + 1]).ravel()])


def board_like_capture(path: Path, pairs: int = 550) -> Path:
    """A synthetic capture at ``board_like_times_ms``, alternating between two transmitters."""
    times = board_like_times_ms(pairs)
    macs = [MAC if i % 2 == 0 else MAC_B for i in range(len(times))]
    path.write_bytes(b"".join(frame_groups(times, macs)))
    return path


# ---------------------------------------------------------------------- #
#  1. Detection                                                           #
# ---------------------------------------------------------------------- #


def test_detects_an_mtk_capture(tmp_path: Path) -> None:
    assert can_read(write(tmp_path, group_records(1, {(0, 0): band()})))


def test_rejects_a_file_without_the_magic(tmp_path: Path) -> None:
    assert not can_read(write(tmp_path, b"\x00" * 64))
    assert not can_read(write(tmp_path, b""))


# ---------------------------------------------------------------------- #
#  2. Grouping is driven by tag 18, not the clock                         #
# ---------------------------------------------------------------------- #


def test_a_group_spanning_a_millisecond_boundary_stays_one_frame(tmp_path: Path) -> None:
    """The real captures tick mid-group; timestamps must not split a frame."""
    blob = b"".join([
        record(group=1, idx=0, last=False, tpi=0, rpi=0, csi=band(), ts=6746499),
        record(group=1, idx=1, last=False, tpi=1, rpi=0, csi=band(seed=1), ts=6746499),
        record(group=1, idx=2, last=False, tpi=0, rpi=1, csi=band(seed=2), ts=6746499),
        record(group=1, idx=3, last=True, tpi=1, rpi=1, csi=band(seed=3), ts=6746500),
    ])
    idx = MTKIndex(write(tmp_path, blob))
    assert idx.count == 1
    assert idx.num_rx_arr.tolist() == [2]


def test_records_sharing_a_timestamp_across_groups_stay_separate(tmp_path: Path) -> None:
    """Two groups at the same millisecond are two frames, not one."""
    blob = b"".join([
        group_records(1, {(0, 0): band(), (1, 0): band(seed=1)}, ts=500),
        group_records(2, {(0, 0): band(seed=2), (1, 0): band(seed=3)}, ts=500),
    ])
    idx = MTKIndex(write(tmp_path, blob))
    assert idx.count == 2
    assert idx.times.tolist() == [0.0, 0.0]


def test_an_unclosed_group_is_withheld(tmp_path: Path) -> None:
    """No bit-15 record yet: the group is still arriving."""
    blob = group_records(1, {(0, 0): band(), (1, 0): band(seed=1)})
    blob += record(group=2, idx=0, last=False, tpi=0, rpi=0, csi=band(seed=2))
    idx = MTKIndex(write(tmp_path, blob))
    assert idx.count == 1


def test_extend_picks_up_a_group_once_it_closes(tmp_path: Path) -> None:
    path = write(tmp_path, group_records(1, {(0, 0): band(), (1, 0): band(seed=1)}))
    idx = MTKIndex(path)
    assert idx.count == 1

    with path.open("ab") as fh:  # a partial group adds nothing
        fh.write(record(group=2, idx=0, last=False, tpi=0, rpi=0, csi=band(seed=2)))
    assert idx.extend() == 0 and idx.count == 1

    with path.open("ab") as fh:  # closing it yields the frame
        fh.write(record(group=2, idx=1, last=True, tpi=1, rpi=0, csi=band(seed=3)))
    assert idx.extend() == 1 and idx.count == 2


def test_a_truncated_record_is_not_indexed(tmp_path: Path) -> None:
    blob = group_records(1, {(0, 0): band(), (1, 0): band(seed=1)})
    idx = MTKIndex(write(tmp_path, blob + record(
        group=2, idx=0, last=True, tpi=0, rpi=0, csi=band(seed=2))[:40]))
    assert idx.count == 1


# ---------------------------------------------------------------------- #
#  3. Cell layout                                                         #
# ---------------------------------------------------------------------- #


def test_tpi_fills_the_rx_slots_and_rpi_selects_the_plane(tmp_path: Path) -> None:
    """Only plane RPI_PLANE is read; tpi ascending becomes rx0, rx1."""
    other = 1 - RPI_PLANE
    blob = group_records(1, {
        (0, RPI_PLANE): band(seed=1),
        (1, RPI_PLANE): band(seed=2),
        (0, other): band(seed=3),
        (1, other): band(seed=4),
    })
    path = write(tmp_path, blob)
    idx = MTKIndex(path)
    assert idx.num_rx_arr.tolist() == [2] and idx.num_tx_arr.tolist() == [1]

    amp, _, _, _ = decode_frames(path, idx, np.array([0]))
    solo = MTKIndex(write(tmp_path, group_records(
        2, {(0, RPI_PLANE): band(seed=1)}), "solo.bin"))
    solo_amp, _, _, _ = decode_frames(tmp_path / "solo.bin", solo, np.array([0]))
    np.testing.assert_allclose(amp, solo_amp, equal_nan=True)


def test_a_single_stream_group_has_no_ratio(tmp_path: Path) -> None:
    idx = MTKIndex(write(tmp_path, group_records(1, {(0, RPI_PLANE): band()})))
    assert idx.num_rx_arr.tolist() == [1]
    _, _, ratio_amp, ratio_phase = decode_frames(
        tmp_path / "cap.bin", idx, np.array([0]))
    assert np.isnan(ratio_amp).all() and np.isnan(ratio_phase).all()


# ---------------------------------------------------------------------- #
#  4. Sample decoding                                                     #
# ---------------------------------------------------------------------- #


def test_samples_are_sign_extended_from_14_bits(tmp_path: Path) -> None:
    """0x2000 is negative in 14-bit; read as int16 it would be +8192."""
    n = 256
    z = np.zeros(n, dtype=complex)
    k = np.fft.fftfreq(n, 1 / n).astype(int)
    live = np.flatnonzero(np.abs(k) == 5)[0]
    z[live] = -8192 + 0j  # 0x2000 once masked to 14 bits

    path = write(tmp_path, group_records(1, {(0, RPI_PLANE): z}))
    idx = MTKIndex(path)
    amp, phase, _, _ = decode_frames(path, idx, np.array([0]), interpolate=False)
    col = n // 2 + int(k[live])  # fftshift moves bin k to centre+k
    assert amp[0, col] == pytest.approx(20 * np.log10(8192), abs=1e-3)
    assert phase[0, col] == pytest.approx(np.pi, abs=1e-5)


def test_subcarriers_are_fftshifted_to_centre_dc(tmp_path: Path) -> None:
    """MTK arrives in raw FFT bin order (DC first); the decoder centres DC."""
    n = 256
    z = np.ones(n, dtype=complex) * 100
    k = np.fft.fftfreq(n, 1 / n).astype(int)
    z[k == 40] = 3000  # a marker at a known signed subcarrier

    path = write(tmp_path, group_records(1, {(0, RPI_PLANE): z}))
    amp, _, _, _ = decode_frames(
        path, MTKIndex(path), np.array([0]), interpolate=False)
    assert int(np.nanargmax(amp[0])) == n // 2 + 40


def test_the_ratio_divides_along_the_tpi_axis(tmp_path: Path) -> None:
    """rx1/rx0 must be tpi1/tpi0 — the axis that cancels receiver offsets."""
    base = band(seed=7)
    scaled = base * 2  # exactly +6.02 dB, zero phase shift
    path = write(tmp_path, group_records(
        1, {(0, RPI_PLANE): base, (1, RPI_PLANE): scaled}))
    _, _, ratio_amp, ratio_phase = decode_frames(
        path, MTKIndex(path), np.array([0]), interpolate=False)
    live = np.isfinite(ratio_amp[0])
    np.testing.assert_allclose(ratio_amp[0][live], 20 * np.log10(2), atol=1e-4)
    np.testing.assert_allclose(ratio_phase[0][live], 0.0, atol=1e-5)


# ---------------------------------------------------------------------- #
#  5. Nulls                                                               #
# ---------------------------------------------------------------------- #


def test_pilots_are_interpolated_and_the_guard_band_is_not(tmp_path: Path) -> None:
    """Structural nulls are found in the data; no rate table exists."""
    path = write(tmp_path, b"".join(
        group_records(g, {(0, RPI_PLANE): band(seed=g)}) for g in (1, 2, 3)))
    idx = MTKIndex(path)
    amp, _, _, _ = decode_frames(path, idx, np.arange(3))

    n = 256
    col = lambda kk: n // 2 + kk  # noqa: E731
    for pilot in (11, 39, 75, 103):
        assert np.isfinite(amp[:, col(pilot)]).all(), f"pilot {pilot} left null"
    assert np.isfinite(amp[:, col(0)]).all(), "DC null not interpolated"
    for guard in (123, 127, -123, -128):
        assert np.isnan(amp[:, col(guard)]).all(), f"guard {guard} was filled"


def test_a_long_interior_null_is_not_spanned(tmp_path: Path) -> None:
    """A wide dead region is not guessed across; the guard runs only prove the
    edge condition, so this is what MAX_NULL_RUN actually guards."""
    n = 256
    k = np.fft.fftfreq(n, 1 / n).astype(int)
    wide, short = np.isin(k, np.arange(50, 59)), np.isin(k, np.arange(-62, -59))

    def notched(seed: int) -> np.ndarray:
        z = band(n, seed=seed)
        z[wide] = 0
        z[short] = 0  # exactly MAX_NULL_RUN long
        return z

    path = write(tmp_path, b"".join(
        group_records(g, {(0, RPI_PLANE): notched(g)}) for g in (1, 2, 3)))
    amp, _, _, _ = decode_frames(path, MTKIndex(path), np.arange(3))

    assert np.isnan(amp[:, n // 2 + 50: n // 2 + 59]).all(), "9-bin gap invented"
    assert np.isfinite(amp[:, n // 2 - 62: n // 2 - 59]).all(), "3-bin gap left null"


def test_interpolation_can_be_turned_off(tmp_path: Path) -> None:
    path = write(tmp_path, group_records(1, {(0, RPI_PLANE): band()}))
    idx = MTKIndex(path)
    raw, _, _, _ = decode_frames(path, idx, np.array([0]), interpolate=False)
    assert np.isneginf(raw[0, 256 // 2 + 11])  # db(0) at an untouched pilot


# ---------------------------------------------------------------------- #
#  6. Mixed bandwidth                                                     #
# ---------------------------------------------------------------------- #


def test_narrow_frames_are_centred_and_nan_padded(tmp_path: Path) -> None:
    """Both bandwidths centre on DC, so centring is the honest placement."""
    wide = band(256, seed=1)
    narrow = np.ones(64, dtype=complex) * 500
    path = write(tmp_path, b"".join([
        group_records(1, {(0, RPI_PLANE): wide}, bw_code=2),
        group_records(2, {(0, RPI_PLANE): narrow}, bw_code=0),
    ]))
    idx = MTKIndex(path)
    assert idx.num_subcarriers == 256
    assert idx.channel_widths == ["80", "20"]

    amp, _, _, _ = decode_frames(path, idx, np.arange(2), interpolate=False)
    assert amp.shape == (2, 256)
    lo = (256 - 64) // 2
    assert np.isnan(amp[1, :lo]).all() and np.isnan(amp[1, lo + 64:]).all()
    assert np.isfinite(amp[1, lo:lo + 64]).all()


# ---------------------------------------------------------------------- #
#  7. Filters                                                             #
# ---------------------------------------------------------------------- #


def test_filter_mask_selects_by_mimo_and_mac(tmp_path: Path) -> None:
    other = "60:38:e0:bb:ee:02"
    path = write(tmp_path, b"".join([
        group_records(1, {(0, RPI_PLANE): band(), (1, RPI_PLANE): band(seed=1)}),
        group_records(2, {(0, RPI_PLANE): band(seed=2)}),
        group_records(3, {(0, RPI_PLANE): band(seed=3)}, mac=other),
    ]))
    idx = MTKIndex(path)
    assert idx.filter_mask(mimo=(2, 1)).tolist() == [True, False, False]
    assert idx.filter_mask(source_mac=other).tolist() == [False, False, True]
    assert idx.filter_mask().all()


# ---------------------------------------------------------------------- #
#  8. Real captures                                                       #
# ---------------------------------------------------------------------- #


@pytest.mark.skipif(not PING.is_file(), reason="MTK ping capture not present")
def test_the_ping_capture_indexes_as_expected() -> None:
    idx = MTKIndex(PING)
    assert idx.count == 38
    assert idx._scan_end == PING.stat().st_size  # every byte accounted for
    assert idx.num_subcarriers == 256 and idx.bandwidth == "80"
    assert idx.stride is None  # record length varies with bandwidth
    modes = [f"{rx}x{tx}" for rx, tx in zip(idx.num_rx_arr, idx.num_tx_arr)]
    labels = dict(zip(*np.unique(modes, return_counts=True)))
    assert labels == {"2x1": 36, "1x1": 2}
    assert set(idx.source_macs) == {MAC}
    assert idx.times[0] == 0.0 and idx.times[-1] == pytest.approx(28.039)


@pytest.mark.skipif(not PING.is_file(), reason="MTK ping capture not present")
def test_the_tpi_ratio_is_temporally_coherent() -> None:
    """The property the tpi mapping exists for: rpi scores ~0.68 here."""
    idx = MTKIndex(PING)
    ids = np.flatnonzero(idx.filter_mask(mimo=(2, 1)))
    _, _, _, ratio_phase = decode_frames(PING, idx, ids)
    live = np.isfinite(ratio_phase).all(axis=0)
    coherence = np.abs(np.exp(1j * ratio_phase[:, live]).mean(axis=0)).mean()
    step = np.angle(np.exp(1j * np.diff(ratio_phase[:, live], axis=0)))
    assert coherence > 0.9
    assert np.median(np.abs(step)) < 0.2
    assert np.mean(np.abs(step) > np.pi / 2) < 0.01


@pytest.mark.skipif(not BEACON.is_file(), reason="MTK beacon capture not present")
def test_the_beacon_capture_is_a_single_frame() -> None:
    idx = MTKIndex(BEACON)
    assert idx.count == 1
    assert idx.num_subcarriers == 128 and idx.bandwidth == "40"
    assert idx.num_rx_arr.tolist() == [1]


@pytest.mark.skipif(not PING.is_file(), reason="MTK ping capture not present")
def test_incremental_extension_matches_a_full_scan(tmp_path: Path) -> None:
    blob = PING.read_bytes()
    path = write(tmp_path, blob[:100_000], "grow.bin")
    incremental = MTKIndex(path)
    partial = incremental.count
    with path.open("ab") as fh:
        fh.write(blob[100_000:])
    added = incremental.extend()
    full = MTKIndex(path)

    assert partial + added == full.count == incremental.count
    for field in ("offsets", "times", "csi_lengths", "num_rx_arr", "rssi_1"):
        np.testing.assert_array_equal(
            getattr(incremental, field), getattr(full, field))
    assert incremental.source_macs == full.source_macs
    ids = np.arange(full.count)
    for a, b in zip(decode_frames(path, incremental, ids),
                    decode_frames(path, full, ids)):
        np.testing.assert_array_equal(a, b)


@pytest.mark.skipif(not PING.is_file(), reason="MTK ping capture not present")
def test_decoding_a_subset_matches_decoding_everything() -> None:
    idx = MTKIndex(PING)
    every = decode_frames(PING, idx, np.arange(idx.count))
    picks = np.array([3, 11, 12, 30])
    subset = decode_frames(PING, idx, picks)
    for whole, part in zip(every, subset):
        np.testing.assert_array_equal(whole[picks], part)


def test_an_empty_file_indexes_to_nothing(tmp_path: Path) -> None:
    idx = MTKIndex(write(tmp_path, b""))
    assert idx.count == 0 and idx.num_subcarriers == 0
    for arr in decode_frames(tmp_path / "cap.bin", idx, np.array([], dtype=np.int64)):
        assert arr.shape == (0, 0)


# ---------------------------------------------------------------------- #
#  9. get_index reads the bytes, not the extension                       #
# ---------------------------------------------------------------------- #


def test_get_index_reads_the_bytes_not_the_extension(tmp_path: Path) -> None:
    from backend.tiles import get_index, reset_tile_caches

    reset_tile_caches()
    mtk_path = write(tmp_path, group_records(1, {(0, RPI_PLANE): band()}), "x.csi")
    assert isinstance(get_index(mtk_path), MTKIndex), "extension must not decide"
    with pytest.raises(ValueError, match="not a MediaTek capture"):
        get_index(write(tmp_path, b"\x00" * 64, "other.bin"))
    reset_tile_caches()


def test_tiles_decode_frames_is_the_mtk_decoder(tmp_path: Path) -> None:
    from backend.tiles import decode_frames as dispatched

    path = write(tmp_path, group_records(
        1, {(0, RPI_PLANE): band(seed=1), (1, RPI_PLANE): band(seed=2)}))
    idx = MTKIndex(path)
    ids = np.array([0])
    for routed, direct in zip(dispatched(path, idx, ids), decode_frames(path, idx, ids)):
        np.testing.assert_array_equal(routed, direct)


@pytest.mark.skipif(not PING.is_file(), reason="MTK ping capture not present")
def test_the_api_serves_an_mtk_capture() -> None:
    from fastapi.testclient import TestClient

    from backend.app import app
    from backend.tiles import reset_tile_caches

    reset_tile_caches()
    client = TestClient(app)

    listed = {c["filename"] for c in client.get("/api/captures").json()}
    assert PING.name in listed, "MTK captures must appear in the picker"

    meta = client.get("/api/meta", params={"path": str(PING)}).json()
    assert meta["chipset"] == "MediaTek"
    assert (meta["total_frames"], meta["num_subcarriers"]) == (38, 256)

    assert client.get("/api/filters", params={"path": str(PING)}).json() == {
        "mimo_modes": ["1x1", "2x1"],
        "source_macs": [MAC],
        "dominant_mac": MAC,
    }

    body = client.get("/api/tile", params={
        "path": str(PING), "metric": "csi_ratio_phase", "width": 120,
        "t0": meta["t_min"], "t1": meta["t_max"],
        "mimo": "2x1", "source_mac": MAC,
    })
    assert body.status_code == 200
    grid = np.frombuffer(body.content, dtype="<f4").reshape(256, -1)
    # Only the guard band and empty time columns may be blank.
    blank_rows = (~np.isfinite(grid)).all(axis=1).sum()
    blank_cols = (~np.isfinite(grid)).all(axis=0).sum()
    total = (~np.isfinite(grid)).sum()
    assert blank_rows == 11
    assert total == blank_rows * grid.shape[1] + blank_cols * grid.shape[0] \
        - blank_rows * blank_cols, "NaN outside the guard band and time gaps"
    reset_tile_caches()


# ---------------------------------------------------------------------- #
#  10. Cyclic shift                                                       #
# ---------------------------------------------------------------------- #


def _slope(ratio_phase: np.ndarray) -> float:
    """Median per-subcarrier phase step, the quantity the estimator votes on."""
    steps = np.angle(np.exp(1j * np.diff(ratio_phase.astype(float), axis=1)))
    return float(np.nanmedian(np.nanmedian(steps, axis=1)))


def ramped(z: np.ndarray, slope: float) -> np.ndarray:
    """*z* with a linear phase ramp of *slope* rad per subcarrier about DC.

    ``band`` is in raw FFT bin order, and ``fftfreq`` gives each bin its
    signed distance from DC there — the same axis ``decode_frames`` corrects
    along once it has fftshifted. Rounding keeps the result representable in
    the 14 bits the hardware uses.
    """
    k = np.fft.fftfreq(len(z), 1 / len(z))
    out = z * np.exp(1j * slope * k)
    return np.round(out.real) + 1j * np.round(out.imag)


def _ramped_capture(
    tmp_path: Path, slopes, n_bins: int = 256, seed: int = 3, **kw
) -> Path:
    """One group per entry in *slopes*, tpi1 being tpi0 under that ramp."""
    blob = b"".join(
        group_records(
            g,
            {(0, RPI_PLANE): band(n_bins, seed=seed + g),
             (1, RPI_PLANE): ramped(band(n_bins, seed=seed + g), sl)},
            ts=1000 + 50 * g,
            **kw,
        )
        for g, sl in enumerate(slopes)
    )
    return write(tmp_path, blob)


def test_a_constant_ramp_is_measured_and_removed(tmp_path: Path) -> None:
    path = _ramped_capture(tmp_path, [0.7793] * 12)
    idx = MTKIndex(path)
    assert idx.csd_slope() == pytest.approx(0.7793, abs=0.01)

    ids = np.arange(idx.count)
    assert _slope(decode_frames(path, idx, ids, deslope=False)[3]) == pytest.approx(
        0.7793, abs=0.01
    )
    assert abs(_slope(decode_frames(path, idx, ids)[3])) < 0.01


def test_deslope_touches_the_ratio_phase_and_nothing_else(tmp_path: Path) -> None:
    """Only one of the four arrays moves.

    ``amplitude`` and ``phase`` read rx0, which the correction never reaches.
    ``ratio_amp`` is reached but not moved: a unit-magnitude rotation cannot
    change a magnitude, up to ``exp`` not being exactly unit-modulus in
    binary — the residual measures a few 1e-15 dB.
    """
    path = _ramped_capture(tmp_path, [0.7793] * 12)
    idx = MTKIndex(path)
    ids = np.arange(idx.count)
    off = decode_frames(path, idx, ids, deslope=False)
    on = decode_frames(path, idx, ids)

    for name, a, b in zip(("amplitude", "phase"), off, on):
        np.testing.assert_array_equal(
            np.nan_to_num(a, nan=-999.0), np.nan_to_num(b, nan=-999.0),
            err_msg=f"{name} must not move",
        )
    np.testing.assert_allclose(
        np.nan_to_num(off[2], nan=-999.0), np.nan_to_num(on[2], nan=-999.0),
        atol=1e-12, err_msg="ratio_amp must not move beyond floating point",
    )
    assert not np.allclose(off[3], on[3], equal_nan=True)


def test_a_capture_without_a_ramp_is_left_alone(tmp_path: Path) -> None:
    """A transmitter with one chain applies no cyclic shift; invent none."""
    path = _ramped_capture(tmp_path, [0.0] * 12)
    idx = MTKIndex(path)
    assert idx.csd_slope() is None

    ids = np.arange(idx.count)
    np.testing.assert_array_equal(
        np.nan_to_num(decode_frames(path, idx, ids, deslope=False)[3], nan=-999.0),
        np.nan_to_num(decode_frames(path, idx, ids)[3], nan=-999.0),
    )


def test_frames_disagreeing_on_the_sign_are_refused(tmp_path: Path) -> None:
    """A ramp deep enough to pass the floor, but only 7 of 12 frames agree.

    The magnitude gate alone would accept this; a real cyclic shift is
    deterministic, so a split this wide means the quantity is not one.
    """
    path = _ramped_capture(tmp_path, [0.7793] * 7 + [-0.7793] * 5)
    idx = MTKIndex(path)
    assert _slope(decode_frames(path, idx, np.arange(12), deslope=False)[3]) > 0.5
    assert idx.csd_slope() is None


def test_too_few_two_stream_frames_to_vote(tmp_path: Path) -> None:
    path = _ramped_capture(tmp_path, [0.7793] * (CSD_MIN_FRAMES - 1))
    assert MTKIndex(path).csd_slope() is None


def test_both_bandwidths_are_corrected_about_their_own_dc(tmp_path: Path) -> None:
    """A 20 MHz frame sits centred in a 256-wide row; the ramp is about DC.

    802.11 spaces subcarriers 312.5 kHz apart at 20 and 80 MHz alike, so one
    cyclic shift is the same rad/subcarrier in both, and both bands are
    centred on DC. Anchoring the correction at each band's own centre is
    what keeps the narrow frame from being corrected about the wide frame's
    edge. No capture on hand mixes bandwidths among two-stream frames, so
    this case exists only here.
    """
    wide = b"".join(
        group_records(
            g,
            {(0, RPI_PLANE): band(256, seed=g),
             (1, RPI_PLANE): ramped(band(256, seed=g), 0.7793)},
            ts=1000 + 50 * g,
        )
        for g in range(12)
    )
    narrow = group_records(
        99,
        {(0, RPI_PLANE): band(64, seed=99),
         (1, RPI_PLANE): ramped(band(64, seed=99), 0.7793)},
        bw_code=0,
        ts=2000,
    )
    path = write(tmp_path, wide + narrow)
    idx = MTKIndex(path)
    assert idx.num_subcarriers == 256
    assert idx.channel_widths[-1] == "20"

    ratio_phase = decode_frames(path, idx, np.array([idx.count - 1]))[3]
    live = np.isfinite(ratio_phase[0])
    assert live.sum() > 30, "the narrow frame should decode"
    assert abs(_slope(ratio_phase)) < 0.01

    # Centred, not left-aligned: the live span straddles the row's midpoint.
    span = np.flatnonzero(live)
    assert span.min() < 128 < span.max()


def test_the_estimate_is_anchored_to_the_file_not_the_batch(tmp_path: Path) -> None:
    """Decoding a slice must give that slice the same numbers as the whole.

    The reason ``ratio.Reference`` exists, applied to the ramp: an estimate
    rebuilt per view would let panning change the picture.
    """
    path = _ramped_capture(tmp_path, [0.7793] * 12)
    idx = MTKIndex(path)
    whole = decode_frames(path, idx, np.arange(12))[3]
    part = decode_frames(path, idx, np.arange(4, 8))[3]
    np.testing.assert_allclose(part, whole[4:8], equal_nan=True)


def test_extend_keeps_the_measurement(tmp_path: Path) -> None:
    """A cyclic shift belongs to the transmitter, not to how much has arrived."""
    blob = _ramped_capture(tmp_path, [0.7793] * 12).read_bytes()
    path = write(tmp_path, blob, name="growing.bin")
    idx = MTKIndex(path)
    first = idx.csd_slope()
    assert first is not None

    with path.open("ab") as fh:
        fh.write(blob)
    idx.extend()
    assert idx.count == 24
    assert idx.csd_slope() == first


@pytest.mark.skipif(not PING.is_file(), reason="MTK ping capture not present")
def test_the_ping_capture_carries_the_standard_cyclic_shift() -> None:
    """~400 ns is what 802.11 specifies for a second stream."""
    idx = MTKIndex(PING)
    slope = idx.csd_slope()
    assert slope is not None
    delay_ns = slope / (2 * np.pi * 312_500) * 1e9
    assert delay_ns == pytest.approx(400, abs=10)

    ids = np.flatnonzero(idx.filter_mask(mimo=(2, 1)))
    raw = decode_frames(PING, idx, ids, deslope=False)[3]
    fixed = decode_frames(PING, idx, ids)[3]
    assert _slope(raw) == pytest.approx(slope, abs=0.01)
    assert abs(_slope(fixed)) < 0.01

    # 30 wraps across the band leave the raw phase indistinguishable from
    # uniform; removing them is what makes a subcarrier-axis mean mean anything.
    live = np.isfinite(raw)
    assert abs(np.mean(np.exp(1j * raw[live]))) < 0.05
    assert abs(np.mean(np.exp(1j * fixed[live]))) > 0.3



# ---------------------------------------------------------------------- #
#  8. Vectorised scan                                                     #
# ---------------------------------------------------------------------- #


def _slow_index(path: Path, monkeypatch) -> MTKIndex:
    """An index built with the vectorised scan disabled."""
    monkeypatch.setattr(MTKIndex, "_build_fast", lambda self, *a, **k: None)
    return MTKIndex(path)


_INDEX_FIELDS = (
    "offsets",
    "_stamps",
    "rssi_1",
    "csi_lengths",
    "_bins",
    "num_rx_arr",
    "num_tx_arr",
    "_real_off",
    "_imag_off",
    "times",
    "source_macs",
    "channel_widths",
    "count",
    "num_subcarriers",
    "num_rx",
    "num_tx",
    "bandwidth",
)


def assert_same_index(fast: MTKIndex, slow: MTKIndex) -> None:
    for field in _INDEX_FIELDS:
        a, b = getattr(fast, field), getattr(slow, field)
        if isinstance(a, np.ndarray):
            assert a.shape == b.shape, field
            assert np.array_equal(a, b), field
        else:
            assert a == b, field


def test_the_vectorised_scan_matches_the_record_walk(tmp_path, monkeypatch) -> None:
    """The whole point: same index, whichever path built it."""
    blob = b"".join(
        group_records(
            g,
            {(t, r): band(seed=g * 4 + 2 * r + t) for r in range(2) for t in range(2)},
            ts=1000 + 50 * g,
        )
        for g in range(12)
    )
    cap = write(tmp_path, blob)
    fast = MTKIndex(cap)
    assert fast.count == 12
    assert_same_index(fast, _slow_index(cap, monkeypatch))


def test_interleaved_bandwidths_scan_the_same(tmp_path, monkeypatch) -> None:
    """An 80 MHz capture still receives the odd 20 MHz frame, mid-file."""
    blob = b""
    for g in range(9):
        if g in (3, 4):  # a short burst of narrow single-record groups
            blob += group_records(g, {(0, 0): band(64, seed=g)}, bw_code=0, ts=1000 + 50 * g)
        else:
            blob += group_records(
                g,
                {(t, r): band(seed=g * 4 + 2 * r + t) for r in range(2) for t in range(2)},
                ts=1000 + 50 * g,
            )
    cap = write(tmp_path, blob)
    fast = MTKIndex(cap)
    assert fast.count == 9
    assert set(fast.channel_widths) == {"80", "20"}
    assert_same_index(fast, _slow_index(cap, monkeypatch))


def test_the_vectorised_scan_stops_at_a_truncated_record(tmp_path, monkeypatch) -> None:
    blob = b"".join(
        group_records(g, {(0, 0): band(seed=g), (1, 0): band(seed=g + 50)},
                      ts=1000 + 50 * g)
        for g in range(4)
    )
    cap = write(tmp_path, blob[:-40])  # cut mid-record
    fast = MTKIndex(cap)
    assert fast.count == 3
    assert_same_index(fast, _slow_index(cap, monkeypatch))


def test_the_vectorised_scan_refuses_a_desynchronised_file(tmp_path) -> None:
    """A record not starting on MAGIC ends the scan, as the walk does."""
    good = group_records(0, {(0, 0): band(seed=1), (1, 0): band(seed=2)})
    blob = good + b"\x00" * 64 + good
    idx = MTKIndex(write(tmp_path, blob))
    assert idx.count == 1


def test_a_class_missing_a_tag_falls_back_to_the_walk(tmp_path) -> None:
    """No tag, no vectorised layout — and no silently wrong index either."""
    body = b"".join([
        _tlv(TAG_VERSION, bytes([13])),
        _tlv(TAG_TIMESTAMP, struct.pack("<Q", 1000)),
        _tlv(TAG_SEQUENCE, struct.pack("<I", 0x8000)),
    ])
    blob = bytes([MAGIC]) + struct.pack("<H", len(body)) + body
    cap = write(tmp_path, blob)
    mm = np.memmap(cap, dtype=np.uint8, mode="r")
    idx = MTKIndex.__new__(MTKIndex)
    idx.path = cap
    assert idx._build_fast(mm, 0, mm.size, existing=None) is None


def test_extend_through_the_vectorised_scan_matches_a_full_scan(tmp_path) -> None:
    """A file that grew in pieces indexes like one that arrived whole."""
    blobs = [
        group_records(
            g,
            {(t, r): band(seed=g * 4 + 2 * r + t) for r in range(2) for t in range(2)},
            ts=1000 + 50 * g,
        )
        for g in range(10)
    ]
    whole = b"".join(blobs)
    cap = tmp_path / "grow.bin"

    cap.write_bytes(whole[:700])  # starts mid-record
    live = MTKIndex(cap)
    for cut in (1800, 3100, 5000, len(whole)):
        cap.write_bytes(whole[:cut])
        live.extend()

    assert live.count == 10
    assert_same_index(live, MTKIndex(cap))


def test_consecutive_groups_reusing_an_id_stay_separate(tmp_path, monkeypatch) -> None:
    """Bit 15 ends a group even when the next one carries the same id.

    Tag 18's group id is only 16 bits, so it wraps roughly hourly; two
    neighbouring groups sharing an id is rare but not impossible, and merging
    them would splice two measurements into one frame.
    """
    blob = (
        group_records(7, {(0, 0): band(seed=1), (1, 0): band(seed=2)}, ts=1000)
        + group_records(7, {(0, 0): band(seed=3), (1, 0): band(seed=4)}, ts=1050)
    )
    cap = write(tmp_path, blob)
    fast = MTKIndex(cap)
    assert fast.count == 2
    assert list(fast._stamps) == [1000, 1050]
    assert_same_index(fast, _slow_index(cap, monkeypatch))


def test_same_sized_records_with_different_layouts_fall_back(tmp_path) -> None:
    """One record's tag offsets only stand in for a class if they really hold.

    Two records can share a length and still place their tags differently.
    Reading the second through the first's offsets would mislabel every field,
    so the layout is verified across the class before it is trusted.
    """
    csi = band(seed=1)
    common = [
        _tlv(TAG_VERSION, bytes([13])),
        _tlv(TAG_TIMESTAMP, struct.pack("<Q", 1000)),
        _tlv(TAG_RSSI, bytes([200])),
        _tlv(TAG_BANDWIDTH, bytes([2])),
        _tlv(TAG_SOURCE_MAC, bytes(int(x, 16) for x in MAC.split(":"))),
        _tlv(TAG_CSI_REAL, _csi_bytes(np.real(csi))),
        _tlv(TAG_CSI_IMAG, _csi_bytes(np.imag(csi))),
    ]
    tpi_t, rpi_t = _tlv(TAG_TPI, bytes([0])), _tlv(TAG_RPI, bytes([0]))

    def rec(tags: list[bytes], seq: int) -> bytes:
        body = b"".join(tags + [_tlv(TAG_SEQUENCE, struct.pack("<I", seq))])
        return bytes([MAGIC]) + struct.pack("<H", len(body)) + body

    # Identical length, tpi and rpi transposed.
    blob = rec(common + [tpi_t, rpi_t], 0x8000) + rec(common + [rpi_t, tpi_t], (1 << 16) | 0x8000)
    cap = write(tmp_path, blob)

    mm = np.memmap(cap, dtype=np.uint8, mode="r")
    probe = MTKIndex.__new__(MTKIndex)
    probe.path = cap
    assert probe._build_fast(mm, 0, mm.size, existing=None) is None

    assert MTKIndex(cap).count == 2  # the walk still indexes it


def test_a_payload_disagreeing_with_its_bandwidth_fills_no_slot(tmp_path, monkeypatch) -> None:
    """A 20 MHz payload under an 80 MHz code is not silently read as 80 MHz."""
    blob = group_records(0, {(0, 0): band(64, seed=1)}, bw_code=2, ts=1000)
    cap = write(tmp_path, blob)
    fast = MTKIndex(cap)
    assert fast.count == 1
    assert int(fast.num_rx_arr[0]) == 0
    assert int(fast.csi_lengths[0]) == 0
    assert_same_index(fast, _slow_index(cap, monkeypatch))


def test_the_scan_stops_at_a_bad_magic_mid_run(tmp_path, monkeypatch) -> None:
    """Predicting record starts is only sound if the prediction is checked.

    A stride is guessed from one record and then extrapolated, so a corrupt
    byte that leaves the length field intact would still land the next
    prediction on a plausible-looking boundary. Only the magic says otherwise.
    """
    good = group_records(0, {(0, 0): band(seed=1)}, ts=1000)
    corrupt = bytearray(group_records(1, {(0, 0): band(seed=2)}, ts=1050))
    corrupt[0] = MAGIC ^ 0x07  # same length, same layout, wrong magic

    cap = write(tmp_path, good + bytes(corrupt))
    fast = MTKIndex(cap)
    assert fast.count == 1
    assert int(fast._stamps[0]) == 1000
    assert_same_index(fast, _slow_index(cap, monkeypatch))


def test_rssi_is_read_as_a_signed_byte() -> None:
    """Tag 3 is dBm, so the byte is two's complement, not unsigned.

    Read unsigned the value lands near +210 instead of -46 -- a 256 dB offset
    that silently poisons any RSSI-scaled amplitude. The capture used here was
    taken while the board reported -48/-49 dBm on its own wifi link.
    """
    path = Path("captures/20260904_192623.bin")
    if not path.exists():
        pytest.skip("capture not available")
    index = MTKIndex(path)
    assert index.rssi_1.max() < 0
    assert -90 < index.rssi_1.mean() < -20


def test_the_rpi_plane_is_selectable_and_both_planes_carry_signal() -> None:
    """Plane 1 is a second receive path, not a copy of plane 0.

    Both index to the same frames and both ratio coherently; they differ in
    what the channel did on that path. Averaging them is what fails -- see
    RPI_PLANE -- so the parser selects rather than combines.
    """
    path = Path("captures/20260904_192623.bin")
    if not path.exists():
        pytest.skip("capture not available")
    a = MTKIndex(path, plane=0)
    b = MTKIndex(path, plane=1)
    assert a.count == b.count
    ids_a = np.flatnonzero(a.num_rx_arr >= 2)
    ids_b = np.flatnonzero(b.num_rx_arr >= 2)
    assert ids_a.size > 0 and ids_b.size > 0

    amp_a, _, _, _ = decode_frames(path, a, ids_a[:64])
    amp_b, _, _, _ = decode_frames(path, b, ids_b[:64])
    # Same order of magnitude, but genuinely different measurements.
    assert abs(np.nanmean(amp_a) - np.nanmean(amp_b)) < 6.0
    assert not np.allclose(np.nan_to_num(amp_a), np.nan_to_num(amp_b))


def test_an_unknown_rpi_plane_is_refused() -> None:
    with pytest.raises(ValueError):
        MTKIndex("captures/20260904_192623.bin", plane=2)


def test_the_dominant_peer_is_reported_and_filters_out_strays() -> None:
    """The CSI engine latches other transmitters; naming the AP lets us drop them."""
    path = Path("captures/20260904_192623.bin")
    if not path.exists():
        pytest.skip("capture not available")
    index = MTKIndex(path)
    peer = index.dominant_peer()
    assert peer is not None and peer.count(":") == 5
    mask = index.filter_mask(source_mac=peer)
    # Overwhelmingly the AP, but not quite everything.
    assert mask.mean() > 0.99
    assert mask.sum() <= index.count
