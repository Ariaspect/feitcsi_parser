"""The presence detector's input planes (``backend.tiles.PRESENCE_METRICS``)."""

from __future__ import annotations

from backend.tiles import PRESENCE_METRICS


def test_presence_reads_the_raw_ratio() -> None:
    """The detector sees what the NIC delivered, with no swap correction.

    Pinned because the choice is load-bearing rather than incidental, and it
    is not free: uncorrected, 1.2% of frame steps exceed pi outright, and a pi
    step is a broadband impulse with energy inside 0.1-0.6 Hz. Both planes
    move together -- a swap negates the phase and the dB amplitude, so a mixed
    pair would describe a ratio the radio never saw.
    """
    assert PRESENCE_METRICS == (
        "csi_ratio_amplitude",
        "csi_ratio_phase",
    )
