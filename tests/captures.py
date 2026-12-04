"""Where the tests find a real capture: the repository's ``captures/``, flat (``<stem>.bin``) or in day folders
(``<yyyymmdd>/<stem>.bin``, the dataset's layout; REPRODUCE.md step 4 links it there). Without it those tests skip."""

from __future__ import annotations

from pathlib import Path

CAPTURES = Path(__file__).resolve().parent.parent / "captures"


def capture(stem: str) -> Path:
    """The capture's ``.bin``: flat if it is there, else in its day folder (which may not exist either)."""
    flat = CAPTURES / f"{stem}.bin"
    return flat if flat.exists() else CAPTURES / stem[:8] / f"{stem}.bin"
