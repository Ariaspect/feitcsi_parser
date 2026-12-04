"""This machine's capture rig: the board's addresses, the wired interface towards it, the AP, the webcam.

Read from the environment, else from ``rig.env`` at the repository root (``RIG_ENV`` names another file); the
capture script (``scripts/capture_mtk_hourly.sh``) reads the same file the same way, so the web server and a capture
run by hand agree. Nothing here has a default: an unset or empty value turns its part off -- no ``BOARD`` and
``WIRED_IFACE``, no wired path; no ``WEBCAM_DEV``, no frames. ``rig.env.example`` lists every key.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def env_file() -> Path:
    """The rig file: ``$RIG_ENV``, else ``rig.env`` at the repository root."""
    return Path(os.environ.get("RIG_ENV") or REPO / "rig.env")


def read_file(path: Path | None = None) -> dict[str, str]:
    """``KEY=VALUE`` lines of the rig file (``#`` comments and blank lines skipped, one pair of quotes stripped)."""
    try:
        text = (path or env_file()).read_text()
    except OSError:
        return {}
    out: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key.isidentifier():
            out[key] = value
    return out


def get(name: str) -> str | None:
    """``name`` from the environment when it is set there (even empty), else from the rig file; empty is ``None``."""
    value = os.environ[name] if name in os.environ else read_file().get(name, "")
    return value.strip() or None
