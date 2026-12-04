"""Shared test fixtures across test modules."""

from __future__ import annotations

import os

# The suite is many small numpy problems, where OpenBLAS's thread pool costs more than it saves:
# the feature-bank tests (no longer in this tree) took 161 s with the default 12 threads and 105 s
# with one. Set before numpy is first imported (the imports below load it).
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
# The capture rig (board address, interfaces, webcam) is this machine's rig.env; the tests never read it, so no
# test can reach out to a real board. A test that needs a rig passes one, or points RIG_ENV at its own file.
os.environ["RIG_ENV"] = os.devnull
for _var in ("BOARD", "WIRED_IFACE", "WIFI_SSID", "BOARD_WIFI", "WEBCAM_DEV"):
    os.environ.pop(_var, None)

from pathlib import Path

import pytest

from tests.parts import PART_OF, PARTS


@pytest.fixture(scope="session")
def mtk_capture(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A synthetic MediaTek capture shaped like a board capture, shared by the tile, lattice and
    Doppler tests: 1101 two-stream frames over 220 s from two interleaved transmitters, in bursts
    of two every 400 ms (``tests.test_mtk.board_like_capture``). Written once per session, under
    the temp root the API is allowed to read."""
    from tests.test_mtk import board_like_capture

    return board_like_capture(tmp_path_factory.mktemp("mtk") / "capture.bin")


@pytest.fixture(scope="session", autouse=True)
def _allow_tmp_capture_root(tmp_path_factory: pytest.TempPathFactory):
    """Let the API read fixtures built under pytest's temp directory.

    ``resolve_capture_path`` confines reads to ``backend.app.capture_roots()``.
    Most fixtures here are synthesised into ``tmp_path`` rather than dropped in
    the real ``captures/``, so the temp root is registered for the test session
    the same way a deployment would register a data mount.
    """
    import os

    from backend.app import ROOTS_ENV_VAR

    base = str(tmp_path_factory.getbasetemp())
    previous = os.environ.get(ROOTS_ENV_VAR)
    os.environ[ROOTS_ENV_VAR] = base if not previous else f"{previous}{os.pathsep}{base}"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(ROOTS_ENV_VAR, None)
        else:
            os.environ[ROOTS_ENV_VAR] = previous


def pytest_configure(config: pytest.Config) -> None:
    for part in PARTS:
        config.addinivalue_line("markers", f"{part}: the {part} part of the suite (tests/parts.py)")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Mark every test with its file's part, so ``pytest -m classifier`` runs one part."""
    for item in items:
        part = PART_OF.get(Path(str(item.fspath)).stem)
        if part:
            item.add_marker(getattr(pytest.mark, part))
