"""The test suite's parts: which test files cover which part of the code.

Each test file belongs to exactly one part; ``tests/conftest.py`` marks its tests with the part's
name, so one part runs with ``pytest -m <part>``. ``scripts/test_changed.py`` runs only the tests a
change can reach, and reports them by part.

A new test file must be added here -- ``test_every_test_file_has_a_part`` fails until it is.
"""

from __future__ import annotations

PARTS: dict[str, tuple[str, ...]] = {
    # reading captures: file formats, the frame index, tiles, live growth, the static cache
    "io": ("test_index", "test_mtk", "test_tiles", "test_batch", "test_live_growth", "test_lattice", "test_filters",
           "test_static_cache"),
    # per-frame signal processing, the views drawn from it (ratio correction, phase, AGC, CIR, Doppler) and the uniform
    # frame set the models read
    "signal": ("test_ratio", "test_phase", "test_agc", "test_cir", "test_doppler", "test_doppler_api", "test_spectro",
               "test_framediff"),
    # presence building blocks: the complex-ratio operations and the FarSense pieces the breathing channels use
    "presence": ("test_presence", "test_farsense"),
    # the models: the final model (tfm_phys, tfm_phys_fast) and the ratio-grid / breathing-line primitives its channels
    # are built from, the E2E runtime, ground truth
    "ml": ("test_af8", "test_tfm_phys", "test_breath_components", "test_build_ground_truth", "test_stream_e2e"),
    # the app shell: capture listing, capture controls, labels, the Realtime tab's stream and its presence judgments;
    # and this map itself
    "app": ("test_capture_listing", "test_capture_control", "test_labels_api", "test_parts", "test_realtime",
            "test_realtime_presence"),
}

PART_OF: dict[str, str] = {t: p for p, ts in PARTS.items() for t in ts}
assert len(PART_OF) == sum(len(ts) for ts in PARTS.values()), "a test file is listed in two parts"
