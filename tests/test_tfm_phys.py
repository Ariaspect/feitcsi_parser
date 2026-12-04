"""Tests for backend.tfm_phys (the Physics tab, the Realtime tab and the board): the final model of the final deck --
seq13pw, one net per fold (seed 0, trained on whole 61-s windows with SWA, one P per window), a 30 Hz rate floor;
backend/tfm_deck.npz -- against the deck's own rows (experiments/final_window_swa_20261130/lg/results/final60), and
the board-speed series (backend.tfm_phys_fast) against the reference arithmetic."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend import tfm_model, tfm_phys as TP, tfm_series as TS

ROOT = Path(__file__).resolve().parents[1]
CAPTURES = ROOT / "captures"
META = json.loads((ROOT / "backend" / "tfm_phys.json").read_text())
FINAL = ROOT / "experiments" / "final_window_swa_20261130"
DECK_ROWS = FINAL / "lg" / "results" / "final60" / "loeo_rows.csv"
SCN_C = FINAL / "lg" / "results" / "final60" / "scn_C.csv"
# raw series of the env2 minutes of 10-30 / 11-02, as the final model's training read them (rows: phys_channels)
ENV2_SERIES = FINAL / "lg" / "inputs" / "data" / "cy_env2_extra_series.pkl"
DECK30 = FINAL / "models" / "tfm_deck30.npz"
SEQ13PW = ["s025", "s2", "lgrow", "g15_res", "sT", "u_g15v", "pk_w", "bs_w", "rpm", "bs_f", "plf_res", "plf_g", "swing_ab"]


def _deck_rows() -> pd.DataFrame:
    return pd.read_csv(DECK_ROWS, dtype={"stem": str}).set_index("stem")


def _raw_reference_minute(fold: str, i: int) -> np.ndarray:
    """The fold's i-th reference minute as a raw (C, 61) input: tfm_deck.npz keeps them with the log channels logged."""
    m = META["models"][TP.MODEL]
    X = TP._REF[fold][1][i].copy()
    lg = [m["channels"].index(c) for c in m["log_channels"]]
    X[lg] = np.exp(X[lg])
    return X


def _local_stems(per_room: int = 1) -> list[str]:
    """Deck rows whose capture is on this machine, ``per_room`` per environment room."""
    rows = _deck_rows()
    have = rows[[(CAPTURES / f"{s}.bin").exists() for s in rows.index]]
    stems = [s for _, g in have.groupby("room") for s in g.index[:per_room]]
    if not stems:
        pytest.skip("no capture of the deck's rows on this machine")
    return stems


# ------------------------------------------------------------------ the model
def test_the_model_is_the_decks() -> None:
    deck = TP.DECK
    assert TP.MODEL == deck["model"] == "seq13pw" and deck["seed"] == 0
    assert deck["verdict"] == {"rule": "window", "threshold": 0.5, "min_rate_hz": 30.0} and TP.THRESHOLD == 0.5
    assert deck["training"]["crop"] is None and deck["training"]["swa_epochs"] == [13, 25]
    m = META["models"][TP.MODEL]
    assert m["channels"] == deck["channels"] == TP.PHYS_CHANNELS == SEQ13PW
    assert META["phys_channels"][:13] == SEQ13PW               # the row order of the training caches
    assert {"lgrow", "swing_ab", "rpm", "bs_f", "plf_res", "plf_g"}.isdisjoint(m["calibrated_channels"])
    assert set(m["log_channels"]) == {"s025", "s2", "g15_res", "sT", "u_g15v"}


def test_folds_never_see_the_judged_room() -> None:
    for f, d in TP.DECK["folds"].items():
        assert len(TP.NETS[TP.MODEL][f]) == 1 and f not in d["trained_on"]
        assert TP._REF[f][0] == d["ref_keys"] and TP._REF[f][1].shape == (5, len(SEQ13PW), TS.N)
    scnc = TP.DECK["folds"]["scnC"]
    assert scnc["trained_on"] == ["env1", "env2"] and scnc["ref_keys"] == META["ref_keys"]["env3-1"]   # install minutes
    assert tfm_model.room_for(tfm_model.SCNC_STEM)["fold"] == "scnC"


def test_the_rate_floor_is_the_trainings() -> None:
    assert TP.MIN_RATE_HZ == 30.0
    assert TP.rate_ok(41.9) and TP.rate_ok(30.0)
    assert not TP.rate_ok(18.4) and not TP.rate_ok(float("nan")) and not TP.rate_ok(None)


def test_the_30s_model_is_the_same_recipe_on_31_tokens() -> None:
    """The deck's 30 s model (export_final30_model.py): the 1-min model's folds, verdict and seed on a 30-s window; its
    re-run reproduced every stored P of the deck exactly, and numpy runs its nets."""
    meta, z = json.loads(DECK30.with_suffix(".json").read_text()), np.load(DECK30)
    assert meta["model"] == TP.DECK["model"] and meta["seed"] == TP.DECK["seed"] and meta["verdict"] == TP.DECK["verdict"]
    assert meta["training"]["window_tokens"] == 31 and meta["training"]["swa_epochs"] == [13, 25]
    assert set(meta["folds"]) == set(TP.DECK["folds"]) and meta["folds"]["scnC"]["trained_on"] == ["env1", "env2"]
    assert max(meta["checks"]["max_abs_dP_rerun_vs_deck_rows"].values()) == 0.0
    for f, d in meta["folds"].items():
        P = {k: z[f"seq13pw_{f}_{k}"] for k in TP._PARAMS}
        assert f not in d["trained_on"] and P["pos"].shape == (31, 16)
        assert z[f"seq13pw_{f}_mu"].shape == z[f"seq13pw_{f}_sd"].shape == (len(meta["channels"]),)
        assert np.isfinite(tfm_model.forward(P, np.zeros((P["inp_w"].shape[1], 31))))


def test_reproduces_the_decks_p() -> None:
    """The training's own raw series of env2 minutes through tfm_phys.judge vs the deck's P of the same minutes."""
    deck = _deck_rows()
    rows = [r for r in pickle.loads(ENV2_SERIES.read_bytes())[60] if r["stem"] in deck.index]
    assert len(rows) > 40
    for r in rows:
        room = tfm_model.room_for(r["stem"])
        assert room["fold"] == "env2"
        X = TP.matrix(dict(zip(META["phys_channels"], r["X"])))
        _, v = TP.judge(X, TP.MODEL, room, r["stem"])
        assert v["p"] == pytest.approx(deck.loc[r["stem"], "p_base"], abs=1e-6), r["stem"]
        assert v["label"] == int(v["p"] > 0.5)


def test_a_reference_minute_is_judged_with_the_other_four() -> None:
    """Each environment fold's reference minutes (label-free low-P5 picks) reproduce the deck's P only when the minute
    itself is left out of the reference statistics."""
    deck = _deck_rows()
    checked = 0
    for fold in ("env1", "env2", "env3", "env3-1"):
        for i, stem in enumerate(TP._REF[fold][0]):
            if stem not in deck.index:
                continue
            assert deck.loc[stem, "pick"]
            room = tfm_model.room_for(stem)
            assert room["fold"] == fold and TP.is_reference(stem, room)
            X = _raw_reference_minute(fold, i)
            assert TP.judge(X, TP.MODEL, room, stem)[1]["p"] == pytest.approx(deck.loc[stem, "p_base"], abs=1e-6)
            loo, full = TP._ref_stats(fold, stem), TP._ref_stats(fold, None)
            assert not np.allclose(loo[0], full[0], equal_nan=True)
            checked += 1
    assert checked >= 15
    room = tfm_model.room_for("20261012_221025")
    assert not TP.is_reference("20261013_030002", room)            # an install minute is not env1's reference
    assert TP._ref_stats("env1", "20261013_030002") is TP._ref_stats("env1", None)


def test_swing_share_sees_a_swing_and_not_noise() -> None:
    rng = np.random.default_rng(1)
    fs, T = 20.0, 400                                           # 20 s swing
    n = int(61 * fs)
    ph = 2 * np.pi * np.arange(n) / T
    swing = (np.sin(3 * ph) + 0.5 * np.sin(7 * ph))[:, None] * rng.normal(size=8)
    noise = rng.normal(size=(n, 8))
    assert TP.swing_alpha(swing + 0.05 * noise, T, fs, band=True) > 0.8
    assert TP.swing_alpha(noise, T, fs, band=True) < 0.1
    x = swing + 0.05 * noise
    assert np.allclose(TP.sync_average(x, T)[:T], TP.sync_average(x, T)[T:2 * T])


# ------------------------------------------------------------------ on captures
def test_captures_reproduce_the_decks_p() -> None:
    """A minute per environment room, and windows of the scenario C session, from the capture to the deck's P."""
    from backend import mtk, tfm_phys_fast as TF

    deck = _deck_rows()
    for stem in _local_stems():
        s = TF.series(CAPTURES / f"{stem}.bin", 0.0, 61.0)
        assert TP.rate_ok(s["rate_hz"])
        _, v = TP.judge(TP.matrix(s["S"]), TP.MODEL, tfm_model.room_for(stem), stem)
        assert v["p"] == pytest.approx(deck.loc[stem, "p_base"], abs=1e-6), stem
    path = CAPTURES / f"{tfm_model.SCNC_STEM}.bin"
    if not path.exists():
        return
    idx, room = mtk.MTKIndex(path), tfm_model.room_for(tfm_model.SCNC_STEM)
    scn = pd.read_csv(SCN_C)
    for _, w in scn.iloc[[0, 100, 1000]].iterrows():
        s = TF.series(path, w.t0, w.t1, idx)
        assert TP.judge(TP.matrix(s["S"]), TP.MODEL, room)[1]["p"] == pytest.approx(w.p_base, abs=1e-6), w.t0


def test_evaluate_judges_a_window_of_a_capture() -> None:
    deck = _deck_rows()
    stem = _local_stems()[0]
    out = TP.evaluate(CAPTURES / f"{stem}.bin", 0)
    assert set(out) == {"window", "windows", "window_s", "channels", "rate_hz", "rate_ok", "raw", "swing_period_s",
                        "swing_a", "swing_ab", "w", "room", "reference", "reference_minute", "calibrated", "verdict",
                        "timings"}
    assert out["window"] == 0 and out["windows"] == [[0.0, 61.0]] and out["window_s"] == [0.0, 61.0]
    assert out["channels"] == SEQ13PW and out["raw"].shape == out["calibrated"].shape == (len(SEQ13PW), TS.N)
    assert out["rate_ok"] and out["room"] == tfm_model.room_for(stem)
    fold = out["room"]["fold"]
    assert out["reference"] == {"kind": TP.DECK["folds"][fold]["kind"], "minutes": TP.DECK["folds"][fold]["ref_keys"]}
    assert out["reference_minute"] == bool(deck.loc[stem, "pick"])
    assert out["verdict"]["p"] == pytest.approx(deck.loc[stem, "p_base"], abs=1e-6)
    assert out["verdict"]["trained_on"] == TP.DECK["folds"][fold]["trained_on"]
    with pytest.raises(ValueError, match="out of range"):
        TP.evaluate(CAPTURES / f"{stem}.bin", 1)


# ------------------------------------------------------------------ the board-speed series (backend.tfm_phys_fast)
from backend import af8, af8_env1 as E, breath_components as BC, farsense, mtk, tfm_phys_fast as TF  # noqa: E402


def _cap() -> Path:
    return CAPTURES / f"{_local_stems()[0]}.bin"


def test_fast_pieces_equal_the_originals() -> None:
    rng = np.random.default_rng(3)
    fs, n = 41.6667, 2500
    t = np.arange(n) / fs
    g = (1.0 + 0.02 * rng.normal(size=(n, 31)) + 0.02j * rng.normal(size=(n, 31))
         + 0.05 * np.exp(2j * np.pi * 0.25 * t)[:, None] * rng.normal(size=31))
    for k in (1, 10, 42, 250):                                   # running-sum moving average = np.convolve "same"
        ref = np.apply_along_axis(lambda c: np.convolve(c, np.ones(k) / k, "same"), 0, g)
        assert np.allclose(TF._ma(g, k), ref, rtol=0, atol=1e-12)
    A = np.abs(g)
    for L in (10, 83, 830):
        assert np.array_equal(TF._step(g, A, L), af8._step(g, L))
    assert TF.swing_period(g, A, fs) == af8.swing_period(g, fs)
    T = af8.swing_period(g, fs)
    for band in (False, True):
        assert TF.swing_alpha(g, T, fs, band) == pytest.approx(TP.swing_alpha(g, T, fs, band), abs=1e-12)
    z0, V0, _ = TP._fast_subspace(g, fs)
    z1, V1, _ = TF.fast_subspace(g, fs)
    assert np.allclose(np.abs(V0.conj().T @ V1), np.eye(V0.shape[1]), atol=1e-9)
    fab = np.zeros(n, bool); fab[1200:1230] = True
    for rpm in (True, False):
        a, b = TF.farsense_pk(g, fab, fs, rpm)
        ra, rb = TS._fs_windows(g, fab, fs, 0)
        assert np.allclose(a, ra, rtol=1e-9, equal_nan=True)
        assert b is None if not rpm else np.allclose(b, rb, rtol=1e-9, equal_nan=True)
    gf = (1.0 + 0.02 * rng.normal(size=(n, 245)) + 0.02j * rng.normal(size=(n, 245))
          + 0.05 * np.exp(2j * np.pi * 0.25 * t)[:, None] * rng.normal(size=245))
    ra, rf = TP._bs_lines(gf, fs)                                # reads the full grid's every 8th column
    for gram in ("stretch", "direct"):
        a, f = TF.bs_lines(gf[:, ::af8.STRIDE], fs, gram)
        assert np.allclose(a, ra, rtol=1e-9, equal_nan=True) and np.array_equal(f, rf, equal_nan=True)
    Y = rng.normal(size=(833, 8)).cumsum(0)
    v, fr = TF._prominences(Y, fs)
    ref = [BC.prominence(Y[:, j], fs) for j in range(8)]
    assert np.allclose(v, [p[0] for p in ref], rtol=1e-9) and np.array_equal(fr, [p[1] for p in ref])
    pat = rng.normal(size=(417, 31)); bnr = rng.random(31)
    r0, s0 = farsense.combine_autocorrelations(pat, bnr, keep_fraction=TF.FS_KEEP)
    r1, s1 = TF.combine_autocorrelations(pat, bnr)
    assert np.array_equal(s0, s1) and np.allclose(r0, r1, rtol=0, atol=1e-12 * np.abs(r0).max())


def test_farsense_holds_each_window_fs_hop_seconds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each FarSense window's value sits at the window's centre and is held FS_HOP one-second columns, in both
    implementations, whatever FS_HOP is (the 30-s training scripts' own copy holds it so)."""
    rng = np.random.default_rng(5)
    fs, n = 41.6667, 2500
    t = np.arange(n) / fs
    g = (1.0 + 0.02 * rng.normal(size=(n, 31)) + 0.02j * rng.normal(size=(n, 31))
         + 0.05 * np.exp(2j * np.pi * 0.25 * t)[:, None] * rng.normal(size=31))
    fab = np.zeros(n, bool)
    c0 = int(TS.FS_WINDOW / 2)
    for hop in (1.0, 2.0, 3.0):
        monkeypatch.setattr(TS, "FS_HOP", hop)
        a, b = TF.farsense_pk(g, fab, fs)
        ra, rb = TS._fs_windows(g, fab, fs, 0)
        assert np.allclose(a, ra, rtol=1e-9, equal_nan=True) and np.allclose(b, rb, rtol=1e-9, equal_nan=True)
        nw = len(range(0, n - round(TS.FS_WINDOW * fs) + 1, round(hop * fs)))
        h, m = TS.fs_hold(nw)
        assert h == int(hop) and np.isnan(a[:c0]).all() and np.isnan(a[c0 + m:]).all()
        for i in range(nw):
            block = a[c0 + i * h: min(c0 + (i + 1) * h, c0 + m, TS.N)]
            assert np.allclose(block, block[0], equal_nan=True)


def test_fast_decode_and_gating_equal_the_originals() -> None:
    p = _cap()
    idx = mtk.MTKIndex(p)
    G = TF.load_grid(p, idx, 0.0, 61.0)
    H, tt, live, nb = E.load_chains(p, idx, 0.0, 61.0)
    assert np.array_equal(G["tt"], tt) and np.array_equal(G["live"], live)
    assert np.array_equal(G["h0"], H[:, 0, ::af8.STRIDE]) and np.array_equal(G["h1"], H[:, 1, ::af8.STRIDE])
    ref = E.direct_path_gated(H, live, nb)[:, ::af8.STRIDE]
    assert np.allclose(TF.gated8(G["full1"], G["live"]), ref, rtol=0, atol=1e-9 * np.abs(ref).max())


def test_fast_series_equals_the_reference() -> None:
    p = _cap()
    idx = mtk.MTKIndex(p)
    s0, s1 = TP.series(p, 0.0, 61.0, idx), TF.series(p, 0.0, 61.0, idx)
    assert s0["T"] == s1["T"] and s0["w"] == pytest.approx(s1["w"], abs=1e-12)
    assert s0["rate_hz"] == pytest.approx(s1["rate_hz"], rel=1e-12)
    assert set(s1["S"]) >= set(TP.PHYS_CHANNELS)
    for c in TP.PHYS_CHANNELS:
        assert np.allclose(s0["S"][c], s1["S"][c], rtol=1e-9, atol=0, equal_nan=True), c
    room = tfm_model.room_for(p.stem)
    assert TP.judge(TP.matrix(s1["S"]), TP.MODEL, room, p.stem)[1]["p"] == pytest.approx(
        TP.judge(TP.matrix(s0["S"]), TP.MODEL, room, p.stem)[1]["p"], abs=1e-12)
