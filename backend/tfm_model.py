"""The final model's Transformer forward in numpy, and the room a capture was recorded in.

``forward``: one token a second, Linear 2C -> 16, learned position, CLS, one post-norm encoder layer (2 heads, FFN 32),
Linear 16 -> 1; the logit of one (2C, T) input (the calibrated channels and their availability, ``backend.tfm_phys``).
The training scripts check their exported weights against torch with it
(experiments/final_window_swa_20261130/lg/scripts/export_final_model.py, export_final30_model.py).

``room_for``: a capture is judged by the net that never saw its room, calibrated by that room's reference
(``backend.tfm_phys``). Rooms: the GT table's ``env`` (data/gt_tables.csv), else the training list's
(data/ml_heads_train.csv), else the room of the capture's day when every labelled capture that day is in one room; the
2.6 h scenario C session (Day 1, LG 실생활룸) is the scnC fold, trained on env1 + env2. A capture of no known room has no
reference, so no verdict. numpy only.
"""

from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

_DATA = Path(__file__).resolve().parent.parent / "data"
ROOMS = ("env1", "env2", "env3", "env3-1")
SCNC_STEM = "20261023_132301"
# the days on which every labelled capture is in one room
DAY_ROOMS = {"20261001": "env2", "20261002": "env2", "20261005": "env2", "20261006": "env2", "20261007": "env2",
             "20261008": "env2", "20261009": "env2", "20261013": "env1", "20261014": "env1", "20261019": "env2",
             "20261021": "env3", "20261022": "env3", "20261023": "env3-1"}


@lru_cache(maxsize=1)
def _room_tables() -> tuple[dict[str, str], dict[str, str]]:
    gt, train = {}, {}
    try:
        with (_DATA / "gt_tables.csv").open(newline="") as fh:
            gt = {r["stem"]: r["env"] for r in csv.DictReader(fh) if r.get("env") in ROOMS}
    except OSError:
        pass
    try:
        with (_DATA / "ml_heads_train.csv").open(newline="") as fh:
            train = {r["key"]: r["ds"] for r in csv.DictReader(fh) if r.get("ds") in ROOMS}
    except OSError:
        pass
    return gt, train


def room_for(stem: str) -> dict[str, Any] | None:
    """{room, fold, source} for a capture stem, or None when its room is unknown."""
    if stem == SCNC_STEM:
        return {"room": "env3-1", "fold": "scnC", "source": "scenario C session"}
    gt, train = _room_tables()
    for table, src in ((gt, "GT table"), (train, "training list")):
        if stem in table:
            r = table[stem]
            return {"room": r, "fold": r, "source": src}
    r = DAY_ROOMS.get(stem[:8])
    if r:
        return {"room": r, "fold": r, "source": f"day {stem[4:6]}/{stem[6:8]} (one room that day)"}
    return None


def _ln(z: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (z - z.mean(1, keepdims=True)) / np.sqrt(z.var(1, keepdims=True) + 1e-5) * g + b


def forward(P: dict[str, np.ndarray], x: np.ndarray) -> float:
    """Logit of one (2C, T) input."""
    z = x.T @ P["inp_w"].T + P["inp_b"] + P["pos"][: x.shape[1]]
    z = np.vstack([P["cls"], z])
    d = z.shape[1]; hh = 2; dh = d // hh
    qkv = z @ P["in_w"].T + P["in_b"]
    q, k, v = qkv[:, :d], qkv[:, d:2 * d], qkv[:, 2 * d:]
    heads = []
    for i in range(hh):
        sl = slice(i * dh, (i + 1) * dh)
        a = q[:, sl] @ k[:, sl].T / np.sqrt(dh)
        a = np.exp(a - a.max(1, keepdims=True)); a /= a.sum(1, keepdims=True)
        heads.append(a @ v[:, sl])
    z = _ln(z + np.hstack(heads) @ P["out_w"].T + P["out_b"], P["n1_g"], P["n1_b"])
    z = _ln(z + np.maximum(z @ P["l1_w"].T + P["l1_b"], 0) @ P["l2_w"].T + P["l2_b"], P["n2_g"], P["n2_b"])
    return float(z[0] @ P["h_w"][0] + P["h_b"][0])
