"""Reading a window's two transmit chains, and the direct-path gate (from the 11-feature model of 2026-10-21; the final
model's reference series ``tfm_phys.series`` reads captures through these):

* ``load_chains``: the uniform frame set (``framediff._uniform_selection``) in [t0, t1) s, both chains ``H`` on the
  subcarriers live in more than ``af8.LIVE_FRACTION`` of frames, the frames where both are finite and nonzero;
  ``H[:, 1] / H[:, 0]`` is the CSI ratio;
* ``direct_path_gated``: per frame, chain 1 over all live subcarriers goes to the delay domain (IFFT, zero-padded
  x ``GATE_PAD``); everything within ``GATE_TAPS`` taps (1 tap = 1/80 MHz ~ 3.75 m) of the strongest tap is zeroed and
  the rest transformed back; chain 0 stays as the reference (the ``g15_res`` / ``u_g15v`` channels' signal);
* ``FAN_DIRECTIONS`` / ``HIGHPASS``: the fan subspace -- the top two eigendirections of the 1 s high-pass, the blades'
  fast part -- that ``tfm_phys._fast_subspace`` projects out.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from backend import af8, framediff, mtk


FAN_DIRECTIONS = 2        # eigendirections of the high-pass projected out
HIGHPASS = 1.0            # seconds; moving average removed to leave the blades' fast part
GATE_PAD = 4              # IFFT zero-padding: 1 tap = 4 points
GATE_TAPS = 1.5           # the direct path is zeroed within +-this many taps of the peak


def load_chains(path: Path, index: mtk.MTKIndex, t0: float, t1: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Both chains of the window's uniform frames: ``(H, tt, live, n_bins)``.

    ``H`` is ``(frames, 2, live subcarriers)`` complex, ``tt`` the frames' times, ``live`` the mask of live
    subcarriers among the ``n_bins``; ``H[:, 1] / H[:, 0]`` is the CSI ratio.
    """
    t = np.asarray(index.times, dtype=float)
    tr = t - t[0]
    sel = framediff._uniform_selection(index, None, None)
    ids = np.flatnonzero(np.asarray(sel["mask"], bool) & (tr >= t0) & (tr < t1))
    if ids.size < 2:
        raise ValueError(f"fewer than 2 frames in [{t0:g}, {t1:g}) s once the set was made uniform")
    H = mtk.decode_complex(path, index, ids)[:, :2, :]
    n_bins = H.shape[2]
    live = np.isfinite(H).all(axis=1).mean(axis=0) > af8.LIVE_FRACTION
    H = H[:, :, live]
    tt = t[ids]
    keep = np.isfinite(H).all(axis=(1, 2)) & (np.abs(H[:, 0, :]).min(axis=1) > 0)
    return H[keep], tt[keep], live, n_bins


def direct_path_gated(H: np.ndarray, live: np.ndarray, n_bins: int) -> np.ndarray:
    """Chain 1 with the direct path zeroed in the delay domain, on the live subcarriers."""
    pos = np.flatnonzero(live)
    full = np.zeros((len(H), n_bins), complex)
    full[:, pos] = H[:, 1]
    L = n_bins * GATE_PAD
    h = np.fft.ifft(full, n=L, axis=1)
    pk = (np.abs(h) ** 2).argmax(axis=1)
    d = (np.arange(L)[None, :] - pk[:, None] + L // 2) % L - L // 2
    h = np.where(np.abs(d) < GATE_TAPS * GATE_PAD, 0, h)
    return np.fft.fft(h, axis=1)[:, :n_bins][:, pos]
