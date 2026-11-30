"""Physics channels, version 2 (user 2026-11-30: "파이프라인을 좀 다듬자" -- one shared time-frequency computation, time
scales with a reason, no repeated work, features that can be explained). Same inputs as ``tfm_phys_fast.series_grid``
(a window's uniform frames: chain ratio on the 31 read subcarriers, chain 1 on every bin for the direct-path gate).

Three time scales, each chosen for a physical reason:
* token, 1 s     -- the model reads one value per second (60 tokens for a 60 s window);
* breathing, 20 s (BREATH_FRAME_S) -- the slowest breathing counted (9 / min, 0.15 Hz) completes 3 cycles in a frame,
                   and the frame's bins are 0.05 Hz (3 / min) apart;
* context, 60 s  -- two cycles of the slowest fan swing (30 s): the swing period T, its share and the strongest fast
                   patterns are estimated once over the whole window.

What is computed, in order:
1. ``resample40``: the frames' ratio is put on a uniform grid at their own rate (``af8.resample``, linear, as before),
   then band-limited (Kaiser-windowed sinc, cut at 0.95 x the lower Nyquist) onto 40 Hz -- every window, training,
   evaluation and live, on the same 40 Hz grid. A linear re-grid between rates leaves the source rate in the noise
   (memory note 2026-10-28), the sinc does not. ``rate`` = (frames - 1) / span, the window's effective CSI rate;
   windows under MIN_RATE (30 Hz) are not used (``usable``).
2. Motion (unchanged definitions, on the 40 Hz grid): s025, s2 = the step of the ratio at 0.25 s / 2 s
   (|r_t - r_t-L| / (|r_t| + |r_t-L|), median over subcarriers, mean per second); lgrow = log(5 s step / 0.25 s step).
3. Context (unchanged definitions): T = the swing period (``tfm_phys_fast.swing_period``), sT = the step at T,
   plf_g / plf_res = the share of the 0.25 s motion energy that repeats at +-T and +-2T (plf_res after the window's two
   strongest fast patterns are projected out), swing_ab = the swing-locked share of the breathing band (one value per
   window), g15_res / u_g15v = the 2 s step of the direct-path-gated ratio without those patterns (u_g15v also without
   the swing-phase average).
4. Breathing (new; replaces FarSense pk_w / rpm and the breathing lines bs_w / bs_f): ONE short-time Fourier transform
   of the window -- 20 s Hann frames, one per second (centred on the token), linear trend removed, on the ratio with
   the swing-phase average removed as much as the swing is seen (w = max(swing_a, swing_ab), as pk_w / bs_w did). The
   real and imaginary parts of each subcarrier are the I / Q of a breathing displacement; from each frame:
   * br_pk  -- breathing strength on the subcarriers: per subcarrier the I / Q direction with the most breathing-band
               power (the 2 x 2 band covariance's top eigenvector, closed form; FarSense swept 200 angles), its spectrum
               divided by its own median over 0.05-2 Hz away from the peak, the subcarriers averaged weighted by their
               peak; log of the peak in 0.15-0.6 Hz (9-36 / min).
   * br_f   -- the frequency of that peak, refined between bins (parabola), in breaths per minute.
   * br_com -- breathing shared by the subcarriers: the top eigenvector of the band cross-spectral matrix (PCA in the
               frequency domain, all subcarriers' I and Q), the spectrum of that common component, log peak prominence.
   Tokens whose frame does not fit in the window (the first and last 10 s) are NaN; the model gets an availability
   row per channel, as before. A frame with more than half its samples interpolated across a dropout is NaN.
numpy only (runs on the board). ``CHANNELS`` is the 12-channel set (seq13pw's 13 with the four breathing channels
replaced by three).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from backend import af8, farsense, tfm_phys_fast as TF
from backend.presence import fractional_motion
from backend.tfm_phys import sync_average

FS = 40.0                 # the common grid rate, Hz
MIN_RATE = 30.0           # windows below this effective CSI rate are not used (two 18.4 Hz env2 captures, 11-30)
WINDOW_S = 60             # tokens (seconds) per window
BREATH_FRAME_S = 20.0
BREATH_BAND_HZ = (0.15, 0.6)
REFERENCE_HZ = (0.05, 2.0)
GUARD_HZ = 0.05
CHANNELS = ["s025", "s2", "lgrow", "g15_res", "sT", "u_g15v", "br_pk", "br_com", "br_f", "plf_res", "plf_g", "swing_ab"]
LOG_CHANNELS = ["s025", "s2", "g15_res", "sT", "u_g15v"]
CALIBRATED_CHANNELS = ["s025", "s2", "g15_res", "sT", "u_g15v", "br_pk", "br_com"]


@dataclass(frozen=True)
class Config:
    """The knobs the 11-30 comparison varies; the defaults are the proposed pipeline."""
    tokens: int = WINDOW_S
    breath_frame_s: float = BREATH_FRAME_S
    swing_removed: bool = True          # breathing on the ratio minus w x the swing-phase average (False: the raw ratio)


# ----------------------------------------------------------------------------------------------- 40 Hz grid
def resample40(r: np.ndarray, tt: np.ndarray, fs_out: float = FS, half: int = 16, beta: float = 8.0
               ) -> tuple[np.ndarray, np.ndarray, float]:
    """(grid at fs_out from the first frame, interpolated-across-a-dropout mask, the window's effective CSI rate).
    r: (frames, columns) complex at times tt (s). First the native uniform grid (``af8.resample``: linear at the median
    frame interval), then a Kaiser-windowed sinc (half-width ``half`` native samples) at the output times, the weights
    normalised to sum 1 (a constant passes unchanged); the edges repeat the end samples."""
    x, fab, fs_in = af8.resample(r, tt)
    n_in = len(x)
    rate = (len(tt) - 1) / float(tt[-1] - tt[0]) if len(tt) > 1 and tt[-1] > tt[0] else float("nan")
    n_out = int(np.floor((n_in - 1) / fs_in * fs_out)) + 1
    pos = np.arange(n_out) * (fs_in / fs_out)                 # output times in native samples
    fc = 0.5 * 0.95 * min(fs_in, fs_out) / fs_in              # cutoff, cycles per native sample
    base = np.floor(pos).astype(int)
    y = np.zeros((n_out,) + x.shape[1:], dtype=x.dtype)
    wsum = np.zeros(n_out)
    for j in range(-half + 1, half + 1):
        idx = base + j
        d = pos - idx
        u = np.clip(d / half, -1.0, 1.0)
        w = 2 * fc * np.sinc(2 * fc * d) * np.i0(beta * np.sqrt(1.0 - u * u)) / np.i0(beta)
        y += w[:, None] * x[np.clip(idx, 0, n_in - 1)]
        wsum += w
    y /= wsum[:, None]
    fab40 = fab[np.clip(np.rint(pos).astype(int), 0, n_in - 1)]
    return y, fab40, rate


def usable(rate: float) -> bool:
    return bool(np.isfinite(rate) and rate >= MIN_RATE)


# ----------------------------------------------------------------------------------------------- per second
def per_sec(v: np.ndarray, t0: int, fs: float, n: int) -> np.ndarray:
    """Mean of v per second of the window (sample i of v sits at sample t0 + i of the grid); NaN where empty."""
    sec = ((np.arange(len(v)) + t0) / fs).astype(int)
    ok = np.isfinite(v) & (sec < n) & (sec >= 0)
    s = np.bincount(sec[ok], v[ok], n)
    c = np.bincount(sec[ok], minlength=n)
    out = np.full(n, np.nan)
    out[c > 0] = s[c > 0] / c[c > 0]
    return out


def plf(x: np.ndarray, T: int, fs: float, n: int, A: np.ndarray | None = None) -> np.ndarray:
    """``tfm_phys_fast._plf`` for an n-token window: the 0.25 s step energy (0.5 s mean) compared with itself at +-T and
    +-2T; per second, the share that comes back."""
    L = max(1, int(round(0.25 * fs)))
    e = TF._step(x, np.abs(x) if A is None else A, L)
    k = max(1, int(round(0.5 * fs)))
    e = np.convolve(np.nan_to_num(e), np.ones(k) / k, "same")
    m = len(e); num = np.zeros(m); den = np.zeros(m)
    for j in (-2, -1, 1, 2):
        s = j * T
        i = np.arange(max(0, -s), min(m, m - s))
        if len(i) == 0:
            continue
        a, b = e[i], e[i + s]; w = a + b
        num[i] += w * (1 - np.abs(a - b) / (w + 1e-12)); den[i] += w
    sec = ((np.arange(m) + L) / fs).astype(int); ok = (den > 0) & (sec < n)
    ps = np.bincount(sec[ok], num[ok], n); pd_ = np.bincount(sec[ok], den[ok], n)
    out = np.full(n, np.nan)
    out[pd_ > 0] = ps[pd_ > 0] / pd_[pd_ > 0]
    return out


# ----------------------------------------------------------------------------------------------- breathing
def _parabola(y: np.ndarray, i: int) -> float:
    """Offset (bins) of the peak of the parabola through y[i - 1], y[i], y[i + 1]; 0 at an edge."""
    if i <= 0 or i >= len(y) - 1:
        return 0.0
    a, b, c = y[i - 1], y[i], y[i + 1]
    den = a - 2 * b + c
    return float(0.5 * (a - c) / den) if den < 0 else 0.0


def breathing(g: np.ndarray, fab: np.ndarray, fs: float, n: int, frame_s: float = BREATH_FRAME_S,
              edges: str = "nan") -> dict[str, np.ndarray]:
    """br_pk, br_com, br_f per token from one STFT of the window (see the module docstring). ``edges``: "nan" leaves
    the tokens whose centred frame does not fit empty; "clip" gives them the first / last whole frame."""
    out = {k: np.full(n, np.nan) for k in ("br_pk", "br_com", "br_f")}
    W = int(round(frame_s * fs))
    ks, starts = [], []
    for k in range(n):
        s0 = int(round((k + 0.5 - frame_s / 2) * fs))
        if edges == "clip" and W <= len(g):
            s0 = min(max(s0, 0), len(g) - W)
        if s0 >= 0 and s0 + W <= len(g) and fab[s0:s0 + W].mean() <= farsense.MAX_GAP_FRACTION:
            ks.append(k); starts.append(s0)
    if not ks:
        return out
    idx = np.asarray(starts)[:, None] + np.arange(W)[None, :]
    F = np.nan_to_num(g)[idx]                                     # (frames, W, columns) complex
    t = np.arange(W) - (W - 1) / 2
    F = F - F.mean(axis=1, keepdims=True)
    F = F - (np.einsum("fwc,w->fc", F, t) / (t @ t))[:, None, :] * t[None, :, None]   # linear trend
    F = F * np.hanning(W)[None, :, None]
    f = np.fft.rfftfreq(W, 1.0 / fs)
    ref = np.flatnonzero((f >= REFERENCE_HZ[0]) & (f <= REFERENCE_HZ[1]))
    fr = f[ref]
    band = np.flatnonzero((fr >= BREATH_BAND_HZ[0]) & (fr <= BREATH_BAND_HZ[1]))
    X = np.fft.rfft(F.real, axis=1)[:, ref]                       # (frames, bins, columns): I
    Y = np.fft.rfft(F.imag, axis=1)[:, ref]                       # Q
    # br_pk: per subcarrier the I / Q direction with the most breathing-band power
    a = (np.abs(X[:, band]) ** 2).sum(1); b = (np.abs(Y[:, band]) ** 2).sum(1)
    c = (X[:, band] * np.conj(Y[:, band])).real.sum(1)
    th = 0.5 * np.arctan2(2 * c, a - b)                           # (frames, columns)
    P = np.abs(np.cos(th)[:, None, :] * X + np.sin(th)[:, None, :] * Y) ** 2
    # br_com: the band cross-spectral matrix of all I and Q, its top eigenvector's spectrum
    Z = np.concatenate([X, Y], axis=2)                            # (frames, bins, 2 columns)
    Rb = np.einsum("fbi,fbj->fij", Z[:, band], np.conj(Z[:, band]))
    _, V = np.linalg.eigh(Rb)
    v = V[:, :, -1]
    s_com = np.abs(np.einsum("fbi,fi->fb", Z, np.conj(v))) ** 2
    for j, k in enumerate(ks):
        Pj = P[j]                                                  # (bins, columns)
        pk_bin = band[np.argmax(Pj[band], axis=0)]
        norm = np.empty(Pj.shape[1])
        for col in range(Pj.shape[1]):
            far = np.abs(fr - fr[pk_bin[col]]) > GUARD_HZ
            norm[col] = np.median(Pj[far, col]) + 1e-30
        Q = Pj / norm[None, :]
        wcol = Q[band].max(axis=0)
        S = (Q * wcol[None, :]).sum(1) / (wcol.sum() + 1e-30)
        i = band[int(np.argmax(S[band]))]
        out["br_pk"][k] = float(np.log(S[i]))
        out["br_f"][k] = 60.0 * float(fr[i] + _parabola(S, i) * (fr[1] - fr[0]))
        sc = s_com[j]
        ic = band[int(np.argmax(sc[band]))]
        far = np.abs(fr - fr[ic]) > GUARD_HZ
        out["br_com"][k] = float(np.log(sc[ic] / (np.median(sc[far]) + 1e-30)))
    return out


# ----------------------------------------------------------------------------------------------- breathing, v1 operations
# The 11-30 comparison found the STFT peak prominence above weaker than the deployed operations for telling machines
# from people (KPI#2 -5 to -6 %p), so these keep FarSense's autocorrelation and the breathing lines, with the window
# and hop as parameters, computed once on the swing-removed ratio (the deployed code ran each twice when a swing is seen).
def farsense_series(z: np.ndarray, fab: np.ndarray, fs: float, n_tok: int, win_s: float, hop_s: float,
                    rpm: bool = True) -> tuple[np.ndarray, np.ndarray | None]:
    """``tfm_phys_fast.farsense_pk`` (FarSense: the breathing periodicity -- the first autocorrelation peak of the
    I / Q projection with the best breathing-to-total ratio, combined over subcarriers) with the window and hop as
    parameters: a window's value goes to the token of its centre and is held for the hop. Same operation, same
    numbers for win_s 10, hop_s 2 except the last window (held one token there)."""
    n, n_sc = z.shape
    win = min(max(farsense.MIN_WINDOW_SAMPLES, int(round(win_s * fs))), n)
    hop = max(1, int(round(hop_s * fs)))
    lag_hi = int(round(fs * 60.0 / TF.FS_BAND[0]))
    if (win < farsense.MIN_WINDOW_SAMPLES or lag_hi + 1 >= win or win > TF.FS_FFT or not np.isfinite(z).all()
            or TF.FS_BAND[1] / 60.0 >= fs / 2.0):
        return np.full(n_tok, np.nan), (np.full(n_tok, np.nan) if rpm else None)
    smooth = farsense.smooth_ratio(z, fs, seconds=1.0, order=3)
    starts = np.arange(0, n - win + 1, hop)
    kb = farsense.band_bins(fs, TF.FS_BAND, TF.FS_FFT)
    nk = kb.size
    X = np.c_[smooth.real, smooth.imag]
    X = X - X.mean(0)                                         # small numbers into the stretch sums
    tab = TF._phase_tab(kb, n)
    cut, i0, i1 = TF._edges(starts, win, n)
    seg = [tab[:, cut[j]:cut[j + 1]] @ X[cut[j]:cut[j + 1]] for j in range(len(cut) - 1)]
    m = np.arange(win)
    pw = 2.0 * np.pi * ((kb[:, None] * m[None, :]) % TF.FS_FFT) / TF.FS_FFT
    Dw = np.cos(pw).sum(1) - 1j * np.sin(pw).sum(1)           # the window mean's DFT per unit
    theta = farsense.projection_angles(TF.FS_THETA)
    c, s = np.cos(theta), np.sin(theta)
    cc, ss, cs = c * c, s * s, c * s
    half = (TF.FS_THETA + 1) // 2
    basis = np.stack([cc[:half], ss[:half], cs[:half]]).astype(np.float32)
    frac = fractional_motion(z) if rpm else None
    nw = starts.size
    unknown = np.zeros(nw, bool)
    acf = np.full(nw, np.nan)
    rp = np.full(nw, np.nan)
    for i, st in enumerate(starts):
        st = int(st)
        if fab[st:st + win].mean() > farsense.MAX_GAP_FRACTION:
            unknown[i] = True
            continue
        P = seg[i0[i]].copy()
        for j in range(i0[i] + 1, i1[i]):
            P += seg[j]
        ps = 2.0 * np.pi * ((kb * st) % TF.FS_FFT) / TF.FS_FFT
        xw = X[st:st + win]
        mu = xw.mean(0)
        F = (P[:nk] - 1j * P[nk:]) * (np.cos(ps) + 1j * np.sin(ps))[:, None] - Dw[:, None] * mu[None, :]
        a, b = F[:, :n_sc], F[:, n_sc:]
        xc = xw - mu
        x, y = xc[:, :n_sc], xc[:, n_sc:]
        aa = np.abs(a) ** 2
        bb = np.abs(b) ** 2
        ab = (a * np.conj(b)).real
        coef = np.stack([aa, bb, 2.0 * ab], axis=-1).reshape(-1, 3).astype(np.float32)
        energy = (coef @ basis).reshape(nk, n_sc, half)
        peak_half = energy.max(axis=0).astype(float)
        peak = np.concatenate([peak_half, peak_half[:, : TF.FS_THETA - half]], axis=1)
        exx = (x * x).sum(axis=0)[:, None]
        eyy = (y * y).sum(axis=0)[:, None]
        exy = (x * y).sum(axis=0)[:, None]
        total = exx * cc[None, :] + eyy * ss[None, :] + 2.0 * exy * cs[None, :]
        one_sided = TF.FS_FFT * total / 2.0
        with np.errstate(divide="ignore", invalid="ignore"):
            bnr_all = np.where(one_sided > 0, peak / one_sided, 0.0)
        bnr_all[~np.isfinite(bnr_all)] = 0.0
        best = np.argmax(bnr_all, axis=1)
        bnr = bnr_all[np.arange(n_sc), best]
        pattern = x * c[best][None, :] + y * s[best][None, :]
        r_msc, selected = TF.combine_autocorrelations(pattern, bnr)
        pk = TF._first_peak(r_msc, fs)
        wsum = float(bnr[selected].sum())
        pn = pk["height"] / wsum if wsum > 0 else float("nan")
        acf[i] = pn
        if rpm:
            sf = frac[st: st + win - 1]
            level = float(np.nanmedian(sf)) if sf.size and np.isfinite(sf).any() else float("nan")
            if np.isfinite(level) and level <= 1e9 and np.isfinite(pk["lag_refined"]) and pn >= -1.0:
                rp[i] = 60.0 * fs / pk["lag_refined"]
    A, B = np.full(n_tok, np.nan), np.full(n_tok, np.nan)
    hold = max(1, int(round(hop_s)))
    for i, st in enumerate(starts):
        if unknown[i]:
            continue
        c = int(np.floor(st / fs + win_s / 2 + 1e-9))       # the token holding the window's centre
        for k in range(c, min(c + hold, n_tok)):
            A[k] = acf[i]
            if rpm:
                B[k] = rp[i]
    return A, (B if rpm else None)


def bs_series(z: np.ndarray, fs: float, n_tok: int, win_s: float, hop_s: float, gram: str = "stretch"
              ) -> tuple[np.ndarray, np.ndarray]:
    """``tfm_phys_fast.bs_lines`` (the breathing lines: the 8 strongest principal components of the subcarriers' I / Q,
    the largest breathing-band peak prominence among them and its frequency) with the window and hop as parameters;
    a window's value goes to the token of its centre."""
    W = int(round(win_s * fs)); st = int(round(hop_s * fs)); n = len(z)
    a, f = np.full(n_tok, np.nan), np.full(n_tok, np.nan)
    if n < W or z.shape[1] < TF.BC.N_COMPONENTS:
        return a, f
    X = np.c_[z.real, z.imag]
    starts = np.arange(0, n - W + 1, st)
    if gram == "stretch":
        X = X - X.mean(0)
        cut, i0, i1 = TF._edges(starts, W, n)
        G = [X[cut[j]:cut[j + 1]].T @ X[cut[j]:cut[j + 1]] for j in range(len(cut) - 1)]
    for i, s0 in enumerate(starts):
        c = int(np.floor((s0 + W / 2) / fs + 1e-9))
        if c >= n_tok:
            continue
        x = X[s0:s0 + W]
        mu = x.mean(axis=0)
        Xc = x - mu
        if gram == "stretch":
            C = G[i0[i]].copy()
            for j in range(i0[i] + 1, i1[i]):
                C += G[j]
            C -= W * np.outer(mu, mu)
        else:
            C = Xc.T @ Xc
        _, V = np.linalg.eigh(C)
        v, fr = TF._prominences(Xc @ V[:, ::-1][:, :TF.BC.N_COMPONENTS], fs)
        a[c] = v.max()
        f[c] = fr[int(np.argmax(v))]
    return a, f



@dataclass(frozen=True)
class Breath:
    """Breathing channels of ``series_grid_multi``: FarSense and breathing-line windows / hops (s), ``dedupe`` = one
    run of each on the swing-removed ratio for both of its channels (False: the deployed split -- rpm and bs_f on the
    raw ratio, pk_w and bs_w on the swing-removed one), ``extra_br`` = append the STFT br_pk, br_com, br_f."""
    fs_win: float = 10.0
    fs_hop: float = 2.0
    bs_win: float = 20.0
    bs_hop: float = 4.0
    dedupe: bool = True
    extra_br: bool = False


V1_CHANNELS = ["s025", "s2", "lgrow", "g15_res", "sT", "u_g15v", "pk_w", "bs_w", "rpm", "bs_f", "plf_res", "plf_g", "swing_ab"]


def series_grid_multi(G: dict[str, Any], breaths: dict[str, Breath], n: int = WINDOW_S) -> dict[str, Any] | None:
    """The deployed 13 channels on the 40 Hz grid with an n-token window, the non-breathing part computed once and
    the breathing part per entry of ``breaths``: {"X": {name: (13 or 16, n) matrix}, "rate", "T", "w"}."""
    fs = FS
    g, fab, rate = resample40(G["h1"] / G["h0"], G["tt"])
    if not np.isfinite(g).all():
        return None
    A = np.abs(g)
    S: dict[str, np.ndarray] = {}
    st = {}
    for nm, lag in (("s025", 0.25), ("s2", 2.0), ("s5", 5.0)):
        L = int(round(lag * fs)); st[nm] = per_sec(TF._step(g, A, L), L, fs, n)
    S["s025"], S["s2"] = st["s025"], st["s2"]
    with np.errstate(divide="ignore", invalid="ignore"):
        S["lgrow"] = np.where((st["s5"] > 0) & (st["s025"] > 0), np.log(st["s5"] / st["s025"]), np.nan)
    T = TF.swing_period(g, A, fs)
    S["sT"] = per_sec(TF._step(g, A, T), T, fs, n)
    z, V, mu = TF.fast_subspace(g, fs)
    res = z - (z @ V) @ V.conj().T + mu
    S["plf_res"] = plf(res, T, fs, n)
    S["plf_g"] = plf(g, T, fs, n, A)
    a = TF.swing_alpha(g, T, fs)
    ab = TF.swing_alpha(g, T, fs, band=True)
    w = max(a, ab)
    S["swing_ab"] = np.full(n, ab)
    gg, _, _ = resample40(TF.gated8(G["full1"], G["live"]) / G["h0"], G["tt"])
    L2 = int(round(af8.P90_LAG * fs))
    zg, Vg, mug = TF.fast_subspace(gg, fs)
    resg = zg - (zg @ Vg) @ Vg.conj().T + mug
    Ar = np.abs(resg)
    S["g15_res"] = per_sec(TF._step(resg, Ar, L2), L2, fs, n)
    u = resg - a * sync_average(resg, T)
    S["u_g15v"] = per_sec(TF._med(np.abs(u[L2:] - u[:-L2]) / (Ar[L2:] + Ar[:-L2])), L2, fs, n)
    gw = g - w * sync_average(g, T) if w != 0 else g
    out = {}
    for name, b in breaths.items():
        B = dict(S)
        if b.dedupe:
            B["pk_w"], B["rpm"] = farsense_series(gw, fab, fs, n, b.fs_win, b.fs_hop, rpm=True)
            B["bs_w"], B["bs_f"] = bs_series(gw, fs, n, b.bs_win, b.bs_hop)
        else:
            pk, B["rpm"] = farsense_series(g, fab, fs, n, b.fs_win, b.fs_hop, rpm=True)
            B["pk_w"] = pk if w == 0 else farsense_series(gw, fab, fs, n, b.fs_win, b.fs_hop, rpm=False)[0]
            bs_all, B["bs_f"] = bs_series(g, fs, n, b.bs_win, b.bs_hop)
            B["bs_w"] = bs_all if w == 0 else bs_series(gw, fs, n, b.bs_win, b.bs_hop)[0]
        ch = list(V1_CHANNELS)
        if b.extra_br:
            B.update(breathing(gw, fab, fs, n, BREATH_FRAME_S)); ch += ["br_pk", "br_com", "br_f"]
        out[name] = np.array([B[c] for c in ch], dtype=float)
    return {"X": out, "rate": rate, "T": T / fs, "w": w}


# ----------------------------------------------------------------------------------------------- the window
def series_grid(G: dict[str, Any], cfg: Config = Config(), timings: dict[str, float] | None = None
                ) -> dict[str, Any] | None:
    """The 12 channels (n = cfg.tokens values each) of one window's grid (``tfm_phys_fast.load_grid`` /
    ``grid_from_frames``); None when the ratio is not finite. Also returns T (s), w, the swing shares and the
    effective CSI rate (``usable(out["rate"])`` before using the window)."""
    import time
    tm = timings if timings is not None else {}
    c0 = [time.perf_counter()]

    def lap(name: str) -> None:
        now = time.perf_counter(); tm[name] = tm.get(name, 0.0) + now - c0[0]; c0[0] = now

    n = cfg.tokens; fs = FS
    tt = G["tt"]
    g, fab, rate = resample40(G["h1"] / G["h0"], tt)
    if not np.isfinite(g).all():
        return None
    A = np.abs(g)
    lap("resample 40 Hz")
    S: dict[str, np.ndarray] = {}
    st = {}
    for nm, lag in (("s025", 0.25), ("s2", 2.0), ("s5", 5.0)):
        L = int(round(lag * fs)); st[nm] = per_sec(TF._step(g, A, L), L, fs, n)
    S["s025"], S["s2"] = st["s025"], st["s2"]
    with np.errstate(divide="ignore", invalid="ignore"):
        S["lgrow"] = np.where((st["s5"] > 0) & (st["s025"] > 0), np.log(st["s5"] / st["s025"]), np.nan)
    T = TF.swing_period(g, A, fs)
    S["sT"] = per_sec(TF._step(g, A, T), T, fs, n)
    lap("motion + swing period")
    z, V, mu = TF.fast_subspace(g, fs)
    res = z - (z @ V) @ V.conj().T + mu
    S["plf_res"] = plf(res, T, fs, n)
    S["plf_g"] = plf(g, T, fs, n, A)
    a = TF.swing_alpha(g, T, fs)
    ab = TF.swing_alpha(g, T, fs, band=True)
    w = max(a, ab)
    S["swing_ab"] = np.full(n, ab)
    lap("repeat share + swing share")
    gg, _, _ = resample40(TF.gated8(G["full1"], G["live"]) / G["h0"], tt)
    L2 = int(round(af8.P90_LAG * fs))
    zg, Vg, mug = TF.fast_subspace(gg, fs)
    resg = zg - (zg @ Vg) @ Vg.conj().T + mug
    Ar = np.abs(resg)
    S["g15_res"] = per_sec(TF._step(resg, Ar, L2), L2, fs, n)
    u = resg - a * sync_average(resg, T)
    S["u_g15v"] = per_sec(TF._med(np.abs(u[L2:] - u[:-L2]) / (Ar[L2:] + Ar[:-L2])), L2, fs, n)
    lap("reflection")
    gb = g - w * sync_average(g, T) if (cfg.swing_removed and w != 0) else g
    S.update(breathing(gb, fab, fs, n, cfg.breath_frame_s))
    lap("breathing STFT")
    return {"S": S, "T": T / fs, "swing_a": a, "swing_ab": ab, "w": w, "rate": rate}


def matrix(S: dict[str, np.ndarray]) -> np.ndarray:
    return np.array([S[c] for c in CHANNELS], dtype=float)


def series(path, t0: float, t1: float, index=None, cfg: Config = Config(), timings: dict[str, float] | None = None
           ) -> dict[str, Any] | None:
    """``series_grid`` of the window [t0, t1) s of a capture file (frames of the uniform set)."""
    from pathlib import Path
    from backend import mtk
    p = Path(path)
    idx = index if index is not None else mtk.MTKIndex(p)
    return series_grid(TF.load_grid(p, idx, t0, t1), cfg, timings)
