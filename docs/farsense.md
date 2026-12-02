# FarSense and this pipeline

Zeng, Wu, Xiong, Yi, Gao, Zhang — *FarSense: Pushing the Range Limit of
WiFi-based Respiration Sensing with CSI Ratio of Two Antennas*, IMWUT 3(3):121,
September 2019. [arXiv 1907.03994](https://arxiv.org/abs/1907.03994),
[ACM DL](https://dl.acm.org/doi/10.1145/3351279).

`backend/farsense.py` is a step-for-step copy of the paper's pipeline. In the
final model it supplies two of the 13 channels (`backend/tfm_phys.py`):

* `pk_w` — the normalised first-peak height of the BNR-weighted
  autocorrelation, after `w` × the swing-phase average is subtracted (so a
  rotating fan's swing does not read as a breath; with no fan `w = 0`);
* `rpm` — the breathing rate from the same peak.

Both are computed every 2 s on 10-s windows and held for 2 s
(`backend/tfm_phys_fast.py` `farsense_pk`, which rearranges the arithmetic of
`backend/tfm_series.py` `_fs_windows` for the board). This note records what
the paper does, where the copy differs, and what the copy did on the
September data when it was tried alone as a breathing detector (§3, §5); the
model's channels are those numbers fed to the Transformer, not a threshold.

> **Settings the model uses** differ from the paper: window 10 s (paper 12),
> band 10–30 rpm (paper 10–37), keep ≥ 0.65 × best (paper 0.7), 200 θ steps
> (paper 100), Savitzky-Golay 1.0 s cubic (paper unstated), no high-pass, no
> motion gate and no peak gate (the network weighs the values). They are
> `farsense.py`'s module constants (set 2026-09-22); §3 and §5 below were
> measured at the paper's values and the variants named there.

## 1. What FarSense does

**The problem it solves.** Respiration sensing from CSI amplitude works to
2–4 m and then dies in noise; CSI phase is unusable because every packet
carries a random offset (CFO, SFO, packet-detection delay). Existing
"blind spots" — positions where the chest moves the signal but the amplitude
does not change — come from the same place.

**The two ideas.**

1. **The ratio of two antennas' CSI** (Sec. 4). Both receive chains share
   one oscillator, so the random per-packet phase `e^{-jθ}` is identical on
   both and divides out. Amplitude impulse noise, which is also common to the
   chains, divides out too. What is left is a complex number whose phase is
   finally meaningful. Their Sec. 3 measurement: a metal plate moving 29 cm
   at 5.5 m LoS shows 5 clear Fresnel peaks in the amplitude *ratio* and none
   readable in either raw amplitude.
2. **The CSI-ratio model** (Sec. 4.2). With `H = H_s + A·e^{-j2πd/λ}` on each
   antenna and `Δd` between the antennas constant for a small motion, the
   ratio is a Möbius transform `(AZ+B)/(CZ+D)` of the unit-circle rotation
   `Z`. Möbius maps circles to circles, so:
   - **P1** a reflection-path change of several wavelengths traces a circle;
   - **P2** the rotation is clockwise when the static path dominates the
     dynamic one (the usual case) and reverses when it does not;
   - **P3** a change of less than one wavelength traces an arc whose angle
     matches the path change — a 5–12 mm chest at λ = 5.7 cm is an arc of
     roughly 60–150°.

**Extracting the breath** (Sec. 5.2). A point `a + bi` projected on an axis
at angle θ is `a cos θ + b sin θ` — a linear combination of I and Q, of which
"pick the better of amplitude and phase" (FullBreathe) is the special case
θ ∈ {0, π/2}. They sweep θ over 100 values and keep, per subcarrier, the
projection with the largest **breathing-to-noise ratio (BNR)**: energy of the
strongest FFT bin inside 10–37 bpm over the energy of the spectrum, on a 12 s
window zero-padded to 8192 points. Periodicity, not variance: at range the
arc is gone and the largest-variance axis is the noise axis.

**Rate** (Sec. 6.4). Autocorrelate each subcarrier's pattern (the biased
estimator, Eq. 10); sum the autocorrelations weighted by BNR over the
subcarriers whose BNR is above 0.7 × the best (Eq. 11); the lag of the first
peak is the period. A motion detector (Li et al. 2018's speed spectrum, fed
the ratio) blanks windows with large motion; a Savitzky-Golay filter smooths
each subcarrier first.

**Setup and result.** Intel 5300, 1 Tx antenna, 2 Rx antennas, 5.24 GHz /
20 MHz / 30 subcarriers, **100 packets per second**, MATLAB on a laptop
(0.54 s per 30-subcarrier sweep). Ground truth from a respiration belt.
Detection = rate within 0.5 bpm; sensing range = farthest distance with
≥ 95 % detection. HRD (amplitude) < 2.9 m, FullBreathe 3.7 m, FarSense
> 8 m; mean error 0.28 bpm at 6 m, 0.64 at 9 m; through one wall 0.34 bpm;
ceiling-mounted over a bed under a quilt < 0.3 bpm in every posture.

**No public code.** The authors released none; the only public reference is
`citysu/csiread`'s `examples/csiratioA.py`, which plots `|csi[..., 0, 0] /
csi[..., 1, 0]|` live and nothing more. The copy here is from the paper.

## 2. Where the copy differs from the paper

| | FarSense | This repo |
|---|---|---|
| Base signal | ratio of two **Rx** antennas, same NIC | ratio of the AP's two **Tx** chains at one Rx chain (`backend/mtk.py`): the same per-packet phase divides out; the Rx-pair on the MT7921 is 5.7× noisier per frame and is not used |
| Phase usable | yes, that is the point | yes, same reason |
| Subcarriers | 30 of a 20 MHz channel | 245 of an 80 MHz channel |
| Packet rate | 100 Hz | ≈42 Hz (0.02 s stimulus; 19.6 Hz on the September captures of §3) |
| Range | up to 8–9 m | 1.2–3 m in every labelled capture |
| Motion gate | speed spectrum of Li et al. 2018 | fractional change of the ratio, median over the window (`presence.fractional_motion`); off in the model |
| Smoothing | Savitzky-Golay, window unstated | Savitzky-Golay 1.0 s cubic, numpy (`farsense.savgol`, matches scipy to 4e-14) |
| Axis choice | sweep θ, keep max **BNR** | the same, 200 angles |
| Subcarrier weight | BNR, keep those > 0.7 × best | BNR, keep those ≥ 0.65 × best |
| Rate | first peak of the BNR-weighted autocorrelation sum, 12 s window | the same, 10 s window |
| Ground truth | respiration belt | camera (presence only); no rate reference exists in the corpus |

## 3. What the copy does on our data

Measured at the paper's settings (12 s window, 10–37 bpm, 100 angles, 8192-point
FFT, keep > 0.7 × best, S-G 0.5 s cubic, gate at |Δr|/|r| > 0.25). MIMO
2×1, all labelled September captures with a camera sidecar (43 captures,
~11 700 stationary windows).

**Synthetic check** (a 3 % chest along a random axis per subcarrier, 3 %
complex noise, 19.6 Hz): the rate is recovered within 0.5 rpm in > 95 % of
windows at 12, 15, 25, 30 and 36 rpm, including a chest purely along the
imaginary axis where |r| is flat; the refinement removes the +0.2 rpm lean
the biased autocorrelation carries. An empty synthetic room still gets a
rate in 60 % of windows, by design.

**Real captures, window by window, camera-occupied vs camera-empty:**

| score | AUC | median occupied | median empty |
|---|---|---|---|
| normalised first-peak height | 0.54 | −0.011 | −0.028 |
| best BNR | 0.69 | 0.0137 | 0.0111 |
| subcarriers kept (> 0.7 × best) | 0.68 | 58 | 35 |

A **threshold on the normalised peak** buys at best 59 % balanced accuracy
(recall 0.34 / specificity 0.84 at 0.10). In other words, on this link the
paper's rate reads a period in the empty room about as readily as with an
occupant, and the median peak behind an occupied rate is *negative* — the
autocorrelation is reading a drift's slope, not a breath.

Per capture the picture is uneven: a handful of still captures carry a
clear breath (peak 0.13–0.46, rate 15–22 rpm, 40–64 % of windows within
±1 rpm of the capture median), most do not (peak ≈ 0, rate scattered across
the band), and no empty capture stays quiet. The captures that work are
not distinguished by distance or activity label.

## 4. What the model took from it

The rate alone is not a respiration monitor on this link (§3, §5), and the
model does not use it as one. What carried over:

1. **The ratio.** Every channel of the final model is computed from a ratio
   of the two chains' CSI, for the paper's reason: the per-packet phase and
   the common gain divide out.
2. **Projection with maximal periodicity.** The BNR sweep chooses the axis by
   periodicity rather than variance; `pk_w` and `rpm` are its outputs.
3. **Evidence, not a verdict.** BNR and the peak are weak presence scores on
   their own (AUC 0.54–0.78 below) but carry information the motion channels
   do not (a still occupant), so they go into the network beside the motion,
   breathing-line and machine channels instead of being thresholded.

## 5. Variants

Same corpus, same scoring, four settings of the two knobs the paper did not
need. "Rate stable" is the fraction of a capture's rated windows within
±1 rpm of that capture's median rate, averaged over captures with ≥ 30
stationary windows — a proxy for "is the number the same from window to
window", since no belt exists to compare against.

| window | high-pass | AUC peak | AUC BNR | AUC kept | best balanced acc. (peak >) | captures with median peak > 0.1 | rate stable, occupied | rate stable, empty |
|---|---|---|---|---|---|---|---|---|
| 12 s (paper) | off (paper) | 0.54 | 0.69 | 0.68 | 0.59 (0.18) | 7 / 29 | 0.28 | 0.19 |
| 12 s | 0.1 Hz | 0.55 | 0.73 | 0.68 | 0.61 (0.18) | 7 / 29 | 0.30 | 0.18 |
| 30 s | off | 0.56 | 0.73 | 0.61 | 0.62 (0.14) | 9 / 28 | 0.30 | 0.19 |
| 30 s | 0.1 Hz | 0.54 | **0.78** | 0.66 | 0.63 (0.10) | 10 / 28 | 0.43 | 0.35 |

Neither knob rescues the **rate**: the peak's AUC stays at 0.54–0.56 in
every setting, and the longer window with the high-pass makes the rate more
self-consistent in the *empty* room too (0.19 → 0.35), which is the
signature of a filter shaping noise into a period rather than of a breath
being found. What the knobs do improve is **BNR as a presence score**, from
0.69 to 0.78 — still short of the motion detectors of the time, and
measured here without any calibration, which is the one thing in its
favour.

So the paper's rate estimator, at this packet rate and window, is not a
respiration monitor on this link; its projection and its peak are kept as
evidence for the network (§4).
