"""11-28 (user: "9쪽, 10쪽, 11쪽에서 보정관련 바뀌거나 추가된 내용 있으면 넣어주고 그림도 다시 그려줘"): reference = the 5 minutes with the lowest motion and breathing ranks (no labels), scale = the training rooms' MAD.
The Transformer pipeline as a picture only (user 11-25: "글 설명은 넣지 말고 그림만"): stage boxes with their names,
the 13 features as chips under their group, the calibration and network as stacked blocks, the verdict as two coloured
chips. Same layout and colours as tfm_pipeline.py / the deck's E2E pipeline (page 37); no fan-specific words.
11-26 (user: "바뀐 파이프라인대로 9쪽 그림 다시"): one model (seed 3) instead of the 5-seed mean; the empty-room reference is
the 5 minutes with the lowest presence probability, picked without labels.
11-26 later: the ⑧ output box removed (Transformer straight into the verdict, now ⑧); feature chips named as deck page 4
(the hidden variants folded into their base names; 반복 뺀 반사 변화 -> 신호 반사 세기 및 변화율).
11-26 later still (user: "사진속 feature 명만 드러나게"): only the 8 names on deck page 4 are shown (가짜 호흡 비율 and
넓은 반사 변화 dropped from the chips); three equal lanes, chip widths follow the name length.
Then "60초 창" and "60 토큰" to match the deck's 60 s wording (the model window is really 61 s, 61 tokens)."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.family"] = "Noto Sans CJK KR"
plt.rcParams["axes.unicode_minus"] = False
INK = "#1F2933"
C_IN, BG_IN = "#2F6DB5", "#EAF2FB"
C_MD, BG_MD = "#6A4FB3", "#F2EFFA"
C_OUT, BG_OUT = "#C96A12", "#FDF1E6"
C_CAL, BG_CAL = "#1F8A70", "#F4FBF8"
OCC_BG, OCC_FG, EMP_BG, EMP_FG = "#CFEBD7", "#1F6E43", "#F7D0CF", "#A23B3B"
fig = plt.figure(figsize=(20, 11.5), dpi=150)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 200); ax.set_ylim(0, 115); ax.axis("off"); fig.patch.set_facecolor("white")


def rbox(x, y, w, h, fc, ec, lw=1.6, ls="-", r=1.2, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))


def label(x, y, w, h, s, ec, fc="white", fs=13.5, color=None, bold=True, lw=1.6, ls="-", r=1.2):
    rbox(x, y, w, h, fc, ec, lw=lw, ls=ls, r=r, z=2)
    ax.text(x + w / 2, y + h / 2, s, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", color=color or ec, zorder=3, linespacing=1.6)


def arrow(p0, p1, color=INK, lw=1.8):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=16, color=color, lw=lw, zorder=4, shrinkA=0, shrinkB=0))


def line(pts, color=INK, lw=1.8):
    xs, ys = zip(*pts); ax.plot(xs, ys, color=color, lw=lw, zorder=4, solid_capstyle="round")


ax.text(3, 108.5, "Transformer 사람 감지 파이프라인", fontsize=24, fontweight="bold", color=INK, va="center")
for x, w, bg, c, en, ko in ((2, 51, BG_IN, C_IN, "INPUT", "입력"), (56, 102, BG_MD, C_MD, "MODEL", "모델"), (161, 37, BG_OUT, C_OUT, "OUTPUT", "출력")):
    rbox(x, 2, w, 99, bg, bg, lw=0, r=2.0, z=0)
    ax.text(x + 2.5, 97.6, en, fontsize=16, fontweight="bold", color=c, va="center")
    ax.text(x + 2.5 + len(en) * 2.35, 97.6, ko, fontsize=14, color=c, va="center")

# ---------------------------------------------------------------- INPUT
IN = [(80, "① CSI 캡처 (60초 창)"), (61, "② 송신 안테나 비율  h1 / h0"), (42, "③ 균일 격자 + 반사 신호"), (23, "④ 반복 주기 T")]
for y, s in IN:
    label(6, y, 43, 11, s, C_IN, fs=14)
for (y0, _), (y1, _) in zip(IN[:-1], IN[1:]):
    arrow((27.5, y0), (27.5, y1 + 11))
label(6, 4, 43, 11, "기준 5분 = 움직임, 호흡이 가장 작은 5분\n(라벨 없이 자동 선택)", C_CAL, fc=BG_CAL, fs=12.5, ls="--")

# ---------------------------------------------------------------- MODEL
LX, LW, CX, CW, TX, TW = 59.5, 57.5, 120, 16.5, 139.5, 16.5
for x, w, s, c in ((LX, LW, "⑤ 물리 특징 (1초마다)", C_MD), (CX, CW, "⑥ 빈 방 보정", C_CAL), (TX, TW, "⑦ Transformer", C_MD)):
    ax.text(x + w / 2, 93.5, s, ha="center", fontsize=12.5, fontweight="bold", color=c)
lanes = [("움직임 감지", [["순간 변화량", "이동 변화량", "변화 증가율"]], 73, 16),
         ("호흡 감지", [["호흡 세기", "호흡수"]], 51, 16),
         ("비인체 구분", [["주기 차이", "반복 움직임 비율", "신호 반사 세기 및 변화율"]], 29, 16)]
line([(57.5, 89), (57.5, 29 + 8)], color=C_MD)
for name, rows, y, h in lanes:
    cy = y + h / 2
    arrow((57.5, cy), (LX, cy), color=C_MD)
    rbox(LX, y, LW, h, "white", C_MD, z=2)
    ax.text(LX + 1.6, y + h - 2.6, name, ha="left", va="center", fontsize=12.5, fontweight="bold", color=C_MD, zorder=3)
    for ri, row in enumerate(rows):
        n = len(row); gap = 1.2; free = LW - 3.2 - gap * (n - 1); wt = [len(s) + 3 for s in row]; x = LX + 1.6
        for ci, s in enumerate(row):
            cw = free * wt[ci] / sum(wt); yy = y + 3.4 - ri * 7.6
            label(x, yy, cw, 6.0, s, "#B9AEE0", fc=BG_MD, fs=11, color=INK, bold=False, lw=1.1, r=0.9); x += cw + gap
    arrow((LX + LW, cy), (CX, cy), color=C_MD)
line([(49, 47.5), (53.5, 47.5), (53.5, 89), (57.5, 89)])
line([(49, 28.5), (53.5, 28.5), (53.5, 47.5)])
top, bot = 89, 29
rbox(CX, bot, CW, top - bot, "white", C_CAL, z=2)
steps = ["log", "− 기준 5분 중앙값", "÷ 학습 방 MAD"]
for i, s in enumerate(steps):
    yy = top - 18 - i * 14
    label(CX + 1.2, yy, CW - 2.4, 7, s, C_CAL, fc=BG_CAL, fs=10.5, color=INK, bold=False, lw=1.1, r=0.9)
    if i: arrow((CX + CW / 2, yy + 7 + 7), (CX + CW / 2, yy + 7), color=C_CAL)
ax.text(CX + CW / 2, top - 6, "신호 세기 특징", ha="center", va="center", fontsize=10.5, fontweight="bold", color=C_CAL, zorder=3)
line([(49, 9.5), (CX + CW / 2, 9.5)], color=C_CAL); arrow((CX + CW / 2, 9.5), (CX + CW / 2, bot), color=C_CAL)
arrow((CX + CW, (top + bot) / 2), (TX, (top + bot) / 2), color=C_MD)
rbox(TX, bot, TW, top - bot, "white", C_MD, z=2)
blocks = ["60 토큰 × 26", "Linear → 16", "+ 위치 · CLS", "인코더 1층", "CLS → logit"]
for i, s in enumerate(blocks):
    yy = top - 12 - i * 11
    label(TX + 1.2, yy, TW - 2.4, 6.5, s, "#B9AEE0", fc=BG_MD if i < 4 else "#E4DDF7", fs=10.5, color=C_MD if i == 4 else INK, bold=i == 4, lw=1.1, r=0.9)
    if i: arrow((TX + TW / 2, yy + 6.5 + 4.5), (TX + TW / 2, yy + 6.5), color=C_MD)
arrow((TX + TW, (top + bot) / 2), (164, (top + bot) / 2))

# ---------------------------------------------------------------- OUTPUT
label(164, 51.5, 31, 15, "⑧ 판정  P > 0.5", C_OUT, fs=15.5, lw=2.6)
label(165, 26, 13.5, 14, "재실", OCC_FG, fc=OCC_BG, fs=18)
label(180.5, 26, 13.5, 14, "부재", EMP_FG, fc=EMP_BG, fs=18)
line([(179.5, 51.5), (179.5, 46)], color=C_OUT); line([(171.75, 46), (187.25, 46)], color=C_OUT)
arrow((171.75, 46), (171.75, 40), color=C_OUT); arrow((187.25, 46), (187.25, 40), color=C_OUT)
ax.text(171.75, 22.5, "P > 0.5", ha="center", va="center", fontsize=11, color=OCC_FG)
ax.text(187.25, 22.5, "P ≤ 0.5", ha="center", va="center", fontsize=11, color=EMP_FG)
fig.savefig(sys.argv[1], dpi=150, facecolor="white"); print("saved", sys.argv[1])
