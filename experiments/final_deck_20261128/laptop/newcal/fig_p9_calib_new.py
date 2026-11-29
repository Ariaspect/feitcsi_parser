"""11-28 copy for the new calibration (user: "9쪽 ... 그림도 다시 그려줘"): after = (x - median of the room's mb pick) / the training
rooms' floor MAD (w 0); data calib_viz_new.csv (lg embed/cy_calib_viz_new.py); no suptitle.
Page 8 chart (user 11-26: "8페이지에 환경별 보정 전 후 차이 visualization, 7페이지랑 비슷한 느낌"): for the three rooms,
each KPI#1 minute's value (median over its 61 s) of three calibrated features before and after the empty-room calibration,
빈방 vs 사람 있음. Calibration = the deck's label-free reference (each room's 5 lowest-P minutes, cy_lowp5 pass 2), MAD shrunk
toward the training pool as in the model. Dashed line = the one shared threshold that best splits all three rooms (balanced
accuracy in the panel). Data: calib_viz.csv (lg ml_lab/scripts/cy_calib_viz.py). Style as p7/fig_p7d.py."""
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({"font.family": "Noto Sans CJK KR", "axes.unicode_minus": False, "axes.edgecolor": "#444444",
                     "axes.linewidth": 0.9, "grid.color": "#dddddd", "xtick.labelsize": 9.5, "ytick.labelsize": 9.5})
d = pd.read_csv("calib_viz_new.csv"); d = d[(d.obj == 0) & (d.calibrated == 1)]
FEAT = [("s025", "순간 변화량"), ("s2", "이동 변화량"), ("sT", "주기 차이")]
ROOMS = [("env1", "작은 방\n(KAIST 연구실1)"), ("env2", "큰 방\n(KAIST 연구실2)"), ("env3", "가정집 환경\n(LG 실생활룸)")]
EMPTY, PER = "#9AA5B1", "#2166AC"


def best(x, y):
    bt, bb = None, -1
    for t in np.unique(x):
        p = x > t; b = 0.5 * (p[y == 1].mean() + (~p[y == 0]).mean())
        if b > bb: bb, bt = b, t
    return bt, bb


fig, axes = plt.subplots(2, 3, figsize=(15, 7.34), dpi=200)
for j, (ch, name) in enumerate(FEAT):
    g = d[d.ch == ch]
    for i, (col, rowname) in enumerate((("raw", "보정 전"), ("cal_new", "보정 후"))):
        ax = axes[i, j]; pos = []
        for k, (rm, _) in enumerate(ROOMS):
            for h, (yy, c) in enumerate(((0, EMPTY), (1, PER))):
                v = g[(g.room == rm) & (g.y == yy)][col].to_numpy(); x = k * 3 + h
                bp = ax.boxplot(v, positions=[x], widths=0.7, patch_artist=True, showfliers=False, whis=(5, 95),
                                medianprops=dict(color="white", lw=1.6), boxprops=dict(facecolor=c, edgecolor=c),
                                whiskerprops=dict(color=c, lw=1.1), capprops=dict(color=c, lw=1.1))
                jit = np.random.default_rng(k * 7 + h).uniform(-0.22, 0.22, len(v))
                ax.scatter(x + jit, v, s=5, color=c, alpha=0.35, lw=0, zorder=3)
        t, b = best(g[col].to_numpy(), g.y.to_numpy())
        ax.axhline(t, color="#C0392B", ls="--", lw=1.3, zorder=4)
        ax.text(0.99, 0.97, f"공통 기준선 하나로 구분: {100 * b:.1f}%", transform=ax.transAxes, ha="right", va="top", fontsize=9.5,
                color="#C0392B", weight="bold", bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
        ax.set_xticks([0.5, 3.5, 6.5]); ax.set_xticklabels([n for _, n in ROOMS] if i == 1 else ["", "", ""])
        ax.set_xlim(-0.8, 7.8)
        if i == 1:
            lo, hi = np.percentile(g[col], [1, 99]); ax.set_ylim(min(lo, -3) - 1, hi * 1.08)
            ax.axhline(0, color="#555555", lw=0.8, zorder=2)
        if j == 0: ax.set_ylabel("원래 값 (로그)" if i == 0 else "빈 방 기준 보정 값", fontsize=10, color="#555555")
        if i == 0: ax.set_title(name, fontsize=13, weight="bold", loc="left")
for i, rn in enumerate(("보정 전", "보정 후")):
    axes[i, 0].annotate(rn, xy=(-0.30, 0.5), xycoords="axes fraction", rotation=90, ha="center", va="center", fontsize=13, weight="bold", color="#333333")
# no suptitle: the slide carries its own title
fig.legend(handles=[Patch(color=EMPTY, label="빈방"), Patch(color=PER, label="사람 있음"),
                    Line2D([], [], color="#C0392B", ls="--", lw=1.3, label="세 방 공통 기준선")],
           loc="upper right", ncol=3, frameon=False, fontsize=10.5, bbox_to_anchor=(0.995, 0.985))
fig.text(0.01, 0.006, "※ 보정 기준: 판정할 방에서 움직임, 호흡이 가장 작은 5분의 중앙값 (라벨 없이 자동 선택), 크기는 학습한 방들의 MAD. 상자는 5~95% 범위, 흰 선은 중앙값. "
         "보정 전에는 방마다 빈방 높이가 달라 한 기준선으로 나누기 어렵고, 보정 후에는 세 방의 빈방이 0 근처로 모임.", fontsize=9, color="#666666")
fig.tight_layout(rect=(0.02, 0.035, 1, 0.95), h_pad=1.2, w_pad=1.6)
out = sys.argv[1] if len(sys.argv) > 1 else "p8_calib_before_after.png"
fig.savefig(out, facecolor="white"); print("saved", out)
