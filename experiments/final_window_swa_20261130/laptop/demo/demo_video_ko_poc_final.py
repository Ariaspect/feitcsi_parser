"""(11-30 final: the final model -- trained on the whole 61-s window with SWA, seed 0, one P per window -- from
scratchpad final/scn_D.csv (p_final = lg cy_v2_eval v1_full_swa s0 scn_D p_base); user "그래 이 방식으로 갱신하자".)
(11-30: the crop-min verdict of the final deck -- P = the smallest of the four 40-s crops of the window, from
lg cy_deck_cropmin.py's scn_D.csv (p_cmin; its p_base equals demo_replay_s3.csv p13 to 1e-7); user "이 판정방식으로 demo
판정영상 다시 줘". Layout, PoC card (21 dB) and span unchanged.)
(11-26 later: named "Ours", video and judgments end at 6 min 45 s = 17:13:15; PoC threshold 21 dB = just above the
demo's empty-minute peak 20.5 dB, so the walking (peak 25.9 dB) is caught; user "poc 할 때 그냥 demo에서 큰 움직임이 잡힐 정도의 thr")
(11-26 copy: ours = seed 3 of the all-data 13F alone, demo_replay_s3.csv; user "데모영상 판정영상 다시 만들기")
The 11-23 demo judgment video (Korean, real time, 1-min window, demo_video_ko.py's layout) with the LG PoC's state as a
second card left of ours, no PoC chart; our model is named "Transformer 모델" instead of 13F (user 11-25). PoC = the replay
json of a threshold (default 264.9 dB, picked on env1 + env2 by cy_poc_thr.py); its card is scored against the person being in the
room at that instant (the PoC reports the current state), ours against the last minute as before.
Args: [poc suffix (_t265)] [threshold label] [note]. Out: demo_judgment_replay_1min_Transformer_PoC<suffix>_20261123_1x_ko.mp4."""
import sys, time, os, subprocess, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
OUT = "/tmp/claude-1000/-home-cyphy-feitcsi-parser-wt-ml/fa963124-939d-4e6f-93f8-1515da3c59dc/scratchpad/rtp"
SUF = sys.argv[1] if len(sys.argv) > 1 else "_t265"; THRL = sys.argv[2] if len(sys.argv) > 2 else "264.9"
NOTE = sys.argv[3] if len(sys.argv) > 3 else "환경 1·2 기준"
FR = f"{OUT}/demo_ko61_poc_final_frames{SUF}"; os.makedirs(FR, exist_ok=True)
for f in os.listdir(FR): os.remove(os.path.join(FR, f))
W = 61; wl = "최근 1분"
df = pd.read_csv(OUT + "/../final/scn_D.csv").rename(columns={"p_final": "p13"})[["t", "p13"]]
ts = lambda s: time.mktime(time.strptime("2026-11-23 " + s, "%Y-%m-%d %H:%M:%S"))
T0, T1 = ts("17:06:30"), ts("17:13:15")
df = df[(df.t >= T0) & (df.t <= T1)].reset_index(drop=True)
ENTER, EXIT, FAN = ts("17:07:30"), ts("17:11:40"), ts("17:10:00")
SCENES = [(ts("17:06:00"), "빈방"), (ts("17:07:30"), "사람 입장 후 걸어다님"), (ts("17:08:30"), "앉아 있음 (작은 움직임)"),
          (ts("17:10:00"), "회전 선풍기 켜고 앉아 있음"), (ts("17:11:30"), "선풍기 켠 채로 퇴실"), (ts("17:11:40"), "빈방 + 회전 선풍기")]
scene = lambda t: [s for a, s in SCENES if a <= t][-1]
PRE = ts("17:05:20")                                      # last movement before the demo (person leaving)
gt = lambda t: ((t - W < EXIT) and (t > ENTER)) or (t - W < PRE)   # ours: a person in any part of the window
now = lambda t: ENTER <= t < EXIT                                  # PoC: a person in the room at t
r = json.load(open(f"{OUT}/poc_demo{SUF}.json")); o = json.load(open(f"{OUT}/poc_off.json")); T00 = o["st0"] / 1e3 + o["off"]
EVT = np.array([T00 + e["t"] for e in r["events"]]); EVP = np.array([e["kind"] == "+" for e in r["events"]])
poc = lambda t: bool(EVP[np.searchsorted(EVT, t, side="right") - 1]) if np.searchsorted(EVT, t, side="right") else False
# pastel palette (user 11-25): 재실 = green, 부재 = red; dark text of the same hue on the pastel cards
BG = {True: "#CFEBD7", False: "#F7D0CF"}; FG = {True: "#1F6E43", False: "#A23B3B"}
TXT = {True: "#2E8B57", False: "#C2453F"}
GREY, LINE, PERSON, FANC = "#9aa5b1", "#6D5BD0", "#DDF1E2", "#F7D2A6"
plt.rcParams.update({"font.family": "Noto Sans CJK KR", "axes.unicode_minus": False})
x = (df.t - T0) / 60.0; span = (T1 - T0) / 60.0
ticks = [0] + [(ts(f"17:{m:02d}:00") - T0) / 60 for m in range(7, 14)]
okP, okM = [], []
for k, rw in df.iterrows():
    t = rw.t; g = gt(t); gn = now(t); p = rw.p13; occ = p > 0.5; po = poc(t)
    okM.append(occ == g); okP.append(po == gn)
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100); fig.patch.set_facecolor("white")
    fig.text(0.04, 0.83, time.strftime("%H:%M:%S", time.localtime(t)), fontsize=44, weight="bold")
    fig.text(0.04, 0.765, scene(t), fontsize=18)
    fig.text(0.04, 0.705, f"Ours 정답 ({wl}): " + ("재실" if g else "부재"), fontsize=13.5, color=TXT[g], weight="bold")
    fig.text(0.04, 0.655, "PoC 정답 (현재): " + ("재실" if gn else "부재"), fontsize=13.5, color=TXT[gn], weight="bold")
    # PoC card (left)
    ax = fig.add_axes([0.40, 0.62, 0.26, 0.33]); ax.axis("off"); fg = FG[po]
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.06", fc=BG[po], ec=fg, lw=1.2, transform=ax.transAxes))
    ax.text(0.08, 0.82, "LG PoC", color=fg, fontsize=18, weight="bold", transform=ax.transAxes, va="center")
    ax.text(0.08, 0.47, "재실" if po else "부재", color=fg, fontsize=34, weight="bold", transform=ax.transAxes, va="center")
    pass   # no note under the PoC verdict (user 11-26: "poc 결과 상자에 글 그냥 지워줘")
    # our card (right)
    ax = fig.add_axes([0.69, 0.62, 0.27, 0.33]); ax.axis("off"); fg = FG[bool(occ)]
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.06", fc=BG[bool(occ)], ec=fg, lw=1.2, transform=ax.transAxes))
    ax.text(0.08, 0.82, "Ours", color=fg, fontsize=16, weight="bold", transform=ax.transAxes, va="center")
    ax.text(0.92, 0.82, f"P {p:.2f}", color=fg, fontsize=20, weight="bold", ha="right", transform=ax.transAxes, va="center")
    ax.text(0.08, 0.47, "재실" if occ else "부재", color=fg, fontsize=34, weight="bold", transform=ax.transAxes, va="center")
    ax.add_patch(plt.Rectangle((0.08, 0.17), 0.84, 0.06, color=fg, alpha=0.18, transform=ax.transAxes))
    ax.add_patch(plt.Rectangle((0.08, 0.17), 0.84 * p, 0.06, color=fg, alpha=0.85, transform=ax.transAxes))
    # our chart only
    ax = fig.add_axes([0.06, 0.09, 0.9, 0.44])
    ax.axvspan((ENTER - T0) / 60, (EXIT - T0) / 60, color=PERSON, alpha=0.9, label="사람 있음")
    ax.axvspan((FAN - T0) / 60, span, ymin=0.92, ymax=1.0, color=FANC, alpha=0.95, label="회전 선풍기 켜짐")
    m = df.index <= k
    ax.plot(x[m], df.p13[m], color=LINE, lw=2.2, label="Ours P (최근 1분 창)")
    ax.axhline(0.5, color=GREY, ls="--", lw=1)
    ax.axvline(x[k], color="#333", lw=1)
    ax.set_xlim(0, span); ax.set_ylim(-0.02, 1.08)
    ax.set_xticks(ticks); ax.set_xticklabels([time.strftime("%H:%M:%S" if i == 0 else "%H:%M", time.localtime(T0 + 60 * v)) for i, v in enumerate(ticks)])
    ax.set_ylabel("P(재실)"); ax.legend(loc="center left", fontsize=11, ncol=1, frameon=False, bbox_to_anchor=(0.0, 0.62))
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.savefig(f"{FR}/f{k:04d}.png"); plt.close(fig)
okP, okM = np.array(okP), np.array(okM)
print(f"frames {len(df)}  Ours correct {100 * okM.mean():.1f} %  PoC correct {100 * okP.mean():.1f} %")
mp4 = f"{OUT}/demo_judgment_replay_1min_Ours_final_PoC{SUF}_0645_20261123_1x_ko.mp4"
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "0.2", "-i", f"{FR}/f%04d.png", "-vf", "fps=30,format=yuv420p",
                "-c:v", "libx264", "-crf", "20", mp4], check=True)
print(mp4, os.path.getsize(mp4) // 1024, "KB")
