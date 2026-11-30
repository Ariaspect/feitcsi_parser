"""11-30 final-recipe update of the 보정수정후 deck (user: "그래 이 방식으로 갱신하자"): every number from the deployed
seed-0 net trained on the whole 60-s window with SWA and judged by one forward per window (lg cy_v2_eval v1_full_swa s0;
values.py on this directory's p_final columns), the 30 s model the same way (lg cy_final30.py, seed 0), the ablation
re-run on the same recipe (lg cy_v2_ablation.py -> ablation_final_table.csv), delays from delays.py, and every sentence
that described the 40-s crop verdict rewritten. All requests are built from one read (cur.json) and grouped per object,
so the groups can be sent in several guarded batches.
Usage: python gen_final.py cur.json plan | batches <max> <out_prefix>
The final deck (1uurD6aN...) is never written."""
import json, sys
import numpy as np, pandas as pd
import deck, gen, values as VV
H, P, Q = VV.H, VV.P, VV.Q
rn, N, on = deck.load(sys.argv[1]); ro, O, oo = deck.load("old_full.json")
V = VV.compute("p_final"); E = {r: V[("env", r)] for _, r in gen.ENV}; C1, D1 = V[("scn", "C")], V[("scn", "D")]

# --- 30 s values (gen30.v30 on the p_final column) ---
src = open("gen30.py").read(); ns = {"np": np, "pd": pd, "VV": VV}
exec(src[src.index("def kpis"):src.index("B30, N30 =")], ns); N30 = ns["v30"]("p_final")
S30 = "s30_l1m"; CELL30 = [(2, "env1", 2), (3, "env2", 1), (4, "env3", 1), (5, "all", 1), (6, "C", 2), (7, "D", 1)]
LAB30 = {"acc42chart_16": ("acc42chart_15", "env1", 0), "acc42chart_21": ("acc42chart_20", "env2", 0), "acc42chart_26": ("acc42chart_25", "env3", 0),
         "acc42chart_41": ("acc42chart_40", "C", 0), "acc42chart_46": ("acc42chart_45", "D", 0),
         "acc42chart_60": ("acc42chart_59", "env1", 1), "acc42chart_65": ("acc42chart_64", "env2", 1), "acc42chart_70": ("acc42chart_69", "env3", 1),
         "acc42chart_82": ("acc42chart_81", "C", 1), "acc42chart_87": ("acc42chart_86", "D", 1)}
BASE30 = {0: 2311400, 1: 4241800}

T = gen.targets(V, "P_final", O); G = gen.bars(V, O)
for r, k, c0 in CELL30:
    for j in range(3): T[(S30, r, c0 + 2 * j + 1)] = P(N30[k][j])
for lab, (bar, k, j) in LAB30.items():
    T[lab] = P(N30[k][j]); h = float(H(N30[k][j])) * 11176.0; G[bar] = (BASE30[j] - h, h); G[lab] = BASE30[j] - h - 228600

# --- delays (delays.py on p_final): real detections only, as gen30.rng ---
def rng(d, kind):
    g = d[(d.event == kind) & d.scenario.isin(["Day 1", "Day 2", "데모", "Discussion 1"])]
    g = g[(g["p_final before"] == ("부재" if kind == "entry" else "재실")) & (g["p_final first after"] <= 10)]
    v = g["p_final delay s"].dropna().to_numpy(); return f"{int(v.min())}~{int(v.max())}초"


D60, D30 = pd.read_csv("delays_60.csv"), pd.read_csv("delays_30.csv")
EN60, EX60, EN30, EX30 = rng(D60, "entry"), rng(D60, "exit"), rng(D30, "entry"), rng(D30, "exit")

# --- text operations (per object, applied last index first; style of the first replaced character kept) ---
OPS = {}


def loc(k):
    if isinstance(k, tuple):
        f = N[k]; return {"objectId": k[0], "cellLocation": {"rowIndex": f["loc"][0], "columnIndex": f["loc"][1]}}
    return {"objectId": k}


def rep(k, old, new):
    raw = N[k]["raw"]; assert raw.count(old) == 1, (k, old, raw); assert all(ord(ch) < 0x10000 for ch in raw + new)
    if old != new: OPS.setdefault(k, []).append((raw.index(old), "rep", old, new))


def ins(k, i, text, bold=None):
    OPS.setdefault(k, []).append((i, "ins", text, bold))


def dele(k, text):
    raw = N[k]["raw"]; assert raw.count(text) == 1, (k, text); a = raw.index(text); OPS.setdefault(k, []).append((a, "del", a + len(text), None))


def ops_requests(k):
    R = []; L = sorted(OPS[k], key=lambda o: -o[0])
    tr = lambda a, b: dict(loc(k), textRange={"type": "FIXED_RANGE", "startIndex": a, "endIndex": b})
    for i, kind, x, y in L:
        if kind == "rep":
            R += [{"insertText": dict(loc(k), insertionIndex=i + 1, text=y)}, {"deleteText": tr(i + 1 + len(y), i + len(x) + len(y))}, {"deleteText": tr(i, i + 1)}]
        elif kind == "ins":
            R.append({"insertText": dict(loc(k), insertionIndex=i, text=x)})
            if y is not None:
                R.append({"updateTextStyle": dict(tr(i, i + len(x)), style={"bold": False}, fields="bold")})
                for sub in y: j = x.index(sub); R.append({"updateTextStyle": dict(tr(i + j, i + j + len(sub)), style={"bold": True}, fields="bold")})
        else:
            R.append({"deleteText": tr(i, x)})
    return R


ce = V[("hard", "ceilfan_empty")]["all"]; lo, hi = V["range"]; lm = V[("cond", "env2", "큰 움직임")]
# p11 model pipeline: training and verdict on the whole window
rep("cm11_txt", "60초 창 안의 40초 구간 4개를 각각 판정,", "학습과 판정 모두 60초 창 하나 전체를 사용")
rep("cm11_txt", "4개 모두 P > 0.5일 때만 재실", "13~25 epoch 가중치 평균(SWA)")
# p12 realtime
rep("rt_intro", "60초 창 안의 40초 구간 4개(7초 간격)를 각각 판정, 4개 모두 P > 0.5일 때만 재실", "5초마다 최근 60초 창 하나를 판정, P > 0.5면 재실")
rep("rt_pro_b", "5~26초", EN60); rep("rt_con_b", "56~75초", EX60)
# p26 ceiling fan, empty room
rep("h36d3379fb85ca886_3_330", "100%", P(ce))
# p27 60 s -> 30 s
rep("h4f7758df5ea63f9f_0_192", "56~75초", EX60)
K = "h4f7758df5ea63f9f_0_199"; rep(K, "11~70초", EX30); rep(K, "56~75초", EX60)
ins(K, N[K]["raw"].index("\n싱글 코어"), f"\n입장 후 재실 판정 {EN30} (60초 모델 {EN60})", bold=[EN30])
K = "h4f7758df5ea63f9f_0_201"; rep(K, "92.4% → 82.8%", f"{P(E['all'][2])} → {P(N30['all'][2])}")
dele(K, "\n입장 후 재실 판정 11~35초로 늦어짐 (60초 모델 5~26초)")
# p28 limitations
K = "h36d3379fb85ca886_3_332"
rep(K, "89.1~94.4%", f"{lo:.1f}~{hi:.1f}%"); rep(K, "실링팬 빈방 100%", f"실링팬 빈방 {P(ce)}")
rep(K, "56~75초", EX60); rep(K, "11~70초", EX30); rep(K, "92.4%에서 82.8%로", f"{P(E['all'][2])}에서 {P(N30['all'][2])}로")
dele(K, "\n판정 방식(40초 구간 4개가 모두 재실이어야 재실) 때문에 위 상황에서 정확도가 더 낮아짐, 뒤 슬라이드 3장 참고")
# p34 KPI evidence cells
K = "h3935d6d5117594b7_15_87"
rep((K, 1, 4), "각 100%, 94.5%, 100%", "각 " + ", ".join(P(E[r][0]) for r in ("env1", "env2", "env3")))
rep((K, 2, 4), "81.9%, 94.4%, 89.4%", ", ".join(P(E[r][1]) for r in ("env1", "env2", "env3")))
rep((K, 3, 4), "89.1~94.4%", f"{lo:.1f}~{hi:.1f}%")
# p43 large-move note (the missed minutes are mostly the ones the crop verdict missed: continuous movement)
rep("cm43_note", "76.7%", P(lm)); rep("cm43_note", "로봇청소기처럼 보여 40초 구간 하나가 부재로 판정됨 (60초 창 하나로 판정하면 90.0%)", "로봇청소기 빈방과 비슷해 보여 부재로 판정됨")
# p45 Day 1 sentence
rep("acc42chart_89", "1분 95.9%, 30초 66.6%로 29.3%p", f"1분 {P(C1['k2'])}, 30초 {P(N30['C'][1])}로 {float(H(C1['k2'])) - float(H(N30['C'][1])):.1f}%p")
# p50 comparison note
rep("calib_note", "60초 창 안의 40초 구간 4개(30초 모델은 20초 구간 4개)가 모두 P > 0.5일 때 재실", "60초 창(30초 모델은 30초 창) 하나의 P > 0.5면 재실")
# p51 ablation
b, ep, hi_c, lo_c, best = gen.abl("P_final"); oth = b.drop(index="base")
josa = lambda w, a, b: w + (a if (ord(w[-1]) - 0xAC00) % 28 else b) if "가" <= w[-1] <= "힣" else w + b   # 은/는 after the last syllable
take = (f"배포 구성보다 유의하게 높은 설정 없음 (최고 {gen.ABL_NAME[best]} {gen.dfmt(oth.loc[best, 'd_all'])}%p, p {oth.loc[best, 'p_session']:.2f})" if not hi_c else
        josa(", ".join(gen.ABL_NAME[c] for c in hi_c), "이", "가") + " 유의하게 높음") + (" · " + josa(", ".join(gen.ABL_NAME[c] for c in lo_c), "은", "는") + " 유의하게 낮음" if lo_c else " · 유의하게 낮은 설정 없음")
K = "h765c5506c42535b3_6_28"; rep(K, "25 epoch)", "25 epoch · SWA)"); rep(K, "800분", f"{V[('n', 'all')][5]}분")
K = "h765c5506c42535b3_6_31"; raw = N[K]["raw"]; l1 = raw[raw.index("): ") + 3:raw.index("\n")]; l2 = raw[raw.index("\n") + 1:].rstrip("\n")
rep(K, l1, ep); rep(K, l2, take)
K = "h765c5506c42535b3_6_32"
rep(K, "seed 3 한 모델 (배포 구성 seed 3 = 92.4%)", f"seed 0 한 모델 (배포 구성 seed 0 = {P(E['all'][2])})")
rep(K, "판정: 40초 구간 4개가 모두 재실일 때만 재실", "학습: 60초 창 전체, 마지막 절반 epoch 가중치 평균(SWA) · 판정: 60초 창 하나")

# --- groups: object -> requests ---
# A cell / label change goes as one page-scoped replaceAllText when every occurrence of its old text on that slide (any
# element, as a substring) is a target cell holding exactly that text and getting the same new text; otherwise a cell edit.
GROUPS = {}
todo = {k: v for k, v in T.items() if N[k]["text"].strip() != v and k not in OPS}
by = {}
for k, v in todo.items(): by.setdefault((N[k]["pid"], N[k]["text"].strip()), []).append((k, v))
# every text this update writes on a slide: a replaceAllText whose old text is inside one of them could chain
written = {}
for k, v in todo.items(): written.setdefault(N[k]["pid"], []).append(v)
for k, L in OPS.items(): written.setdefault(N[k]["pid"], []).extend(y if kind == "rep" else x for _, kind, x, y in L if kind in ("rep", "ins"))
for (pid, old), L in by.items():
    news = {v for _, v in L}; occ = sum(f["text"].count(old) for f in N.values() if f["pid"] == pid and f["where"] == "body")
    chain = any(old in w for w in written.get(pid, []))
    if len(news) == 1 and occ == len(L) and not chain and all(N[k]["text"].strip() == N[k]["text"].strip("\n") for k, _ in L):
        GROUPS[("rat", pid, old)] = [{"replaceAllText": {"containsText": {"text": old, "matchCase": True}, "replaceText": news.pop(), "pageObjectIds": [pid]}}]
    else:
        for k, v in L: GROUPS.setdefault(k, []).extend(gen.cell_edit(k, N[k], v))
for k in OPS: GROUPS.setdefault(k, []).extend(ops_requests(k))
for k, g in G.items():
    x, y, w, h = gen.geo(N[k])
    if isinstance(g, tuple):
        if abs(y - g[0]) > 300 or abs(h - g[1]) > 300: GROUPS.setdefault(("geo", k), []).append(gen.tf_req(k, N[k], ty=g[0], h=g[1]))
    elif abs(y - g) > 300: GROUPS.setdefault(("geo", k), []).append(gen.tf_req(k, N[k], ty=g))

# --- speaker notes: one line on top of every slide that changes ---
NID = json.load(open("notes_ids.json"))
pid_of = lambda k: (N[k[1]]["pid"] if k[0] == "geo" else k[1]) if isinstance(k, tuple) and k[0] in ("geo", "rat") else N[k]["pid"]
changed = sorted({pid_of(k) for k in GROUPS}, key=lambda p: next(f["page"] for f in N.values() if f["pid"] == p))
BASE = ("[11-30 수정 3] 최종 학습 방식으로 다시 학습한 모델로 수치를 다시 계산함: 60초 창 전체로 학습(40초 구간 자르기 없음), "
        "13~25 epoch 가중치 평균(SWA), 미리 정한 seed 0 한 모델, 판정은 60초 창 하나(P > 0.5면 재실). "
        "수집 속도가 18.4 Hz였던 큰 방 2분은 30 Hz 미만이라 학습과 평가에서 뺌. 아래 11-29, 11-30의 40초 구간 4개 판정은 더 이상 적용되지 않음.")
EXTRA = {"h4f7758df5ea63f9f_0_187": f" 30초 모델도 같은 방식(30초 창 전체로 학습, SWA, seed 0)으로 다시 학습함. 지연: 60초 모델 입장 {EN60}, 퇴장 {EX60}, 30초 모델 입장 {EN30}, 퇴장 {EX30}. "
                                     "보드 판정 시간은 최종 코드로 잰 창 하나 판정 값(60초 1.882초, 30초 0.631초)이라 그대로임.",
         "rt_slide": f" 지연은 같은 규칙으로 다시 잼(입장 {EN60}, 퇴장 {EX60}). 보드 판정 시간은 최종 코드로 잰 창 하나 판정 값 1.882초라 1.88 s 그대로임.",
         "h36d3379fb85ca886_3_363": " 30초 모델도 같은 방식(30초 창 전체로 학습, SWA, seed 0)으로 다시 학습함.",
         "s30_slide": " 30초 모델도 같은 방식(30초 창 전체로 학습, SWA, seed 0)으로 다시 학습함.",
         "lim_pg": f" 지연 범위(60초 모델 퇴장 {EX60}, 30초 모델 퇴장 {EX30})와 30초 모델 전체 정확도를 바꾸고, 40초 구간 판정 때문에 정확도가 더 낮아진다는 줄을 뺌.",
         "h765c5506c42535b3_6_23": " 같은 설정을 seed 0~4로 이 방식(60초 창 전체 학습, SWA, 창 하나 판정)으로 다시 학습함. 학습 길이 E epoch는 마지막 절반(E/2+1 ~ E) epoch의 가중치 평균. 배포 구성 seed 0이 본문 수치와 같게 나오는 것을 확인함.",
         "h1dcc368025deaaba_0_327": " 큰 움직임 주석에서 40초 구간 판정 설명을 뺌. 틀린 8분 중 7분은 40초 구간 판정에서도 틀린 분임.",
         "h4f7758df5ea63f9f_0_279": " 모델 그림 옆 설명을 학습과 판정 모두 60초 창 하나 전체를 쓰는 내용으로 바꿈."}
ADD = {}
for p in changed + [p for p in EXTRA if p not in changed]:
    ADD[p] = BASE + EXTRA.get(p, "") + "\n"
for p, text in ADD.items():
    GROUPS[("note", p)] = [{"insertText": {"objectId": NID[p], "insertionIndex": 0, "text": text}}]

if __name__ == "__main__":
    mode = sys.argv[2]
    print("revision", rn, "| 1 min all", P(E["all"][2]), "| 30 s all", P(N30["all"][2]), "| delays", EN60, EX60, EN30, EX30)
    if mode == "plan":
        for k, R in GROUPS.items():
            if isinstance(k, tuple) and k[0] in ("geo", "note"): continue
            if isinstance(k, tuple) and k[0] == "rat": print(f"  rat  {k[1]} {k[2]!r} -> {R[0]['replaceAllText']['replaceText']!r}"); continue
            if k in OPS:
                for i, kind, x, y in OPS[k]: print(f"  text p{N[k]['page']} {k}: {kind} {x!r} -> {y!r}")
            else:
                print(f"  cell p{N[k]['page']} {k}: {N[k]['text'].strip()!r} -> {T[k]!r}")
        print(len(GROUPS), "groups,", sum(len(v) for v in GROUPS.values()), "requests;", sum(1 for k in GROUPS if isinstance(k, tuple) and k[0] == "geo"), "geometry;",
              len(ADD), "notes on slides", [next(f["page"] for f in N.values() if f["pid"] == p) for p in ADD])
    else:
        mx, pre = int(sys.argv[3]), sys.argv[4]; out, cur = [], []
        for k, R in GROUPS.items():
            if cur and len(cur) + len(R) > mx: out.append(cur); cur = []
            cur = cur + R
        if cur: out.append(cur)
        for i, R in enumerate(out): json.dump(R, open(f"{pre}{i}.json", "w"), ensure_ascii=False, separators=(",", ":"))
        print(len(out), "batches:", [len(R) for R in out])
