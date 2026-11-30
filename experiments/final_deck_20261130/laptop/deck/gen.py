"""Targets for the new-calibration deck (1RRFsmpj...) under the crop-min verdict with the current nets (user 11-29), and
the batches that bring a fresh read of the deck to them. Idempotent: only what still differs is emitted.
  gen.py check                  targets computed with p_base must equal the FINAL deck (read-only reference) cell by cell
  gen.py plan  <new.json>       print every pending change
  gen.py batch <new.json> <kind> <max> <out.json>   kind: rat (replaceAllText, unguarded) | cells | bars
The final deck is never written (user 11-29: "최종발표 슬라이드는 건드리지마")."""
import json, sys
import numpy as np, pandas as pd
import deck, values as VV
H, P, Q = VV.H, VV.P, VV.Q
ENV = [(0, "env1"), (1, "env2"), (2, "env3"), (4, "all")]
ALIAS = {"h765c5506c42535b3_6_12": "h4f7758df5ea63f9f_0_251", "h765c5506c42535b3_6_29": "abl_tl", "h765c5506c42535b3_6_30": "abl_tr",
         "h765c5506c42535b3_6_31": "abl_take", "h765c5506c42535b3_6_32": "abl_note"}
ABL_L = ["base", "d4", "d8", "d12", "d24", "d32", "L0", "L2", "L3"]; ABL_R = ["ffnone", "ff16", "ff64", "h1", "h4", "noatt", "nopos", "nomask", "mean"]
ABL_NAME = {"d4": "폭 d 4", "d8": "폭 d 8", "d12": "폭 d 12", "d24": "폭 d 24", "d32": "폭 d 32", "L0": "층 0", "L2": "층 2", "L3": "층 3", "ffnone": "FFN 없음", "ff16": "FFN 16",
            "ff64": "FFN 64", "h1": "head 1", "h4": "head 4", "noatt": "attention 없음", "nopos": "위치 임베딩 없음", "nomask": "마스크 입력 없음", "mean": "평균 풀링"}
AT = pd.read_csv(f"{VV.D}/ablation_cropmin_table.csv")


def dfmt(d, p=None):
    s = H(abs(d)); out = "0.0" if s == "0.0" else ("+" if d > 0 else "−") + s
    return out + ("*" if p is not None and p < 0.05 else "")


def abl(verdict):
    a = AT[AT.verdict == verdict]; b = a[a.epoch == 25].set_index("cn"); e = a[a.cn == "base"].set_index("epoch")
    ep = " · ".join(f"{k} epoch {H(e.loc[k, 'all'])} ({'기준' if k == 25 else dfmt(e.loc[k, 'd_all'], e.loc[k, 'p_session'])})" for k in (10, 15, 25, 40, 60))
    oth = b.drop(index="base"); order = [c for c in ABL_L + ABL_R if c != "base"]
    hi = [c for c in order if oth.loc[c, "p_session"] < 0.05 and oth.loc[c, "d_all"] > 0]; lo = [c for c in order if oth.loc[c, "p_session"] < 0.05 and oth.loc[c, "d_all"] < 0]
    best = oth.d_all.idxmax()
    return b, ep, hi, lo, best


def targets(V, verdict, O30):
    """key -> core text. O30: the final deck's flat dict (source of the unchanged 30 s numbers)."""
    T = {}; E = {r: V[("env", r)] for _, r in ENV}
    spread = f"{V['spread']:.1f}%p"
    T[("h3935d6d5117594b7_15_3", 1, 2)] = P(E["all"][0]); T[("h3935d6d5117594b7_15_3", 2, 2)] = P(E["all"][1]); T[("h3935d6d5117594b7_15_3", 3, 2)] = spread
    for e, r in ENV:
        for k in (0, 1): T[f"vbar24value{e}_{k}"] = P(E[r][k])
        T[f"p24_val{e}_0"] = P(E[r][2])
    for i, (_, r) in enumerate(ENV, 1):
        for c in range(3): T[("h3935d6d5117594b7_15_100", i, c + 1)] = P(E[r][c]); T[("acc_r", i, c + 1)] = P(E[r][c])
    C, Dd, B, A = (V[("scn", x)] for x in "CDBA")
    for i, v in enumerate(C["segs"], 1): T[("h6809bff125179836_0_46", i, 3)] = Q(v)
    T[("h6809bff125179836_0_46", 9, 2)] = Q(C["all"])
    for i, v in enumerate(Dd["segs"], 2): T[("h4f7758df5ea63f9f_0_13", i, 3)] = Q(v)
    T[("h4f7758df5ea63f9f_0_13", 9, 2)] = Q(Dd["all"])
    T[("h1dcc368025deaaba_0_393", 2, 3)] = Q(B["segs"][0]); T[("h1dcc368025deaaba_0_393", 3, 3)] = Q(B["segs"][1])
    for tab, name in (("h4f7758df5ea63f9f_0_90", "lying_side"), ("h4f7758df5ea63f9f_0_107", "ceilfan_empty"), ("h4f7758df5ea63f9f_0_82", "lying_ceiling"), ("h4f7758df5ea63f9f_0_98", "ceilfan_still")):
        h = V[("hard", name)]
        for i, v in enumerate(h["mins"], 1): T[(tab, i, 2)] = Q(v)
        T[(tab, 5, 2)] = Q(h["all"])
    for i, v in enumerate(A["segs"], 1): T[("p45_tab", i, 3)] = Q(v)
    T[("h3935d6d5117594b7_15_87", 1, 2)] = P(E["all"][0]); T[("h3935d6d5117594b7_15_87", 2, 2)] = P(E["all"][1]); T[("h3935d6d5117594b7_15_87", 3, 2)] = spread
    for i, v in enumerate(V["demo"]["segs"], 1): T[("h765c5506c42535b3_6_12", i, 4)] = Q(v)
    T[("h765c5506c42535b3_6_12", 7, 2)] = Q(V["demo"]["all"])
    pl = lambda k: P(V[("pool", k)])
    for i, k in enumerate(["빈방", "큰 움직임", "작은 움직임", "정적 재실", "일상 재실"], 1): T[("h36d3379fb85ca886_3_209", i, 3)] = pl(k)
    T[("h36d3379fb85ca886_3_209", 6, 2)] = pl("KPI1")
    for i, k in enumerate(VV.K2 + ["회전 선풍기 + 일상 재실", "실링팬 (빈방)", "실링팬 + 일상 재실"], 1): T[("h36d3379fb85ca886_3_210", i, 3)] = pl(k)
    T[("h36d3379fb85ca886_3_210", 12, 2)] = pl("KPI2")
    for rm, t1, t2 in (("env1", "h1dcc368025deaaba_0_578", "h1dcc368025deaaba_0_579"), ("env2", "h1dcc368025deaaba_0_330", "h1dcc368025deaaba_0_331"), ("env3", "h1c056d24b64585c7_8_38", "h1c056d24b64585c7_8_39")):
        for i, k in enumerate(VV.K1, 1): T[(t1, i, 3)] = Q(V[("cond", rm, k)])
        T[(t1, 5, 2)] = Q(E[rm][0])
        k2 = [k for k in VV.K2 if ("cond", rm, k) in V]
        for i, k in enumerate(k2, 1): T[(t2, i, 3)] = Q(V[("cond", rm, k)])
        T[(t2, len(k2) + 1, 2)] = Q(E[rm][1])
    # 1 min vs 30 s: 1-min columns new, 30-s columns as the final deck (the 30-s model keeps its verdict)
    S = "s30_l1m"
    for r, rm, c0 in ((2, "env1", 2), (3, "env2", 1), (4, "env3", 1), (5, "all", 1)):
        for j in range(3):
            T[(S, r, c0 + 2 * j)] = P(E[rm][j]); T[(S, r, c0 + 2 * j + 1)] = O30[(S, r, c0 + 2 * j + 1)]["text"].strip()
    for r, sc, c0 in ((6, C, 2), (7, Dd, 1)):
        for j, k in enumerate(("k1", "k2", "all")): T[(S, r, c0 + 2 * j)] = P(sc[k])
    for r, sc in ((5, C), (6, Dd)):
        for j, k in enumerate(("k1", "k2", "all")): T[("acc_r", r, j + 1)] = P(sc[k])
    for lab, v in CHART(V, O30).items(): T[lab] = P(v[1])
    # ablation
    b, ep, hi, lo, best = abl(verdict)
    for tab, cfgs in (("h765c5506c42535b3_6_29", ABL_L), ("h765c5506c42535b3_6_30", ABL_R)):
        for i, c in enumerate(cfgs, 1):
            T[(tab, i, 2)] = H(b.loc[c, "k1"]); T[(tab, i, 3)] = H(b.loc[c, "k2"]); T[(tab, i, 4)] = "기준" if c == "base" else dfmt(b.loc[c, "d_all"], b.loc[c, "p_session"])
    return T


def CHART(V, O30):
    """label id -> (bar id, value, base y) for the 1 min vs 30 s chart and the E2E vs Ours chart (bars that can change)."""
    E = {r: V[("env", r)] for _, r in ENV}; C, Dd = V[("scn", "C")], V[("scn", "D")]; B1, B2 = 2311400, 4241800
    o30 = lambda lab: float(O30[lab]["text"].strip().rstrip("%"))
    X = {"acc42chart_19": ("acc42chart_18", E["env2"][0], B1), "acc42chart_24": ("acc42chart_23", E["env3"][0], B1), "acc42chart_39": ("acc42chart_38", C["k1"], B1), "acc42chart_44": ("acc42chart_43", Dd["k1"], B1),
         "acc42chart_63": ("acc42chart_62", E["env2"][1], B2), "acc42chart_68": ("acc42chart_67", E["env3"][1], B2), "acc42chart_80": ("acc42chart_79", C["k2"], B2), "acc42chart_85": ("acc42chart_84", Dd["k2"], B2),
         "acc42chart_14": ("acc42chart_13", E["env1"][0], B1), "acc42chart_58": ("acc42chart_57", E["env1"][1], B2),
         "acc44chart_17": ("acc44chart_16", E["env1"][0], B1), "acc44chart_22": ("acc44chart_21", E["env2"][0], B1), "acc44chart_27": ("acc44chart_26", E["env3"][0], B1), "acc44chart_47": ("acc44chart_46", C["k1"], B1),
         "acc44chart_52": ("acc44chart_51", Dd["k1"], B1), "acc44chart_65": ("acc44chart_64", E["env1"][1], B2), "acc44chart_70": ("acc44chart_69", E["env2"][1], B2), "acc44chart_75": ("acc44chart_74", E["env3"][1], B2),
         "acc44chart_89": ("acc44chart_88", C["k2"], B2), "acc44chart_94": ("acc44chart_93", Dd["k2"], B2)}
    for lab, bar, base in (("acc42chart_16", "acc42chart_15", B1), ("acc42chart_21", "acc42chart_20", B1), ("acc42chart_26", "acc42chart_25", B1),
                           ("acc42chart_60", "acc42chart_59", B2), ("acc42chart_65", "acc42chart_64", B2), ("acc42chart_70", "acc42chart_69", B2)):
        X[lab] = (bar, o30(lab), base)
    return X


def bars(V, O30):
    """bar id -> (top, height); label id -> y. Values shown are the rounded ones (as the labels)."""
    G = {}; E = {r: V[("env", r)] for _, r in ENV}; r1 = lambda v: float(H(v))
    B19, K19, Y90 = 4412689.0, (4412689.0 - 1452589.0) / 40, 4412689.0 - 30 * (4412689.0 - 1452589.0) / 40
    for e, r in ENV:
        for k in (0, 1):
            h = (r1(E[r][k]) - 60) * K19; top = B19 - h; y = top - 321600
            if y < Y90 < y + 321600: y = 1851014.0                       # the user's place for a label that would sit on the 90 % target line
            G[f"vbar24bar{e}_{k}"] = (top, h); G[f"vbar24value{e}_{k}"] = y
        h = r1(E[r][2]) * 28779.3; top = 4481995.0 - h; G[f"p24_bar{e}_0"] = (top, h); G[f"p24_val{e}_0"] = top - 266476
    for lab, (bar, v, base) in CHART(V, O30).items():
        h = r1(v) * 11176.0; G[bar] = (base - h, h); G[lab] = base - h - 228600
    return G


def geo(f):
    t = f["transform"] or {}; s = f["size"] or {}
    return t.get("translateX", 0), t.get("translateY", 0), s.get("width", {}).get("magnitude", 0) * t.get("scaleX", 1), s.get("height", {}).get("magnitude", 0) * t.get("scaleY", 1)


def RAT(V, N):
    """(page id, old, new): sentence-level replacements, page-scoped replaceAllText. Only those whose old text is present."""
    E = {r: V[("env", r)] for _, r in ENV}; C = V[("scn", "C")]; lo, hi = V["range"]; ce = V[("hard", "ceilfan_empty")]["all"]
    b, ep, hi_c, lo_c, best = abl("P_cmin"); oth = b.drop(index="base")
    take2 = (f"배포 구성보다 유의하게 높은 설정 없음 (최고 {ABL_NAME[best]} {dfmt(oth.loc[best, 'd_all'])}%p, p {oth.loc[best, 'p_session']:.2f})" if not hi_c else
             ", ".join(ABL_NAME[c] for c in hi_c) + "이 유의하게 높음") + (" · " + ", ".join(ABL_NAME[c] for c in lo_c) + "는 유의하게 낮음" if lo_c else " · 유의하게 낮은 설정 없음")
    e1, e2, e3 = (E[r] for r in ("env1", "env2", "env3"))
    R = [("h4f7758df5ea63f9f_0_187", "93.3% → 88.1%", f"{P(E['all'][2])} → 84.6%"),
         ("lim_pg", "98.1%", f"{hi:.1f}%"), ("lim_pg", "97.9%", P(ce)), ("lim_pg", "93.3%", P(E['all'][2])), ("lim_pg", "88.1%", "84.6%"),
         ("h4f7758df5ea63f9f_0_104", "97.9%", P(ce)),
         ("h36d3379fb85ca886_3_363", "1분 97.9%, 30초 70.3%로 27.6%p", f"1분 {P(C['k2'])}, 30초 70.3%로 {float(H(C['k2'])) - 70.3:.1f}%p"),
         ("h3935d6d5117594b7_15_84", "98.6%", P(e2[0])), ("h3935d6d5117594b7_15_84", "99.0%", P(e3[0])), ("h3935d6d5117594b7_15_84", "97.6%", P(e2[1])),
         ("h3935d6d5117594b7_15_84", "88.1%", P(e3[1])), ("h3935d6d5117594b7_15_84", "98.1%", f"{hi:.1f}%"),
         ("h3935d6d5117594b7_15_84", "움직임과 호흡 신호가 가장 작은 5분으로 보정", "재실 확률이 가장 낮게 판단된 5분으로 보정"),
         ("h4f7758df5ea63f9f_0_279", "그 방 기록 중 값이 가장 작은 10%의 분 선택 및 해당 방들 중앙값과 MAD로", "각 방의 설치 직후 빈방 5분의 중앙값과 MAD로"),
         ("h4f7758df5ea63f9f_0_279", "움직임, 호흡이 가장 작은 5분", "재실 확률이 가장 낮은 5분"),
         ("h4f7758df5ea63f9f_0_279", "학습한 방들의 MAD로 나눔", "그 5분의 MAD와 학습한 방들 MAD의 기하평균으로 나눔"),
         ("calib_slide", "판정할 방: 라벨 없이 고른 움직임, 호흡이 가장 작은 5분 (설치 직후 빈방 분도 후보)", "판정할 방: 라벨 없이 고른 재실 확률이 가장 낮은 5분"),
         ("calib_slide", "학습한 방: 특징마다 가장 조용한 10%의 분 (설치 직후 빈방 분 포함, 라벨 없이)", "학습한 방: 설치 직후 빈방 5분"),
         ("calib_slide", "÷ 빈방 MAD (환경별 평가는 학습한 방들의 MAD)    E2E", "÷ 빈방 MAD    Ours 판정: 60초 창 안의 40초 구간 4개가 모두 P > 0.5일 때 재실    E2E"),
         ("h765c5506c42535b3_6_23", "10 epoch 87.7 (−1.9) · 15 epoch 88.8 (−0.8) · 25 epoch 89.7 (기준) · 40 epoch 88.3 (−1.4) · 60 epoch 88.8 (−0.9)", ep),
         ("h765c5506c42535b3_6_23", "배포 구성보다 유의하게 높은 설정 없음 (최고 FFN 없음 +1.4%p, p 0.07) · 폭 d 4, 층 2, FFN 64, 위치 임베딩 없음, 마스크 입력 없음은 유의하게 낮음", take2),
         ("h765c5506c42535b3_6_23", "(배포 구성 seed 3 = 91.5%)", f"(배포 구성 seed 3 = {P(E['all'][2])})"),
         ("h765c5506c42535b3_6_23", "판정할 방은 재실 확률이 가장 낮은 5분", "판정할 방은 재실 확률이 가장 낮은 5분 · 판정: 40초 구간 4개가 모두 재실일 때만 재실")]
    out = []
    for pid, old, new in R:
        body = "\n".join(f["text"] for k, f in N.items() if f["pid"] == pid and f["where"] == "body")
        n = body.count(old)
        if old == new: continue
        if new in body and n == 0: continue                              # already applied
        if n and new.startswith(old) and body.count(new) == n: continue   # appended form already there
        out.append((pid, old, new, n))
    return out


def cell_edit(key, f, new):
    raw = f["raw"]; core = raw.strip(); st = raw.index(core) if core else 0
    assert all(ord(ch) < 0x10000 for ch in raw + new)
    if isinstance(key, tuple):
        assert f.get("loc") is not None, "read the deck with tableCells(location) before building cell edits"
        loc = {"objectId": key[0], "cellLocation": {"rowIndex": f["loc"][0], "columnIndex": f["loc"][1]}}
    else: loc = {"objectId": key}
    R = [{"insertText": dict(loc, text=new, insertionIndex=st)}]
    if core: R.append({"deleteText": dict(loc, textRange={"type": "FIXED_RANGE", "startIndex": st + len(new), "endIndex": st + len(new) + len(core)})})
    return R


def tf_req(k, f, ty=None, h=None):
    t = dict(f["transform"]); sy = t.get("scaleY", 1) if h is None else h / f["size"]["height"]["magnitude"]
    return {"updatePageElementTransform": {"objectId": k, "applyMode": "ABSOLUTE", "transform": {"scaleX": t.get("scaleX", 1), "scaleY": sy, "shearX": t.get("shearX", 0), "shearY": t.get("shearY", 0),
                                                                                                  "translateX": t.get("translateX", 0), "translateY": t.get("translateY", 0) if ty is None else ty, "unit": "EMU"}}}


if __name__ == "__main__":
    mode = sys.argv[1]; ro, O, oo = deck.load("old_full.json")
    if mode == "check":
        V = VV.compute("p_base"); T = targets(V, "P_base", O); bad = 0; n = 0
        for k, v in T.items():
            ko = (ALIAS.get(k[0], k[0]),) + k[1:] if isinstance(k, tuple) else ALIAS.get(k, k)
            if ko not in O: print("missing in final deck", k); bad += 1; continue
            n += 1
            if O[ko]["text"].strip() != v: print("MISMATCH", k, "final deck", repr(O[ko]["text"]), "computed", repr(v)); bad += 1
        G = bars(V, O)
        for k, g in G.items():
            x, y, w, h = geo(O[k]); n += 1
            if isinstance(g, tuple):
                if abs(y - g[0]) > 400 or abs(h - g[1]) > 400: print("BAR MISMATCH", k, (round(y), round(h)), tuple(round(v) for v in g)); bad += 1
            elif abs(y - g) > 400: print("LABEL Y MISMATCH", k, round(y), round(g)); bad += 1
        b, ep, hi, lo, best = abl("P_base"); print("ablation epochs (base verdict):", ep); print("sig lower:", [ABL_NAME[c] for c in lo], "best:", ABL_NAME[best], dfmt(b.loc[best, "d_all"]), round(b.loc[best, "p_session"], 3))
        print("abl_take in final deck:", O["abl_take"]["text"])
        print(f"checked {n} items against the final deck: {bad} problems")
        sys.exit()
    rn, N, on = deck.load(sys.argv[2]); V = VV.compute("p_cmin"); T = targets(V, "P_cmin", O); G = bars(V, O)
    cells = [(k, N[k]["text"].strip(), v) for k, v in T.items() if N[k]["text"].strip() != v]
    geo_ch = []
    for k, g in G.items():
        x, y, w, h = geo(N[k])
        if isinstance(g, tuple):
            if abs(y - g[0]) > 300 or abs(h - g[1]) > 300: geo_ch.append((k, (round(y), round(h)), g))
        elif abs(y - g) > 300: geo_ch.append((k, round(y), g))
    rat = RAT(V, N)
    if mode == "plan":
        print("revision", rn)
        for k, a, b in cells: print(f"  cell  p{N[k]['page']:<2} {str(k):46s} {a!r:10s} -> {b!r}")
        for k, a, b in geo_ch: print(f"  geo   p{N[k]['page']:<2} {k:18s} {a} -> {tuple(round(v) for v in b) if isinstance(b, tuple) else round(b)}")
        for pid, old, new, n in rat: print(f"  text  {pid} x{n}\n        - {old}\n        + {new}")
        print(len(cells), "cells,", len(geo_ch), "geometry,", len(rat), "sentences")
    elif mode == "batch":
        kind, mx, out = sys.argv[3], int(sys.argv[4]), sys.argv[5]; R = []
        if kind == "rat":
            assert all(n >= 1 for *_, n in rat), [r for r in rat if r[3] < 1]
            R = [{"replaceAllText": {"containsText": {"text": old, "matchCase": True}, "replaceText": new, "pageObjectIds": [pid]}} for pid, old, new, n in rat]
        elif kind == "cells":
            for k, a, b in cells:
                if len(R) + 2 > mx: break
                R += cell_edit(k, N[k], b)
        elif kind == "bars":
            for k, a, g in geo_ch:
                if len(R) + 1 > mx: break
                R.append(tf_req(k, N[k], ty=g[0], h=g[1]) if isinstance(g, tuple) else tf_req(k, N[k], ty=g))
        json.dump({"revision": rn, "requests": R}, open(out, "w"), ensure_ascii=False); print(kind, len(R), "requests; revision", rn)
