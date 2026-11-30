"""End-to-end review of the new-calibration deck after the crop-min rewrite (11-29). fin.json = a fresh full read.
1. every target cell / label equals the value computed from the verdict files (p_cmin), bar geometry matches the labels;
2. the sentence-level numbers are the computed ones;
3. every body text that differs from the FINAL deck is listed (so each difference can be explained), and every number
   in the deck that is NOT covered by a target and differs from the final deck is flagged;
4. words of the abandoned calibration must not remain anywhere in the slide bodies."""
import re, sys
import deck, gen, values as VV
H, P, Q = VV.H, VV.P, VV.Q
rn, N, on = deck.load("fin.json"); ro, O, oo = deck.load("old_full.json"); V = VV.compute("p_cmin"); T = gen.targets(V, "P_cmin", O); G = gen.bars(V, O)
bad = []
for k, v in T.items():
    if N[k]["text"].strip() != v: bad.append(("cell", k, N[k]["text"], v))
for k, g in G.items():
    x, y, w, h = gen.geo(N[k])
    if isinstance(g, tuple):
        if abs(y - g[0]) > 300 or abs(h - g[1]) > 300: bad.append(("bar", k, (round(y), round(h)), g))
    elif abs(y - g) > 300: bad.append(("label y", k, round(y), g))
print(f"1. targets: {len(T)} texts + {len(G)} geometry checked, {len(bad)} wrong"); [print("   ", b) for b in bad]
E = {r: V[("env", r)] for _, r in gen.ENV}; C = V[("scn", "C")]; lo, hi = V["range"]; ce = V[("hard", "ceilfan_empty")]["all"]
body = lambda pid: "\n".join(f["text"] for k, f in N.items() if f["pid"] == pid and f["where"] == "body")
b_, ep, hi_c, lo_c, best = gen.abl("P_cmin")
S = [("h4f7758df5ea63f9f_0_187", f"정확도 하락: 전체 {P(E['all'][2])} → 84.6%"),
     ("lim_pg", f"학습 외 환경에서도 {lo:.1f}~{hi:.1f}%, 학습에 없던 실링팬 빈방 {P(ce)}로"), ("lim_pg", f"전체 정확도가 {P(E['all'][2])}에서 84.6%로"),
     ("h4f7758df5ea63f9f_0_104", f"그럼에도 불구하고 {P(ce)} 정확도 달성"),
     ("h36d3379fb85ca886_3_363", f"1분 {P(C['k2'])}, 30초 70.3%로 {float(H(C['k2'])) - 70.3:.1f}%p 차이 존재"),
     ("h3935d6d5117594b7_15_84", "환경(1, 2, 실생활)별 정확도 각 " + ", ".join(P(E[r][0]) for r in ("env1", "env2", "env3"))),
     ("h3935d6d5117594b7_15_84", "환경(1, 2, 실생활)별 " + ", ".join(P(E[r][1]) for r in ("env1", "env2", "env3"))),
     ("h3935d6d5117594b7_15_84", f"환경별 전체 정확도 {lo:.1f}~{hi:.1f}%"), ("h3935d6d5117594b7_15_84", "재실 확률이 가장 낮게 판단된 5분으로 보정"),
     ("h765c5506c42535b3_6_23", ep), ("h765c5506c42535b3_6_23", f"(배포 구성 seed 3 = {P(E['all'][2])})"),
     ("h765c5506c42535b3_6_23", "폭 d 4, 폭 d 24, 층 2, 층 3, FFN 16, FFN 64는 유의하게 낮음"), ("h765c5506c42535b3_6_23", "판정: 40초 구간 4개가 모두 재실일 때만 재실"),
     ("h4f7758df5ea63f9f_0_279", "각 방의 설치 직후 빈방 5분의 중앙값과 MAD로"), ("h4f7758df5ea63f9f_0_279", "판정할 방: 재실 확률이 가장 낮은 5분"),
     ("h4f7758df5ea63f9f_0_279", "4개 모두 P > 0.5일 때만 재실"), ("rt_slide", "60초 창 안의 40초 구간 4개(7초 간격)를 각각 판정, 4개 모두 P > 0.5일 때만 재실"),
     ("h3935d6d5117594b7_4_66", "기준값 저장\n특징별 중앙값,  MAD값"), ("calib_slide", "판정할 방: 라벨 없이 고른 재실 확률이 가장 낮은 5분\n학습한 방: 설치 직후 빈방 5분"),
     ("calib_slide", "Ours 판정: 60초 창 안의 40초 구간 4개가 모두 P > 0.5일 때 재실")]
miss = [(pid, s) for pid, s in S if s not in body(pid)]
print(f"2. sentences: {len(S)} checked, {len(miss)} missing"); [print("   ", m) for m in miss]
# 3. differences from the final deck
ALI = {v: k for k, v in gen.ALIAS.items()}
num = re.compile(r"[−+-]?\d+(?:\.\d+)?%?p?\*?")
unexp = []; ndiff = 0
for k in on:
    f = N[k]
    if f["where"] != "body" or not f["text"].strip(): continue
    ko = (gen.ALIAS.get(k[0], k[0]),) + k[1:] if isinstance(k, tuple) else gen.ALIAS.get(k, k)
    o = O.get(ko)
    if o is None or o["text"] == f["text"]: continue
    ndiff += 1
    if k in T: continue
    if num.findall(o["text"]) != num.findall(f["text"]): unexp.append((f["page"], k, o["text"][:160], f["text"][:160]))
print(f"3. body texts that differ from the final deck: {ndiff}; of those, not a target and with different numbers: {len(unexp)}")
for pg, k, a, b in unexp: print(f"   p{pg} {k}\n      final : {a!r}\n      newcal: {b!r}")
# 4. leftovers of the abandoned calibration
STALE = ["조용한 10%", "가장 작은 10%", "움직임, 호흡이 가장 작은", "움직임과 호흡 신호가 가장 작은", "학습한 방들의 MAD로 나눔", "학습 방 MAD", "기준 5분"]
left = [(f["page"], k, s) for k, f in N.items() if f["where"] == "body" for s in STALE if s in f["text"]]
print(f"4. leftover wording of the abandoned calibration in slide bodies: {len(left)}"); [print("   ", x) for x in left]
print("revision", rn)
