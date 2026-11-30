"""Summarise a board_sample2.sh output (also reads v1 files). Prints a JSON summary line after the text.
Usage: python3 parse_sample2.py FILE [label]"""
import json
import re
import sys

import numpy as np

HZ, PAGE = 100, 4096
GROUPS = {"load": r"load_worker", "ours": r"stream_run|csi_stream|ping -I wlan0|timeout \d+ ping", "video": r"WebAppMgr|starfish-media-pipeline|umediaserver|audiod", "youtube_app": r"youtube\.leanback|cobalt",
          "netflix": r"netflix"}


def parse(path):
    snaps, S, cur, mode = {}, [], None, None
    for line in open(path, errors="replace"):
        line = line.rstrip("\n")
        if line.startswith("== snap_"):
            mode = line.split()[1]; snaps[mode] = {"t": float(line.split()[2]), "procs": {}, "threads": {}}; continue
        if line.startswith("== t "):
            mode = "sample"; cur = {"t": float(line.split()[2]), "cpu": {}}; S.append(cur); continue
        if line.startswith("== done"):
            break
        if mode in snaps and line.startswith("P|"):
            body = line[2:]
            parts = body.split("|", 2)
            stat, statm, cmd = (parts + ["", ""])[:3]
            m = re.match(r"(\d+) \((.*)\) (\S) (.*)", stat)
            if not m:
                continue
            rest = m.group(4).split()
            rss = int(statm.split()[1]) * PAGE if statm.split() else 0
            snaps[mode]["procs"][int(m.group(1))] = dict(comm=m.group(2), cpu=int(rest[10]) + int(rest[11]), rss=rss,
                                                         cmd=cmd.strip())
            continue
        if mode in snaps and line.startswith("M|"):
            a = line.split("|", 2)
            kv = dict(re.findall(r"(\w+): (\d+) kB", a[2]))
            snaps[mode].setdefault("mem", {})[int(a[1])] = {k: int(v) / 1024 for k, v in kv.items()}
            continue
        if mode in snaps and line.startswith("T|"):
            a = line.split("|")
            v = a[3].split()
            if len(v) >= 2:
                snaps[mode]["threads"][(int(a[1]), int(a[2]))] = (int(v[0]), int(v[1]))
            continue
        if mode == "sample" and cur is not None:
            if re.match(r"^[\d.]+ [\d.]+ [\d.]+ \d+/\d+", line):
                cur["load"] = [float(x) for x in line.split()[:3]]
            elif line.startswith("cpu"):
                a = line.split(); cur["cpu"][a[0]] = [int(x) for x in a[1:]]
            elif line.startswith("procs_"):
                a = line.split(); cur[a[0]] = int(a[1])
            elif line.startswith("psi_"):
                a = line.split(); cur[f"{a[0]}_{a[1]}"] = int(a[-1].split("=")[1])
            elif line.startswith("freq"):
                cur["freq"] = [int(x) / 1000 for x in line.split()[1:]]
            elif line.startswith("wlan"):
                a = line.split()[1:]
                if len(a) == 2:
                    cur["rx"], cur["tx"] = int(a[0]), int(a[1])
            elif ":" in line:
                k, v = line.split(":", 1); cur[k] = int(v.split()[0])
    return snaps, S


def util(a, b):
    d = np.array(b) - np.array(a); tot = d[:8].sum()
    return 100 * (tot - d[3] - d[4]) / tot


def group_of(cmd):
    for g, pat in GROUPS.items():
        if re.search(pat, cmd):
            return g
    return "tv_other"


def main(path, label=""):
    snaps, S = parse(path)
    span = S[-1]["t"] - S[0]["t"]
    tot = np.array([util(a["cpu"]["cpu"], b["cpu"]["cpu"]) for a, b in zip(S, S[1:])])
    cores = {c: np.mean([util(a["cpu"][c], b["cpu"][c]) for a, b in zip(S, S[1:])]) for c in ("cpu0", "cpu1", "cpu2", "cpu3")}
    used = np.array([(s["MemTotal"] - s["MemAvailable"]) / 1024 for s in S])
    out = {"label": label, "span_s": round(span), "cpu_mean": tot.mean(), "cpu_p95": np.percentile(tot, 95), "cpu_max": tot.max(),
           "load1": np.mean([s["load"][0] for s in S]), "run_q": np.mean([s.get("procs_running", 0) for s in S]),
           "mem_used_mean": used.mean(), "mem_used_max": used.max(), "mem_avail_min": min(s["MemAvailable"] for s in S) / 1024,
           "swap_used": np.mean([(s["SwapTotal"] - s["SwapFree"]) / 1024 for s in S]),
           "shmem": np.mean([s["Shmem"] / 1024 for s in S])}
    for k in ("psi_cpu_some", "psi_memory_some", "psi_memory_full"):
        if k in S[0] and k in S[-1]:
            out[k] = 100 * (S[-1][k] - S[0][k]) / 1e6 / span     # % of wall time with a task stalled
    if "freq" in S[0]:
        out["freq_mhz"] = float(np.mean([np.mean(s["freq"]) for s in S if s.get("freq")]))
    if "rx" in S[0]:
        out["wlan_rx_mbps"] = (S[-1]["rx"] - S[0]["rx"]) * 8 / 1e6 / span
        out["wlan_tx_mbps"] = (S[-1]["tx"] - S[0]["tx"]) * 8 / 1e6 / span
    p0, p1 = snaps["snap_start"]["procs"], snaps["snap_end"]["procs"]
    dt = snaps["snap_end"]["t"] - snaps["snap_start"]["t"]
    groups = {}
    rows = []
    for pid, e in p1.items():
        s = p0.get(pid)
        c = 100 * (e["cpu"] - s["cpu"]) / HZ / dt if s and s["comm"] == e["comm"] else None
        g = group_of(e["cmd"])
        G = groups.setdefault(g, {"cpu": 0.0, "rss_mb": 0.0, "n": 0})
        G["cpu"] += c or 0.0; G["rss_mb"] += e["rss"] / 2**20; G["n"] += 1
        rows.append((pid, e["comm"], e["cmd"], c, e["rss"] / 2**20, g))
    out["groups"] = groups
    # per-process runqueue wait from thread schedstat
    t0, t1 = snaps["snap_start"]["threads"], snaps["snap_end"]["threads"]
    sched = {}
    for key, (run1, wait1) in t1.items():
        if key in t0:
            run0, wait0 = t0[key]
            d = sched.setdefault(key[0], [0, 0, 0]); d[0] += run1 - run0; d[1] += wait1 - wait0; d[2] += 1
    out["sched"] = {}
    for pid, (run, wait, n) in sched.items():
        name = p1.get(pid, {}).get("cmd", "?")[:60]
        mem = snaps["snap_end"].get("mem", {}).get(pid, {})
        out["sched"][pid] = {"cmd": name, "cpu_pct": 100 * run / 1e9 / dt, "wait_ms_per_s": wait / 1e6 / dt,
                             "wait_per_run": wait / run if run else None, "threads": n,
                             "pss_mb": mem.get("Pss"), "private_mb": (mem.get("Private_Dirty", 0) + mem.get("Private_Clean", 0)) or None}
    print(f"### {label} ({len(S)} samples, {span:.0f} s)")
    print(f"CPU % of 4 cores: mean {out['cpu_mean']:.1f}, p95 {out['cpu_p95']:.1f}, max {out['cpu_max']:.1f}; "
          "per core " + ", ".join(f"{k} {v:.1f}" for k, v in cores.items()))
    print(f"load1 {out['load1']:.2f}, running {out['run_q']:.2f}"
          + (f", PSI cpu some {out['psi_cpu_some']:.2f} %" if "psi_cpu_some" in out else "")
          + (f", PSI mem some {out['psi_memory_some']:.2f} %" if "psi_memory_some" in out else "")
          + (f", freq {out['freq_mhz']:.0f} MHz" if "freq_mhz" in out else "")
          + (f", wlan rx {out['wlan_rx_mbps']:.2f} / tx {out['wlan_tx_mbps']:.2f} Mbit/s" if "wlan_rx_mbps" in out else ""))
    print(f"RAM used mean {out['mem_used_mean']:.0f} max {out['mem_used_max']:.0f} MB, available min {out['mem_avail_min']:.0f} MB, "
          f"swap {out['swap_used']:.0f} MB, shmem {out['shmem']:.0f} MB")
    print("groups: " + "; ".join(f"{g} cpu {v['cpu']:.1f}% rss {v['rss_mb']:.0f} MB ({v['n']} procs)" for g, v in groups.items()))
    print("top CPU:")
    for pid, comm, cmd, c, r, g in sorted([x for x in rows if x[3] is not None], key=lambda x: -x[3])[:8]:
        print(f"  {c:5.1f}%  rss {r:6.1f} MB  [{g}] {pid} {comm} {cmd[:70]}")
    for pid, d in out["sched"].items():
        print(f"sched {pid} {d['cmd'][:50]}: cpu {d['cpu_pct']:.1f}%, runqueue wait {d['wait_ms_per_s']:.1f} ms/s "
              f"({(d['wait_per_run'] or 0):.2f} per ms run), {d['threads']} threads, PSS {d['pss_mb'] or 0:.0f} MB, "
              f"private {d['private_mb'] or 0:.0f} MB")
    print("JSON " + json.dumps(out, default=float))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "")
