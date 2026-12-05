"""Benchmark: the Python reference (backend: MTKIndex + tfm_phys_fast.series + tfm_phys.judge) against native builds on
the same windows. One thread each, pinned to one core; every figure is the median of REPS runs.

  latency     seconds per window for the series + calibration + forward (the index and the process start excluded):
              Python in-process timer; native from its --timing stages
  end to end  wall seconds to judge the env set as the CLI would be used (one process per capture: start, index, one
              window, output), and the Day 1 subset (one process, one index, many windows)
  memory      peak RSS of judging one one-minute capture, and of the Day 1 subset
  throughput  Day 1 windows per second with --threads 1, 2, 4, 6 (native only; one process)

Usage (repo root): .venv/bin/python native/bench/bench.py [--reps N] [--core C] [--no-python]
                    [--throughput LABEL,...] LABEL=BINARY ... > results.json
The binaries are built by native/bench/build_variants.sh. Python is measured when no --no-python flag is given."""
from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tests.captures import capture  # noqa: E402

ENV_STEMS = ["20261013_030844", "20261013_031054", "20261013_031305", "20261030_171347", "20261009_112535",
             "20261013_120426", "20261021_142736", "20261022_040441", "20261022_115821", "20261023_115348"]
ENV_FOLDS = ["env1", "env1", "env1", "env2", "env2", "env1", "env3", "env3", "env3", "env3-1"]
DAY1 = "20261023_132301"
DAY1_T0 = [float(t) for t in range(0, 9000, 300)]       # 30 windows across the 2.6 h session


def median(xs):
    return statistics.median(xs)


def maxrss_kb(cmd: list[str], env=None) -> int:
    out = subprocess.run(["/usr/bin/time", "-f", "%M"] + cmd, capture_output=True, text=True, env=env, check=True)
    return int(out.stderr.strip().splitlines()[-1])


def python_latency(reps: int) -> dict:
    """Per-window seconds of series + judge in one Python process (index built once per capture, outside the timer)."""
    code = r"""
import json, sys, time
sys.path.insert(0, %r)
from backend import mtk, tfm_phys as TP, tfm_phys_fast as TF
from tests.captures import capture
jobs = json.loads(sys.argv[1]); reps = int(sys.argv[2])
out = []; idx_s = []
for stem, fold, t0s in jobs:
    p = capture(stem)
    a = time.perf_counter(); idx = mtk.MTKIndex(p); idx_s.append(time.perf_counter() - a)
    for t0 in t0s:
        best = []
        for r in range(reps):
            a = time.perf_counter()
            s = TF.series(p, t0, t0 + 61.0, idx, channels=TP.PHYS_CHANNELS)
            TP.judge(TP.matrix(s["S"]), TP.MODEL, {"fold": fold}, stem)
            best.append(time.perf_counter() - a)
        out.append(sorted(best)[len(best) // 2])
print(json.dumps({"window_s": out, "index_s": idx_s}))
""" % str(ROOT)
    jobs = [[s, f, [0.0]] for s, f in zip(ENV_STEMS, ENV_FOLDS)] + [[DAY1, "scnC", DAY1_T0]]
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    r = subprocess.run(["taskset", "-c", CORE, sys.executable, "-c", code, json.dumps(jobs), str(reps)],
                       capture_output=True, text=True, env=env, check=True)
    return json.loads(r.stdout)


def native_latency(binary: str, reps: int) -> dict:
    out, stages = [], {}
    for stem, fold, t0s in [(s, f, [0.0]) for s, f in zip(ENV_STEMS, ENV_FOLDS)] + [(DAY1, "scnC", DAY1_T0)]:
        cmd = ["taskset", "-c", CORE, binary, "--fold", fold, "--timing", "--repeat", str(reps),
               "--t0", ",".join(map(str, t0s)), str(capture(stem))]
        for line in subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.splitlines():
            t = json.loads(line)["timings"]
            out.append(sum(t.values()))
            for k, v in t.items():
                stages.setdefault(k, []).append(v)
    return {"window_s": out, "stages": {k: median(v) for k, v in stages.items()}}


def end_to_end(cmds: list[list[str]], reps: int, env=None) -> float:
    walls = []
    for _ in range(reps):
        a = time.perf_counter()
        for c in cmds:
            subprocess.run(["taskset", "-c", CORE] + c, capture_output=True, check=True, env=env)
        walls.append(time.perf_counter() - a)
    return median(walls)


def python_cli(stem: str, fold: str, t0s: list[float]) -> list[str]:
    code = r"""
import sys; sys.path.insert(0, %r)
from backend import mtk, tfm_phys as TP, tfm_phys_fast as TF
from tests.captures import capture
stem, fold = sys.argv[1], sys.argv[2]; p = capture(stem); idx = mtk.MTKIndex(p)
for t0 in map(float, sys.argv[3].split(",")):
    s = TF.series(p, t0, t0 + 61.0, idx, channels=TP.PHYS_CHANNELS)
    print(TP.judge(TP.matrix(s["S"]), TP.MODEL, {"fold": fold}, stem)[1]["p"])
""" % str(ROOT)
    return [sys.executable, "-c", code, stem, fold, ",".join(map(str, t0s))]


def main() -> None:
    global CORE
    args = sys.argv[1:]
    reps = int(args[args.index("--reps") + 1]) if "--reps" in args else 5
    CORE = args[args.index("--core") + 1] if "--core" in args else "11"
    want_py = "--no-python" not in args
    thr_labels = args[args.index("--throughput") + 1].split(",") if "--throughput" in args else []
    bins = dict(a.split("=", 1) for a in args if "=" in a)
    env1 = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    res: dict = {"reps": reps, "core": CORE, "env_windows": len(ENV_STEMS), "day1_windows": len(DAY1_T0)}
    one_min = str(capture(ENV_STEMS[7]))
    if want_py:
        lat = python_latency(max(1, reps // 2))
        res["python"] = {
            "latency_ms": 1e3 * median(lat["window_s"]),
            "latency_env_ms": 1e3 * median(lat["window_s"][:len(ENV_STEMS)]),
            "latency_day1_ms": 1e3 * median(lat["window_s"][len(ENV_STEMS):]),
            "index_1min_ms": 1e3 * median(lat["index_s"][:len(ENV_STEMS)]),
            "index_day1_s": lat["index_s"][-1],
            "e2e_env_s": end_to_end([python_cli(s, f, [0.0]) for s, f in zip(ENV_STEMS, ENV_FOLDS)], max(1, reps // 2), env1),
            "e2e_day1_s": end_to_end([python_cli(DAY1, "scnC", DAY1_T0)], 1, env1),
            "rss_1min_mb": maxrss_kb(python_cli(ENV_STEMS[7], "env3", [0.0]), env1) / 1024,
            "rss_day1_mb": maxrss_kb(python_cli(DAY1, "scnC", DAY1_T0[:3]), env1) / 1024,
        }
        print(json.dumps({"python": res["python"]}), file=sys.stderr, flush=True)
    for label, b in bins.items():
        lat = native_latency(b, reps)
        day1 = [b, "--fold", "scnC", "--t0", ",".join(map(str, DAY1_T0)), str(capture(DAY1))]
        thr = {}
        all_t0 = ",".join(str(float(t)) for t in range(0, 9300, 5))
        for th in ((1, 2, 4, 6) if label in thr_labels else ()):
            a = time.perf_counter()
            subprocess.run([b, "--fold", "scnC", "--threads", str(th), "--t0", all_t0, str(capture(DAY1))],
                           capture_output=True, check=True)
            thr[th] = (9300 // 5) / (time.perf_counter() - a)
        intra = {}
        if label in thr_labels:   # one window's wall time with its stages on 1, 2, 4, 6 threads
            for name, stem, fold, t0 in (("env_w0", ENV_STEMS[7], "env3", 0.0), ("day1_w", DAY1, "scnC", 3000.0)):
                for th in (1, 2, 4, 6):
                    out = subprocess.run([b, "--fold", fold, "--timing", "--repeat", str(max(5, reps)), "--threads",
                                          str(th), "--t0", str(t0), str(capture(stem))], capture_output=True, text=True,
                                         check=True).stdout
                    intra[f"{name}_t{th}"] = round(1e3 * json.loads(out)["wall_s"], 2)
        res[label] = {
            "intra_wall_ms": intra,
            "latency_ms": 1e3 * median(lat["window_s"]),
            "latency_env_ms": 1e3 * median(lat["window_s"][:len(ENV_STEMS)]),
            "latency_day1_ms": 1e3 * median(lat["window_s"][len(ENV_STEMS):]),
            "stages_ms": {k: round(1e3 * v, 2) for k, v in lat["stages"].items()},
            "e2e_env_s": end_to_end([[b, "--fold", f, str(capture(s))] for s, f in zip(ENV_STEMS, ENV_FOLDS)], reps),
            "e2e_day1_s": end_to_end([day1], reps),
            "rss_1min_mb": maxrss_kb([b, "--fold", "env3", one_min]) / 1024,
            "rss_day1_mb": maxrss_kb(day1[:4] + [",".join(map(str, DAY1_T0[:3])), day1[-1]]) / 1024,
            "day1_windows_per_s": {str(k): round(v, 1) for k, v in thr.items()},
        }
        print(json.dumps({label: res[label]}), file=sys.stderr, flush=True)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
