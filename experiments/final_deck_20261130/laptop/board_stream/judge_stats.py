"""Judgment timing and stream rate from a stream_run judgments.jsonl, restricted to the sampling window in MARKS.
Usage: python3 judge_stats.py JUDGMENTS.jsonl MARKS.txt"""
import json
import sys

import numpy as np

rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
marks = dict(l.split() for l in open(sys.argv[2]) if l.strip())
t0, t1 = float(marks["sample_start"]), float(marks.get("sample_end", 1e18))
R = [r for r in rows if "wall" in r and "event" not in r and t0 <= r["wall"] <= t1]
J = [r for r in R if "p" in r]
tt = np.array([r["t_total"] for r in J])
gaps = np.diff([r["wall"] for r in R])
fps = np.array([r["frames_new"] for r in R[1:]]) / gaps if len(R) > 1 else np.array([])
win = np.array([r["frames"] for r in J])
print(f"hops in window {len(R)}, judged {len(J)}, span {t1 - t0:.0f} s -> expected {int((t1 - t0) / 5)} hops")
if len(J):
    print(f"judgment total s: median {np.median(tt):.2f}, p95 {np.percentile(tt, 95):.2f}, max {tt.max():.2f}; "
          f"> 5 s: {np.mean(tt > 5) * 100:.1f} %")
    keys = sorted({k for r in J for k in r["t"]})
    print("stages median s: " + ", ".join(f"{k} {np.median([r['t'].get(k, 0) for r in J]):.3f}" for k in keys))
    print(f"hop interval s: median {np.median(gaps):.2f}, max {gaps.max():.2f}")
    print(f"stream frames/s per hop: median {np.median(fps):.1f}, p5 {np.percentile(fps, 5):.1f}, min {fps.min():.1f}; "
          f"frames in the 61 s window: median {np.median(win):.0f} ({np.median(win) / 61:.1f} /s)")
    print(f"P median {np.median([r['p'] for r in J]):.3f}; ring {J[-1].get('ring_mb')} MB")
    print("JSON " + json.dumps({"n": len(J), "t_med": float(np.median(tt)), "t_p95": float(np.percentile(tt, 95)),
                                "t_max": float(tt.max()), "over5": float(np.mean(tt > 5)), "fps_med": float(np.median(fps)),
                                "fps_p5": float(np.percentile(fps, 5)), "win_fps": float(np.median(win) / 61),
                                "gap_max": float(gaps.max()),
                                "stages": {k: float(np.median([r['t'].get(k, 0) for r in J])) for k in keys}}))
