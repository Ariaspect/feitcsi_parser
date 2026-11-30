"""Assemble experiments/final_deck_20261130 (verbatim copies + MANIFEST.tsv: path, origin, bytes, sha256).
Usage: python3 build_pkg.py REPO_ROOT [stage...]   stages: lg laptop board report manifest (default: all)"""
import hashlib, os, shutil, subprocess, sys
from pathlib import Path

REPO = Path(sys.argv[1]); STAGES = sys.argv[2:] or ["lg", "laptop", "board", "report", "manifest"]
PKG = REPO / "experiments" / "final_deck_20261130"
SP = Path("/tmp/claude-1000/-home-cyphy-feitcsi-parser-wt-ml/fa963124-939d-4e6f-93f8-1515da3c59dc/scratchpad")
LGS = "/home/lg_csi/ml_lab/scripts"; LGD = "/home/lg_csi/ml_lab/data/env2data13"
ORIGIN = {}                                            # package path -> origin
LG = {
    "lg/scripts": [f"{LGS}/{f}" for f in (
        "cy_vac_posthoc.py", "cy_vac_posthoc2.py", "cy_vac_posthoc3.py", "cy_vac_posthoc_seeds.py", "cy_deck_cropmin.py",
        "cy_deck_cropmin30.py", "cy_deck_cropmin_lowp5.py", "cy_cropmin_why.py", "cy_calib_sep_s3.py",
        "cy_ablation_cropmin.py", "cy_export_deck_model.py")],
    "lg/results/cropmin": [f"{LGD}/cropmin/{f}" for f in (
        "loeo_rows.csv", "lowp5_rows.csv", "loeo30_rows.csv", "scn_A.csv", "scn_B.csv", "scn_C.csv", "scn_D.csv",
        "scn30_A.csv", "scn30_B.csv", "scn30_C.csv", "scn30_D.csv", "scn30_DEMO.csv", "cy_deck_cropmin30.out",
        "cy_deck_cropmin30_D.out", "cy_deck_cropmin_lowp5.out", "cy_calib_sep_s3.out", "cy_cropmin_why.out")]
                         + [f"{LGD}/cropmin_run.out"],
    "lg/results/vac_posthoc": [f"{LGD}/{f}" for f in (
        "vac_posthoc.out", "vac_posthoc2.out", "vac_posthoc3.out", "vac_posthoc_seeds.out", "vac_posthoc.pkl",
        "vac_posthoc2.pkl", "vac_posthoc3.pkl")],
    "lg/results/ablation_cropmin": [f"{LGD}/embed/{f}" for f in (
        "ablation_cropmin.out", "ablation_cropmin_table.csv", "ablation_cropmin_rows.csv.gz")],
    "lg/results/deck_model": [f"{LGD}/deck_model/tfm_deck.json", f"{LGD}/deck_model/tfm_deck.npz"],
}
LAPTOP = {
    "laptop/deck": [SP / "cropmin" / f for f in ("values.py", "gen.py", "review.py", "gen30.py", "review30.py", "delays.py",
                                                 "deck.py", "delays_60.csv", "delays_30.csv")],
    "laptop/export": [SP / "repo" / "export_deck_model.py", SP / "repo" / "build_pkg.py"],
}
BOARD = {
    "laptop/board_single": [SP / "bench" / f for f in ("bench_cropmin_board.py", "board_cropmin.log", "board_cropmin.json",
                                                       "board_deck.log", "board_deck.json", "board_deck2.log", "board_deck2.json")],
    "laptop/board_stream": [p for p in sorted((SP / "perf2").iterdir())
                            if p.is_file() and not p.name.startswith(".") and "smoke" not in p.name],   # the smoke run judged nothing
}
REPORT = {"report": [SP / "report" / "final_report.md"]}


def put(dst_dir: str, src, remote: bool) -> None:
    d = PKG / dst_dir; d.mkdir(parents=True, exist_ok=True)
    name = Path(str(src)).name; out = d / name
    if remote:
        subprocess.run(["scp", "-q", f"lg:{src}", str(out)], check=True); ORIGIN[f"{dst_dir}/{name}"] = f"lg:{src}"
    else:
        if not Path(src).exists():
            print("missing", src); return
        shutil.copy2(src, out); ORIGIN[f"{dst_dir}/{name}"] = f"laptop:{src}"


for stage, table, remote in (("lg", LG, True), ("laptop", LAPTOP, False), ("board", BOARD, False), ("report", REPORT, False)):
    if stage in STAGES:
        for d, files in table.items():
            for f in files:
                put(d, f, remote)
# origins accumulate across runs in .origins.tsv (each stage can run alone)
of = PKG / ".origins.tsv"
mf = PKG / "MANIFEST.tsv"                              # origins of an earlier build, then this run's
old = {l.split("\t")[0]: l.split("\t")[1] for l in mf.read_text().splitlines()[1:]} if mf.exists() else {}
old.update(dict(l.rstrip("\n").split("\t") for l in of.open()) if of.exists() else {})
old.update(ORIGIN); of.write_text("".join(f"{k}\t{v}\n" for k, v in sorted(old.items())))
if "manifest" in STAGES:
    rows = ["path\torigin\tbytes\tsha256"]
    for p in sorted(PKG.rglob("*")):
        if p.is_file() and p.name not in ("MANIFEST.tsv", ".origins.tsv"):
            rel = str(p.relative_to(PKG))
            rows.append(f"{rel}\t{old.get(rel, 'written in the repo')}\t{p.stat().st_size}\t{hashlib.sha256(p.read_bytes()).hexdigest()}")
    (PKG / "MANIFEST.tsv").write_text("\n".join(rows) + "\n")
    of.unlink()
    print("manifest", len(rows) - 1, "files")
