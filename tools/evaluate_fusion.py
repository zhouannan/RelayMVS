"""Evaluate fused point clouds against DTU and Tanks and Temples laser scans."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from evaluation.dtu import evaluate_dtu, from_mat
from evaluation.tanks_laser import PUBLIC_TAU_M, laser_score


def markdown(report):
    if report["format"] == "dtu-points-v1":
        lines = ["# DTU", "", "| Scan | Accuracy (mm) | Completeness (mm) | Overall (mm) |",
                 "| --- | ---: | ---: | ---: |"]
        for name, row in [*report["scans"].items(), ("Mean", report["macro"])]:
            lines.append(f"| {name} | {row['accuracy_mm']:.5f} | {row['completeness_mm']:.5f} | "
                         f"{row['overall_mm']:.5f} |")
    elif report["format"] == "tanks-public-laser-v1":
        lines = [f"# Tanks and Temples · {report['scene']}", "",
                 "| Threshold (mm) | Precision (%) | Recall (%) | F-score (%) |",
                 "| ---: | ---: | ---: | ---: |",
                 f"| {1000 * report['threshold_m']:g} | {report['precision_pct']:.3f} | "
                 f"{report['recall_pct']:.3f} | {report['fscore_pct']:.3f} |"]
    else:
        raise ValueError("Unknown evaluation format")
    return "\n".join(lines) + "\n"


def save_text(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(content, encoding="utf-8")
        if os.name == "posix":
            temporary.chmod(0o640)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def run_dtu(args):
    standard = [int(s[4:]) for s in (CODE / "lists/dtu/test.txt").read_text().split()]
    scans = args.scans or standard
    if len(set(scans)) != len(scans):
        raise ValueError("Duplicate scan identifiers")
    if args.points and not args.pattern:
        raise ValueError("Provide --pattern, for example 'relaymvs_{scan:03d}.ply' or 'scan{scan}.ply'")
    if args.mat_dir and not args.method:
        raise ValueError("Provide the MATLAB --method prefix")
    rows = {}
    for scan in scans:
        if args.mat_dir:
            row = from_mat(args.mat_dir / f"{args.method}_Eval_IJCV_{scan}.mat", scan)
        else:
            row = evaluate_dtu(args.points / args.pattern.format(scan=scan), args.gt_root, scan, args.seed)
        rows[str(scan)] = row
        print(f"scan{scan}: Acc {row['accuracy_mm']:.5f}  Comp {row['completeness_mm']:.5f}  "
              f"Overall {row['overall_mm']:.5f} mm", flush=True)
    aggregate = {k: float(np.mean([r[k] for r in rows.values()])) for k in
                 ("accuracy_mm", "completeness_mm", "overall_mm")}
    return {"format": "dtu-points-v1", "source": "archived_matlab" if args.mat_dir else "python_points",
            "seed": None if args.mat_dir else args.seed, "complete_standard_split": set(scans) == set(standard),
            "scans": rows, "macro": aggregate}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    d = subs.add_parser("dtu", help="Evaluate DTU point clouds or load MATLAB distances")
    src = d.add_mutually_exclusive_group(required=True)
    src.add_argument("--points", type=Path)
    src.add_argument("--mat-dir", type=Path)
    d.add_argument("--method")
    d.add_argument("--pattern")
    d.add_argument("--gt-root", type=Path, default=CODE.parent / "data/dtu/evaluation")
    d.add_argument("--scans", type=positive, nargs="+")
    d.add_argument("--seed", type=int, default=20261202)
    g = subs.add_parser("tanks-laser", help="Public training scenes with local laser ground truth and an initial registration")
    g.add_argument("--scene", choices=sorted(PUBLIC_TAU_M), required=True)
    g.add_argument("--points", type=Path, required=True, help="Individual reconstructed PLY")
    g.add_argument("--reference", type=Path, required=True, help="Directory containing Scene.ply and the official Scene.json crop")
    frame = g.add_mutually_exclusive_group(required=True)
    frame.add_argument("--transform", type=Path, help="4x4 transform from reconstruction to laser coordinates")
    frame.add_argument("--in-laser-frame", action="store_true")
    g.add_argument("--refine-alignment", action="store_true", help="Refine the initial similarity using three cropped ICP passes")
    for command in (d, g):
        command.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "dtu":
        report = run_dtu(args)
    else:
        report = laser_score(args.points, args.reference, args.scene, args.transform, args.refine_alignment)
        print(f"{args.scene}: P {report['precision_pct']:.2f} R {report['recall_pct']:.2f} F {report['fscore_pct']:.2f}")
    save_text(args.out, json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    md = args.out.with_suffix(".md") if args.out.suffix == ".json" else Path(str(args.out) + ".md")
    save_text(md, markdown(report))
    print(md)
    print(args.out)


if __name__ == "__main__":
    main()
