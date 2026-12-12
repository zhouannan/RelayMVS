"""Screen Tanks & Temples submissions and measure DTU fused point clouds."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from evaluation.cloud import evaluate_cloud, freeze_scene
from evaluation.dtu import evaluate_dtu, from_mat
from evaluation.reporting import DECISIONS, markdown
from evaluation.tanks_laser import PUBLIC_TAU_M, laser_score


def json_file(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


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


def tanks_scenes(split, chosen):
    standard = (CODE / "lists/tanksandtemples" / (split + ".txt")).read_text().split()
    scenes = chosen or standard
    if len(set(scenes)) != len(scenes) or not set(scenes) <= set(standard):
        raise ValueError(f"Expected distinct {split} scene names from {standard}")
    return scenes, set(scenes) == set(standard)


def run_tanks(args):
    scenes, full_split = tanks_scenes(args.split, args.scenes)
    profile = json_file(args.profile)[args.split] if args.profile else {}
    for key in ("evidence", "baseline", "calibration"):
        if getattr(args, key) is None and profile.get(key):
            setattr(args, key, (args.profile.parent / profile[key]).resolve())
    args.depth_folder = args.depth_folder or profile.get("depth_folder", "depth_est")
    args.camera_folder = args.camera_folder or profile.get("camera_folder", "cams_test")
    if not args.evidence:
        raise ValueError("Provide --evidence or --profile with a fixed evidence directory")
    if args.sample_points < 25:
        raise ValueError("Use at least 25 sample points")
    if args.points.is_file() and (len(scenes) != 1 or args.pattern != "{scene}.ply"):
        raise ValueError("For an individual PLY, select exactly one --scenes entry and omit --pattern")
    files = {scene: args.points if args.points.is_file() else args.points / args.pattern.format(scene=scene)
             for scene in scenes}
    if len({p.resolve() for p in files.values()}) != len(files):
        raise ValueError("The point-file pattern resolves multiple scenes to the same file")
    protocol = {k: getattr(args, k) for k in ("views", "stride", "sample_points", "pca_points",
                                             "seed", "depth_folder", "camera_folder", "radius_px")}
    report = {"format": "tanks-depth-screen-v1", "run": args.run_id or args.points.name,
              "split": args.split, "full_split": full_split, "protocol": protocol,
              "scenes": {}}
    for scene in scenes:
        row = evaluate_cloud(files[scene], args.evidence / scene, protocol)
        report["scenes"][scene] = row
        print(f"{scene}: local F@1% {100*row['metrics']['f_01']:.2f}, "
              f"depth coverage {100*row['metrics']['visible_coverage']:.2f}%", flush=True)
    report["mean_local_f_pct"] = float(np.mean([100*r["metrics"]["f_01"] for r in report["scenes"].values()]))
    if args.calibration and not args.baseline:
        raise ValueError("--calibration requires a --baseline report")
    if args.baseline:
        from evaluation.screening import compare
        report["comparison"] = compare(report, json_file(args.baseline),
                                       json_file(args.calibration) if args.calibration else None)
    return report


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
    t = subs.add_parser("tanks", help="Score fused PLYs against fixed same-frame depth evidence")
    t.add_argument("--points", type=Path, required=True, help="Directory of clouds, or a single PLY with --scenes")
    t.add_argument("--pattern", default="{scene}.ply", help="Relative PLY path inside --points, e.g. {scene}/depth_est.ply")
    t.add_argument("--evidence", type=Path, help="Directory of frozen Scene.npz files or native fixed depth/camera folders")
    t.add_argument("--profile", type=Path, help="Machine-specific reference, incumbent, and calibration paths")
    t.add_argument("--split", choices=["advanced", "intermediate"], required=True)
    t.add_argument("--scenes", nargs="+")
    t.add_argument("--depth-folder")
    t.add_argument("--camera-folder")
    t.add_argument("--run-id")
    t.add_argument("--baseline", type=Path)
    t.add_argument("--calibration", type=Path)
    t.add_argument("--views", type=positive, default=24)
    t.add_argument("--stride", type=positive, default=8)
    t.add_argument("--sample-points", type=positive, default=400000)
    t.add_argument("--pca-points", type=positive, default=6000)
    t.add_argument("--radius-px", type=positive, default=32,
                   help="PCA sphere radius in fixed reference native-pixel footprints")
    t.add_argument("--seed", type=int, default=20261202)
    d = subs.add_parser("dtu", help="Evaluate a candidate PLY set or summarize existing official MATLAB distance files")
    src = d.add_mutually_exclusive_group(required=True)
    src.add_argument("--points", type=Path)
    src.add_argument("--mat-dir", type=Path)
    d.add_argument("--method")
    d.add_argument("--pattern")
    d.add_argument("--gt-root", type=Path, default=CODE.parent / "data/dtu/evaluation")
    d.add_argument("--scans", type=positive, nargs="+")
    d.add_argument("--seed", type=int, default=20261202)
    c = subs.add_parser("calibrate", help="Backtest local directions against recorded server F-scores")
    c.add_argument("--reports", nargs="+", type=Path, required=True)
    c.add_argument("--labels", type=Path, required=True)
    c.add_argument("--path-map", nargs=2, metavar=("OLD_ROOT", "LOCAL_ROOT"))
    c.add_argument("--deadband", type=float, default=.10, help="Ignore near-ties up to this many official F points in direction statistics")
    pair = subs.add_parser("compare", help="Compare cached reports without rereading large PLYs")
    pair.add_argument("--report", type=Path, required=True)
    pair.add_argument("--baseline", type=Path, required=True)
    pair.add_argument("--calibration", type=Path)
    g = subs.add_parser("tanks-laser", help="Public training scenes with local laser ground truth and an initial registration")
    g.add_argument("--scene", choices=sorted(PUBLIC_TAU_M), required=True)
    g.add_argument("--points", type=Path, required=True, help="Individual reconstructed PLY")
    g.add_argument("--reference", type=Path, required=True, help="Directory containing Scene.ply and the official Scene.json crop")
    frame = g.add_mutually_exclusive_group(required=True)
    frame.add_argument("--transform", type=Path, help="4x4 from the candidate world to the laser coordinate system")
    frame.add_argument("--in-laser-frame", action="store_true")
    g.add_argument("--refine-alignment", action="store_true", help="Refine the initial similarity using three cropped ICP passes")
    f = subs.add_parser("freeze", help="Cache the exact evaluation rays/depths once for use across fusion runs")
    f.add_argument("--source", type=Path, required=True)
    f.add_argument("--split", choices=["advanced", "intermediate"], required=True)
    f.add_argument("--scenes", nargs="+")
    f.add_argument("--depth-folder", default="depth_est")
    f.add_argument("--camera-folder", default="cams_test")
    f.add_argument("--views", type=positive, default=24)
    f.add_argument("--stride", type=positive, default=8)
    for p in (t, d, c, f, g, pair):
        p.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "freeze":
        scenes, _ = tanks_scenes(args.split, args.scenes)
        manifest = args.out / "manifest.json"
        entries = {}
        if manifest.exists():
            old = json_file(manifest)
            if (old["split"] != args.split or old["source"] != str(args.source.resolve())
                    or old["views"] != args.views or old["stride"] != args.stride
                    or old["depth_folder"] != args.depth_folder or old["camera_folder"] != args.camera_folder):
                raise ValueError("The existing manifest uses different sources or settings")
            entries.update(old["scenes"])
        entries.update({scene: freeze_scene(args.source / scene, args.out, args.depth_folder, args.camera_folder,
                                             args.views, args.stride) for scene in scenes})
        _, full = tanks_scenes(args.split, list(entries))
        report = {"split": args.split, "source": str(args.source.resolve()), "views": args.views, "stride": args.stride,
                  "depth_folder": args.depth_folder, "camera_folder": args.camera_folder,
                  "full_split": full, "scenes": entries}
        args.out = manifest
    elif args.command == "tanks-laser":
        report = laser_score(args.points, args.reference, args.scene, args.transform, args.refine_alignment)
        print(f"{args.scene}: P {report['precision_pct']:.2f} R {report['recall_pct']:.2f} F {report['fscore_pct']:.2f}")
    elif args.command == "tanks":
        report = run_tanks(args)
    elif args.command == "dtu":
        report = run_dtu(args)
    elif args.command == "compare":
        from evaluation.screening import compare
        report = json_file(args.report)
        report["comparison"] = compare(report, json_file(args.baseline),
                                       json_file(args.calibration) if args.calibration else None)
    else:
        from evaluation.screening import backtest
        report = backtest([json_file(f) for f in args.reports], json_file(args.labels), args.deadband, args.path_map)
        report["label_source"] = str(args.labels.resolve())
        report["source_reports"] = [str(path.resolve()) for path in args.reports]
        print(report["status"])
    save_text(args.out, json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    if args.command != "freeze":
        md = args.out.with_suffix(".md") if args.out.suffix == ".json" else Path(str(args.out) + ".md")
        save_text(md, markdown(report))
        if "comparison" in report:
            print(DECISIONS[report["comparison"]["decision"]])
        print(md)
    print(args.out)


if __name__ == "__main__":
    main()
