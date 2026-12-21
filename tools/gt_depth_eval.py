"""Depth maps of test runs against ground-truth depth maps (T&T-style scenes: <scene>/depth/<view>.pfm with
<view>_mask.png, cameras in <scene>/cams), e.g. the Hunyuan3D reflective scenes.

The networks run below the ground-truth resolution, so the ground truth is brought to the output grid either
like the usual MVS loaders (--gt legacy: nearest neighbour) or by area on the pixel grid (--gt exact,
datasets.supervised.resize_depth).  Fine shares (1/16, 1/8) depend on that choice, coarse ones (1/2, Bad2)
hardly.  Errors are in the depth interval of each view's camera file, and also in ground-truth units: the mean
absolute error and the percentages under 0.05 / 0.1 / 0.2 that the earlier Hunyuan3D evaluation reported (as
fractions, Hunyuan3D_eval5/eval_1536_four_methods).  Both read-outs are scored when a run saved depth_peak/ next
to depth_est/.

Only surface pixels count: inside the mask if there is one, with a finite ground truth above zero and below the
largest float16 value.  The Hunyuan3D renders store the empty background at that value (65504) and their masks
are all white, so without the last test the background was scored as well.

    python tools/gt_depth_eval.py --data DATA_ROOT --runs base old new --gt exact --out report.json
"""

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from datasets.supervised import resize_depth  # noqa: E402

LIMITS = (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0, 2.0)
UNITS = (0.05, 0.1, 0.2)
BACKGROUND = float(np.finfo(np.float16).max)


def read_pfm(path):
    with open(path, "rb") as stream:
        header = stream.readline().decode().rstrip()
        width, height = map(int, re.findall(r"\d+", stream.readline().decode()))
        scale = float(stream.readline().decode().rstrip())
        data = np.fromfile(stream, "<f4" if scale < 0 else ">f4")
    channels = 3 if header == "PF" else 1
    return np.flipud(data.reshape(height, width, channels)[..., 0] if channels == 3 else data.reshape(height, width))


def interval_of(cam_path):
    lines = [line for line in Path(cam_path).read_text().split("\n") if line.strip()]
    return float(lines[-1].split()[1])


def surface(truth, mask_path):
    """Pixels with a ground-truth surface: in the mask if there is one, finite, above zero and below BACKGROUND."""
    with np.errstate(invalid="ignore"):
        mask = np.isfinite(truth) & (truth > 0) & (truth < BACKGROUND)
    if mask_path.exists():
        mask &= cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 0
    return mask


def add(table, key, error, interval):
    """error in depth intervals; interval turns it into ground-truth units."""
    row = table.setdefault(key, np.zeros(len(LIMITS) + len(UNITS) + 4))
    row[: len(LIMITS)] += [(error <= limit).sum() for limit in LIMITS]
    absolute = error * interval
    row[len(LIMITS): len(LIMITS) + len(UNITS)] += [(absolute < limit).sum() for limit in UNITS]
    inlier = error <= 1.0
    row[-4] += absolute.sum()
    row[-3] += error[inlier].sum()
    row[-2] += inlier.sum()
    row[-1] += error.size


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", type=Path, required=True, help="dataset root holding <scene>/depth and <scene>/cams")
    parser.add_argument("--runs", nargs="+", required=True, help="folders under results/inference")
    parser.add_argument("--root", type=Path, default=CODE.parent)
    parser.add_argument("--gt", choices=("exact", "legacy"), default="exact")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    table = {}
    for run in args.runs:
        folder = args.root / "results/inference" / run
        for scene_dir in sorted(p for p in folder.iterdir() if p.is_dir() and (p / "depth_est").is_dir()):
            scene = scene_dir.name
            for path in sorted((scene_dir / "depth_est").glob("*.npy")):
                view = int(path.stem)
                truth_path = args.data / scene / "depth" / f"{view:08d}.pfm"
                if not truth_path.exists():
                    continue
                truth = read_pfm(truth_path).astype(np.float32)
                mask = surface(truth, args.data / scene / "depth" / f"{view:08d}_mask.png")
                interval = interval_of(args.data / scene / "cams" / f"{view:08d}_cam.txt")
                maps = {"expectation": np.load(path)}
                peak_path = scene_dir / "depth_peak" / path.name
                if peak_path.exists():
                    maps["peak"] = np.load(peak_path)
                height, width = maps["expectation"].shape
                if args.gt == "legacy":
                    gt = cv2.resize(truth, (width, height), interpolation=cv2.INTER_NEAREST)
                    valid = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
                else:
                    gt, valid = resize_depth(truth, mask.astype(np.float32), (width, height))
                    valid = valid > 0.5
                valid &= gt > 0
                for readout, depth in maps.items():
                    error = np.abs(depth.astype(np.float64) - gt)[valid] / interval
                    add(table, (run, readout, scene), error, interval)
                    add(table, (run, readout, "all"), error, interval)
            print(f"{run} {scene} done", flush=True)
    report = {}
    print(f"\n{'run':16s} {'read-out':12s} {'scene':6s}  1/16   1/8   1/4   1/2    1     2  | inMAE  Bad2  "
          f"|  MAE    <.05   <.1   <.2  | pixels")
    for (run, readout, scene), row in sorted(table.items(), key=lambda item: (item[0][0], item[0][1], item[0][2] != "all", item[0][2])):
        total = max(row[-1], 1)
        share = 100 * row[: len(LIMITS)] / total
        units = 100 * row[len(LIMITS): len(LIMITS) + len(UNITS)] / total
        entry = dict(zip(("1/16", "1/8", "1/4", "1/2", "1", "2"), share.round(2).tolist()),
                     inlier_mae=round(float(row[-3] / max(row[-2], 1)), 4), bad2=round(float(100 - share[-1]), 2),
                     mae=round(float(row[-4] / total), 5),
                     **{f"lt_{limit:g}": round(float(value), 2) for limit, value in zip(UNITS, units)},
                     pixels=int(row[-1]))
        report.setdefault(run, {}).setdefault(readout, {})[scene] = entry
        print(f"{run:16s} {readout:12s} {scene:6s} " + " ".join(f"{v:5.2f}" for v in share)
              + f" | {entry['inlier_mae']:.3f} {entry['bad2']:5.2f} | {entry['mae']:.4f} "
              + " ".join(f"{v:5.2f}" for v in units) + f" | {entry['pixels']}")
    if args.out:
        args.out.write_text(json.dumps(dict(gt=args.gt, report=report), indent=1))


if __name__ == "__main__":
    main()
