"""Check multi-scale training windows on real data, CPU only.

Warps every source window into the reference window with the ground-truth depth and the stage-4 cameras
of the sample, and reports per domain: window size, content scale, ground-truth cover, overlap (share of
the reference's valid pixels that land inside each source window) and the photometric error, next to the
error with the source camera deliberately `--offset` pixels off (the geometry must be clearly better) and
next to the whole-frame pipeline (the same config without `multi_scale`).

    python tools/check_windows.py --config CFG --samples 40
"""

import argparse
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from trainer.incremental import datasets_for_split  # noqa: E402

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def warp_errors(sample, offset=0.0):
    """[(overlap, mean absolute RGB error)] of every source view warped into the reference."""
    images = sample["imgs"] * STD + MEAN
    cameras = torch.as_tensor(sample["proj_matrices"]["stage4"]).double()
    depth = torch.as_tensor(sample["depth"]["stage4"]).double()
    valid = torch.as_tensor(sample["mask"]["stage4"]) > 0.5
    height, width = depth.shape
    rows, cols = torch.nonzero(valid, as_tuple=True)
    z = depth[rows, cols]
    pixels = torch.stack([cols.double(), rows.double(), torch.ones_like(z)])
    camera = torch.linalg.solve(cameras[0, 1, :3, :3], pixels) * z
    world = torch.linalg.inv(cameras[0, 0]) @ torch.cat([camera, torch.ones_like(z)[None]])
    reference = images[0][:, rows, cols]
    result = []
    for view in range(1, images.shape[0]):
        intrinsics = cameras[view, 1, :3, :3].clone()
        intrinsics[0, 2] += offset
        projected = intrinsics @ (cameras[view, 0] @ world)[:3]
        x, y = projected[0] / projected[2], projected[1] / projected[2]
        inside = (projected[2] > 0) & (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
        grid = torch.stack([x / (width - 1) * 2 - 1, y / (height - 1) * 2 - 1], -1).float()[None, None]
        colour = F.grid_sample(images[view][None], grid, align_corners=True)[0, :, 0]
        error = (colour - reference).abs().mean(0)[inside]
        result.append((inside.float().mean().item(), error.mean().item() if inside.any() else float("nan")))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=40)
    parser.add_argument("--offset", type=float, default=4.0, help="pixels at the window resolution")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    config["data"]["photometric_augmentation"] = False
    whole = copy.deepcopy(config)
    for name in ("dtu", "blended", "blended_low"):
        if name in whole["data"]:
            whole["data"][name].pop("multi_scale", None)
    for label, variant in (("windows", config), ("whole_frame", whole)):
        for name, dataset in datasets_for_split(variant, "train").items():
            random.seed(args.seed)
            picks = random.Random(args.seed).sample(range(len(dataset)), min(args.samples, len(dataset)))
            rows = []
            for index in picks:
                sample = dataset[index]
                height, width = sample["depth"]["stage4"].shape
                good, bad = warp_errors(sample), warp_errors(sample, args.offset)
                cover = float((sample["mask"]["stage4"] > 0.5).mean())
                scan, ref, _ = dataset.metas[index]
                native = dataset.read_cam_file(dataset._camera_path(scan, ref), 1.0)[0][0, 0] * 4.0
                scale = float(sample["proj_matrices"]["stage4"][0, 1, 0, 0]) / native
                rows.append((height, width, np.mean([g[0] for g in good]), min(g[0] for g in good),
                             np.nanmean([g[1] for g in good]), np.nanmean([b[1] for b in bad]), cover, scale))
            r = np.asarray(rows)
            sizes = sorted({(int(h), int(w)) for h, w in r[:, :2]})
            print(f"{label:11s} {name:11s} n={len(r)} windows {len(sizes)} kinds, median {np.median(r[:, 0]):.0f}x"
                  f"{np.median(r[:, 1]):.0f} | scale {r[:, 7].min():.2f}-{np.median(r[:, 7]):.2f}-{r[:, 7].max():.2f}"
                  f" | gt cover {r[:, 6].mean():.2f} | overlap mean {r[:, 2].mean():.2f}"
                  f" worst view {r[:, 3].min():.2f} | photometric {np.nanmedian(r[:, 4]):.4f}"
                  f" vs camera {args.offset:g}px off {np.nanmedian(r[:, 5]):.4f}", flush=True)


if __name__ == "__main__":
    main()
