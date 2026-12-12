"""Check a RelayMVS checkpoint and both E inference steps on a small synthetic scene."""

import argparse
import json
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.checkpoint import load_model_checkpoint
from utils import init_model


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="Use a trained checkpoint instead of random weights")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.manual_seed(17)
    os.environ.update(MRMVS_HANDOFF="234", MRMVS_HO_DEBUG="1", MRMVS_REMEASURE="0.5")
    config = json.loads((ROOT / "config/mr_mvs_v2_multiscale.json").read_text())
    config["arch"]["args"].update(stage_refine_iters=0, last_stage_readout="expectation")
    model = init_model(config)
    if args.model:
        load_model_checkpoint(model, str(args.model))
    model.to(args.device).eval()
    h, w, views = 128, 160, 3
    imgs = torch.rand(1, views, 3, h, w, device=args.device)
    mono = torch.ones(1, h, w, device=args.device)
    mono[:, :, :w // 2] *= 2
    depths = torch.linspace(1, 5, 192, device=args.device)[None]
    cameras = {}
    for index, scale in enumerate((8, 4, 2, 1), 1):
        cam = torch.eye(4, device=args.device).repeat(1, views, 2, 1, 1)
        cam[0, :, 0, 0, 3] = torch.tensor([0., 0.06, -0.06], device=args.device)
        cam[:, :, 1, 0, 0] = cam[:, :, 1, 1, 1] = w / scale
        cam[:, :, 1, 0, 2] = w / (2 * scale)
        cam[:, :, 1, 1, 2] = h / (2 * scale)
        cameras[f"stage{index}"] = cam

    calls = []
    hook = model.fusions[-1].register_forward_hook(lambda *args: calls.append(1))
    result = model(imgs, cameras, depths, mono_depth=mono)
    hook.remove()
    depth = result["refined_depth"]
    assert depth.shape[-2:] == (h, w) and torch.isfinite(depth).all() and (depth > 0).all()
    assert set(model._handoff_debug) == {2, 3, 4}
    assert len(calls) == 2
    print(f"E forward OK on {args.device} · 3 hand-offs · 2 full-resolution passes · {w} × {h}")


if __name__ == "__main__":
    main()
