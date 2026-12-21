"""Held-out validation views (not used for training) against their ground-truth depth, several networks, GPU.

Every network sees the same samples from one dataset build, so they share one ground truth.  BlendedMVS low
resolution is read at its native 576x768: nothing is resized, so the resizing convention plays no part.
For the resized domains (Blended high resolution, DTU) run once with --gt exact and once with --gt legacy;
the fine shares (1/16, 1/8) depend on that convention, the coarse ones (1/2, Bad2) hardly.

    python tools/val_depth_eval.py --gt exact --domains blended_low blended dtu --stride 3 \
        --model base=CFG:CKPT:base --model old=CFG:CKPT --out report.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from models.checkpoint import load_model_checkpoint  # noqa: E402
from models.module import peak_regression  # noqa: E402
from trainer.incremental import datasets_for_split  # noqa: E402
from utils import init_model, tocuda  # noqa: E402

LIMITS = (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0, 2.0)


def load(spec):
    name, rest = spec.split("=", 1)
    parts = rest.split(":")
    config = json.loads(Path(parts[0]).read_text())
    torch.manual_seed(123)
    model = init_model(config)
    if len(parts) > 2 and parts[2] == "base":
        load_model_checkpoint(model, parts[1], base_initialization=True)
    else:
        state = torch.load(parts[1], map_location="cpu", weights_only=True)
        model.load_state_dict(state["state_dict"], strict=True)
    return name, model.cuda().eval()


def add(table, key, error):
    row = table.setdefault(key, np.zeros(len(LIMITS) + 3))
    row[: len(LIMITS)] += [(error <= limit).sum() for limit in LIMITS]
    inlier = error <= 1.0
    row[-3] += error[inlier].sum()
    row[-2] += inlier.sum()
    row[-1] += error.size


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", action="append", required=True, help="name=config.json:checkpoint[:base]")
    parser.add_argument("--data-config", type=Path, help="data section to use (default: the first model's config)")
    parser.add_argument("--gt", choices=("exact", "legacy"), default="exact")
    parser.add_argument("--domains", nargs="+", default=["blended_low"])
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    config = json.loads((args.data_config or Path(args.model[0].split("=", 1)[1].split(":")[0])).read_text())
    config["data"]["pixel_centre_alignment"] = args.gt == "exact"
    data = datasets_for_split(config, "val")
    table = {}
    for spec in args.model:
        name, model = load(spec)
        spacing = getattr(model.fusions[-1], "spacing", "inverse")
        for domain in args.domains:
            subset = Subset(data[domain], list(range(0, len(data[domain]), args.stride)))
            started = time.time()
            for batch in DataLoader(subset, batch_size=1, num_workers=4):
                sample = tocuda(batch)
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(sample["imgs"], sample["proj_matrices"], sample["depth_values"],
                                mono_depth=sample["mono_depth"])
                final = out["stage4"]
                logits = final["prob_volume_pre"].float()
                values = final["depth_values"].float()
                readouts = {"expectation": (torch.softmax(logits, dim=1) * values).sum(dim=1),
                            "peak": peak_regression(logits, values, spacing)}
                truth = sample["depth"]["stage4"].float()
                valid = sample["mask"]["stage4"] > 0.5
                interval = float(sample["depth_values"][0, 1] - sample["depth_values"][0, 0])
                for readout, depth in readouts.items():
                    error = ((depth - truth).abs()[valid] / abs(interval)).cpu().numpy()
                    add(table, (name, domain, readout), error)
            print(f"{name} {domain}: {len(subset)} views, {time.time() - started:.0f}s", flush=True)
        del model
        torch.cuda.empty_cache()
    report = {}
    print(f"\n{'network':10s} {'domain':12s} {'read-out':12s}  1/16   1/8   1/4   1/2    1     2  | inMAE  Bad2  | pixels")
    for (name, domain, readout), row in table.items():
        share = 100 * row[: len(LIMITS)] / max(row[-1], 1)
        entry = dict(zip(("1/16", "1/8", "1/4", "1/2", "1", "2"), share.round(2).tolist()),
                     inlier_mae=round(float(row[-3] / max(row[-2], 1)), 4), bad2=round(float(100 - share[-1]), 2),
                     pixels=int(row[-1]))
        report.setdefault(name, {}).setdefault(domain, {})[readout] = entry
        print(f"{name:10s} {domain:12s} {readout:12s} " + " ".join(f"{v:5.2f}" for v in share)
              + f" | {entry['inlier_mae']:.3f} {entry['bad2']:5.2f} | {entry['pixels']}")
    if args.out:
        args.out.write_text(json.dumps(dict(gt=args.gt, stride=args.stride, report=report), indent=1))


if __name__ == "__main__":
    main()
