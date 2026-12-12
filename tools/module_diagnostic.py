"""Do the trained modules earn their keep?  CPU check of one checkpoint on a fixed validation panel.

Every panel image runs once per configuration of the same weights:

    full           everything on
    prior_off      no monocular prior                                  (module 1 off)
    view_gate_off  learned view weight off                             (module 2)
    rel_as_conf    learned reliability replaced by max-probability     (module 2)
    module2_off    both of the above, and the triangulation statistics hidden from the fusion gate
    range_off      fixed cascade range instead of the reliability-adaptive one (only if it is enabled)
    surface_off    last-stage depth without the surface step                   (only if it is enabled)
    sigma_const    surface step with one triangulation uncertainty per image   (only if it is enabled)
    surface_flat   surface step on a free local plane, no monocular surface    (only if it is enabled)
    expectation    last-stage depth as the softmax expectation                 (only if the run reads the peak)

Fused point clouds reward pixels that are accurate, not pixels that are merely not outliers, so the
main numbers are the share of valid pixels within 1/16, 1/8, 1/4 and 1/2 of a depth interval of the
truth and the mean error of the inliers (within one interval).  `precision_at_coverage` keeps the 50%
or 80% most trusted pixels, ranked by the photometric confidence or by the module 2 reliability, and
reports how many of the kept pixels are within 1/8 and 1/4 interval: a stand-in for the fusion filter.
Bad2 (error above two intervals) and the share of pixels whose truth is outside the last stage's
range are kept as secondary numbers.  The full configuration also reports
`trainer.incremental.module_stats`.

The ground truth is always registered on the image pixel grid (`datasets.supervised.resize_depth`), whatever
the run was trained with.  Switching a part off in a network that was trained with it measures how
much the network relies on that part; it is not the accuracy of a network trained without it.

With --watch the tool keeps scoring the newest `model_last.pth` of a run that is still training.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader, Subset

from models.checkpoint import load_model_checkpoint
from models.dino.layers import attention
from models.losses import ground_truth_bin
from trainer.incremental import datasets_for_split, module_stats
from utils import init_model

PROTOCOL = "cpu-fp32-five-views-module-ablation-area-gt-v3"
THRESHOLDS = (0.0625, 0.125, 0.25, 0.5, 1.0, 2.0)
CONFIGS = {
    "full": (True, ()),
    "prior_off": (False, ()),
    "view_gate_off": (True, ("view_gate",)),
    "rel_as_conf": (True, ("reliability",)),
    "module2_off": (True, ("view_gate", "reliability", "evidence")),
    "range_off": (True, ("range",)),
    "surface_off": (True, ("surface",)),
    "sigma_const": (True, ("surface_sigma",)),
    "surface_flat": (True, ("surface_mono",)),
    "expectation": (True, ("readout",)),
}


def panel_indices(data, refs_per_scene):
    """Evenly spaced references of every scene; one per scene is the median used by score_validation_panel."""
    scenes = {}
    for index, (scene, ref, _) in enumerate(data.metas):
        scenes.setdefault(scene, []).append((ref, index))
    picked = []
    for scene in sorted(scenes):
        refs = sorted(scenes[scene])
        picked += [refs[(j + 1) * len(refs) // (refs_per_scene + 1)][1] for j in range(refs_per_scene)]
    return picked


def new_row():
    return dict(valid=0, within=[0] * len(THRESHOLDS), inlier_error=0.0, out4=0, absrel=0.0, kept={})


def add_to_row(row, out, depth, truth, mask, interval, in_range):
    error = (depth[mask] - truth[mask]).abs() / interval
    row["valid"] += error.numel()
    for index, limit in enumerate(THRESHOLDS):
        row["within"][index] += int((error <= limit).sum())
    row["inlier_error"] += error[error <= 1.0].sum().item()
    row["out4"] += int((mask & ~in_range).sum())
    row["absrel"] += (error * interval / truth[mask]).sum().item()
    for name, score in (("confidence", out.get("photometric_confidence")), ("reliability", out.get("reliability_cum"))):
        if score is None:
            continue
        values = score.float()[mask]
        for coverage in (50, 80):
            keep = values >= torch.quantile(values, 1.0 - coverage / 100.0)
            kept = row["kept"].setdefault(f"{name}{coverage}", [0, 0, 0])
            kept[0] += int(keep.sum())
            kept[1] += int((error[keep] <= 0.125).sum())
            kept[2] += int((error[keep] <= 0.25).sum())


def finish_row(row):
    n = row["valid"]
    within = {f"{limit:g}": 100.0 * count / n for limit, count in zip(THRESHOLDS, row["within"])}
    inliers = row["within"][THRESHOLDS.index(1.0)]
    return dict(valid=n, within_pct=within, bad2_pct=100.0 - within["2"], inlier_mae=row["inlier_error"] / max(inliers, 1),
                out4_pct=100.0 * row["out4"] / n, absrel=row["absrel"] / n,
                precision_at_coverage={key: [100.0 * kept[1] / max(kept[0], 1), 100.0 * kept[2] / max(kept[0], 1)]
                                       for key, kept in sorted(row["kept"].items())})


def evaluate(model, config, names, blended_refs, dtu_scenes):
    inverse = config["arch"]["args"]["inverse_depth"]
    domains, panel = {}, {}
    with torch.inference_mode():
        for domain, data in datasets_for_split(config, "val").items():
            if data.nviews != 5:
                raise ValueError("The diagnostic panel uses five views")
            ids = panel_indices(data, 1 if domain == "dtu" else blended_refs)
            if domain == "dtu" and dtu_scenes:
                ids = ids[:: max(1, len(ids) // dtu_scenes)][:dtu_scenes]
            panel[domain] = [[data.metas[i][0], data.metas[i][1]] for i in ids]
            rows = {name: new_row() for name in names}
            stats = {}
            for batch in DataLoader(Subset(data, ids), batch_size=1, num_workers=0):
                mask = batch["mask"]["stage4"] > 0.5
                truth = batch["depth"]["stage4"].float()
                interval = (batch["depth_values"][0, 1] - batch["depth_values"][0, 0]).item()
                if not (mask.any() and interval > 0):
                    raise ValueError(f"Invalid mask or depth interval for {batch['filename']}")
                for name in names:
                    prior, off = CONFIGS[name]
                    model.set_ablation(off)
                    out = model(batch["imgs"], batch["proj_matrices"], batch["depth_values"],
                                mono_depth=batch["mono_depth"] if prior else None)
                    model.set_ablation(())
                    depth = out["refined_depth"].float()
                    if not torch.isfinite(depth).all() or (depth <= 0).any():
                        raise FloatingPointError(f"Invalid depth for {batch['filename']} ({name})")
                    in_range = ground_truth_bin(out["stage4"]["depth_values"].float(), truth, inverse)[1]
                    add_to_row(rows[name], out, depth, truth, mask, interval, in_range)
                    if name == "full":
                        for key, value in module_stats(out, batch, inverse).items():
                            stats.setdefault(key, []).append(value)
            result = {name: finish_row(row) for name, row in rows.items()}
            domains[domain] = dict(configs=result, stages={k: sum(v) / len(v) for k, v in sorted(stats.items())})
            for name in names:
                r = result[name]
                w = r["within_pct"]
                print(f"{domain:12s} {name:14s} within 1/16={w['0.0625']:.2f} 1/8={w['0.125']:.2f} 1/4={w['0.25']:.2f} "
                      f"1/2={w['0.5']:.2f} | inlier_mae={r['inlier_mae']:.4f} bad2={r['bad2_pct']:.3f} "
                      f"out4={r['out4_pct']:.3f}", flush=True)
    blended = [value for key, value in domains.items() if key.startswith("blended")]

    def mean(pick):
        return {name: (pick(domains["dtu"]["configs"][name])
                       + sum(pick(d["configs"][name]) for d in blended) / len(blended)) / 2 for name in names}

    # DTU 50%, the two BlendedMVS resolutions 25% each, as in the training validation.
    summary = dict(within_eighth_pct=mean(lambda r: r["within_pct"]["0.125"]),
                   within_quarter_pct=mean(lambda r: r["within_pct"]["0.25"]),
                   inlier_mae=mean(lambda r: r["inlier_mae"]), bad2_pct=mean(lambda r: r["bad2_pct"]))
    return dict(domains=domains, summary=summary, panel=panel)


def load_weights(model, config, path, base):
    """Returns (optimizer updates, sha256) of the weights now in `model`."""
    if base:
        path = config["initialization"]["checkpoint"]
        load_model_checkpoint(model, path, base_initialization=True)
        return 0, config["initialization"]["sha256"]
    with open(path, "rb") as handle:
        # Training replaces model_last atomically. Hash and load the same open inode.
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
        handle.seek(0)
        state = torch.load(handle, map_location="cpu", weights_only=True)
    model.load_state_dict(state["state_dict"], strict=True)
    return int(state["scheduler"]["last_epoch"]), digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True, help="Training run with config.json and checkpoints/")
    parser.add_argument("--checkpoint", type=Path, help="Defaults to <run-dir>/checkpoints/model_last.pth")
    parser.add_argument("--base", action="store_true", help="Score the run's initialization checkpoint instead")
    parser.add_argument("--output-dir", type=Path, help="Defaults to <run-dir>/diagnostics")
    parser.add_argument("--configs", default="", help="Comma-separated subset of: " + ", ".join(CONFIGS))
    parser.add_argument("--blended-refs", type=int, default=2, help="References per BlendedMVS validation scene")
    parser.add_argument("--dtu-scenes", type=int, default=0, help="Limit the DTU validation scenes (0 keeps all)")
    parser.add_argument("--cpu-threads", type=int, default=12)
    parser.add_argument("--watch", type=int, default=0, help="Seconds between looks for a new checkpoint (0: score once)")
    args = parser.parse_args()
    if min(args.cpu_threads, args.blended_refs) < 1 or min(args.dtu_scenes, args.watch) < 0:
        parser.error("Thread and reference counts must be positive")
    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(1)
    # The installed xFormers kernel only supports CUDA. Use the model's native PyTorch attention on CPU.
    attention.XFORMERS_AVAILABLE = False
    config = json.loads((args.run_dir / "config.json").read_text())
    config["data"]["pixel_centre_alignment"] = True
    adaptive = bool(config["arch"]["args"].get("adaptive_range", {}).get("enabled", False))
    surface = bool(config["arch"]["args"].get("surface_refine", {}).get("enabled", False))
    peak = config["arch"]["args"].get("last_stage_readout", "expectation") == "peak"
    optional = {"range_off": adaptive, "surface_off": surface, "sigma_const": surface, "surface_flat": surface,
                "expectation": peak}
    names = [n for n in args.configs.split(",") if n] or [n for n in CONFIGS if optional.get(n, True)]
    if "full" not in names or any(n not in CONFIGS for n in names):
        parser.error("--configs must include full and only use: " + ", ".join(CONFIGS))
    checkpoint = args.checkpoint or args.run_dir / "checkpoints" / "model_last.pth"
    out_dir = args.output_dir or args.run_dir / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)
    model = init_model(config)
    model.eval()
    seen = None
    while True:
        stamp = None
        if not args.base and checkpoint.is_file():
            stat = checkpoint.stat()
            stamp = (stat.st_mtime_ns, stat.st_size)
        if args.base or (stamp is not None and stamp != seen):
            started = time.time()
            update, sha = load_weights(model, config, checkpoint, args.base)
            identity = dict(protocol=PROTOCOL, checkpoint_sha256=sha, configs=names,
                            blended_refs=args.blended_refs, dtu_scenes=args.dtu_scenes)
            out = out_dir / f"diag_update{update:06d}.json"
            previous = json.loads(out.read_text()) if out.exists() else None
            if previous and all(previous.get(key) == value for key, value in identity.items()):
                print(out, flush=True)
            else:
                if previous:
                    out = out_dir / f"diag_update{update:06d}_{sha[:8]}.json"
                print(f"update={update} checkpoint={sha[:12]} configs={names}", flush=True)
                result = dict(identity, optimizer_updates=update, torch_version=str(torch.__version__),
                              **evaluate(model, config, names, args.blended_refs, args.dtu_scenes))
                result["seconds"] = round(time.time() - started)
                temp = out.with_suffix(f".{os.getpid()}.tmp")
                temp.write_text(json.dumps(result, indent=1) + "\n")
                temp.replace(out)
                line = dict(optimizer_updates=update, checkpoint_sha256=sha, file=out.name, **result["summary"])
                with (out_dir / "summary.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(line) + "\n")
                print("summary", json.dumps(result["summary"]), flush=True)
                print(out, flush=True)
            seen = stamp
        if args.base or not args.watch:
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
