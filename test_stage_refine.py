import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from datasets.mvs_dataset_all import MVSDatasetAll
from models.checkpoint import file_sha256, load_model_checkpoint
from models.multi_stage_infer import MultiStageInferencer
from test import (
    amp_dtype,
    copy_pair_file,
    load_config,
    parse_tmp,
    save_prediction,
)
from utils import init_model


def write_run_config(args, model_args):
    os.makedirs(args.outdir, exist_ok=True)
    path = os.path.join(args.outdir, "mr_mvs_run.json")
    with open(path, "w", encoding="utf-8") as handle:
        record = dict(vars(args), model_sha256=file_sha256(args.model),
                      handoff=os.getenv("MRMVS_HANDOFF", "0"),
                      remeasure=float(os.getenv("MRMVS_REMEASURE", "0") or 0),
                      scenes=Path(args.testlist).read_text(encoding="utf-8").split(),
                      effective_arch=model_args, torch_version=str(torch.__version__))
        json.dump(record, handle, indent=2, sort_keys=True)


@torch.no_grad()
def run(args):
    if args.base_init:
        torch.manual_seed(args.seed)
    config = load_config(args.config)
    model_args = config["arch"]["args"]
    for key, value in (
        ("stage_refine_iters", args.refine_iters),
        ("stage_refine_reproj_threshold", args.reproj_threshold),
        ("stage_refine_use_noise", args.refine_noise),
        ("stage_refine_max_srcs", args.refine_max_srcs),
    ):
        if value is not None:
            model_args[key] = value
    if args.vit_path:
        model_args["vit_path"] = args.vit_path
    if args.alpha_scale is not None:
        model_args.setdefault("alpha_fusion", {})[
            "alpha_scale"
        ] = args.alpha_scale

    if args.refine_mode is not None:
        model_args["stage_refine_mode"] = args.refine_mode
    if args.readout is not None:
        model_args["last_stage_readout"] = args.readout
    if args.surface:
        model_args.setdefault("surface_refine", {})["enabled"] = True
    if args.refine_cfg:
        refine_cfg = model_args.setdefault("consensus_refine", {})
        for item in args.refine_cfg.split(","):
            key, value = (part.strip() for part in item.split("=", 1))
            lowered = value.lower()
            refine_cfg[key] = (None if lowered == "none" else lowered == "true" if lowered in ("true", "false")
                               else float(value))
    consensus_fusion = bool(
        model_args.get("consensus_fusion", {}).get("enabled", False)
    )
    if consensus_fusion and args.mono_depths_path is None:
        args.mono_depths_path = args.testpath

    model = init_model(config)
    load_model_checkpoint(
        model,
        args.model,
        alpha_checkpoint_path=args.alpha_checkpoint,
        require_alpha=args.mono_depths_path is not None
        and not consensus_fusion,
        base_initialization=args.base_init,
    )
    device = torch.device("cuda")
    model = model.to(device).eval()
    model.set_ablation([name for name in args.ablation.split(",") if name])

    dataset = MVSDatasetAll(
        datapath=args.testpath,
        listfile=args.testlist,
        mode="multi_stage",
        nviews=args.num_view,
        mono_depths_path=args.mono_depths_path,
        ndepths=args.numdepth,
        interval_scale=args.interval_scale,
        max_h=args.max_h,
        max_w=args.max_w,
        dataset=args.dataset,
        chunk_size=args.chunk_size,
        view_cache_size=args.view_cache_size,
        use_short_range=args.use_short_range,
    )
    dtype = amp_dtype(args.amp_dtype)
    inferencer = MultiStageInferencer(
        model=model,
        device=device,
        num_stages=4,
        tmp=parse_tmp(args.tmps),
        enable_pair_cache=args.pair_cache_size > 0,
        max_pair_cache_size=args.pair_cache_size,
        profile_timing=args.profile_timing,
        amp_dtype=dtype,
    )
    write_run_config(args, model_args)

    total_chunks = len(dataset)
    if args.max_batches is not None:
        total_chunks = min(total_chunks, max(0, args.max_batches))
    saved = 0
    wall_start = time.time()
    last_scan = None

    for chunk_index in range(total_chunks):
        sample = dataset[chunk_index]
        scan = sample["scan"]
        copy_pair_file(args.testpath, scan, args.outdir, args.dataset)
        if last_scan is not None and scan != last_scan:
            inferencer.clear_cache()
        last_scan = scan

        inferencer.reset_timing()
        results = inferencer.run(
            imgs_cpu=sample["imgs_all"],
            projections=sample["projs_all"],
            mono_depths=sample.get("mono_all"),
            depth_values=sample["depth_values_all"],
            pairs=sample["pairs"],
            view_ids=sample["view_ids"],
            view_num=sample["view_num"],
            cache_namespace=scan,
        )
        view_local = {
            int(view_id): index
            for index, view_id in enumerate(sample["view_ids"])
        }
        for view_id, result in results.items():
            local_index = view_local[int(view_id)]
            save_prediction(
                args.outdir,
                scan,
                int(view_id),
                result["depth"].squeeze(0).numpy(),
                result["confidence"].squeeze(0).numpy(),
                result["stage_4_confidence"].squeeze(0).numpy(),
                sample["imgs_all"][0, local_index],
                sample["projs_all"][local_index]["stage4"][0, 0],
            )
            if "support" in result:
                support_path = os.path.join(
                    args.outdir, scan, "support", f"{int(view_id):08d}.npy"
                )
                os.makedirs(os.path.dirname(support_path), exist_ok=True)
                np.save(
                    support_path,
                    result["support"].squeeze(0).numpy().astype(np.float32),
                )
            if "reliability" in result:
                # Same 8-bit layout as confidence/, usable with fusion.py --conf_choose reliability.
                reliability_path = os.path.join(
                    args.outdir, scan, "reliability", f"{int(view_id):08d}.npy"
                )
                os.makedirs(os.path.dirname(reliability_path), exist_ok=True)
                np.save(
                    reliability_path,
                    np.clip(
                        result["reliability"].squeeze(0).numpy() * 255, 0, 255
                    ).astype(np.uint8),
                )
            if "depth_peak" in result:
                # Peak read-out of the last stage (before refinement), next to depth_est in whatever
                # read-out the run uses: fusion.py --point_depth_folder depth_peak.
                peak_path = os.path.join(
                    args.outdir, scan, "depth_peak", f"{int(view_id):08d}.npy"
                )
                os.makedirs(os.path.dirname(peak_path), exist_ok=True)
                np.save(peak_path, result["depth_peak"].squeeze(0).numpy().astype(np.float32))
            if "sigma_rel" in result:
                # Module 2's relative depth uncertainty (fraction of depth) of the last stage,
                # for uncertainty-aware fusion (fusion.py --sigma_folder).
                sigma_path = os.path.join(
                    args.outdir, scan, "sigma", f"{int(view_id):08d}.npy"
                )
                os.makedirs(os.path.dirname(sigma_path), exist_ok=True)
                np.save(
                    sigma_path,
                    result["sigma_rel"].squeeze(0).numpy().astype(np.float32),
                )
            saved += 1

        message = (
            f"[chunk {chunk_index + 1}/{total_chunks}] "
            f"scene={scan} saved={len(results)} total={saved}"
        )
        if args.profile_timing:
            timing = inferencer.timing_summary(len(results))
            message += (
                f" forward={timing['forward_s']:.2f}s"
                f" refine={timing['refine_s']:.2f}s"
            )
        print(message, flush=True)

    print(
        f"Saved {saved} refined depth maps to {args.outdir} "
        f"in {(time.time() - wall_start) / 60.0:.1f} min"
    )


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Run multi-stage RelayMVS depth inference with optional geometric refinement"
        )
    )
    parser.add_argument("--config", default="config/legacy_inference.json")
    parser.add_argument("--model", required=True)
    parser.add_argument("--base_init", action="store_true", help="Evaluate freshly initialized v2 heads on a plain MVSFormer++ base")
    parser.add_argument("--seed", type=int, default=123, help="Seed for freshly initialized v2 heads")
    parser.add_argument("--ablation", default="", help="Comma-separated v2 parts to switch off for a point-cloud "
                        "ablation: prior (module 1), view_gate, reliability, evidence (module 2), refine_evidence "
                        "(module 3 without module 2's uncertainty), readout, surface, surface_sigma, surface_mono")
    parser.add_argument("--refine_cfg", default="",
                        help="Module 3 settings over the configuration's consensus_refine, e.g. "
                        "anchor_weight=4,freeze_support=0.5,random_candidate=false (see models/consensus_refine.py)")
    parser.add_argument("--readout", choices=("expectation", "peak"), default=None,
                        help="Continuous depth of the last stage; default: what the run's configuration says")
    parser.add_argument("--surface", action="store_true",
                        help="Apply the surface step (models/surface_refine.py) even if the run was trained without it; "
                        "its four scalars then keep their initial values")
    parser.add_argument("--alpha_checkpoint", default=None)
    parser.add_argument("--vit_path", default=None)
    parser.add_argument("--testpath", required=True)
    parser.add_argument("--testlist", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--mono_depths_path", default=None)
    parser.add_argument(
        "--dataset", choices=("tt", "dtu", "eth3d", "blended"), default="tt"
    )
    parser.add_argument("--num_view", type=int, default=5)
    parser.add_argument("--numdepth", type=int, default=192)
    parser.add_argument("--interval_scale", type=float, default=1.06)
    parser.add_argument("--max_h", type=int, default=1088)
    parser.add_argument("--max_w", type=int, default=1920)
    parser.add_argument("--tmps", default="5,5,5,1")
    parser.add_argument(
        "--amp_dtype", choices=("none", "fp16", "bf16"), default="bf16"
    )
    parser.add_argument("--alpha_scale", type=float, default=None)
    parser.add_argument("--refine_iters", type=int, default=None)
    parser.add_argument(
        "--reproj_threshold",
        type=float,
        default=None,
        help=(
            "Pixel reprojection threshold. Each source is rejected "
            "independently when its error exceeds this value."
        ),
    )
    noise_flags = parser.add_mutually_exclusive_group()
    noise_flags.add_argument("--refine_noise", dest="refine_noise", action="store_true")
    noise_flags.add_argument("--no-refine_noise", dest="refine_noise", action="store_false")
    parser.set_defaults(refine_noise=None)
    parser.add_argument("--refine_max_srcs", type=int, default=None)
    parser.add_argument(
        "--refine_mode",
        choices=("planes", "consensus"),
        default=None,
        help=(
            "planes: v1 plane propagation with a pixel threshold. "
            "consensus: models/consensus_refine.py (the pixel threshold is "
            "not used). Defaults to the value in the config."
        ),
    )
    parser.add_argument("--chunk_size", type=int, default=50)
    parser.add_argument("--view_cache_size", type=int, default=64)
    parser.add_argument("--pair_cache_size", type=int, default=128)
    parser.add_argument("--profile_timing", action="store_true")
    parser.add_argument("--max_batches", type=int, default=None)
    parser.add_argument("--use_short_range", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
