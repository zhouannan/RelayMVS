"""Mixed DTU/BlendedMVS training, joint fine-tuning and validation."""

import json
import math
import os
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import ConcatDataset, DataLoader, DistributedSampler, Subset

from datasets.supervised import PairedBlendedResolutions, SupervisedPairs
from models.checkpoint import ALPHA_KEY, V2_KEY, file_sha256, load_model_checkpoint
from models.evidence import binary_auroc
from models.losses import get_multi_stage_losses, ground_truth_bin
from utils import get_lr_schedule_with_warmup, init_model, tocuda


@torch.no_grad()
def module_stats(outputs, sample, inverse_depth):
    """Health of the two trained modules on one batch, measured against the ground truth.

    Per stage: `out` share of valid pixels whose truth is outside the hypothesis range, `raw` / `fused`
    share whose multi-view / fused argmax is within one bin of the truth, `beta` / `keep` mean fusion
    gates, `auc_rel` / `auc_conf` how well the learned reliability and the max-probability rank the
    pixels where the multi-view argmax is right, `scale` mean widening of the stage's adaptive range.
    """
    stats = {}
    for index in range(1, 5):
        key = f"stage{index}"
        stage = outputs.get(key)
        if not stage or "raw_logits" not in stage:
            continue
        valid = sample["mask"][key] > 0.5
        count = int(valid.sum())
        if not count:
            continue
        raw_logits = stage["raw_logits"].float()
        gt_index, in_range = ground_truth_bin(stage["depth_values"].float(), sample["depth"][key].float(), inverse_depth)
        raw_ok = (in_range & ((raw_logits.argmax(dim=1) - gt_index).abs() <= 1))[valid]
        stats[f"s{index}_out"] = 1.0 - in_range[valid].float().mean().item()
        stats[f"s{index}_raw"] = raw_ok.float().mean().item()
        if "range_scale" in stage:
            stats[f"s{index}_scale"] = stage["range_scale"].float().mean().item()
        if "reliability" in stage and 0 < int(raw_ok.sum()) < count:
            stats[f"s{index}_auc_rel"] = binary_auroc(stage["reliability"].float()[valid], raw_ok)
            stats[f"s{index}_auc_conf"] = binary_auroc(torch.softmax(raw_logits, dim=1).amax(dim=1)[valid], raw_ok)
        consensus = stage.get("consensus")
        if consensus is not None:
            fused_index = stage["prob_volume_pre"].float().argmax(dim=1)
            stats[f"s{index}_fused"] = (in_range & ((fused_index - gt_index).abs() <= 1))[valid].float().mean().item()
            for name in ("beta", "keep"):
                gate = getattr(consensus, name).float()
                if gate.ndim == 4:
                    stats[f"s{index}_{name}"] = gate.squeeze(1)[valid].mean().item()
    # Last stage: share of valid pixels within 1/8 interval for the regressed depth (`s4_in8`); inside
    # the training window of the surface step the same share before / after it (`s4_win8` / `s4_surf8`),
    # its mean gain and its four scalars (`sr_*`).
    final = outputs.get("stage4") or {}
    valid = sample["mask"]["stage4"] > 0.5 if "prob_volume" in final else None
    if valid is not None and bool(valid.any()):
        limit = 0.125 * (sample["depth_values"][:, 1] - sample["depth_values"][:, 0])[:, None, None]
        truth = sample["depth"]["stage4"].float()
        regressed = final.get("depth_regressed")
        if regressed is None:
            regressed = (final["prob_volume"].float() * final["depth_values"].float()).sum(dim=1)
        fine = (regressed.float() - truth).abs() <= limit
        stats["s4_in8"] = fine[valid].float().mean().item()
        if "surface_depth" in final:
            top, left, rows, cols = final["surface_window"]
            crop = (slice(None), slice(top, top + rows), slice(left, left + cols))
            inside = valid[crop]
            if bool(inside.any()):
                refined = (final["surface_depth"].float() - truth[crop]).abs() <= limit
                stats["s4_win8"] = fine[crop][inside].float().mean().item()
                stats["s4_surf8"] = refined[inside].float().mean().item()
                stats["s4_gain"] = final["surface_gain"].float()[inside].mean().item()
        for name, value in final.get("surface_scalars", {}).items():
            stats[f"sr_{name}"] = value
    return stats


class Monitor:
    """Window means of the loss terms and of `module_stats`, printed with every training log line."""

    def __init__(self):
        self.sums, self.counts = {}, {}

    @torch.no_grad()
    def add(self, terms, outputs, sample, inverse_depth):
        values = {key: value.item() for key, value in terms.items()}
        values.update(module_stats(outputs, sample, inverse_depth))
        for key, value in values.items():
            if math.isfinite(value):
                self.sums[key] = self.sums.get(key, 0.0) + value
                self.counts[key] = self.counts.get(key, 0) + 1

    def flush(self):
        means = {key: round(self.sums[key] / self.counts[key], 4) for key in sorted(self.sums)}
        self.sums, self.counts = {}, {}
        return means


def range_ramp(window, updates_done):
    """Share of the adaptive range rule in force after `updates_done` optimizer updates."""
    start, end = window
    if end <= start:
        return 1.0
    return min(1.0, max(0.0, (updates_done - start) / (end - start)))


def out_of_memory(error):
    """A CUDA allocation failure, after which the process is usable again once the memory is released."""
    return isinstance(error, torch.cuda.OutOfMemoryError) or "CUBLAS_STATUS_ALLOC_FAILED" in str(error)


def guarded(step, release, attempts=2):
    """Run step() up to `attempts` times while it fails with a CUDA out-of-memory error, calling release()
    after each failure. release() runs after the handler, when the traceback no longer holds the
    activations of the failed pass. Returns (result, failures); result is None if every attempt failed."""
    for failures in range(attempts):
        try:
            return step(), failures
        except RuntimeError as error:
            if not out_of_memory(error):
                raise
        release()
    return None, attempts


def apply_overrides(config, args):
    data, trainer = config["data"], config["trainer"]
    for name in ("dtu", "blended"):
        if getattr(args, name + "_root"):
            data[name]["root"] = getattr(args, name + "_root")
        if getattr(args, name + "_mono_root"):
            data[name]["mono_root"] = getattr(args, name + "_mono_root")
    if args.image_size:
        data["image_size"] = args.image_size
        for name in source_names(data):
            data[name].pop("image_size", None)
    if args.num_views is not None:
        data["views"] = args.num_views
    if args.blended_train_views is not None:
        for name in source_names(data):
            if name != "dtu":
                data[name]["train_views"] = args.blended_train_views
                # Keep three extra ranked sources for the same sampling diversity as five-view training.
                data[name]["train_source_candidates"] = max(7, args.blended_train_views + 2)
    if args.blended_samples_per_epoch is not None:
        data["blended_samples_per_epoch"] = args.blended_samples_per_epoch
    if args.num_workers is not None:
        data["num_workers"] = args.num_workers
    if args.batch_size is not None:
        trainer["batch_size"] = args.batch_size
    if args.lr is not None:
        config["optimizer"]["lr"] = args.lr
    if args.vit_path:
        config["arch"]["args"]["vit_path"] = args.vit_path
    if args.data_path or args.mono_depths_path:
        raise ValueError("Use --dtu_root/--blended_root or their --*_mono_root options for the mixed dataset")
    if not args.resume:
        args.pretrained = args.pretrained or config["initialization"]["checkpoint"]
    sizes = {tuple(data[name].get("image_size", data["image_size"])) for name in source_names(data)}
    views = [data["views"]] + [training_views(data, name) for name in source_names(data)]
    if min(views) < 3 or any(x < 64 or x % 64 for size in sizes for x in size):
        raise ValueError("Use at least 3 views and image height/width that are positive multiples of 64")
    if "blended_samples_per_epoch" in data and ("blended_low" not in data or data["blended_samples_per_epoch"] < 1):
        raise ValueError("A positive BlendedMVS epoch budget requires paired high- and low-resolution datasets")
    if len(sizes) > 1 and trainer["batch_size"] != 1:
        raise ValueError("Mixed image sizes require batch_size 1. Increase accumulation_steps for a larger batch.")
    if trainer.get("accumulation_steps", 1) < 1:
        raise ValueError("accumulation_steps must be positive")


def source_names(data):
    return ("dtu", "blended", "blended_low") if "blended_low" in data else ("dtu", "blended")


def training_views(data, name):
    return data[name].get("train_views", data["views"])


def sampling_settings(data):
    return (data["views"], data.get("blended_samples_per_epoch"), {
        name: (training_views(data, name),
               data[name].get("train_source_candidates", max(training_views(data, name) - 1, 7)))
        for name in source_names(data)
    })


def datasets_for_split(config, split):
    data = config["data"]
    return {
        name: SupervisedPairs(name, data[name], split, data[name].get("image_size", data["image_size"]),
                              training_views(data, name) if split == "train" else data["views"],
                              data["num_depths"], data.get("photometric_augmentation", False),
                              data.get("pixel_centre_alignment", False))
        for name in source_names(data)
    }


def forward_batch(model, sample, config):
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[config["trainer"]["precision"]]
    with torch.autocast("cuda", dtype=dtype or torch.float32, enabled=dtype is not None):
        return model(sample["imgs"], sample["proj_matrices"], sample["depth_values"], mono_depth=sample["mono_depth"])


def backward_batch(model, batch, config, scaler, divisor=1, monitor=None):
    sample = tocuda(batch)
    outputs = forward_batch(model, sample, config)
    arch = config["arch"]
    interval = sample["depth_values"][:, 1] - sample["depth_values"][:, 0]
    terms = get_multi_stage_losses(
        arch["loss"], arch["args"]["depth_type"], outputs, sample["depth"], sample["mask"],
        interval, arch["args"]["inverse_depth"],
    )
    loss = sum(terms.values())
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Non-finite loss on {batch['filename']}: {terms}")
    scaler.scale(loss / divisor).backward()
    if monitor is not None:
        monitor.add(terms, outputs, sample, arch["args"]["inverse_depth"])
    return terms


def training_mode(model, finetune):
    model.train()
    if finetune:
        # Mixed singleton batches should retain the pretrained running statistics.
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()


def check_gradients(net, finetune=False):
    norms = {}
    for name, param in net.named_parameters():
        match = V2_KEY.match(name)
        expected = bool(match) or (finetune and not name.startswith("vit.") and not ALPHA_KEY.match(name))
        if param.requires_grad != expected:
            raise AssertionError(f"Incorrect training scope for {name}")
        if expected:
            if param.grad is None or not torch.isfinite(param.grad).all():
                raise FloatingPointError(f"Missing or non-finite gradient for {name}")
            group = match.group(1) if match else "pretrained_mvs"
            norms[group] = norms.get(group, 0.0) + param.grad.detach().float().norm().item() ** 2
        elif param.grad is not None:
            raise AssertionError(f"Unexpected base gradient for {name}")
    if any(module.training for module in net.modules() if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)):
        raise AssertionError("Base BatchNorm running statistics must be frozen")
    if not norms or min(norms.values()) == 0:
        raise AssertionError(f"At least one head received no gradient signal: {norms}")
    return {key: value ** 0.5 for key, value in norms.items()}


@torch.no_grad()
def validate(net, datasets, config, rank, world, first_only=False):
    net.eval()
    # Blocks cached for the training windows have other shapes than the validation frames.
    torch.cuda.empty_cache()
    result = {}
    # Every val_stride-th pair (default all): native-resolution validation is slower than the training pairs.
    stride = 1 if first_only else max(1, int(config["data"].get("val_stride", 1)))
    for name, dataset in datasets.items():
        # No padded duplicate samples when evaluating on multiple ranks.
        indices = list(range(0, min(len(dataset), 1) if first_only else len(dataset), stride))[rank::world]
        workers = 0 if first_only else config["data"]["num_workers"]
        loader = DataLoader(Subset(dataset, indices), batch_size=1, num_workers=workers)
        counts = torch.zeros(2, device="cuda", dtype=torch.float64)
        for batch in loader:
            sample = tocuda(batch)
            depth, _ = guarded(lambda: forward_batch(net, sample, config)["refined_depth"].float(), torch.cuda.empty_cache)
            if depth is None:
                print(f"out_of_memory validation {batch['filename'][0]} skipped", flush=True)
                continue
            if not torch.isfinite(depth).all() or (depth <= 0).any():
                raise FloatingPointError(f"Invalid predicted depth for {batch['filename']}")
            mask = sample["mask"]["stage4"] > 0.5
            error = (depth - sample["depth"]["stage4"]).abs()
            step = sample["depth_values"][:, 1] - sample["depth_values"][:, 0]
            counts[0] += ((error > 2 * step[:, None, None]) & mask).sum()
            counts[1] += mask.sum()
        if world > 1:
            dist.all_reduce(counts)
        if not counts[1]:
            raise ValueError(f"No valid {name} validation pixels")
        result[name + "_bad2"] = (counts[0] / counts[1]).item()
    # The two Blended resolutions share scans and views. Give each domain equal weight.
    blended = [value for key, value in result.items() if key.startswith("blended")]
    result["mean_bad2"] = (result["dtu_bad2"] + sum(blended) / len(blended)) / 2
    # Validation blocks left in the cache fragment the training memory (an out-of-memory crash right
    # after the epoch-1 validation of v2_r2_precise_01).
    torch.cuda.empty_cache()
    return result


def save_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def run(local_rank, rank, args, config):
    trainer = config["trainer"]
    finetune = trainer["scope"] == "finetune"
    seed = trainer["seed"]
    torch.manual_seed(seed)
    net = init_model(config)
    resume = None
    if args.resume:
        original_config = Path(args.resume).resolve().parent.parent / "config.json"
        if original_config.is_file():
            original_data = json.loads(original_config.read_text(encoding="utf-8"))["data"]
            if sampling_settings(original_data) != sampling_settings(config["data"]):
                raise ValueError("Resume with the original run's view counts, source candidates and epoch budget")
        resume = torch.load(args.resume, map_location="cpu", weights_only=True)
        if resume.get("training_scope") != trainer["scope"]:
            raise ValueError("Resume with the same v2 training scope as the checkpoint")
        net.load_state_dict(resume["state_dict"], strict=True)
        initialization = resume["initialization"]
    else:
        sha = file_sha256(args.pretrained)
        pinned = config["initialization"].get("sha256")
        if pinned and sha != pinned:
            raise ValueError(f"Wrong initialization checkpoint {args.pretrained}: expected {pinned}, got {sha}")
        initialization = {"path": str(Path(args.pretrained).resolve()), "sha256": sha}
        load_model_checkpoint(net, args.pretrained, base_initialization=True)
    if finetune:
        if not net.freeze_vit:
            raise ValueError("Joint MVS fine-tuning expects a frozen DINOv2 encoder")
        net.vit.requires_grad_(False)
        for stage in net.fusions:
            stage.alpha_net.requires_grad_(False)
    else:
        net.freeze_for_incremental_training()
    net.cuda(local_rank)
    world = args.world_size
    model = torch.nn.parallel.DistributedDataParallel(net, device_ids=[local_rank]) if args.ddp else net
    trainable = [p for p in net.parameters() if p.requires_grad]
    if rank == 0:
        print(f"Trainable parameters: {sum(p.numel() for p in trainable):,} / {sum(p.numel() for p in net.parameters()):,}", flush=True)
    val_sets = datasets_for_split(config, "val")
    if args.eval_only:
        metrics = validate(net, val_sets, config, rank, world)
        if rank == 0:
            print(json.dumps(metrics))
        return
    train_sets = datasets_for_split(config, "train")
    if rank == 0:
        print("Training pairs:", {name: len(ds) for name, ds in train_sets.items()}, flush=True)
    opt = config["optimizer"]
    new = [p for n, p in net.named_parameters() if p.requires_grad and V2_KEY.match(n)]
    # The scalars are physical quantities (noise levels, affinity scales); weight decay would pull each
    # of them towards one fixed value whatever the data say.
    groups = [{"name": "new_modules", "lr": opt["lr"], "params": [p for p in new if p.ndim > 0]},
              {"name": "new_scalars", "lr": opt["lr"], "weight_decay": 0.0, "params": [p for p in new if p.ndim == 0]}]
    if finetune:
        groups.append({"name": "pretrained_mvs", "lr": opt["base_lr"],
                       "params": [p for n, p in net.named_parameters() if p.requires_grad and not V2_KEY.match(n)]})
    optimizer = torch.optim.AdamW(groups, lr=opt["lr"], weight_decay=opt["weight_decay"])
    scaler = torch.cuda.amp.GradScaler(enabled=trainer["precision"] == "fp16")
    if args.smoke_test:
        random.seed(seed)
        training_mode(model, finetune)
        for name, dataset in train_sets.items():
            batch = next(iter(DataLoader(dataset, batch_size=1, num_workers=0)))
            views = batch["imgs"].shape[1]
            if views != dataset.nviews:
                raise AssertionError(f"{name} loaded {views} views, expected {dataset.nviews}")
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            terms = backward_batch(model, batch, config, scaler)
            scaler.unscale_(optimizer)
            gradients = check_gradients(net, finetune)
            if scaler.is_enabled():
                scaler.update()
            if rank == 0:
                print(json.dumps({"dataset": name, "sample": batch["filename"][0], "views": views,
                                  "loss": sum(terms.values()).item(), "gradient_norms": gradients,
                                  "peak_mib": torch.cuda.max_memory_allocated() // 1048576, "optimizer_steps": 0}), flush=True)
        metrics = validate(net, val_sets, config, rank, world, first_only=True)
        if rank == 0:
            print("Validation smoke:", json.dumps(metrics), flush=True)
        return

    blended = train_sets["blended"]
    if "blended_low" in train_sets:
        blended = PairedBlendedResolutions(blended, train_sets["blended_low"], seed,
                                           config["data"].get("blended_samples_per_epoch"))
    dataset = ConcatDataset([train_sets["dtu"], blended])
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True, seed=seed)
    accumulation = trainer.get("accumulation_steps", 1)
    batches = math.ceil(len(sampler) / trainer["batch_size"])
    updates_per_epoch = math.ceil(batches / accumulation)
    steps = trainer["epochs"] * updates_per_epoch
    scheduler = get_lr_schedule_with_warmup(
        optimizer, min(opt["warmup_steps"], steps - 1), steps, opt["min_lr_ratio"],
    )
    best, start, completed = float("inf"), 1, 0
    if resume is None:
        run_id = args.exp_name or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        directory = Path(trainer["save_dir"]) / run_id
        if rank == 0:
            directory.mkdir(parents=True, exist_ok=False)
            (directory / "checkpoints").mkdir()
            (directory / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
            info = {"initialization": initialization, "torch": str(torch.__version__), "cuda": torch.version.cuda,
                    "gpu": torch.cuda.get_device_name(local_rank), "world_size": world,
                    "per_gpu_batch_size": trainer["batch_size"], "start_epoch": 1,
                    "scope": trainer["scope"], "effective_batch_size": trainer["batch_size"] * accumulation * world,
                    "parameter_groups": {g["name"]: sum(p.numel() for p in g["params"]) for g in groups},
                    "batches_per_epoch": batches, "updates_per_epoch": updates_per_epoch,
                    "train_views": {name: ds.nviews for name, ds in train_sets.items()},
                    "val_views": {name: ds.nviews for name, ds in val_sets.items()},
                    "val_pairs": {name: len(ds) for name, ds in val_sets.items()},
                    "train_pairs": {name: len(ds) for name, ds in train_sets.items()}}
            (directory / "run.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    else:
        checkpoint_dir = Path(args.resume).resolve().parent
        directory = checkpoint_dir.parent
        if checkpoint_dir.name != "checkpoints" or not (directory / "run.json").is_file():
            raise ValueError("Resume from the checkpoints directory of a v2 run with its run.json")
        optimizer.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        scaler.load_state_dict(resume["scaler"])
        completed = resume.get("batches_done", 0)
        best = resume["best"]
        start = resume["epoch"] if completed else resume["epoch"] + 1
        if completed and (completed >= batches or completed % accumulation or
                          resume["updates_per_epoch"] != updates_per_epoch):
            raise ValueError("Incompatible mid-epoch checkpoint. Use the original configuration and world size.")
        del resume

    def checkpoint(epoch, batches_done=0, metrics=None):
        return dict(training_scope=trainer["scope"], state_dict=net.state_dict(),
                    optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                    scaler=scaler.state_dict(), epoch=epoch, best=best,
                    metrics=metrics, initialization=initialization, batches_done=batches_done,
                    updates_per_epoch=updates_per_epoch)

    save_every = trainer.get("checkpoint_every_updates", 0)
    monitor = Monitor() if rank == 0 else None

    def release():
        # The failed pass may have left partial gradients: drop them with the rest of the update's (the update
        # goes on with its remaining samples) and return the cached memory.
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
    for epoch in range(start, trainer["epochs"] + 1):
        epoch_seed = seed + epoch * world + rank
        random.seed(epoch_seed)
        torch.manual_seed(epoch_seed)
        np.random.seed(epoch_seed)
        sampler.set_epoch(epoch)
        if isinstance(blended, PairedBlendedResolutions):
            blended.set_epoch(epoch)
        order = list(sampler)[completed * trainer["batch_size"]:]
        loader = DataLoader(dataset, batch_size=trainer["batch_size"], sampler=order,
                            num_workers=config["data"]["num_workers"], pin_memory=True)
        training_mode(model, finetune)
        optimizer.zero_grad(set_to_none=True)
        counts = {name: 0 for name in train_sets}
        retried = skipped = 0
        for i, batch in enumerate(loader, completed + 1):
            for name in batch["source"]:
                counts[name] += 1
            group_start = (i - 1) // accumulation * accumulation
            divisor = min(accumulation, batches - group_start)
            if net.adaptive_range:
                # The range widens with (1 - reliability); wait until the new head is calibrated.
                net.range_ramp = range_ramp(net.adaptive_range_ramp, scheduler.last_epoch)
            if model is net:
                # A window close to the memory limit may fail on a fragmented cache: it is tried again on an
                # emptied cache and skipped if that fails too. Under DistributedDataParallel every rank must
                # run the same passes, so there the error ends the run.
                terms, failures = guarded(lambda: backward_batch(model, batch, config, scaler, divisor, monitor), release)
            else:
                terms, failures = backward_batch(model, batch, config, scaler, divisor, monitor), 0
            if failures:
                retried += terms is not None
                skipped += terms is None
                if rank == 0:
                    height, width = batch["imgs"].shape[-2:]
                    print(f"out_of_memory epoch={epoch} batch={i} window={height}x{width} views={batch['imgs'].shape[1]} "
                          f"source={batch['source'][0]} {'retried' if terms is not None else 'skipped'}", flush=True)
            if i % accumulation and i < batches:
                continue
            if opt.get("max_grad_norm"):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, opt["max_grad_norm"], error_if_nonfinite=True)
            previous_scale = scaler.get_scale()
            rates = [g["lr"] for g in optimizer.param_groups]
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if scaler.get_scale() >= previous_scale:
                scheduler.step()
            update = math.ceil(i / accumulation)
            if rank == 0 and (update <= 2 or i % trainer["log_every"] == 0 or i == batches):
                print(f"epoch={epoch} batch={i}/{batches} update={update}/{updates_per_epoch} "
                      f"loss={(sum(terms.values()).item() if terms is not None else float('nan')):.5f} "
                      f"lr={rates} samples={counts}", flush=True)
                # A separate line keeps the line above unchanged for existing log readers.
                print(f"monitor epoch={epoch} update={update} {json.dumps(monitor.flush())}", flush=True)
            if rank == 0 and save_every and i < batches and (update % save_every == 0 or (epoch == 1 and update == 5)):
                save_checkpoint(directory / "checkpoints/model_last.pth", checkpoint(epoch, i))
        completed = 0
        metrics = validate(net, val_sets, config, rank, world)
        if rank == 0:
            score = metrics["mean_bad2"]
            improved = score < best
            best = min(best, score)
            state = checkpoint(epoch, metrics=metrics)
            if improved:
                save_checkpoint(directory / "checkpoints/model_best.pth", state)
            save_checkpoint(directory / "checkpoints/model_last.pth", state)
            if trainer.get("keep_epoch_checkpoints", False):
                # The point-cloud benchmarks pick the final model, so every epoch stays available.
                save_checkpoint(directory / f"checkpoints/epoch{epoch:03d}.pth", state)
            with (directory / "metrics.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(dict(epoch=epoch, **metrics)) + "\n")
            print(f"epoch={epoch} validation={metrics}", flush=True)
            if retried or skipped:
                print(f"out_of_memory_summary epoch={epoch} retried={retried} skipped={skipped}", flush=True)
