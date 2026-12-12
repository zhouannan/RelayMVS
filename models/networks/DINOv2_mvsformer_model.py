import os

import torch
import torch.nn.functional as F
from torch import nn

from models.adaptive_range import range_scale, schedule_adaptive_inverse_range
from models.cost_volume import StageNet
from models.dino.dinov2 import vit_base
from models.FMT import FMT_with_pathway
from models.module import (
    CrossVITDecoder,
    FPNDecoder,
    FPNEncoder,
    init_inverse_range,
    init_range,
    schedule_inverse_range,
    schedule_range,
)
from models.consensus_refine import refine_stage_depth_with_consensus
from models.position_encoding import get_position_3d
from models.stage_refine import refine_stage_depth_with_planes
from models.surface_refine import SurfaceRefine, last_stage_bin


ALIGN_CORNERS = False


class DINOv2MVSNet(nn.Module):
    """Four-stage MVSFormer++ with configurable RelayMVS fusion and refinement."""

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.incremental_only = False
        self.ndepths = args["ndepths"]
        self.depth_intervals_ratio = args["depth_interals_ratio"]
        self.inverse_depth = args.get("inverse_depth", False)
        self.use_pe3d = args.get("use_pe3d", False)
        self.cost_reg_type = args.get(
            "cost_reg_type", ["Normal", "Normal", "Normal", "Normal"]
        )

        self.stage_refine_reproj_threshold = float(
            args.get("stage_refine_reproj_threshold", 0.01)
        )
        self.stage_refine_iters = max(
            0, int(args.get("stage_refine_iters", 10))
        )
        self.stage_refine_use_noise = bool(
            int(args.get("stage_refine_use_noise", 1))
        )
        self.stage_refine_max_srcs = int(
            args.get("stage_refine_max_srcs", 0)
        )
        # "planes": v1 plane propagation; "consensus": models/consensus_refine.py
        self.stage_refine_mode = str(args.get("stage_refine_mode", "planes"))
        self.consensus_refine_cfg = dict(args.get("consensus_refine", {}))

        # Reliability-adaptive cascade range (models/adaptive_range.py).
        adaptive = dict(args.get("adaptive_range", {}))
        self.adaptive_range = bool(adaptive.get("enabled", False))
        self.adaptive_range_stages = tuple(
            int(stage) for stage in adaptive.get("stages", [2, 3, 4])
        )
        self.adaptive_range_rule = dict(
            lam=float(adaptive.get("lam", 2.5)),
            max_scale=float(adaptive.get("max_scale", 3.0)),
        )
        self.adaptive_range_ramp = tuple(
            int(update) for update in adaptive.get("ramp_updates", [0, 0])
        )
        # 0 keeps the fixed range, 1 applies the full rule.  The trainer raises
        # it over `ramp_updates` while the reliability head is still learning.
        self.range_ramp = 1.0
        self.ablation = frozenset()

        self.encoder = FPNEncoder(feat_chs=args["feat_chs"])
        self.decoder = FPNDecoder(feat_chs=args["feat_chs"])
        self.freeze_vit = bool(args["freeze_vit"])
        self.vit = vit_base(
            img_size=518,
            patch_size=14,
            init_values=1.0,
            block_chunks=0,
            ffn_layer="mlp",
            **args.get("dino_cfg", {}),
        )
        self.decoder_vit = CrossVITDecoder(args)
        self.FMT_module = FMT_with_pathway(**args.get("FMT_config"))

        vit_path = os.path.expanduser(args.get("vit_path") or "")
        if vit_path and os.path.isfile(vit_path):
            checkpoint = torch.load(vit_path, map_location="cpu")
            from utils import torch_init_model

            torch_init_model(self.vit, checkpoint, key="model")
        elif vit_path:
            print(
                f"Warning: DINOv2 weights not found at {vit_path}. "
                "Model construction continues for inspection only."
            )

        self.fusions = nn.ModuleList(
            [
                StageNet(args, self.ndepths[index], index)
                for index in range(len(self.ndepths))
            ]
        )
        if len(self.fusions) >= 4:
            for parameter in self.fusions[3].alpha_net.parameters():
                parameter.requires_grad = False
        # Continuous form of the structure transport on the last stage (models/surface_refine.py).
        surface = dict(args.get("surface_refine", {}))
        self.surface_refine = SurfaceRefine(**surface) if surface.pop("enabled", False) else None

    def set_ablation(self, names=()):
        """Diagnostics: switch v2 parts off at run time (see StageNet.ablation)."""
        self.ablation = frozenset(names)
        for stage in self.fusions:
            stage.ablation = self.ablation

    def incremental_modules(self):
        for stage in self.fusions:
            for head in (stage.consensus, stage.reliability_head, stage.view_gate):
                if head is not None:
                    yield head
        if self.surface_refine is not None:
            yield self.surface_refine

    def freeze_for_incremental_training(self):
        """Train only the new heads, including their scalar vote parameters."""
        self.requires_grad_(False)
        for head in self.incremental_modules():
            head.requires_grad_(True)
        self.incremental_only = True
        self.train(self.training)

    def train(self, mode=True):
        if self.incremental_only:
            # StageNet uses its own training flag to select CE depth decoding.
            # The backbone's dropout and BatchNorm running statistics stay frozen.
            super().train(False)
            self.training = mode
            for stage in self.fusions:
                stage.training = mode
            for head in self.incremental_modules():
                head.train(mode)
            return self
        super().train(mode)
        if self.freeze_vit:
            self.vit.eval()
        return self

    @staticmethod
    def _resize_mono_depth(mono_depth, stage_index, target_hw):
        if mono_depth is None:
            return None
        if isinstance(mono_depth, dict):
            mono_depth = mono_depth.get(f"stage{stage_index + 1}")
            if mono_depth is None:
                return None
        if mono_depth.ndim == 3:
            mono_depth = mono_depth.unsqueeze(1)
        if mono_depth.ndim != 4:
            raise ValueError(
                "mono_depth must be [B,H,W], [B,1,H,W], or a stage dict"
            )
        if mono_depth.shape[-2:] != tuple(target_hw):
            mono_depth = F.interpolate(
                mono_depth.float(),
                size=target_hw,
                mode="bilinear",
                align_corners=False,
            )
        return mono_depth

    def vit_forward(self, vit_images, batch, views, vit_h, vit_w):
        if self.freeze_vit:
            with torch.no_grad():
                interval_features = self.vit.forward_interval_features(
                    vit_images
                )
        else:
            interval_features = self.vit.forward_interval_features(vit_images)

        interval_features = [
            feature.reshape(batch, views, -1, self.vit.embed_dim)
            for feature in interval_features
        ]
        vit_shape = [
            batch,
            views,
            vit_h // self.vit.patch_size,
            vit_w // self.vit.patch_size,
            self.vit.embed_dim,
        ]
        return self.decoder_vit(
            interval_features,
            Fmats=None,
            vit_shape=vit_shape,
        )

    def _extract_features(self, images):
        batch, views, _, height, width = images.shape
        vit_h = int(
            height * self.args["rescale"] // self.vit.patch_size
            * self.vit.patch_size
        )
        vit_w = int(
            width * self.args["rescale"] // self.vit.patch_size
            * self.vit.patch_size
        )
        flat_images = images.reshape(batch * views, 3, height, width)
        vit_images = F.interpolate(
            flat_images,
            (vit_h, vit_w),
            mode="bicubic",
            align_corners=ALIGN_CORNERS,
        )
        vit_feature = self.vit_forward(
            vit_images, batch, views, vit_h, vit_w
        )

        if self.training:
            conv01, conv11, conv21, conv31 = self.encoder(flat_images)
            if vit_feature.shape[-2:] != conv31.shape[-2:]:
                vit_feature = F.interpolate(
                    vit_feature,
                    size=conv31.shape[-2:],
                    mode="bilinear",
                    align_corners=ALIGN_CORNERS,
                )
            feat1, feat2, feat3, feat4 = self.decoder(
                conv01,
                conv11,
                conv21,
                conv31 + vit_feature,
            )
            return {
                "stage1": feat1.reshape(
                    batch, views, *feat1.shape[1:]
                ),
                "stage2": feat2.reshape(
                    batch, views, *feat2.shape[1:]
                ),
                "stage3": feat3.reshape(
                    batch, views, *feat3.shape[1:]
                ),
                "stage4": feat4.reshape(
                    batch, views, *feat4.shape[1:]
                ),
            }

        target_hw = (height // 8, width // 8)
        if vit_feature.shape[-2:] != target_hw:
            vit_feature = F.interpolate(
                vit_feature,
                size=target_hw,
                mode="bilinear",
                align_corners=ALIGN_CORNERS,
            )
        vit_feature = vit_feature.reshape(
            batch, views, *vit_feature.shape[1:]
        )
        stage_features = [[], [], [], []]
        for view_index in range(views):
            conv01, conv11, conv21, conv31 = self.encoder(
                images[:, view_index]
            )
            decoded = self.decoder(
                conv01,
                conv11,
                conv21,
                conv31 + vit_feature[:, view_index],
            )
            for stage_index, feature in enumerate(decoded):
                stage_features[stage_index].append(feature)
        return {
            f"stage{index + 1}": torch.stack(features, dim=1)
            for index, features in enumerate(stage_features)
        }

    def forward(
        self,
        imgs,
        proj_matrices,
        depth_values,
        mono_depth=None,
        tmp=(5.0, 5.0, 5.0, 1.0),
    ):
        batch, _, _, image_h, image_w = imgs.shape
        depth_interval = depth_values[:, 1] - depth_values[:, 0]
        features = self.FMT_module(self._extract_features(imgs))

        outputs = {}
        previous = {}
        height_min = height_max = None
        width_min = width_max = None
        confidence_sum = torch.zeros(
            batch,
            image_h,
            image_w,
            dtype=torch.float32,
            device=imgs.device,
        )
        # A pixel is only as reliable as its least reliable stage (module 2).
        reliability_cum = None

        for stage_index in range(len(self.ndepths)):
            stage_name = f"stage{stage_index + 1}"
            stage_range_scale = None
            stage_cameras = proj_matrices[stage_name]
            stage_features = features[stage_name]
            _, _, _, height, width = stage_features.shape
            intrinsics = stage_cameras[:, 0, 1, :3, :3]

            if stage_index == 0:
                if self.inverse_depth:
                    depth_samples = init_inverse_range(
                        depth_values,
                        self.ndepths[stage_index],
                        imgs.device,
                        imgs.dtype,
                        height,
                        width,
                    )
                else:
                    depth_samples = init_range(
                        depth_values,
                        self.ndepths[stage_index],
                        imgs.device,
                        imgs.dtype,
                        height,
                        width,
                    )
            elif self.inverse_depth:
                if (
                    self.adaptive_range
                    and stage_index + 1 in self.adaptive_range_stages
                    and "range" not in self.ablation
                    and self.range_ramp > 0
                ):
                    stage_range_scale = range_scale(
                        previous["prob_volume"],
                        previous.get("reliability"),
                        self.depth_intervals_ratio[stage_index],
                        ramp=self.range_ramp,
                        **self.adaptive_range_rule,
                    )
                    depth_samples = schedule_adaptive_inverse_range(
                        previous["depth"].detach(),
                        previous["depth_values"],
                        self.ndepths[stage_index],
                        self.depth_intervals_ratio[stage_index],
                        height,
                        width,
                        scale=stage_range_scale,
                        inverse_limits=(
                            1.0 / depth_values.amax(dim=1),
                            1.0 / depth_values.amin(dim=1),
                        ),
                    )
                else:
                    depth_samples = schedule_inverse_range(
                        previous["depth"].detach(),
                        previous["depth_values"],
                        self.ndepths[stage_index],
                        self.depth_intervals_ratio[stage_index],
                        height,
                        width,
                    )
            else:
                depth_samples = schedule_range(
                    previous["depth"].detach(),
                    self.ndepths[stage_index],
                    self.depth_intervals_ratio[stage_index]
                    * depth_interval,
                    height,
                    width,
                )

            if stage_index > 0 and self.inverse_depth and not self.training:
                # Module 3: centre the finer stage's window on a chosen surface instead of the interpolation.
                from models.handoff import apply_handoff, handoff_config_of
                handoff = handoff_config_of(self)
                if handoff is not None and stage_index in handoff.stages:
                    depth_samples = apply_handoff(
                        self, handoff, stage_index, depth_samples, previous,
                        self._resize_mono_depth(mono_depth, stage_index, (height, width)),
                        stage_features, stage_cameras, depth_values,
                    )

            use_position = (
                self.cost_reg_type[stage_index] != "Normal"
                and self.use_pe3d
            )
            if use_position:
                (
                    position3d,
                    height_min,
                    height_max,
                    width_min,
                    width_max,
                ) = get_position_3d(
                    batch,
                    height,
                    width,
                    intrinsics,
                    depth_samples,
                    depth_min=depth_values.min(),
                    depth_max=depth_values.max(),
                    height_min=height_min,
                    height_max=height_max,
                    width_min=width_min,
                    width_max=width_max,
                    normalize=True,
                )
            else:
                position3d = None

            stage_mono = self._resize_mono_depth(
                mono_depth,
                stage_index,
                (height, width),
            )
            previous = self.fusions[stage_index](
                stage_features,
                stage_cameras,
                depth_samples,
                tmp=tmp[stage_index],
                position3d=position3d,
                mono_depth=stage_mono if stage_index < 3 else None,
                intrinsics=intrinsics,
                prev_evidence=previous.get("evidence"),
            )
            if stage_mono is not None:
                previous["mono_depth"] = stage_mono.squeeze(1)
            if stage_range_scale is not None:
                # widening of this stage's range, on the previous stage's grid
                previous["range_scale"] = stage_range_scale
            outputs[stage_name] = previous
            outputs.update(previous)

            stage_confidence = previous["photometric_confidence"]
            if stage_confidence.shape[-2:] != (image_h, image_w):
                stage_confidence = F.interpolate(
                    stage_confidence.unsqueeze(1),
                    size=(image_h, image_w),
                    mode="nearest",
                ).squeeze(1)
            confidence_sum += stage_confidence

            stage_reliability = previous.get("reliability")
            if stage_reliability is not None:
                stage_reliability = stage_reliability.float()
                if stage_reliability.shape[-2:] != (image_h, image_w):
                    stage_reliability = F.interpolate(
                        stage_reliability.unsqueeze(1),
                        size=(image_h, image_w),
                        mode="nearest",
                    ).squeeze(1)
                reliability_cum = (
                    stage_reliability
                    if reliability_cum is None
                    else torch.minimum(reliability_cum, stage_reliability)
                )

        zoom = float(os.environ.get("MRMVS_REMEASURE", "0") or 0)
        if zoom > 0 and not self.training and self.inverse_depth:
            # Re-measure the last stage with the same weights and hypothesis count,
            # centred on its own peak depth, hypothesis spacing scaled by `zoom` (uniform in inverse depth).
            from models.module import peak_regression
            with torch.no_grad():
                values = previous["depth_values"].float()
                center = peak_regression(previous["prob_volume_pre"].float(), values, "inverse")
                step = (1.0 / values[:, 2] - 1.0 / values[:, 1]) * zoom
                count = values.shape[1]
                offsets = torch.arange(count, device=values.device, dtype=values.dtype).view(1, -1, 1, 1)
                offsets = offsets - 0.5 * (count - 1)
                inverse = 1.0 / center.unsqueeze(1) + offsets * step.unsqueeze(1)
                remeasure_samples = (1.0 / inverse.clamp_min(1e-8)).to(depth_samples.dtype)
                position3d = None
                if use_position:
                    position3d = get_position_3d(
                        batch, height, width, intrinsics, remeasure_samples,
                        depth_min=depth_values.min(), depth_max=depth_values.max(),
                        height_min=height_min, height_max=height_max,
                        width_min=width_min, width_max=width_max, normalize=True,
                    )[0]
                previous = self.fusions[-1](
                    stage_features,
                    stage_cameras,
                    remeasure_samples,
                    tmp=tmp[-1],
                    position3d=position3d,
                    mono_depth=None,
                    intrinsics=intrinsics,
                    prev_evidence=outputs[f"stage{len(self.ndepths) - 1}"].get("evidence"),
                )
                outputs[stage_name] = previous
                outputs.update(previous)
        if reliability_cum is not None:
            outputs["reliability_cum"] = reliability_cum
        # The continuous last-stage depth of the evaluation path; training keeps it for the precision loss.
        previous["depth_regressed"] = (
            self.fusions[-1].regress(previous["prob_volume_pre"], previous["depth_values"], tmp[-1])
            if self.training
            else previous["depth"]
        )
        if (
            self.surface_refine is not None
            and "surface" not in self.ablation
            and stage_mono is not None
            and "sigma_rel" in previous
        ):
            self._refine_surface(previous, stage_mono, stage_cameras)
            outputs["depth"] = previous["depth"]
        outputs["refined_depth"] = previous["depth"]
        outputs["photometric_confidence"] = confidence_sum / len(
            self.ndepths
        )
        return outputs

    def _refine_surface(self, final, mono, cameras):
        """Sub-interval position on the last stage (models/surface_refine.py).

        The step starts from the continuous depth the evaluation path uses (`depth_regressed`).
        Evaluation refines the whole image and replaces the stage depth.  Training refines a
        random window for the loss; the network outputs are detached there, so that loss fits
        the four scalars of the step and the network's own depth is supervised by the
        precision loss alone.
        """
        with torch.no_grad():
            values = final["depth_values"].float()
            regressed = final["depth_regressed"].detach().float()
            sigma = final["sigma_rel"].float()
            if "surface_sigma" in self.ablation:
                # diagnostics: no per-pixel triangulation uncertainty
                sigma = sigma.flatten(1).median(dim=1).values.view(-1, 1, 1).expand_as(sigma)
            if "surface_mono" in self.ablation:
                # diagnostics: a free local plane instead of the monocular surface
                mono = torch.ones_like(mono)
            inputs = (
                regressed,
                mono,
                sigma,
                final["reliability"],
                cameras[:, 0, 1, 0, 0].float(),
                last_stage_bin(values, regressed),
            )
        if self.training:
            window = self.surface_refine.training_window(*regressed.shape[-2:])
            refined = self.surface_refine(*inputs, window=window)
            final["surface_window"] = window
            final["surface_depth"] = refined["depth"]
            final["surface_scalars"] = self.surface_refine.scalars()
        else:
            with torch.no_grad():
                refined = self.surface_refine(*inputs)
            final["depth"] = refined["depth"]
        final["surface_gain"] = refined["gain"].detach()

    def refine_stage_depth(
        self,
        imgs,
        proj_matrices,
        depths,
        pre_output,
        depth_values,
        stage_idx,
    ):
        if self.stage_refine_mode == "consensus":
            cfg = dict(self.consensus_refine_cfg)
            cfg.setdefault("iters", self.stage_refine_iters)
            cfg.setdefault("random_candidate", self.stage_refine_use_noise)
            refined, support = refine_stage_depth_with_consensus(
                imgs=imgs,
                proj_matrices=proj_matrices,
                depths=depths,
                pre_output=pre_output,
                depth_values=depth_values,
                stage_idx=stage_idx,
                cfg=cfg,
                max_srcs=self.stage_refine_max_srcs,
            )
            pre_output["support"] = support
            return refined
        return refine_stage_depth_with_planes(
            imgs=imgs,
            proj_matrices=proj_matrices,
            depths=depths,
            pre_output=pre_output,
            depth_values=depth_values,
            stage_idx=stage_idx,
            reproj_threshold=self.stage_refine_reproj_threshold,
            refine_iters=self.stage_refine_iters,
            use_noise=self.stage_refine_use_noise,
            max_srcs=self.stage_refine_max_srcs,
        )
