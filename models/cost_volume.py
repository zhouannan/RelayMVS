import os

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn

from models.alpha_fusion import (
    AlphaFusionConfig,
    AlphaNet,
    apply_alpha_fusion,
)
from models.consensus_fusion import ConsensusConfig, ConsensusFusion
from models.evidence import (
    ReliabilityHead,
    ViewGate,
    aggregate_evidence,
    distribution_stats,
    epipolar_step,
    evidence_features,
    relative_sigma,
    view_peak_stats,
)
from models.module import (
    ConvBnReLU,
    CostRegNet,
    CostRegNet3D,
    PureTransformerCostReg,
    conf_regression,
    depth_regression,
    peak_regression,
)
from models.warping import homo_warping_3D_with_mask


class _IdentityContext:
    def __init__(self, enabled=True):
        self.enabled = enabled

    def __enter__(self):
        return None

    def __exit__(self, *args):
        return None


autocast = (
    torch.cuda.amp.autocast
    if torch.__version__ >= "1.6.0"
    else _IdentityContext
)


def _optional_env_float(name, default=None):
    value = os.environ.get(name, "").strip()
    return default if value == "" else float(value)


class StageNet(nn.Module):
    """One MVSFormer++ cost-volume stage.

    v1: AlphaNet correction (models/alpha_fusion.py).
    v2: triangulation-calibrated evidence (models/evidence.py) and the
    structure-consensus prior (models/consensus_fusion.py); both are off
    unless the config has "evidence" / "consensus_fusion" with enabled=true.
    """

    def __init__(self, args, ndepth, stage_idx):
        super().__init__()
        self.args = args
        self.ndepth = ndepth
        self.stage_idx = stage_idx
        # Diagnostics only (tools/module_diagnostic.py): names of v2 parts to
        # switch off at run time.  "view_gate" drops the learned view weight,
        # "reliability" falls back to max-probability, "evidence" hides the
        # triangulation statistics from the fusion gate, "readout" returns the
        # softmax expectation where the run reads the peak, "prior" switches the
        # structure-consensus prior (module 1) off.
        self.ablation = frozenset()
        # Training memory: recompute each source view's share of the cost volume in the backward pass
        # instead of keeping its fp32 warped features and correlations (about 2 GiB per view at 768x1024).
        self.view_checkpoint = bool(args.get("view_checkpoint", False))
        self.fusion_type = args.get("fusion_type", "cnn")
        self.cost_reg_type = args.get(
            "cost_reg_type", ["Normal", "Normal", "Normal", "Normal"]
        )[stage_idx]
        self.depth_type = args["depth_type"]
        if isinstance(self.depth_type, list):
            self.depth_type = self.depth_type[stage_idx]

        alpha_args = dict(args.get("alpha_fusion", {}))
        enabled_stages = tuple(alpha_args.get("enabled_stages", [1, 2, 3]))
        self.alpha_enabled = bool(alpha_args.get("enabled", True)) and (
            stage_idx + 1 in enabled_stages
        )
        self.alpha_net = AlphaNet(
            in_channels=8,
            hidden_channels=int(alpha_args.get("hidden_channels", 32)),
            init_alpha_bias=float(alpha_args.get("init_alpha_bias", -2.0)),
        )
        self.alpha_config = AlphaFusionConfig(
            confidence_high=_optional_env_float(
                "MVSFORMER_ALPHA_CONF_HIGH_THRESHOLD",
                float(alpha_args.get("confidence_high", 0.5)),
            ),
            confidence_low=_optional_env_float(
                "MVSFORMER_ALPHA_CONF_LOW_THRESHOLD",
                float(alpha_args.get("confidence_low", 0.5)),
            ),
            residual_std_factor=float(
                alpha_args.get("residual_std_factor", 1.0)
            ),
            alpha_scale=_optional_env_float(
                "MVSFORMER_ALPHA_SCALE",
                float(alpha_args.get("alpha_scale", 1.0)),
            ),
            fixed_alpha=_optional_env_float(
                "MVSFORMER_FIXED_ALPHA_GATE",
                alpha_args.get("fixed_alpha"),
            ),
            fixed_sigma_bins=_optional_env_float(
                "MVSFORMER_FIXED_SIGMA",
                alpha_args.get("fixed_sigma_bins"),
            ),
            min_alignment_points=int(
                alpha_args.get("min_alignment_points", 4)
            ),
        )

        # --- RelayMVS v2 -------------------------------------------------
        # Module 2: triangulation-calibrated evidence (all stages).
        evidence_args = dict(args.get("evidence", {}))
        self.evidence_enabled = bool(evidence_args.get("enabled", False))
        self.evidence_sigma_feat = float(evidence_args.get("sigma_feat", 1.0))
        self.evidence_quant = float(evidence_args.get("quant", 0.3))
        # Temperature of the per-view matching curve used for the peak
        # statistics.  Raise it if the diagnostic reports n_eff close to 0
        # (curves too flat to have a peak), lower it if n_eff is always the
        # number of views.
        self.evidence_temperature = float(
            evidence_args.get("similarity_temperature", 1.0)
        )
        self.spacing = "inverse" if args.get("inverse_depth", False) else "linear"
        # Continuous depth at evaluation: "expectation" of the softmax or "peak" of the matching curve.
        # The last stage gives the result, the earlier ones centre the next stage's hypotheses.
        last_stage = stage_idx == len(args["ndepths"]) - 1
        self.readout = str(args.get("last_stage_readout" if last_stage else "cascade_readout", "expectation"))
        if self.evidence_enabled:
            self.reliability_head = ReliabilityHead(
                hidden_channels=int(evidence_args.get("hidden_channels", 32))
            )
            self.view_gate = (
                ViewGate() if bool(evidence_args.get("view_gate", True)) else None
            )
        else:
            self.reliability_head = None
            self.view_gate = None

        # Module 1: structure-consensus prior (replaces AlphaNet when enabled).
        consensus_args = dict(args.get("consensus_fusion", {}))
        consensus_stages = tuple(consensus_args.get("enabled_stages", [1, 2, 3]))
        self.consensus_enabled = bool(consensus_args.get("enabled", False)) and (
            stage_idx + 1 in consensus_stages
        )
        if self.consensus_enabled:
            radii = consensus_args.get("radii", [[4, 4, 2, 1], [4, 2, 1], [2, 1]])
            if radii and isinstance(radii[0], (list, tuple)):
                radii = radii[min(stage_idx, len(radii) - 1)]
            probe = consensus_args.get("probe_radius", [8, 8, 6])
            if isinstance(probe, (list, tuple)):
                probe = probe[min(stage_idx, len(probe) - 1)]
            self.consensus = ConsensusFusion(
                ConsensusConfig(
                    radii=tuple(int(r) for r in radii),
                    probe_radius=int(probe),
                    spacing=self.spacing,
                    beta_max=float(consensus_args.get("beta_max", 2.0)),
                    init_beta_bias=float(consensus_args.get("init_beta_bias", -4.0)),
                    init_temper_bias=float(
                        consensus_args.get("init_temper_bias", -6.0)
                    ),
                    init_tau=float(consensus_args.get("init_tau", 0.02)),
                    init_hop_noise=float(consensus_args.get("init_hop_noise", 0.005)),
                    init_anchor_weight=float(
                        consensus_args.get("init_anchor_weight", 0.1)
                    ),
                    hidden_channels=int(consensus_args.get("hidden_channels", 32)),
                    escape=bool(consensus_args.get("escape", True)),
                )
            )
            self.alpha_enabled = False
            # AlphaNet stays in the module so v1 checkpoints still load, but it
            # is no longer part of the graph (DDP rejects unused parameters).
            for parameter in self.alpha_net.parameters():
                parameter.requires_grad = False
        else:
            self.consensus = None

        in_channels = args["base_ch"]
        if isinstance(in_channels, list):
            in_channels = in_channels[stage_idx]

        if self.fusion_type != "cnn":
            raise NotImplementedError(
                f"Unsupported feature fusion type: {self.fusion_type}"
            )
        self.vis = nn.Sequential(
            ConvBnReLU(1, 16),
            ConvBnReLU(16, 16),
            ConvBnReLU(16, 8),
            nn.Conv2d(8, 1, 1),
            nn.Sigmoid(),
        )

        if self.cost_reg_type == "PureTransformerCostReg":
            args["transformer_config"][stage_idx]["base_channel"] = in_channels
            self.cost_reg = PureTransformerCostReg(
                in_channels,
                **args["transformer_config"][stage_idx],
            )
        else:
            model_threshold = args.get("model_th", 8)
            if ndepth <= model_threshold:
                self.cost_reg = CostRegNet3D(in_channels, in_channels)
            else:
                self.cost_reg = CostRegNet(in_channels, in_channels)

    def regress(self, logits, depth_values, tmp):
        """Continuous depth of the stage, as the evaluation path returns it."""
        if self.readout == "peak" and "readout" not in self.ablation:
            return peak_regression(logits, depth_values, self.spacing)
        return depth_regression(F.softmax(logits * tmp, dim=1), depth_values=depth_values)

    def _view_share(self, ref_feat, src_feat, ref_projection, src_projection,
                    depth_values, residual, groups, use_view_gate):
        """One source view's share of the cost volume.

        Returns (correlation x visibility, visibility, evidence) where evidence
        is (epipolar step, its validity, peak position, peak mass) for module 2,
        or None without it.  A pure function of its inputs, so the backward pass
        may recompute it (`view_checkpoint`).
        """
        with autocast(enabled=False):
            warped_volume, _ = homo_warping_3D_with_mask(
                src_feat.float(),
                src_projection,
                ref_projection,
                depth_values,
            )
            batch, channels, hypotheses, height, width = warped_volume.shape
            if groups < channels:
                warped_volume = warped_volume.view(
                    batch,
                    groups,
                    channels // groups,
                    hypotheses,
                    height,
                    width,
                )
                ref_volume = (
                    ref_feat.view(
                        batch,
                        groups,
                        channels // groups,
                        1,
                        height,
                        width,
                    )
                    .repeat(1, 1, 1, hypotheses, 1, 1)
                    .float()
                )
                inner_product = (ref_volume * warped_volume).mean(dim=2)
            elif groups == channels:
                ref_volume = ref_feat.view(
                    batch, groups, 1, height, width
                ).float()
                inner_product = ref_volume * warped_volume
            else:
                raise ValueError("base_ch must not exceed feature channels")

            similarity = inner_product.sum(dim=1)
            similarity_probability = F.softmax(similarity.detach(), dim=1)
            entropy = -(
                similarity_probability
                * torch.log(similarity_probability + 1e-7)
            ).sum(dim=1, keepdim=True)
            visibility = self.vis(entropy)
            stats = None
            if self.evidence_enabled:
                # Module 2: what this view can see (parallax per bin) and
                # where it would put the depth on its own.
                with torch.no_grad():
                    step, step_valid = epipolar_step(
                        ref_projection, src_projection, depth_values
                    )
                    peak_mu, peak_mass = view_peak_stats(
                        similarity_probability
                        if self.evidence_temperature == 1.0
                        else F.softmax(
                            similarity.detach() * self.evidence_temperature,
                            dim=1,
                        )
                    )
                stats = (step, step_valid, peak_mu, peak_mass)
                if use_view_gate:
                    visibility = visibility * self.view_gate(
                        step, peak_mass, residual
                    )
            return inner_product * visibility.unsqueeze(1), visibility, stats

    def forward(
        self,
        features,
        proj_matrices,
        depth_values,
        tmp,
        position3d=None,
        mono_depth=None,
        intrinsics=None,
        prev_evidence=None,
    ):
        ref_feat = features[:, 0]
        src_feats = torch.unbind(features[:, 1:], dim=1)
        projections = torch.unbind(proj_matrices, dim=1)
        if len(src_feats) != len(projections) - 1:
            raise ValueError("Feature and camera view counts do not match")

        ref_proj, src_projs = projections[0], projections[1:]
        volume_sum = 0.0
        visibility_sum = 0.0
        visibility_weights = []
        view_steps, view_mus, view_peaks, view_valids = [], [], [], []
        prev_residuals = None
        use_view_gate = (
            self.view_gate is not None and "view_gate" not in self.ablation
        )
        if (
            self.evidence_enabled
            and use_view_gate
            and prev_evidence is not None
            and prev_evidence.get("residuals") is not None
            and prev_evidence["residuals"].shape[0] == len(src_feats)
        ):
            residuals = prev_evidence["residuals"].detach().float()
            views, batch_size = residuals.shape[:2]
            prev_residuals = F.interpolate(
                residuals.flatten(0, 1),
                size=ref_feat.shape[-2:],
                mode="nearest",
            ).view(views, batch_size, 1, *ref_feat.shape[-2:])

        groups = self.args["base_ch"]
        if isinstance(groups, list):
            groups = groups[self.stage_idx]
        recompute = self.view_checkpoint and self.training and torch.is_grad_enabled()
        if recompute and any(module.training for module in self.vis.modules()
                             if isinstance(module, nn.modules.batchnorm._BatchNorm)):
            # The backward pass runs self.vis again, which would update its running statistics twice.
            raise RuntimeError("view_checkpoint needs frozen BatchNorm statistics (the finetune scope)")
        with autocast(enabled=False):
            ref_projection = ref_proj[:, 0].clone()
            ref_projection[:, :3, :4] = torch.matmul(
                ref_proj[:, 1, :3, :3],
                ref_proj[:, 0, :3, :4],
            )
            for view_index, (src_feat, src_proj) in enumerate(
                zip(src_feats, src_projs)
            ):
                src_projection = src_proj[:, 0].clone()
                src_projection[:, :3, :4] = torch.matmul(
                    src_proj[:, 1, :3, :3],
                    src_proj[:, 0, :3, :4],
                )
                inputs = (
                    ref_feat,
                    src_feat,
                    ref_projection,
                    src_projection,
                    depth_values,
                    None if prev_residuals is None else prev_residuals[view_index],
                    groups,
                    use_view_gate,
                )
                if recompute:
                    share, visibility, stats = torch.utils.checkpoint.checkpoint(
                        self._view_share, *inputs, use_reentrant=False
                    )
                else:
                    share, visibility, stats = self._view_share(*inputs)
                if stats is not None:
                    view_steps.append(stats[0])
                    view_valids.append(stats[1])
                    view_mus.append(stats[2])
                    view_peaks.append(stats[3])
                visibility_weights.append(visibility)
                volume_sum = volume_sum + share
                visibility_sum = visibility_sum + visibility

            volume_mean = volume_sum / (
                visibility_sum.unsqueeze(1) + 1e-6
            )

        raw_logits = self.cost_reg(volume_mean, position3d).squeeze(1)

        evidence = None
        reliability = None
        reliability_logit = None
        sigma_rel = None
        if self.evidence_enabled:
            with autocast(enabled=False):
                with torch.no_grad():
                    evidence = aggregate_evidence(
                        view_steps,
                        view_mus,
                        view_peaks,
                        view_valids,
                        sigma_feat=self.evidence_sigma_feat,
                        quant=self.evidence_quant,
                    )
                    conf, entropy_n, margin, raw_probability = distribution_stats(
                        raw_logits
                    )
                    mu_reg, _ = view_peak_stats(raw_probability)
                    head_features = evidence_features(
                        evidence, conf, entropy_n, margin, mu_reg, len(src_feats)
                    )
                reliability_logit = self.reliability_head(head_features, conf)
                if "reliability" in self.ablation:
                    reliability_logit = torch.logit(
                        conf.float().clamp(1e-3, 1.0 - 1e-3)
                    )
                reliability = torch.sigmoid(reliability_logit).detach()

        alpha_output = None
        consensus_output = None
        logits = raw_logits
        if self.consensus_enabled and mono_depth is not None and "prior" not in self.ablation:
            with autocast(enabled=False):
                consensus_output = self.consensus(
                    raw_logits,
                    mono_depth,
                    depth_values,
                    reliability=reliability,
                    evidence=None if "evidence" in self.ablation else evidence,
                )
            logits = consensus_output.logits
        elif self.alpha_enabled and mono_depth is not None:
            if intrinsics is None:
                raise ValueError(
                    "Stage intrinsics are required for AlphaNet fusion"
                )
            alpha_output = apply_alpha_fusion(
                raw_logits,
                mono_depth,
                depth_values,
                intrinsics,
                self.alpha_net,
                self.alpha_config,
            )
            logits = alpha_output.logits

        probability = F.softmax(logits, dim=1)
        if self.depth_type == "ce":
            if self.training:
                depth_index = probability.argmax(dim=1)
                depth = torch.gather(
                    depth_values, 1, depth_index.unsqueeze(1)
                ).squeeze(1)
                confidence = F.softmax(raw_logits, dim=1).max(dim=1)[0]
            else:
                depth = self.regress(logits, depth_values, tmp)
                confidence = probability.max(dim=1)[0]
        else:
            depth = depth_regression(probability, depth_values=depth_values)
            if self.ndepth >= 32:
                confidence = conf_regression(probability, n=4)
            elif self.ndepth == 16:
                confidence = conf_regression(probability, n=3)
            elif self.ndepth == 8:
                confidence = conf_regression(probability, n=2)
            else:
                confidence = probability.max(dim=1)[0]

        if consensus_output is not None:
            # Range escape: the neighbours agree on a depth outside this
            # pixel's hypothesis range, so re-centre the next stage on it.
            escape = consensus_output.escape_mask.squeeze(1)
            depth = torch.where(
                escape,
                consensus_output.escape_depth.squeeze(1).to(depth.dtype),
                depth,
            )
        if evidence is not None:
            sigma_rel = relative_sigma(
                evidence, depth_values, depth.detach(), self.spacing
            )

        outputs = {
            "depth": depth,
            "prob_volume": probability,
            "photometric_confidence": confidence.detach(),
            "depth_values": depth_values,
            "prob_volume_pre": logits,
            "vis_list": visibility_weights,
            "raw_logits": raw_logits,
        }
        if evidence is not None:
            outputs.update(
                {
                    "evidence": evidence,
                    "reliability_logit": reliability_logit,
                    "reliability": reliability.squeeze(1),
                    "sigma_rel": sigma_rel.squeeze(1),
                }
            )
        if consensus_output is not None:
            outputs["consensus"] = consensus_output
        if alpha_output is not None:
            outputs.update(
                {
                    "alpha": alpha_output.alpha,
                    "sigma_bins": alpha_output.sigma_bins,
                    "prior_mask": alpha_output.prior_mask,
                    "aligned_mono_depth": alpha_output.aligned_mono_depth,
                }
            )
        return outputs
