"""Triangulation-calibrated evidence (MR-MVS v2, module 2).

The plane-sweep loop already knows two things that the usual max-probability
confidence throws away:

* how far each depth hypothesis moves a pixel along the epipolar line of each
  source view (`epipolar_step`, in feature pixels per bin), and
* where each single source view, on its own, would put the depth
  (`view_peak_stats` of the per-view matching curve).

`aggregate_evidence` turns them into three numbers per reference pixel:

    sigma_obs    how well the cameras *could* localise the depth (bins),
    realization  how much of that information is carried by views whose
                 matching curve is actually peaked (texture),
    agreement    whether the views agree, measured as the epipolar residual
                 of each view against the consensus depth and normalised by
                 the residual a Lambertian point would produce (~1).

A sharp aggregated distribution with a poor agreement is the signature of a
confident but wrong match; it is invisible to max-probability.

Every function mirrors tests/np_reference.py.
"""

import math
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor, nn

EPS = 1e-6


def epipolar_step(
    ref_proj: Tensor, src_proj: Tensor, depth_values: Tensor
) -> Tuple[Tensor, Tensor]:
    """Source-image displacement per depth bin.

    ref_proj, src_proj: [B,4,4] full projections (K @ E), as built in StageNet.
    depth_values: [B,D,H,W].
    Returns step [B,1,H,W] (source feature pixels per bin) and valid [B,1,H,W]
    (bool: in front of the source camera and inside its image).
    """
    depth_values = depth_values.float()
    batch, bins, height, width = depth_values.shape
    device = depth_values.device
    proj = torch.matmul(src_proj.float(), torch.inverse(ref_proj.float()))
    rot, trans = proj[:, :3, :3], proj[:, :3, 3:4]
    ys, xs = torch.meshgrid(
        torch.arange(height, dtype=torch.float32, device=device),
        torch.arange(width, dtype=torch.float32, device=device),
        indexing="ij",
    )
    xyz = torch.stack((xs.reshape(-1), ys.reshape(-1), torch.ones_like(xs).reshape(-1)))
    rot_xyz = torch.matmul(rot, xyz.unsqueeze(0).expand(batch, -1, -1))

    def project(depth: Tensor) -> Tuple[Tensor, Tensor]:
        point = rot_xyz * depth.reshape(batch, 1, -1) + trans
        z = point[:, 2]
        return point[:, :2] / (z.unsqueeze(1) + 1e-6), z

    uv_first, z_first = project(depth_values[:, 0])
    uv_last, z_last = project(depth_values[:, -1])
    uv_mid, z_mid = project(depth_values[:, bins // 2])
    step = (uv_last - uv_first).norm(dim=1) / max(bins - 1, 1)
    inside = (
        (uv_mid[:, 0] >= 0)
        & (uv_mid[:, 0] <= width - 1)
        & (uv_mid[:, 1] >= 0)
        & (uv_mid[:, 1] <= height - 1)
    )
    valid = (z_first > 0) & (z_last > 0) & (z_mid > 0) & inside
    return (
        step.reshape(batch, 1, height, width),
        valid.reshape(batch, 1, height, width),
    )


def view_peak_stats(prob: Tensor) -> Tuple[Tensor, Tensor]:
    """Sub-bin peak location and excess peak mass of a per-pixel distribution.

    prob: [B,D,H,W], sums to one along D.
    Returns mu [B,1,H,W] (bins) and peak [B,1,H,W] in [0,1]: the mass of the
    three bins around the argmax, rescaled so a flat distribution gives 0.
    """
    bins = prob.shape[1]
    k = prob.argmax(dim=1, keepdim=True)
    k_minus = (k - 1).clamp(0, bins - 1)
    k_plus = (k + 1).clamp(0, bins - 1)
    p0 = prob.gather(1, k)
    pm = prob.gather(1, k_minus) * (k > 0).to(prob.dtype)
    pp = prob.gather(1, k_plus) * (k < bins - 1).to(prob.dtype)
    mass = p0 + pm + pp
    mu = (
        k.to(prob.dtype) * p0
        + k_minus.to(prob.dtype) * pm
        + k_plus.to(prob.dtype) * pp
    ) / (mass + EPS)
    base = min(3.0 / bins, 0.999)
    peak = ((mass - base) / (1.0 - base)).clamp(0.0, 1.0)
    return mu, peak


def aggregate_evidence(
    steps: List[Tensor],
    mus: List[Tensor],
    peaks: List[Tensor],
    valids: List[Tensor],
    sigma_feat: float = 1.0,
    quant: float = 0.3,
    irls: int = 1,
) -> Dict[str, Tensor]:
    """Fuse per-view statistics (lists of [B,1,H,W]) into the evidence triplet.

    `sigma_feat` is the matching localisation of the features in pixels and
    `quant` the sub-bin localisation of a peak in bins; together they give the
    epipolar residual one expects from a consistent, Lambertian point.
    `residuals` is [N,B,1,H,W], one normalised residual per source view.
    """
    g = torch.stack(steps).float()
    mu = torch.stack(mus).float()
    c = torch.stack(peaks).float()
    v = torch.stack(valids).float()
    w = v * c
    lam_geo = (v * g**2).sum(0)
    info = w * g**2
    lam_eff = info.sum(0)
    tol = torch.sqrt(sigma_feat**2 + (quant * g) ** 2)
    mu_bar = (info * mu).sum(0) / (lam_eff + EPS)
    for _ in range(irls):
        z = g * (mu - mu_bar) / tol
        robust = info / (1.0 + z**2)
        mu_bar = (robust * mu).sum(0) / (robust.sum(0) + EPS)
    z = g * (mu - mu_bar) / tol
    n_eff = w.sum(0)
    return {
        "sigma_obs": sigma_feat / torch.sqrt(lam_geo + EPS),
        "realization": lam_eff / (lam_geo + EPS),
        "agreement": torch.sqrt((w * z**2).sum(0) / (n_eff + EPS)),
        "n_eff": n_eff,
        "mu_bar": mu_bar,
        "rms_step": torch.sqrt(lam_eff / (n_eff + EPS)),
        "residuals": z,
    }


def distribution_stats(logits: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """conf, normalised entropy, top-2 margin ([B,1,H,W]) and probabilities."""
    prob = torch.softmax(logits.float(), dim=1)
    bins = prob.shape[1]
    top = torch.topk(prob, k=min(2, bins), dim=1).values
    conf = top[:, :1]
    margin = top[:, :1] - top[:, 1:2] if bins > 1 else conf
    entropy = -(prob * torch.log(prob + EPS)).sum(dim=1, keepdim=True) / max(
        math.log(bins), EPS
    )
    return conf, entropy, margin, prob


def evidence_features(
    evidence: Dict[str, Tensor],
    conf: Tensor,
    entropy: Tensor,
    margin: Tensor,
    mu_reg: Tensor,
    num_views: int,
) -> Tensor:
    """Eight bounded, scale-free channels for the reliability head.

    The last channel measures how far the regularised peak sits from the raw
    multi-view consensus, in pixels: a regulariser that moved the answer away
    from what the views say is worth knowing about.
    """
    shift = evidence["rms_step"] * (mu_reg - evidence["mu_bar"]).abs()
    features = torch.cat(
        (
            torch.tanh(evidence["sigma_obs"]),
            evidence["realization"],
            torch.tanh(evidence["agreement"] / 3.0),
            evidence["n_eff"] / max(num_views, 1),
            conf,
            entropy,
            margin,
            torch.tanh(shift / 3.0),
        ),
        dim=1,
    )
    return torch.nan_to_num(features, nan=0.0, posinf=1.0, neginf=0.0)


class ReliabilityHead(nn.Module):
    """P(multi-view depth is within one bin of the truth).

    The output is the logit of max-probability plus a learned residual whose
    last layer starts at zero, so an untrained head reproduces the v1
    confidence exactly.  Trained with BCE against the ground truth
    (models.losses.evidence_losses).
    """

    FEATURES = 8

    def __init__(self, hidden_channels: int = 32) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(self.FEATURES, hidden_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Conv2d(hidden_channels, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, features: Tensor, conf: Tensor) -> Tensor:
        prior = torch.logit(conf.float().clamp(1e-3, 1.0 - 1e-3))
        dtype = next(self.parameters()).dtype
        return prior + self.head(self.body(features.to(dtype))).float()


class ViewGate(nn.Module):
    """Geometry-aware correction of the per-view aggregation weight.

    Multiplies the entropy-based visibility of MVSFormer++ by a factor that
    sees what entropy cannot: the parallax of the view (a flat curve of a
    no-parallax view is not a texture problem, a spiky curve of a view that
    moves several pixels per bin is under-sampled) and whether the view
    disagreed with the consensus at the previous, coarser stage.  Starts at 1.
    """

    def __init__(self, hidden_channels: int = 8) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, hidden_channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, 1, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self, step: Tensor, peak: Tensor, prev_residual: Optional[Tensor]
    ) -> Tensor:
        if prev_residual is None:
            prev_residual = torch.zeros_like(step)
        features = torch.cat(
            (
                torch.log(step.clamp_min(1e-3)).clamp(-5.0, 5.0) / 5.0,
                peak,
                torch.tanh(prev_residual.abs() / 3.0),
            ),
            dim=1,
        )
        dtype = next(self.parameters()).dtype
        return 2.0 * torch.sigmoid(self.net(features.to(dtype))).float()


def relative_sigma(
    evidence: Dict[str, Tensor],
    depth_values: Tensor,
    depth: Tensor,
    spacing: str = "inverse",
    floor: float = 1e-4,
    ceil: float = 0.2,
) -> Tensor:
    """Relative depth std [B,1,H,W] implied by the geometry at the estimate.

    sigma_obs is in bins; one bin is |dc| in the hypothesis coordinate c
    (1/d or d), and |delta c| / c is the relative depth error in both cases.
    """
    coord = 1.0 / depth_values.float() if spacing == "inverse" else depth_values.float()
    bins = coord.shape[1]
    dc = (coord[:, -1:] - coord[:, :1]).abs() / max(bins - 1, 1)
    if depth.ndim == 3:
        depth = depth.unsqueeze(1)
    here = 1.0 / depth.float().clamp_min(EPS) if spacing == "inverse" else depth.float()
    sigma = evidence["sigma_obs"] * dc / here.abs().clamp_min(EPS)
    return torch.nan_to_num(sigma, nan=ceil, posinf=ceil).clamp(floor, ceil)


def binary_auroc(score: Tensor, label: Tensor) -> float:
    """Area under the ROC curve of `score` for the boolean `label` (1-D)."""
    score = score.flatten().double()
    label = label.flatten().bool()
    positives = int(label.sum())
    negatives = label.numel() - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    sorted_score, order = torch.sort(score)
    _, counts = torch.unique_consecutive(sorted_score, return_counts=True)
    ends = counts.cumsum(0)
    midranks = ends.double() - (counts - 1).double() / 2
    ranks = torch.empty_like(score)
    ranks[order] = torch.repeat_interleave(midranks, counts)
    return float(
        (ranks[label].sum() - positives * (positives + 1) / 2.0) / (positives * negatives)
    )


@torch.no_grad()
def evidence_diagnostic(
    outputs: Dict,
    depth_gt_ms: Dict[str, Tensor],
    mask_ms: Dict[str, Tensor],
    inverse_depth: bool,
    stages: Tuple[str, ...] = ("stage1", "stage2", "stage3"),
    max_pixels: int = 200000,
) -> Dict[str, float]:
    """Does the evidence know when the multi-view depth is wrong?

    For each stage, the AUROC of several scores for predicting "the multi-view
    argmax is within one bin of the truth", over all valid pixels and over the
    confident ones only (max-probability > 0.5).  The second number is the one
    that matters: max-probability cannot rank pixels it already calls
    confident, so `auroc_*_agreement_confident` well above 0.5 means the
    epipolar agreement sees confident-but-wrong matches.  Needs no training:
    run it with a pretrained checkpoint and "evidence": {"enabled": true}.
    An undefined AUROC (one class only) is reported as 0.5.
    """
    from models.losses import ground_truth_bin

    def auroc(score: Tensor, label: Tensor) -> float:
        if score.numel() > max_pixels:
            pick = torch.randperm(score.numel(), device=score.device)[:max_pixels]
            score, label = score[pick], label[pick]
        value = binary_auroc(score, label)
        return 0.5 if value != value else value

    result: Dict[str, float] = {}
    for stage in stages:
        stage_out = outputs.get(stage)
        if not stage_out or "evidence" not in stage_out:
            continue
        index, in_range = ground_truth_bin(
            stage_out["depth_values"].float(), depth_gt_ms[stage].float(), inverse_depth
        )
        prob = torch.softmax(stage_out["raw_logits"].float(), dim=1)
        conf, argmax = prob.max(dim=1)
        right = in_range & ((argmax - index).abs() <= 1)
        valid = mask_ms[stage] > 0.5
        confident = valid & (conf > 0.5)
        evidence = stage_out["evidence"]
        scores = {
            "conf": conf,
            "agreement": -evidence["agreement"].squeeze(1),
            "realization": evidence["realization"].squeeze(1),
            "reliability": stage_out["reliability"].float(),
        }
        for name, score in scores.items():
            result[f"auroc_{stage}_{name}"] = auroc(score[valid], right[valid])
            result[f"auroc_{stage}_{name}_confident"] = auroc(
                score[confident], right[confident]
            )
        result[f"{stage}_confident_wrong_rate"] = float(
            (confident & ~right).sum() / confident.sum().clamp_min(1)
        )
        result[f"{stage}_n_eff"] = float(evidence["n_eff"].squeeze(1)[valid].mean()) if bool(valid.any()) else 0.0
    return result
