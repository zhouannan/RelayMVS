"""Reliability-adaptive cascade range (MR-MVS v2, module 2 put to work).

A cascade stage hands the next stage a fixed window around its depth estimate.
A pixel whose estimate misses the truth by more than that window is lost for
good: no later stage can see the truth again, and on BlendedMVS this is the
largest single source of error.  Here the window follows the stage's
*calibrated* belief instead of being fixed:

    scale^2 = r * (lam * sigma / rho)^2 + (1 - r) * max_scale^2
    half-width = rho * clamp(scale, 1, max_scale)        (bins of this stage)

sigma is the spread of the fused distribution, r the learned reliability of
module 2 (the probability that the multi-view mode is within one bin of the
truth) and rho the fixed half-width of MVSFormer++.  A sharp, reliable pixel
keeps the fixed window.  A flat or multi-modal distribution is covered by its
own spread.  A sharp but unreliable one, the confident mistake that
max-probability cannot see, gets a window up to `max_scale` times wider.
"""

from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor


def range_scale(
    probability: Tensor,
    reliability: Optional[Tensor],
    split_itv: float,
    lam: float = 2.5,
    max_scale: float = 3.0,
    ramp: float = 1.0,
) -> Tensor:
    """Widening factor [B,H,W] (>= 1) of the next stage's hypothesis range.

    probability: [B,D,H,W] fused distribution of this stage.
    reliability: [B,H,W] in [0,1], or None to use the spread alone.
    split_itv: fixed half-width of the next range, in bins of this stage.
    ramp: 0 keeps the fixed range, 1 applies the full rule (training warm-up).
    """
    prob = probability.detach().float()
    bins = prob.shape[1]
    index = torch.arange(bins, dtype=prob.dtype, device=prob.device).view(1, bins, 1, 1)
    mean = (prob * index).sum(dim=1, keepdim=True)
    variance = (prob * (index - mean) ** 2).sum(dim=1)
    scale_sq = (lam / split_itv) ** 2 * variance
    if reliability is not None:
        r = reliability.detach().float().clamp(0.0, 1.0)
        scale_sq = r * scale_sq + (1.0 - r) * max_scale**2
    scale = scale_sq.sqrt().clamp(1.0, max_scale)
    return 1.0 + float(ramp) * (scale - 1.0)


def schedule_adaptive_inverse_range(
    depth: Tensor,
    depth_hypo: Tensor,
    ndepths: int,
    split_itv: float,
    height: int,
    width: int,
    scale: Optional[Tensor] = None,
    inverse_limits: Optional[Tuple[Tensor, Tensor]] = None,
) -> Tensor:
    """`models.module.schedule_inverse_range` with a per-pixel half-width.

    depth [B,h,w] and depth_hypo [B,D,h,w] come from the previous stage,
    scale [B,h,w] from `range_scale`.  inverse_limits = (lowest, highest)
    inverse depth of the scene, one value per batch element: widening never
    leaves that interval.  With scale None or 1 the result is identical to
    schedule_inverse_range.
    """
    interval = 1.0 / depth_hypo[:, 2] - 1.0 / depth_hypo[:, 1]
    half = split_itv * interval
    center = 1.0 / depth
    low, high = center - half, center + half
    if scale is not None:
        scale = scale.to(center.dtype)
        wide_low, wide_high = center - half * scale, center + half * scale
        if inverse_limits is not None:
            lowest, highest = (
                limit.reshape(-1, 1, 1).to(center.dtype) for limit in inverse_limits
            )
            wide_low = torch.maximum(wide_low, torch.minimum(low, lowest))
            wide_high = torch.minimum(wide_high, torch.maximum(high, highest))
        low, high = wide_low, wide_high
    steps = torch.arange(
        ndepths, device=depth.device, dtype=depth.dtype
    ).view(1, -1, 1, 1) / (ndepths - 1)
    inverse = low.unsqueeze(1) + (high - low).unsqueeze(1) * steps
    inverse = F.interpolate(
        inverse.unsqueeze(1),
        [ndepths, height, width],
        mode="trilinear",
        align_corners=True,
    ).squeeze(1)
    return 1.0 / inverse
