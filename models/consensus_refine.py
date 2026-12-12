"""Optional evidence-anchored consensus refinement for RelayMVS.

What changed with respect to models/stage_refine.py, and why:

* Scoring.  v1 scored a candidate by the round-trip reprojection error in
  pixels, averaged over the views that pass a fixed pixel threshold.  A pixel
  error is proportional to the sine of the angle between the two views, so
  the same depth error is 60 times smaller for a 0.6 degree pair than for a
  31 degree pair, and averaging over inliers only means that one lenient view
  is enough to win.  Here a candidate is scored with the forward depth
  residual (z_src(X) - D_src(u)) / z_src, which is zero exactly when the
  point lies on the surface the source view saw, at any angle.  The residual
  is divided by the uncertainty of the two depth maps involved (module 2) and
  the truncated squares are averaged over every view that sees the point, so
  support counts.

* Anchor.  A candidate also pays for leaving the network's own estimate, in
  units of that estimate's uncertainty divided by its reliability.  Reliable
  pixels stay where the cost volume put them; pixels the evidence marks as
  unreliable (the ones the monocular prior moved) are free to follow the
  cross-view consensus.  This is what stops the refinement from trading
  accuracy for agreement.

* Proposals.  Besides neighbouring planes, each source view proposes a depth:
  the intersection of the reference ray with the plane through the source
  surface point (exact on a plane, however wrong the current depth is) and a
  normal-free ratio step.  Their weighted medians are candidates, so the
  search does not depend on random perturbations.  With a monocular depth,
  normals start from the monocular surface and neighbours also propagate
  along it (d_q * m_p / m_q), which follows curved surfaces where a
  neighbour's plane does not.

The function works on one reference view without a batch dimension and
mirrors tests/np_reference.py.
"""

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from models.consensus_fusion import shift2d

EPS = 1e-6

DEFAULT_REFINE = {
    "iters": 6,
    "trunc": 3.0,
    "inlier": 2.0,
    "floor": 1e-3,
    "anchor_weight": 0.25,
    "anchor_scale": 3.0,
    "anchor_trunc": 6.0,
    "perturb": 2.0,
    "random_candidate": True,
    "seed": 0,
    # Repair mode (off when None): pixels whose own depth already has at least this support keep it.
    "freeze_support": None,
    # With freeze_support: only pixels that module 2 also trusts this much are kept.
    "freeze_reliability": None,
}


def pixel_rays(height: int, width: int, intrinsics: Tensor) -> Tensor:
    """[3,H,W] rays with z = 1 in the camera frame."""
    ys, xs = torch.meshgrid(
        torch.arange(height, dtype=intrinsics.dtype, device=intrinsics.device),
        torch.arange(width, dtype=intrinsics.dtype, device=intrinsics.device),
        indexing="ij",
    )
    pixels = torch.stack((xs, ys, torch.ones_like(xs))).reshape(3, -1)
    return (torch.inverse(intrinsics) @ pixels).reshape(3, height, width)


def normals_from_depth(depth: Tensor, intrinsics: Tensor) -> Tensor:
    """depth [H,W] -> unit normals [3,H,W] (camera frame), forward differences."""
    height, width = depth.shape
    points = pixel_rays(height, width, intrinsics) * depth.unsqueeze(0)
    dx = torch.zeros_like(points)
    dy = torch.zeros_like(points)
    dx[:, :, :-1] = points[:, :, 1:] - points[:, :, :-1]
    dy[:, :-1, :] = points[:, 1:, :] - points[:, :-1, :]
    normal = torch.cross(dx, dy, dim=0)
    return normal / (normal.norm(dim=0, keepdim=True) + 1e-12)


def bilinear(image: Tensor, u: Tensor, v: Tensor) -> Tuple[Tensor, Tensor]:
    """image [C,H,W]; u, v [H,W] pixel coordinates -> [C,H,W] samples, inside."""
    _, height, width = image.shape
    inside = (u >= 0) & (u <= width - 1) & (v >= 0) & (v <= height - 1)
    grid = torch.stack(
        (u / max(width - 1, 1) * 2.0 - 1.0, v / max(height - 1, 1) * 2.0 - 1.0),
        dim=-1,
    ).unsqueeze(0)
    grid = torch.nan_to_num(grid, nan=-2.0, posinf=2.0, neginf=-2.0)
    out = F.grid_sample(
        image.unsqueeze(0), grid, mode="bilinear", padding_mode="border", align_corners=True
    )
    return out[0], inside


def _safe_denominator(value: Tensor, floor: float = 0.05) -> Tensor:
    sign = torch.where(value < 0, -torch.ones_like(value), torch.ones_like(value))
    return torch.where(value.abs() < floor, sign * floor, value)


def source_votes(
    depth: Tensor, normal: Tensor, rays: Tensor, ref_E: Tensor, src: Dict[str, Tensor]
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Residual and depth proposals of one source view for a candidate.

    src: {"K": [3,3], "E": [4,4], "depth": [H,W], "sigma": [H,W]}.
    Returns residual, plane, ratio, sigma_src, valid (all [H,W]).
    """
    height, width = depth.shape
    to_src = src["E"] @ torch.inverse(ref_E)
    to_ref = torch.inverse(to_src)
    points = (rays * depth.unsqueeze(0)).reshape(3, -1)
    in_src = to_src[:3, :3] @ points + to_src[:3, 3:4]
    z_src = in_src[2].reshape(height, width)
    z_safe = torch.where(z_src.abs() < 1e-9, torch.full_like(z_src, 1e-9), z_src)
    pix = (src["K"] @ in_src).reshape(3, height, width)
    u, v = pix[0] / z_safe, pix[1] / z_safe
    sampled, inside = bilinear(torch.stack((src["depth"], src["sigma"])), u, v)
    d_src, s_src = sampled[0], sampled[1]
    homog = torch.stack((u.reshape(-1), v.reshape(-1), torch.ones_like(u).reshape(-1)))
    surface = (torch.inverse(src["K"]) @ homog) * d_src.reshape(1, -1)
    back = (to_ref[:3, :3] @ surface + to_ref[:3, 3:4]).reshape(3, height, width)
    plane = (normal * back).sum(0) / _safe_denominator((normal * rays).sum(0))
    ratio = depth * d_src / z_safe
    residual = (z_src - d_src) / z_safe
    valid = inside & (z_src > 0) & (d_src > 0)
    return residual, plane, ratio, s_src, valid


def score_candidate(
    depth: Tensor,
    normal: Tensor,
    rays: Tensor,
    ref_E: Tensor,
    sources: Sequence[Dict[str, Tensor]],
    weights: Sequence[Tensor],
    sigma_ref: Tensor,
    cfg: Dict,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Robust, precision-normalised multi-view consistency of one candidate.

    Returns energy [H,W] (mean truncated squared residual over the views that
    see the point; trunc**2 when none does), support [H,W] and the stacked
    plane / ratio proposals [N,H,W] with their weights.
    """
    cost_sum = torch.zeros_like(depth)
    weight_sum = torch.zeros_like(depth)
    inlier_sum = torch.zeros_like(depth)
    planes, ratios, vote_weights = [], [], []
    infinity = torch.full_like(depth, float("inf"))
    for src, view_weight in zip(sources, weights):
        residual, plane, ratio, sigma_src, valid = source_votes(depth, normal, rays, ref_E, src)
        tol = torch.sqrt(sigma_ref**2 + sigma_src**2 + cfg["floor"] ** 2)
        z = residual / tol
        w = view_weight * valid.to(depth.dtype)
        cost_sum = cost_sum + w * torch.clamp(z**2, max=cfg["trunc"] ** 2)
        inlier_sum = inlier_sum + w * (z.abs() < cfg["inlier"]).to(depth.dtype)
        weight_sum = weight_sum + w
        planes.append(torch.where(valid & (plane > 0), plane, infinity))
        ratios.append(torch.where(valid, ratio, infinity))
        vote_weights.append(w / tol**2)
    seen = weight_sum > 1e-6
    energy = torch.where(
        seen, cost_sum / (weight_sum + EPS), torch.full_like(depth, cfg["trunc"] ** 2)
    )
    support = inlier_sum / (weight_sum + EPS)
    return energy, support, torch.stack(planes), torch.stack(ratios), torch.stack(vote_weights)


def median_vote(votes: Tensor, weights: Tensor, fallback: Tensor) -> Tensor:
    """Weighted median over views ([N,H,W]); `fallback` where nothing is valid."""
    weights = torch.where(torch.isfinite(votes), weights, torch.zeros_like(weights))
    votes, order = torch.sort(votes, dim=0)
    weights = torch.gather(weights, 0, order)
    cumulative = torch.cumsum(weights, dim=0)
    total = cumulative[-1]
    # Equal precision at the half-mass boundary selects the lower vote.
    # Bilinear sampling of a constant sigma can differ by a few ulps.
    half = 0.5 * total.unsqueeze(0)
    index = (cumulative < half - 4 * torch.finfo(weights.dtype).eps * total).sum(dim=0)
    index = index.clamp(0, votes.shape[0] - 1)
    median = torch.gather(votes, 0, index.unsqueeze(0))[0]
    return torch.where((total > 1e-6) & torch.isfinite(median), median, fallback)


@torch.no_grad()
def refine_depth(
    depth: Tensor,
    ref_K: Tensor,
    ref_E: Tensor,
    sources: Sequence[Dict[str, Tensor]],
    weights: Optional[Sequence[Tensor]] = None,
    sigma_ref: Optional[Tensor] = None,
    reliability: Optional[Tensor] = None,
    mono: Optional[Tensor] = None,
    cfg: Optional[Dict] = None,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Refine one reference depth map.

    depth [H,W]; sources: list of {"K", "E", "depth" [H,W], "sigma" [H,W]}.
    weights: per-source view weights [H,W] (e.g. visibility), default 1.
    sigma_ref [H,W]: relative depth std of the reference estimate.
    reliability [H,W] in [0,1]; mono [H,W]: monocular depth of the reference.
    Returns refined depth, support (weighted inlier fraction) and energy.
    """
    cfg = {**DEFAULT_REFINE, **(cfg or {})}
    generator = torch.Generator(device=depth.device)
    generator.manual_seed(int(cfg["seed"]))
    depth = depth.clone()
    height, width = depth.shape
    rays = pixel_rays(height, width, ref_K)
    if weights is None:
        weights = [torch.ones_like(depth) for _ in sources]
    if sigma_ref is None:
        sigma_ref = torch.full_like(depth, cfg["floor"])
    if reliability is None:
        reliability = torch.ones_like(depth)
    anchor = depth.clone()
    anchor_tol = (
        cfg["anchor_scale"]
        * sigma_ref.clamp_min(cfg["floor"])
        / reliability.clamp(0.1, 1.0)
    )

    if mono is not None:
        mono_ok = torch.isfinite(mono) & (mono > 0)
        mono_safe = torch.where(mono_ok, mono, torch.ones_like(mono))
        mono_normal = normals_from_depth(mono_safe, ref_K)
        normal = torch.where(
            mono_ok.unsqueeze(0), mono_normal, normals_from_depth(depth, ref_K)
        )
    else:
        mono_ok = mono_safe = mono_normal = None
        normal = normals_from_depth(depth, ref_K)

    infinity = torch.full_like(depth, float("inf"))

    def energy_of(cand_depth: Tensor, cand_normal: Tensor):
        bad = ~torch.isfinite(cand_depth) | (cand_depth <= 0)
        safe = torch.where(bad, torch.ones_like(cand_depth), cand_depth)
        cons, support, planes, ratios, vote_w = score_candidate(
            safe, cand_normal, rays, ref_E, sources, weights, sigma_ref, cfg
        )
        z_anchor = (safe - anchor) / (anchor * anchor_tol)
        energy = cons + cfg["anchor_weight"] * torch.clamp(
            z_anchor**2, max=cfg["anchor_trunc"] ** 2
        )
        return torch.where(bad, infinity, energy), support, planes, ratios, vote_w

    best_energy, best_support, planes, ratios, vote_w = energy_of(depth, normal)
    # Repair mode.  At the scale of a fraction of a bin the energy is dominated by the errors of the
    # source depth maps, so moving a pixel that the source views already confirm trades the network's
    # precision for agreement.  Such pixels keep the network's depth (they still propagate to their
    # neighbours); only the pixels the views disagree with may follow the cross-view consensus.
    frozen = torch.zeros_like(depth, dtype=torch.bool)
    if cfg.get("freeze_support") is not None:
        frozen = best_support >= float(cfg["freeze_support"])
        if cfg.get("freeze_reliability") is not None:
            frozen = frozen & (reliability >= float(cfg["freeze_reliability"]))
    for iteration in range(int(cfg["iters"])):
        candidates: List[Tuple[Tensor, Tensor]] = [
            (median_vote(planes, vote_w, depth), normal),
            (median_vote(ratios, vote_w, depth), normal),
        ]
        step = 1 if iteration % 2 == 0 else 3
        for dy, dx in ((-step, 0), (step, 0), (0, -step), (0, step)):
            n_q = shift2d(normal, dy, dx)
            d_q = shift2d(depth, dy, dx)
            offset = (n_q * shift2d(rays, dy, dx)).sum(0) * d_q
            denom = _safe_denominator((n_q * rays).sum(0))
            candidates.append(
                (torch.where(d_q > 0, offset / denom, torch.zeros_like(depth)), n_q)
            )
            if mono is not None:
                m_q = shift2d(mono_safe, dy, dx, fill=1.0)
                both = mono_ok & (shift2d(mono_ok.to(depth.dtype), dy, dx) > 0) & (d_q > 0)
                candidates.append(
                    (torch.where(both, d_q * mono_safe / m_q, torch.zeros_like(depth)), mono_normal)
                )
        if cfg["random_candidate"]:
            scale = cfg["perturb"] * sigma_ref.clamp_min(cfg["floor"])
            jitter = normal + 0.05 * torch.randn(
                normal.shape, generator=generator, device=depth.device, dtype=depth.dtype
            )
            jitter = jitter / (jitter.norm(dim=0, keepdim=True) + 1e-12)
            noise = torch.randn(
                depth.shape, generator=generator, device=depth.device, dtype=depth.dtype
            )
            candidates.append((depth * (1 + scale * noise), jitter))

        for cand_depth, cand_normal in candidates:
            energy, support, cand_planes, cand_ratios, cand_w = energy_of(cand_depth, cand_normal)
            better = (energy < best_energy) & ~frozen
            depth = torch.where(better, cand_depth, depth)
            normal = torch.where(better.unsqueeze(0), cand_normal, normal)
            best_energy = torch.where(better, energy, best_energy)
            best_support = torch.where(better, support, best_support)
            planes = torch.where(better.unsqueeze(0), cand_planes, planes)
            ratios = torch.where(better.unsqueeze(0), cand_ratios, ratios)
            vote_w = torch.where(better.unsqueeze(0), cand_w, vote_w)
    return depth, best_support, best_energy


def _as_hw(tensor: Tensor) -> Tensor:
    while tensor.dim() > 2:
        if tensor.shape[0] != 1:
            raise ValueError(f"Expected a single map, got shape {tuple(tensor.shape)}")
        tensor = tensor[0]
    return tensor


@torch.no_grad()
def refine_stage_depth_with_consensus(
    *,
    imgs: Tensor,
    proj_matrices: Dict[str, Tensor],
    depths: Tensor,
    pre_output: Dict,
    depth_values: Tensor,
    stage_idx: int,
    cfg: Optional[Dict] = None,
    max_srcs: int = 0,
) -> Tuple[Tensor, Tensor]:
    """Drop-in counterpart of stage_refine.refine_stage_depth_with_planes.

    depths: [1+S,H,W] (reference first).  pre_output may hold
      "vis_list"   : S visibility maps of the reference (view weights),
      "sigmas"     : [1+S,H,W] relative depth std of every view,
      "reliability": [H,W] of the reference,
      "mono"       : [H,W] monocular depth of the reference.
    Missing entries fall back to neutral values, so the function also runs on
    v1 outputs.  Returns refined depth [1,H,W] and support [1,H,W].
    """
    cfg = {**DEFAULT_REFINE, **(cfg or {})}
    stage = proj_matrices[f"stage{stage_idx + 1}"].float()
    views = stage.shape[1]
    src_count = views - 1
    if max_srcs > 0:
        src_count = min(src_count, max_srcs)
    src_count = min(src_count, depths.shape[0] - 1)
    ref_K, ref_E = stage[0, 0, 1, :3, :3], stage[0, 0, 0, :4, :4]
    depth = _as_hw(depths[0]).float()
    floor = float(cfg["floor"])

    sigmas = pre_output.get("sigmas")
    vis_list = pre_output.get("vis_list") or []
    sources, weights = [], []
    for index in range(src_count):
        src_depth = _as_hw(depths[index + 1]).float().to(depth.device)
        sigma = (
            _as_hw(sigmas[index + 1]).float().to(depth.device)
            if sigmas is not None
            else torch.full_like(src_depth, floor)
        )
        sources.append(
            {
                "K": stage[0, index + 1, 1, :3, :3],
                "E": stage[0, index + 1, 0, :4, :4],
                "depth": src_depth,
                "sigma": sigma,
            }
        )
        weights.append(
            _as_hw(vis_list[index]).float().to(depth.device)
            if index < len(vis_list)
            else torch.ones_like(depth)
        )
    sigma_ref = (
        _as_hw(sigmas[0]).float().to(depth.device) if sigmas is not None else None
    )
    reliability = pre_output.get("reliability")
    if reliability is not None:
        reliability = _as_hw(reliability).float().to(depth.device)
    mono = pre_output.get("mono")
    if mono is not None:
        mono = _as_hw(mono).float().to(depth.device)
        if mono.shape != depth.shape:
            mono = F.interpolate(
                mono[None, None], size=depth.shape, mode="bilinear", align_corners=False
            )[0, 0]

    refined, support, _ = refine_depth(
        depth,
        ref_K,
        ref_E,
        sources,
        weights=weights,
        sigma_ref=sigma_ref,
        reliability=reliability,
        mono=mono,
        cfg=cfg,
    )
    low, high = depth_values.min(), depth_values.max()
    refined = refined.clamp(min=float(low), max=float(high))
    return refined.unsqueeze(0), support.unsqueeze(0)
