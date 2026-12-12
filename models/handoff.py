"""Layered surface hand-off between cascade stages.

A cascade hands every finer stage a search window centred on the bilinear interpolation of the coarser
stage's inverse depth.  Across a depth edge that centre falls between the two surfaces, and the true depth
of a fine pixel is then in neither side's window: it floats between the surfaces or is lost.

Here the centre is chosen instead of interpolated.  For every fine pixel p:

proposals  every coarse neighbour q extends its own surface to p,
               c(q -> p) = c_q (1 - g_q . (x_p - x_q)),
           c_q the coarse inverse depth, g_q the slope-limited gradient of the log monocular depth at q:
           the level comes from MVS, the slope from the monocular map, which is never aligned.  The
           extended values are split at their largest gap into a near and a far layer when the gap is wider
           than `kappa` window half-widths and both layers carry enough reliable neighbours (module 2).
test       both layers, and the interpolated centre, are matched in the next stage's features (3 depths
           each, the cost volume's group correlation, averaged over the better half of the source views:
           a view in which p is occluded matches none of them) and the monocular map says which layer p is
           on: exp(-|e| / tau) of the offset e of log m_p from each sender's tangent.
hand-off   the next window, same width, is centred on the chosen layer.  Undecided pixels, pixels where
           the old centre matches clearly better and pixels whose neighbours do not separate keep the
           interpolated centre.

Missing layer: where the neighbours lie on one surface U but there is a monocular depth edge next to p and
the monocular map, brought to the local scale of the neighbourhood, puts p clearly in front of U (or behind
it), a sparse ray search around that monocular depth looks for a surface the coarse stages never saw (a pole
thinner than a coarse pixel), accepted only if it matches clearly better than U.  The local scale is the
weighted median of log c + log m over a coarse window, so the few coarse pixels that sit on the pole in the
monocular map but carry the background's depth (the coarse stage missed it) do not move it.

Test time only.  Switch: MRMVS_HANDOFF = the fine stages to hand off to, e.g. "234"; empty or 0 = off.
Settings: MRMVS_HO_<FIELD> for the fields of HandoffConfig.
"""

import json
import os
import time
from dataclasses import asdict, dataclass, fields
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from models.consensus_fusion import shift2d

EPS = 1e-6


@dataclass
class HandoffConfig:
    stages: Tuple[int, ...] = (1, 2, 3)  # 0-based index of the finer stage
    radius: int = 3             # coarse neighbours within this many fine pixels, per axis
    sigma_dist: float = 3.0     # distance weight of a neighbour, fine pixels
    rel_floor: float = 0.02     # lowest neighbour reliability
    kappa: float = 2.0          # two layers when their gap exceeds kappa window half-widths
    min_share: float = 0.1      # weight share each layer needs (one close coarse pixel on a pole)
    slope_clip: float = 0.3     # |g . d| cap, log depth
    slope: str = "hybrid"       # tangent slope: "mono", "mvs" (slope-limited coarse MVS) or "hybrid"
    slope_max: float = 0.03     # hybrid: the monocular slope where it is below this (log depth per fine
                                # pixel), else the MVS slope (a blurred monocular edge is a steep ramp)
    tau: float = 0.02           # monocular offset scale, log depth
    prior: float = 1.0          # weight of the monocular log-odds against the matching log-odds
    z_min: float = 0.5          # |decision| below this keeps the interpolated centre
    keep_margin: float = 1.0    # keep the interpolated centre if it matches better by this much
    two_edge: int = 0           # 1: two layers only next to a monocular edge (validation: off is better)
    missing: int = 0            # 0 off (validation: the search mostly moved right pixels), 1 front, 2 both
    edge_min: float = 0.05      # monocular edge next to p: some neighbour's tangent misses log m_p by this
    miss_min: float = 0.05      # locally scaled monocular depth this far from U opens a search, log depth
    miss_halfwidths: float = 2.0  # ... and at least this many window half-widths
    scale_radius: int = 2       # coarse window (2r+1)^2 of the local monocular scale
    miss_samples: int = 17
    miss_spread: float = 0.25   # search exp(x_mono + t), |t| <= spread (log depth)
    miss_margin: float = 1.0    # matching gain over the neighbours' surface needed to accept
    min_views: int = 2          # source views that must see a tested point
    chunk: int = 262144         # tested pixels per batch of the sparse matching
    log: str = ""               # json lines: one per stage and forward pass
    debug: int = 0              # keep per-pixel maps on the model (diagnostics)

    @classmethod
    def from_env(cls) -> Optional["HandoffConfig"]:
        spec = os.environ.get("MRMVS_HANDOFF", "").strip().lower()
        if spec in ("", "0", "off", "none"):
            return None
        config = cls(stages=tuple(sorted({int(c) - 1 for c in spec if c in "234"})))
        for item in fields(cls):
            if item.name == "stages":
                continue
            value = os.environ.get("MRMVS_HO_" + item.name.upper())
            if value not in (None, ""):
                setattr(config, item.name, type(getattr(config, item.name))(value))
        return config


def handoff_config_of(model) -> Optional[HandoffConfig]:
    """The model's hand-off settings (read from the environment once; tools may set `_handoff_config`)."""
    if not hasattr(model, "_handoff_config"):
        model._handoff_config = HandoffConfig.from_env()
    return model._handoff_config


# --------------------------------------------------------------------------
# monocular slope and candidates
# --------------------------------------------------------------------------
def minmod_gradients(log_m: Tensor, valid: Tensor) -> Tuple[Tensor, Tensor]:
    """Slope-limited gradient of the log monocular depth [B,H,W] per fine pixel (valid: 0/1 float).

    Of the two one-sided differences the smaller one when they agree in sign, zero at an extremum, the
    available one next to an invalid pixel: a pixel next to a depth edge gets the slope of its own side.
    """
    grads = []
    for dy, dx in ((1, 0), (0, 1)):
        forward = shift2d(log_m, dy, dx) - log_m
        backward = log_m - shift2d(log_m, -dy, -dx)
        v_f = valid * shift2d(valid, dy, dx)
        v_b = valid * shift2d(valid, -dy, -dx)
        agree = (forward * backward > 0).float()
        limited = torch.sign(forward) * torch.minimum(forward.abs(), backward.abs()) * agree
        one_sided = v_f * (1 - v_b) * forward + v_b * (1 - v_f) * backward
        grads.append(v_f * v_b * limited + one_sided)
    return grads[0], grads[1]


def _up(x: Tensor) -> Tensor:
    """[B,h,w] -> [B,2h,2w], nearest: fine pixel (y, x) reads coarse (y // 2, x // 2)."""
    return x.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)


def coarse_slopes(cfg: HandoffConfig, c_coarse: Tensor, grad_y: Tensor, grad_x: Tensor,
                  valid_m: Tensor) -> Tuple[Tensor, Tensor]:
    """Log-depth slope (per fine pixel) of each coarse pixel's tangent, [B,h,w] each.

    mono: the monocular slope at the coarse pixel.  mvs: the slope-limited gradient of the coarse MVS depth
    itself (minmod of the one-sided differences, so at an edge each side keeps its own slope).  hybrid: the
    monocular slope where it is gentle, the MVS slope on steep monocular ramps (blurred edges)."""
    gy_m, gx_m, v_m = grad_y[:, ::2, ::2], grad_x[:, ::2, ::2], valid_m[:, ::2, ::2]
    if cfg.slope == "mono":
        return gy_m, gx_m
    valid_c = (c_coarse > 0).float()
    log_depth = -torch.log(torch.where(valid_c > 0, c_coarse, torch.ones_like(c_coarse)))
    gy_c, gx_c = minmod_gradients(log_depth, valid_c)
    gy_c, gx_c = 0.5 * gy_c, 0.5 * gx_c             # per coarse pixel -> per fine pixel
    if cfg.slope == "mvs":
        return gy_c, gx_c
    gentle = (v_m > 0) & (gy_m.abs() <= cfg.slope_max) & (gx_m.abs() <= cfg.slope_max)
    return torch.where(gentle, gy_m, gy_c), torch.where(gentle, gx_m, gx_c)


def neighbour_candidates(cfg: HandoffConfig, c_coarse: Tensor, w_coarse: Tensor, log_m: Tensor,
                         valid_m: Tensor, grad_y: Tensor, grad_x: Tensor) -> Tuple[Tensor, ...]:
    """Every coarse neighbour's surface extended to every fine pixel.

    c_coarse, w_coarse [B,h,w]: inverse depth (0 where invalid) and weight.  log_m, valid_m, grad_* [B,H,W]
    on the fine grid, H = 2h, W = 2w; coarse pixel (i, j) sits on fine pixel (2i, 2j), the pixel-index
    convention of the cameras.  Returns, each [B,N,H,W]: log inverse depth X, weight Wt (geometry x
    reliability), geometric weight Wd and the monocular offset E = log m_p - (log m_q + g_q . d) of p from
    the neighbour's monocular tangent (negative: p is in front of the neighbour's surface).
    """
    _, height, width = log_m.shape
    device = log_m.device
    lq, gyq, gxq, vq = (t[:, ::2, ::2] for t in (log_m, grad_y, grad_x, valid_m))
    syq, sxq = coarse_slopes(cfg, c_coarse, grad_y, grad_x, valid_m)
    parity_y = (torch.arange(height, device=device) % 2).float().view(1, height, 1)
    parity_x = (torch.arange(width, device=device) % 2).float().view(1, 1, width)
    xs, ws, wds, es = [], [], [], []
    for oy in (-1, 0, 1, 2):
        dy = parity_y - 2 * oy
        for ox in (-1, 0, 1, 2):
            dx = parity_x - 2 * ox
            inside = ((dy.abs() <= cfg.radius) & (dx.abs() <= cfg.radius)).float()
            c_n = _up(shift2d(c_coarse, oy, ox))
            w_n = _up(shift2d(w_coarse, oy, ox))
            l_n = _up(shift2d(lq, oy, ox))
            gy_n = _up(shift2d(gyq, oy, ox))
            gx_n = _up(shift2d(gxq, oy, ox))
            v_n = _up(shift2d(vq, oy, ox))
            sy_n = _up(shift2d(syq, oy, ox))
            sx_n = _up(shift2d(sxq, oy, ox))
            slope = (sy_n * dy + sx_n * dx).clamp(-cfg.slope_clip, cfg.slope_clip)
            mono_slope = (gy_n * dy + gx_n * dx).clamp(-cfg.slope_clip, cfg.slope_clip)
            geometric = (
                inside
                * torch.exp(-(dy * dy + dx * dx) / (2.0 * cfg.sigma_dist ** 2))
                * v_n * valid_m * (c_n > 0).float()
            )
            xs.append(torch.log((c_n * (1.0 - slope)).clamp_min(EPS)))
            wds.append(geometric)
            ws.append(geometric * w_n)
            es.append((log_m - l_n - mono_slope) * valid_m * v_n)
    return torch.stack(xs, 1), torch.stack(ws, 1), torch.stack(wds, 1), torch.stack(es, 1)


def split_layers(cfg: HandoffConfig, X: Tensor, Wt: Tensor, Wd: Tensor, A: Tensor,
                 half_rel: Tensor) -> Dict[str, Tensor]:
    """Near and far layer of the extended candidates ([B,N,H,W] each; A = monocular membership).

    The split is the largest gap in log inverse depth if it exceeds kappa window half-widths (half_rel,
    relative) and both sides carry min_share of the weight.  Layer values are weighted medians, membership
    and reliability weighted means.  Returns [B,H,W] maps.
    """
    valid = Wt > 0
    key = torch.where(valid, X, torch.full_like(X, float("inf")))
    xs, order = key.sort(dim=1)
    ws = Wt.gather(1, order)
    wd = Wd.gather(1, order)
    a = A.gather(1, order)
    finite = torch.isfinite(xs)
    xs = torch.where(finite, xs, torch.zeros_like(xs))
    cw = ws.cumsum(1)
    cwd = wd.cumsum(1)
    cwa = (ws * a).cumsum(1)
    total, total_d, total_a = cw[:, -1:], cwd[:, -1:], cwa[:, -1:]
    gap = torch.where(finite[:, 1:], xs[:, 1:] - xs[:, :-1], torch.zeros_like(xs[:, 1:]))
    low = cw[:, :-1]
    ok = (
        finite[:, 1:]
        & (gap > cfg.kappa * half_rel.unsqueeze(1))
        & (low >= cfg.min_share * total)
        & (total - low >= cfg.min_share * total)
    )
    best = torch.where(ok, gap, torch.full_like(gap, -1.0)).argmax(dim=1, keepdim=True)
    w_far = low.gather(1, best)
    w_near = total - w_far
    i_far = (cw >= 0.5 * w_far).float().argmax(dim=1, keepdim=True)
    i_near = (cw >= w_far + 0.5 * w_near).float().argmax(dim=1, keepdim=True)
    a_far = cwa[:, :-1].gather(1, best)
    d_far = cwd[:, :-1].gather(1, best)
    return {
        "two": ok.any(dim=1),
        "near": xs.gather(1, i_near).squeeze(1).exp(),
        "far": xs.gather(1, i_far).squeeze(1).exp(),
        "a_near": ((total_a - a_far) / w_near.clamp_min(EPS)).squeeze(1),
        "a_far": (a_far / w_far.clamp_min(EPS)).squeeze(1),
        "r_near": (w_near / (total_d - d_far).clamp_min(EPS)).squeeze(1),
        "r_far": (w_far / d_far.clamp_min(EPS)).squeeze(1),
        "single": ((ws * xs).sum(1) / total.squeeze(1).clamp_min(EPS)).exp(),
        "total": total.squeeze(1),
    }


def local_scale(radius: int, c_coarse: Tensor, w_coarse: Tensor, log_mq: Tensor, valid_mq: Tensor) -> Tensor:
    """Weighted median of k = log c + log m over a (2r+1)^2 coarse window [B,h,w]: the scale that brings the
    monocular map to the MVS depth locally (k is constant on a surface where both are right)."""
    batch, h, w = c_coarse.shape
    ok = (c_coarse > 0) & (valid_mq > 0)
    k = torch.where(ok, torch.log(c_coarse.clamp_min(EPS)) + log_mq, torch.zeros_like(c_coarse))
    weight = torch.where(ok, w_coarse, torch.zeros_like(w_coarse))
    size = 2 * radius + 1
    ks = F.unfold(k.unsqueeze(1), size, padding=radius)            # [B,size^2,h*w]
    ws = F.unfold(weight.unsqueeze(1), size, padding=radius)
    ks = torch.where(ws > 0, ks, torch.full_like(ks, float("inf")))
    ks, order = ks.sort(dim=1)
    ws = ws.gather(1, order)
    cw = ws.cumsum(1)
    total = cw[:, -1:]
    index = (cw >= 0.5 * total).float().argmax(dim=1, keepdim=True)
    median = torch.where(total > 0, ks.gather(1, index), torch.full_like(total, float("nan")))
    return median.view(batch, h, w)


# --------------------------------------------------------------------------
# sparse matching in the next stage's features
# --------------------------------------------------------------------------
def _composed(cams: Tensor) -> Tensor:
    """[V,2,4,4] (extrinsic, intrinsic) -> [V,4,4] with K E in the top rows, as the cost volume builds it."""
    proj = cams[:, 0].clone()
    proj[:, :3, :4] = torch.matmul(cams[:, 1, :3, :3], cams[:, 0, :3, :4])
    return proj


def sparse_similarity(features: Tensor, cams: Tensor, ys: Tensor, xs: Tensor, inv_depth: Tensor,
                      groups: int) -> Tuple[Tensor, Tensor]:
    """The cost volume's group correlation (summed over groups) of reference pixels (ys, xs) at inverse
    depths inv_depth [N,K] against every source view.  features [V,C,H,W] (view 0 = reference),
    cams [V,2,4,4].  Returns similarity [V-1,N,K] and validity [V-1,N,K] (in front, inside the image)."""
    views, channels, height, width = features.shape
    proj = _composed(cams.float())
    ref_inverse = torch.inverse(proj[0])
    ref = features[0][:, ys, xs].float()
    depth = 1.0 / inv_depth.clamp_min(EPS)
    pix = torch.stack((xs.float(), ys.float(), torch.ones_like(depth[:, 0])))
    scale = groups / channels
    sims, valids = [], []
    for view in range(1, views):
        relative = torch.matmul(proj[view], ref_inverse)
        points = (relative[:3, :3] @ pix).unsqueeze(2) * depth.unsqueeze(0) + relative[:3, 3].view(3, 1, 1)
        z = points[2]
        gx = points[0] / (z + 1e-6) / ((width - 1) / 2) - 1
        gy = points[1] / (z + 1e-6) / ((height - 1) / 2) - 1
        warped = F.grid_sample(
            features[view:view + 1].float(),
            torch.stack((gx, gy), dim=-1).unsqueeze(0),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )[0]
        sims.append((warped * ref.unsqueeze(2)).sum(0) * scale)
        valids.append((z > 0) & (gx.abs() <= 1) & (gy.abs() <= 1))
    return torch.stack(sims), torch.stack(valids)


def pooled_score(sim: Tensor, valid: Tensor) -> Tuple[Tensor, Tensor]:
    """[V,N,K] -> [N,K]: mean over the better half of the views that see all K samples, ranked by each
    view's best similarity over the samples (a view in which the point is occluded matches none well).
    Also returns the number of such views [N]."""
    seen = valid.all(dim=2)
    best = torch.where(seen, sim.amax(dim=2), torch.full_like(sim[..., 0], -1e30))
    count = seen.sum(0)
    keep_n = ((count + 1) // 2).clamp_min(1)
    ranked, _ = best.sort(dim=0, descending=True)
    threshold = ranked.gather(0, (keep_n - 1).unsqueeze(0))
    keep = (seen & (best >= threshold)).float().unsqueeze(2)
    return (sim * keep).sum(0) / keep.sum(0).clamp_min(1.0), count


# --------------------------------------------------------------------------
# the hand-off
# --------------------------------------------------------------------------
@torch.no_grad()
def handoff(cfg: HandoffConfig, depth_samples: Tensor, previous: Dict[str, Tensor], mono_fine: Tensor,
            features: Tensor, cameras: Tensor, depth_range: Tensor, groups: int):
    """depth_samples [B,D,H,W]: the interpolated hypotheses of the finer stage (uniform in inverse depth).
    previous: the coarser stage's outputs.  mono_fine [B,1,H,W]; features [B,V,C,H,W] and cameras
    [B,V,2,4,4] of the finer stage; depth_range [B,M] the scene's hypotheses (only its ends are used).
    Returns the re-centred hypotheses, statistics and per-pixel maps."""
    batch, count, height, width = depth_samples.shape
    coarse = previous["depth"].float()
    if coarse.ndim == 4:
        coarse = coarse[:, 0]
    if coarse.shape[-2] * 2 != height or coarse.shape[-1] * 2 != width:
        return depth_samples, {"skipped": 1}, {}
    inv = 1.0 / depth_samples.float().clamp_min(EPS)
    c_old = 0.5 * (inv[:, 0] + inv[:, -1])
    half = 0.5 * (inv[:, -1] - inv[:, 0]).abs()
    step = 2.0 * half / max(count - 1, 1)
    half_rel = half / c_old.clamp_min(EPS)

    valid_q = torch.isfinite(coarse) & (coarse > 0)
    c_coarse = torch.where(valid_q, 1.0 / coarse.clamp_min(EPS), torch.zeros_like(coarse))
    rel = previous.get("reliability")
    if rel is None:
        rel = previous["photometric_confidence"]
    rel = rel.float()
    if rel.ndim == 4:
        rel = rel[:, 0]
    w_coarse = rel.clamp(0.0, 1.0).clamp_min(cfg.rel_floor) * valid_q.float()

    mono = mono_fine.float()
    if mono.ndim == 4:
        mono = mono[:, 0]
    valid_m = (torch.isfinite(mono) & (mono > 0)).float()
    log_m = torch.log(torch.where(valid_m > 0, mono, torch.ones_like(mono)))
    grad_y, grad_x = minmod_gradients(log_m, valid_m)

    X, Wt, Wd, E = neighbour_candidates(cfg, c_coarse, w_coarse, log_m, valid_m, grad_y, grad_x)
    layers = split_layers(cfg, X, Wt, Wd, torch.exp(-E.abs() / cfg.tau), half_rel)
    valid = Wt > 0
    n_valid = valid.sum(1)
    edge = torch.where(valid, E.abs(), torch.zeros_like(E)).amax(1) > cfg.edge_min
    del X, Wt, Wd, E, valid

    have_mono = valid_m > 0
    two = layers["two"] & have_mono & (edge if cfg.two_edge else torch.ones_like(edge))
    k_hat = _up(local_scale(cfg.scale_radius, c_coarse, w_coarse, log_m[:, ::2, ::2], valid_m[:, ::2, ::2]))
    x_mono = k_hat - log_m                                   # log inverse depth, locally scaled monocular map
    offset = x_mono - torch.log(layers["single"].clamp_min(EPS))   # > 0: p in front of U
    threshold = torch.clamp(cfg.miss_halfwidths * half_rel, min=cfg.miss_min)
    single = (~layers["two"]) & (n_valid >= 3) & have_mono & edge & torch.isfinite(x_mono)
    near = single & (offset > threshold) if cfg.missing >= 1 else torch.zeros_like(single)
    far = single & (offset < -threshold) if cfg.missing >= 2 else torch.zeros_like(single)

    c_new = c_old.clone()
    code = torch.zeros(c_old.shape, dtype=torch.int8, device=c_old.device)
    zmap = torch.zeros_like(c_old) if cfg.debug else None
    mmap = torch.zeros_like(c_old) if cfg.debug else None
    pmap = torch.zeros_like(c_old) if cfg.debug else None
    offsets = torch.tensor([-1.0, 0.0, 1.0], device=c_old.device)
    spread = torch.linspace(-cfg.miss_spread, cfg.miss_spread, cfg.miss_samples, device=c_old.device)
    spread_step = 2.0 * cfg.miss_spread / max(cfg.miss_samples - 1, 1)
    fine_spread = torch.linspace(-1.0, 1.0, 9, device=c_old.device) * spread_step

    for b in range(batch):
        feats, cams = features[b], cameras[b]
        # two layers: near or far
        for chunk in two[b].nonzero(as_tuple=False).split(cfg.chunk):
            if chunk.shape[0] == 0:
                continue
            ys, xs = chunk[:, 0], chunk[:, 1]
            c_near, c_far, c0 = layers["near"][b, ys, xs], layers["far"][b, ys, xs], c_old[b, ys, xs]
            around = step[b, ys, xs].unsqueeze(1) * offsets
            samples = torch.cat((c_near.unsqueeze(1) + around, c_far.unsqueeze(1) + around,
                                 c0.unsqueeze(1) + around), dim=1)
            sim, ok = sparse_similarity(feats, cams, ys, xs, samples, groups)
            score, seen = pooled_score(sim, ok)
            l_near = torch.logsumexp(score[:, 0:3], dim=1)
            l_far = torch.logsumexp(score[:, 3:6], dim=1)
            l_old = torch.logsumexp(score[:, 6:9], dim=1)
            prior = torch.log((layers["a_near"][b, ys, xs] + 0.05) / (layers["a_far"][b, ys, xs] + 0.05))
            z = (l_near - l_far) + cfg.prior * prior
            pick_near = z > cfg.z_min
            chosen = torch.where(pick_near, c_near, c_far)
            l_chosen = torch.where(pick_near, l_near, l_far)
            decided = (pick_near | (z < -cfg.z_min)) & (seen >= cfg.min_views)
            moved = decided & (l_chosen > l_old - cfg.keep_margin)
            label = torch.full_like(ys, 3)
            label[decided] = 6
            label[moved & pick_near] = 1
            label[moved & ~pick_near] = 2
            code[b, ys, xs] = label.to(torch.int8)
            c_new[b, ys[moved], xs[moved]] = chosen[moved]
            if zmap is not None:
                zmap[b, ys, xs] = z
                mmap[b, ys, xs] = l_near - l_far
                pmap[b, ys, xs] = prior
        # missing layers: in front of (4) or behind (5) the neighbours' common surface
        for mask, label in ((near[b], 4), (far[b], 5)):
            for chunk in mask.nonzero(as_tuple=False).split(cfg.chunk):
                if chunk.shape[0] == 0:
                    continue
                ys, xs = chunk[:, 0], chunk[:, 1]
                c_u, x_m = layers["single"][b, ys, xs], x_mono[b, ys, xs]
                samples = torch.cat((c_u.unsqueeze(1), torch.exp(x_m.unsqueeze(1) + spread.unsqueeze(0))), 1)
                sim, ok = sparse_similarity(feats, cams, ys, xs, samples, groups)
                score, seen = pooled_score(sim, ok)
                best = score[:, 1:].argmax(dim=1) + 1
                gain = score.gather(1, best.unsqueeze(1)).squeeze(1) - score[:, 0]
                accept = (gain > cfg.miss_margin) & (best >= 2) & (best <= cfg.miss_samples - 1) & (seen >= cfg.min_views)
                tag = torch.full_like(ys, label)
                tag[accept] = label + 4
                code[b, ys, xs] = tag.to(torch.int8)
                if mmap is not None:
                    mmap[b, ys, xs] = gain
                if not bool(accept.any()):
                    continue
                ys, xs, x_m = ys[accept], xs[accept], x_m[accept]
                around = (x_m + spread[best[accept] - 1]).unsqueeze(1) + fine_spread.unsqueeze(0)
                samples = torch.exp(around)
                sim, ok = sparse_similarity(feats, cams, ys, xs, samples, groups)
                score, _ = pooled_score(sim, ok)
                c_new[b, ys, xs] = samples.gather(1, score.argmax(dim=1, keepdim=True)).squeeze(1)

    moved = (code == 1) | (code == 2) | (code == 8) | (code == 9)
    inv_far = (1.0 / depth_range.float().amax(dim=1)).view(-1, 1, 1)
    inv_near = (1.0 / depth_range.float().amin(dim=1)).view(-1, 1, 1)
    target = torch.minimum(torch.maximum(c_new, inv_far), inv_near)
    target = torch.maximum(target, 1.05 * half)
    shift = torch.where(moved, target - c_old, torch.zeros_like(c_old))
    out = 1.0 / (inv + shift.unsqueeze(1)).clamp_min(EPS)

    pixels = float(c_old.numel())
    stats = {
        "pixels": int(pixels),
        "two": float(two.sum()) / pixels,
        "near": float((code == 1).sum()) / pixels,
        "far": float((code == 2).sum()) / pixels,
        "undecided": float((code == 3).sum()) / pixels,
        "kept": float((code == 6).sum()) / pixels,
        "miss_front": float(((code == 4) | (code == 8)).sum()) / pixels,
        "miss_behind": float(((code == 5) | (code == 9)).sum()) / pixels,
        "found_front": float((code == 8).sum()) / pixels,
        "found_behind": float((code == 9).sum()) / pixels,
        "moved_halfwidths": float((shift.abs() / half.clamp_min(EPS))[moved].mean()) if bool(moved.any()) else 0.0,
    }
    maps = {}
    if cfg.debug:
        maps = {"code": code.cpu(), "c_old": c_old.cpu(), "c_new": torch.where(moved, target, c_old).cpu(),
                "half": half.cpu(), "z": zmap.cpu(), "match": mmap.cpu(), "prior": pmap.cpu(),
                "near": layers["near"].cpu(), "far": layers["far"].cpu()}
    return out, stats, maps


def apply_handoff(model, cfg: HandoffConfig, stage_index: int, depth_samples: Tensor, previous, mono_fine,
                  features: Tensor, cameras: Tensor, depth_range: Tensor) -> Tensor:
    """Called by the network before the finer stage builds its cost volume (test time)."""
    if mono_fine is None or "depth" not in previous:
        return depth_samples
    started = time.time()
    groups = model.fusions[stage_index].args["base_ch"]
    if isinstance(groups, (list, tuple)):
        groups = groups[stage_index]
    with torch.autocast("cuda", enabled=False):
        out, stats, maps = handoff(cfg, depth_samples, previous, mono_fine, features, cameras,
                                   depth_range, int(groups))
    if cfg.log:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        stats.update(stage=stage_index + 1, ms=round(1000.0 * (time.time() - started), 1))
        with open(cfg.log, "a") as handle:
            handle.write(json.dumps(stats) + "\n")
    if cfg.debug:
        model._handoff_debug = getattr(model, "_handoff_debug", {})
        model._handoff_debug[stage_index + 1] = dict(maps, stats=stats)
    return out.to(depth_samples.dtype)


def describe(cfg: Optional[HandoffConfig]) -> str:
    return "off" if cfg is None else json.dumps(asdict(cfg))
