"""Structure-consensus prior (MR-MVS v2, module 1).

v1 aligned the monocular depth to the MVS depth with one global transform and
added a Gaussian bump at the aligned depth.  That uses the part of a monocular
prediction that is least reliable (its absolute level) and ignores the part
that is most reliable (its local shape).

Here the monocular depth is never turned into an absolute depth.  It only
defines how a depth belief moves from one pixel to another: if p and q lie on
the same smooth surface, d(p) / d(q) = m(p) / m(q), whatever the scale of m.
Each pixel therefore receives *votes*: the depth distributions of its
neighbours, transported along the monocular surface (`cdf_transport`) and
weighted by how reliable the sender is and by a same-surface affinity
(`trapezoid_affinity`).  The votes form a distribution over the pixel's own
hypotheses:

* concentrated and in agreement with the MVS belief -> nothing to do,
* concentrated and in conflict with it               -> a correction, if the
                                                         evidence says MVS is
                                                         unreliable here,
* spread or bimodal                                  -> the cost volume keeps
                                                         deciding.

The fused logits are

    keep * L_mvs + beta * max|L_mvs| * normalised_log(votes),

where `keep` tempers the multi-view evidence where it is unreliable and `beta`
sets the strength of the prior; both come from a small gate network.  Pixels
whose belief ends up backed by a strong consensus become senders in the next
round, so a correction travels from the rim of a specular region inwards.

A global, scale-only alignment is kept as one extra low-weight voter (v1 is
the special case "no neighbours, only this voter").

Every function mirrors tests/np_reference.py.
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from models.evidence import distribution_stats, view_peak_stats

EPS = 1e-6


# --------------------------------------------------------------------------
# geometry of the hypothesis grid
# --------------------------------------------------------------------------
def hyp_coords(depth_values: Tensor, spacing: str = "inverse") -> Tuple[Tensor, Tensor]:
    """c0, dc [B,1,H,W] with coordinate(bin k) = c0 + k * dc (c = 1/d or d)."""
    coord = 1.0 / depth_values if spacing == "inverse" else depth_values
    bins = coord.shape[1]
    c0 = coord[:, :1]
    dc = (coord[:, -1:] - coord[:, :1]) / max(bins - 1, 1)
    dc = torch.where(dc.abs() < 1e-12, torch.full_like(dc, 1e-12), dc)
    return c0, dc


def shift2d(x: Tensor, dy: int, dx: int, fill: float = 0.0) -> Tensor:
    """out[..., i, j] = x[..., i + dy, j + dx]; `fill` outside the image."""
    height, width = x.shape[-2:]
    out = x.new_full(x.shape, fill)
    if abs(dy) >= height or abs(dx) >= width:
        return out
    ys = slice(max(0, -dy), min(height, height - dy))
    xs = slice(max(0, -dx), min(width, width - dx))
    yq = slice(max(0, dy), min(height, height + dy))
    xq = slice(max(0, dx), min(width, width + dx))
    out[..., ys, xs] = x[..., yq, xq]
    return out


def interp_edges(cdf: Tensor, edge: Tensor) -> Tensor:
    """Linear interpolation of a CDF sampled at bin edges 0..D."""
    last = cdf.shape[1] - 1
    edge = edge.clamp(0.0, float(last))
    floor = edge.floor().clamp(0, last - 1)
    frac = edge - floor
    index = floor.long()
    low = cdf.gather(1, index)
    high = cdf.gather(1, index + 1)
    return low * (1.0 - frac) + high * frac


def cdf_transport(cdf_q: Tensor, a: Tensor, b: Tensor) -> Tensor:
    """Mass-conserving transport of a neighbour's belief into this pixel's bins.

    cdf_q: [B,D+1,H,W] neighbour CDF at bin edges, already shifted onto the
    receiver grid.  Receiver bin k corresponds to the neighbour index a + b*k
    (a, b: [B,1,H,W]).  Returns [B,D,H,W].
    """
    bins = cdf_q.shape[1] - 1
    k = torch.arange(bins, dtype=a.dtype, device=a.device).view(1, bins, 1, 1)
    low = a + b * (k - 0.5) + 0.5
    high = a + b * (k + 0.5) + 0.5
    low, high = torch.minimum(low, high), torch.maximum(low, high)
    return interp_edges(cdf_q, high) - interp_edges(cdf_q, low)


# --------------------------------------------------------------------------
# monocular structure
# --------------------------------------------------------------------------
def log_gradients(log_mono: Tensor, valid: Tensor) -> Tuple[Tensor, Tensor]:
    """Central differences of log mono depth (one-sided next to invalid pixels)."""
    grads = []
    for dy, dx in ((1, 0), (0, 1)):
        plus = shift2d(log_mono, dy, dx)
        minus = shift2d(log_mono, -dy, -dx)
        v_plus = shift2d(valid, dy, dx)
        v_minus = shift2d(valid, -dy, -dx)
        both = v_plus * v_minus
        grad = both * 0.5 * (plus - minus)
        grad = grad + (1 - both) * v_plus * (plus - log_mono)
        grad = grad + (1 - both) * (1 - v_plus) * v_minus * (log_mono - minus)
        grads.append(grad * valid)
    return grads[0], grads[1]


def trapezoid_affinity(
    log_mono: Tensor,
    grad_y: Tensor,
    grad_x: Tensor,
    valid: Tensor,
    dy: int,
    dx: int,
    tau,
) -> Tensor:
    """Same-surface affinity between p and q = p + (dy, dx).

    On a smooth surface log m(q) - log m(p) equals the trapezoid-rule integral
    of the gradient up to third order, slanted or curved; a depth edge between
    the two pixels shows up as a mismatch of the size of the jump.
    """
    log_q = shift2d(log_mono, dy, dx)
    pred = 0.5 * (
        (grad_y + shift2d(grad_y, dy, dx)) * dy
        + (grad_x + shift2d(grad_x, dy, dx)) * dx
    )
    mismatch = (log_q - log_mono - pred).abs()
    return torch.exp(-mismatch / tau) * valid * shift2d(valid, dy, dx)


def ring_offsets(radius: int) -> List[Tuple[int, int]]:
    r = int(radius)
    return [(-r, -r), (-r, 0), (-r, r), (0, -r), (0, r), (r, -r), (r, 0), (r, r)]


def consensus_votes(
    belief: Tensor,
    c0: Tensor,
    dc: Tensor,
    mono: Tensor,
    valid: Tensor,
    sender_weight: Tensor,
    offsets: Sequence[Tuple[int, int]],
    tau,
    spacing: str = "inverse",
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """One round of monocular-structure belief transport.

    belief [B,D,H,W]; mono, valid, sender_weight [B,1,H,W] (valid is float).
    Returns un-normalised votes [B,D,H,W], vote mass [B,1,H,W] and the first
    two weighted moments of the transported peak coordinate.

    The transported volumes carry no gradient; the weights (affinity, hence
    `tau`) do.
    """
    batch, bins, height, width = belief.shape
    zeros = belief.new_zeros(batch, 1, height, width)
    with torch.no_grad():
        detached = belief.detach()
        cdf = torch.cat((zeros, detached.cumsum(dim=1)), dim=1)
        peak_coord = c0 + detached.argmax(dim=1, keepdim=True).to(c0.dtype) * dc
    safe_mono = torch.where(valid > 0, mono, torch.ones_like(mono))
    log_mono = safe_mono.log()
    grad_y, grad_x = log_gradients(log_mono, valid)

    votes = torch.zeros_like(belief)
    mass = zeros.clone()
    moment1 = zeros.clone()
    moment2 = zeros.clone()
    for dy, dx in offsets:
        affinity = trapezoid_affinity(log_mono, grad_y, grad_x, valid, dy, dx, tau)
        weight = affinity * shift2d(sender_weight, dy, dx)
        with torch.no_grad():
            ratio = safe_mono / shift2d(safe_mono, dy, dx, fill=1.0)
            c0_q = shift2d(c0, dy, dx)
            dc_q = shift2d(dc, dy, dx, fill=1.0)
            peak_q = shift2d(peak_coord, dy, dx)
            if spacing == "inverse":
                a = (c0 * ratio - c0_q) / dc_q
                b = dc * ratio / dc_q
                moved = peak_q / ratio
            else:
                a = (c0 / ratio - c0_q) / dc_q
                b = dc / (ratio * dc_q)
                moved = peak_q * ratio
            transported = cdf_transport(shift2d(cdf, dy, dx), a, b)
        votes = votes + weight * transported
        mass = mass + weight
        moment1 = moment1 + weight * moved
        moment2 = moment2 + weight * moved**2
    return votes, mass, moment1, moment2


# --------------------------------------------------------------------------
# global voter (what v1 did, made robust and demoted to one vote)
# --------------------------------------------------------------------------
def weighted_median(values: Tensor, weights: Tensor) -> Tensor:
    order = torch.argsort(values)
    values, weights = values[order], weights[order]
    cumulative = torch.cumsum(weights, dim=0)
    index = torch.searchsorted(cumulative, 0.5 * cumulative[-1:])
    return values[index.clamp(max=values.numel() - 1)].squeeze(0)


@torch.no_grad()
def global_anchor(
    mono: Tensor,
    valid: Tensor,
    mvs_depth: Tensor,
    weight: Tensor,
    c0: Tensor,
    dc: Tensor,
    bins: int,
    spacing: str = "inverse",
    min_points: int = 16,
) -> Tuple[Tensor, Tensor]:
    """Scale-only robust alignment of the monocular depth, as a distribution.

    The scale is the weighted median of log(d_mvs / m); the width of the
    Gaussian is the weighted MAD of the residual, so a poor global fit turns
    into a vague vote instead of a confident wrong one.  Returns anchor
    [B,D,H,W] (mass < 1 where the aligned depth leaves the range) and ok [B].
    """
    batch = mono.shape[0]
    anchor = mono.new_zeros((batch, bins) + tuple(mono.shape[-2:]))
    ok = torch.zeros(batch, dtype=torch.bool, device=mono.device)
    k = torch.arange(bins, dtype=mono.dtype, device=mono.device).view(bins, 1, 1)
    for index in range(batch):
        select = (
            (valid[index, 0] > 0)
            & (weight[index, 0] > 1e-3)
            & (mvs_depth[index, 0] > 0)
        )
        if int(select.sum()) < min_points:
            continue
        residual = torch.log(mvs_depth[index, 0][select]) - torch.log(mono[index, 0][select])
        w = weight[index, 0][select]
        shift = weighted_median(residual, w)
        spread = 1.4826 * weighted_median((residual - shift).abs(), w)
        aligned = torch.where(
            valid[index, 0] > 0, mono[index, 0], torch.ones_like(mono[index, 0])
        ) * torch.exp(shift)
        coord = 1.0 / aligned if spacing == "inverse" else aligned
        center = (coord - c0[index, 0]) / dc[index, 0]
        sigma = (spread * (coord / dc[index, 0]).abs()).clamp(0.5, bins / 2.0)
        gauss = torch.exp(-((k - center.unsqueeze(0)) ** 2) / (2.0 * sigma.unsqueeze(0) ** 2))
        gauss = gauss / (sigma.unsqueeze(0) * math.sqrt(2.0 * math.pi))
        anchor[index] = gauss * valid[index]
        ok[index] = True
    return anchor, ok


def blur_bins(volume: Tensor, sigma: Tensor, taps: int = 3) -> Tensor:
    """Per-pixel Gaussian blur along the depth axis (sigma [B,1,H,W] in bins)."""
    bins = volume.shape[1]
    padded = F.pad(volume, (0, 0, 0, 0, taps, taps))
    out = torch.zeros_like(volume)
    norm = torch.zeros_like(sigma)
    for offset in range(-taps, taps + 1):
        weight = torch.exp(-(offset**2) / (2.0 * sigma**2))
        out = out + weight * padded[:, taps + offset : taps + offset + bins]
        norm = norm + weight
    return out / norm


def bhattacharyya(p: Tensor, q: Tensor) -> Tensor:
    q_norm = q / (q.sum(dim=1, keepdim=True) + EPS)
    return torch.sqrt((p * q_norm).clamp_min(0.0)).sum(dim=1, keepdim=True)


def normalized_log_votes(votes: Tensor, floor: float = 1e-3) -> Tensor:
    return (torch.log(votes + floor) - math.log(floor)) / (-math.log(floor))


# --------------------------------------------------------------------------
# module
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ConsensusConfig:
    radii: Tuple[int, ...] = (4, 2, 1)
    probe_radius: int = 8
    spacing: str = "inverse"
    beta_max: float = 2.0
    init_beta_bias: float = -4.0
    init_temper_bias: float = -6.0
    init_tau: float = 0.02
    init_hop_noise: float = 0.005
    init_anchor_weight: float = 0.1
    vote_floor: float = 1e-3
    hidden_channels: int = 32
    escape: bool = True
    escape_in_range: float = 0.5
    escape_saturation: float = 0.5
    escape_spread_bins: float = 1.5
    escape_reliability: float = 0.5

    def __post_init__(self) -> None:
        if self.spacing not in ("inverse", "linear"):
            raise ValueError(f"spacing must be 'inverse' or 'linear', got {self.spacing}")
        if not self.radii or any(int(r) < 1 for r in self.radii):
            raise ValueError("radii must be a non-empty tuple of positive integers")
        if self.beta_max <= 0:
            raise ValueError("beta_max must be positive")


@dataclass
class ConsensusOutput:
    logits: Tensor
    probabilities: Tensor
    beta: Tensor
    keep: Tensor
    beta_logit: Optional[Tensor]
    temper_logit: Optional[Tensor]
    votes: Tensor
    saturation: Tensor
    in_range: Tensor
    structure: Tensor
    trust: Tensor
    mono_valid: Tensor
    escape_mask: Tensor
    escape_depth: Tensor
    extras: Dict[str, Tensor] = field(default_factory=dict)


def _inverse_softplus(value: float) -> float:
    return math.log(math.expm1(value))


class GateNet(nn.Module):
    """beta in [0, beta_max] (strength of the prior), keep in [0, 1] (how much
    of the multi-view logits survives).  Both start at "leave MVS alone"."""

    FEATURES = 12

    def __init__(self, config: ConsensusConfig) -> None:
        super().__init__()
        hidden = config.hidden_channels
        self.beta_max = config.beta_max
        self.body = nn.Sequential(
            nn.Conv2d(self.FEATURES, hidden, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.head_beta = nn.Conv2d(hidden, 1, 1)
        self.head_temper = nn.Conv2d(hidden, 1, 1)
        # zero weights: an untrained gate is exactly the two biases below
        nn.init.zeros_(self.head_beta.weight)
        nn.init.zeros_(self.head_temper.weight)
        nn.init.constant_(self.head_beta.bias, config.init_beta_bias)
        nn.init.constant_(self.head_temper.bias, config.init_temper_bias)

    def forward(self, features: Tensor) -> Tuple[Tensor, Tensor]:
        dtype = next(self.parameters()).dtype
        hidden = self.body(features.to(dtype))
        return self.head_beta(hidden).float(), self.head_temper(hidden).float()


class ConsensusFusion(nn.Module):
    def __init__(self, config: Optional[ConsensusConfig] = None) -> None:
        super().__init__()
        self.config = config or ConsensusConfig()
        self.gate = GateNet(self.config)
        self.raw_tau = nn.Parameter(torch.tensor(_inverse_softplus(self.config.init_tau)))
        self.raw_hop_noise = nn.Parameter(
            torch.tensor(_inverse_softplus(self.config.init_hop_noise))
        )
        self.raw_anchor_weight = nn.Parameter(
            torch.tensor(_inverse_softplus(self.config.init_anchor_weight))
        )

    @property
    def tau(self) -> Tensor:
        return F.softplus(self.raw_tau.float()) + 1e-4

    @property
    def hop_noise(self) -> Tensor:
        return F.softplus(self.raw_hop_noise.float())

    @property
    def anchor_weight(self) -> Tensor:
        return F.softplus(self.raw_anchor_weight.float())

    def forward(
        self,
        mvs_logits: Tensor,
        mono_depth: Tensor,
        depth_values: Tensor,
        reliability: Optional[Tensor] = None,
        evidence: Optional[Dict[str, Tensor]] = None,
        gate_override: Optional[Tuple[object, object]] = None,
    ) -> ConsensusOutput:
        """mvs_logits [B,D,H,W]; mono_depth [B,H,W] or [B,1,H,W];
        depth_values [B,D,H,W]; reliability [B,1,H,W] in [0,1] (defaults to
        max-probability); evidence: output of aggregate_evidence (optional).
        gate_override = (keep, beta) replaces the learned gate (tests,
        ablations)."""
        if mvs_logits.ndim != 4:
            raise ValueError("mvs_logits must have shape [B,D,H,W]")
        cfg = self.config
        batch, bins, height, width = mvs_logits.shape
        logits = mvs_logits.float()
        if mono_depth.ndim == 3:
            mono_depth = mono_depth.unsqueeze(1)
        if mono_depth.shape != (batch, 1, height, width):
            raise ValueError(
                f"mono_depth shape {tuple(mono_depth.shape)} does not match "
                f"{(batch, 1, height, width)}"
            )
        if depth_values.shape != mvs_logits.shape:
            raise ValueError("depth_values must have shape [B,D,H,W]")
        depth_values = depth_values.float()
        mono = mono_depth.float()

        with torch.no_grad():
            conf, entropy, margin, belief0 = distribution_stats(logits)
            valid = (torch.isfinite(mono) & (mono > 0)).float()
            mono = torch.where(valid > 0, mono, torch.ones_like(mono))
            c0, dc = hyp_coords(depth_values, cfg.spacing)
            coord_star = c0 + belief0.argmax(dim=1, keepdim=True).float() * dc
            mvs_depth = 1.0 / coord_star if cfg.spacing == "inverse" else coord_star
            if reliability is None:
                reliability = conf
            reliability = reliability.detach().float().clamp(0.0, 1.0)
            anchor, anchor_ok = global_anchor(
                mono, valid, mvs_depth, reliability * valid, c0, dc, bins, cfg.spacing
            )
            anchor_gate = anchor_ok.view(-1, 1, 1, 1).float() * valid
            logit_scale = logits.abs().amax(dim=1, keepdim=True)
            if evidence is not None:
                realization = evidence["realization"].detach().float()
                disagreement = torch.tanh(evidence["agreement"].detach().float() / 3.0)
            else:
                realization = torch.ones_like(conf)
                disagreement = torch.zeros_like(conf)

        tau = self.tau
        hop_sigma = (self.hop_noise * (coord_star / dc).abs()).clamp(0.3, 2.5)
        w_anchor = self.anchor_weight * anchor_gate

        def gather(belief: Tensor, trust: Tensor, radius: int):
            _, sharp = view_peak_stats(belief.detach())
            votes, mass, m1, m2 = consensus_votes(
                belief, c0, dc, mono, valid, (trust * sharp).detach(),
                ring_offsets(radius), tau, cfg.spacing,
            )
            normalised = (votes + w_anchor * anchor) / (mass + w_anchor + EPS)
            return blur_bins(normalised, hop_sigma), mass, m1, m2

        votes, mass, _, _ = gather(belief0, reliability, cfg.probe_radius)
        structure = bhattacharyya(belief0, votes).detach()
        trust = reliability * structure
        belief = belief0
        fused = logits
        beta = keep = beta_logit = temper_logit = None
        m1 = m2 = None
        for radius in cfg.radii:
            votes, mass, m1, m2 = gather(belief, trust, radius)
            in_range = votes.sum(dim=1, keepdim=True)
            _, peak = view_peak_stats((votes / (in_range + EPS)).detach())
            saturation = mass / (mass + 1.0)
            if gate_override is None:
                features = torch.cat(
                    (
                        reliability,
                        conf,
                        entropy,
                        margin,
                        saturation.detach(),
                        in_range.detach(),
                        peak,
                        bhattacharyya(belief0, votes).detach(),
                        structure,
                        realization,
                        disagreement,
                        torch.tanh(hop_sigma.detach() / 2.5),
                    ),
                    dim=1,
                )
                features = torch.nan_to_num(features, nan=0.0, posinf=1.0, neginf=0.0)
                beta_logit, temper_logit = self.gate(features)
                beta = cfg.beta_max * torch.sigmoid(beta_logit)
                keep = 1.0 - torch.sigmoid(temper_logit)
            else:
                keep, beta = gate_override
                keep = torch.as_tensor(keep, dtype=logits.dtype, device=logits.device)
                beta = torch.as_tensor(beta, dtype=logits.dtype, device=logits.device)
            fused = keep * logits + beta * logit_scale * normalized_log_votes(
                votes, cfg.vote_floor
            )
            belief = torch.softmax(fused, dim=1)
            with torch.no_grad():
                backed = saturation * in_range * peak * bhattacharyya(belief, votes)
                trust = torch.maximum(trust, backed)

        with torch.no_grad():
            mean_coord = m1 / (mass + EPS)
            var_coord = (m2 / (mass + EPS) - mean_coord**2).clamp_min(0.0)
            spread = var_coord.sqrt() / dc.abs()
            # never jump further than one range-width beyond either end
            end_a = c0 - bins * dc
            end_b = c0 + (2 * bins - 1) * dc
            mean_coord = torch.maximum(
                torch.minimum(mean_coord, torch.maximum(end_a, end_b)),
                torch.minimum(end_a, end_b),
            )
            escape_depth = (
                1.0 / mean_coord.clamp_min(EPS)
                if cfg.spacing == "inverse"
                else mean_coord
            )
            escape_mask = (
                (in_range < cfg.escape_in_range)
                & (saturation > cfg.escape_saturation)
                & (spread < cfg.escape_spread_bins)
                & (reliability < cfg.escape_reliability)
                & (valid > 0)
                & (mean_coord > 0)
            )
            if not cfg.escape:
                escape_mask = torch.zeros_like(escape_mask)

        return ConsensusOutput(
            logits=fused,
            probabilities=belief,
            beta=beta if torch.is_tensor(beta) else logits.new_tensor(beta),
            keep=keep if torch.is_tensor(keep) else logits.new_tensor(keep),
            beta_logit=beta_logit,
            temper_logit=temper_logit,
            votes=votes,
            saturation=saturation,
            in_range=in_range,
            structure=structure,
            trust=trust,
            mono_valid=valid,
            escape_mask=escape_mask,
            escape_depth=escape_depth,
            extras={"vote_spread_bins": spread, "vote_coord": mean_coord},
        )
