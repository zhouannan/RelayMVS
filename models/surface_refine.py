"""Refine depth by fitting a local plane to log(depth / monocular depth).

The fit weights each neighbour by its triangulation precision and surface
affinity. The Schur complement gives the precision of the plane intercept
at the target pixel. We combine this intercept with the pixel's own estimate
and attenuate corrections near depth discontinuities.
"""

import math
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

EPS = 1e-30
SCALARS = ("sigma_scale", "shape_error", "slope_error", "tau")


def shift(x: Tensor, dy: int, dx: int) -> Tensor:
    """x[..., i + dy, j + dx], zero outside the image."""
    height, width = x.shape[-2:]
    py, px = abs(dy), abs(dx)
    padded = F.pad(x, (px, px, py, py))
    return padded[..., py + dy: py + dy + height, px + dx: px + dx + width]


def ring_offsets(radii: Sequence[int]) -> List[Tuple[int, int]]:
    return [(dy * r, dx * r) for r in radii for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]


def last_stage_bin(depth_values: Tensor, depth: Tensor) -> Tensor:
    """Width of one hypothesis bin relative to the depth: [B,D,H,W], [B,H,W] -> [B,H,W]."""
    bins = depth_values.shape[1]
    width = (depth_values[:, -1] - depth_values[:, 0]).abs().float() / max(bins - 1, 1)
    return width / depth.float().clamp_min(1e-12)


def _as_map(x: Tensor) -> Tensor:
    return x.unsqueeze(1) if x.ndim == 3 else x


class SurfaceRefine(nn.Module):
    def __init__(
        self,
        radii: Sequence[int] = (1, 2, 3, 4, 6),
        init_sigma_scale: float = 0.5,
        init_shape_error: float = 2e-4,
        init_slope_error: float = 0.25,
        init_tau: float = 1.5e-3,
        max_step: float = 1.0,
        robust_scale: float = 2.0,
        loss_window: Sequence[int] = (256, 320),
    ) -> None:
        super().__init__()
        self.offsets = ring_offsets(radii)
        self.margin = max(radii)
        self.max_step = float(max_step)
        self.robust_scale = float(robust_scale)
        self.loss_window = (int(loss_window[0]), int(loss_window[1]))
        # log-parametrised so each stays positive and moves by a ratio per update
        self.log_sigma_scale = nn.Parameter(torch.tensor(math.log(init_sigma_scale)))
        self.log_shape_error = nn.Parameter(torch.tensor(math.log(init_shape_error)))
        self.log_slope_error = nn.Parameter(torch.tensor(math.log(init_slope_error)))
        self.log_tau = nn.Parameter(torch.tensor(math.log(init_tau)))

    def scalars(self) -> Dict[str, float]:
        return {name: float(getattr(self, "log_" + name).detach().exp()) for name in SCALARS}

    def _votes(self, scale: Tensor, mono: Tensor, valid: Tensor, sender: Tensor, tau: Tensor) -> Iterator[Tuple]:
        """Per offset: precision of the vote, its scale offset to the pixel, and the offset itself."""
        inverse = 1.0 / mono
        for dy, dx in self.offsets:
            both = shift(valid, dy, dx) * shift(valid, -dy, -dx)
            bend = ((shift(inverse, dy, dx) + shift(inverse, -dy, -dx)) * mono - 2.0).abs()
            yield torch.exp(-bend / tau) * both * shift(sender, dy, dx), shift(scale, dy, dx) - scale, float(dx), float(dy)

    def _fit(self, votes: Iterator[Tuple], own: Tensor, hop2: Tensor, fit: Optional[Tuple] = None) -> Tuple[Tensor, ...]:
        """Ridge regression of the plane through the votes.

        Returns the consensus offset and its precision (neighbours only) and the plane (c, gx, gy)
        that also contains the pixel itself.  With `fit`, the plane of a first pass, each vote is
        down-weighted by its residual to that plane, measured in its own standard deviation.
        """
        sums = [0.0] * 9
        for precision, delta, dx, dy in votes:
            if fit is not None:
                residual = delta - fit[0] - fit[1] * dx - fit[2] * dy
                precision = precision / (1.0 + precision.detach() * residual ** 2 / self.robust_scale ** 2)
            moment = precision * delta
            terms = (precision, moment, precision * dx, precision * dy, moment * dx, moment * dy,
                     precision * (dx * dx), precision * (dy * dy), precision * (dx * dy))
            sums = [total + term for total, term in zip(sums, terms)]
        s0, t0, s1x, s1y, t1x, t1y, axx, ayy, axy = sums
        axx, ayy = axx + 1.0 / hop2, ayy + 1.0 / hop2
        det = axx * ayy - axy * axy
        vx, vy = (ayy * s1x - axy * s1y) / det, (axx * s1y - axy * s1x) / det
        support = (s0 - s1x * vx - s1y * vy).clamp_min(0.0)
        moment = t0 - t1x * vx - t1y * vy
        centre = moment / (own + support + EPS)
        rx, ry = t1x - s1x * centre, t1y - s1y * centre
        return moment / (support + EPS), support, centre, (ayy * rx - axy * ry) / det, (axx * ry - axy * rx) / det

    def fuse(self, depth: Tensor, mono: Tensor, sigma_rel: Tensor, reliability: Tensor, focal: Tensor,
             bin_rel: Tensor) -> Dict[str, Tensor]:
        """All maps [B,1,H,W]; focal [B] in pixels of this resolution; bin_rel as `last_stage_bin`."""
        out_dtype = depth.dtype
        depth, mono, sigma_rel, reliability, bin_rel = (x.double() for x in (depth, mono, sigma_rel, reliability, bin_rel))
        ok = torch.isfinite(mono) & (mono > 0) & torch.isfinite(depth) & (depth > 0)
        valid = ok.to(depth.dtype)
        mono = torch.where(ok, mono, torch.ones_like(mono))
        scale = torch.log(torch.where(ok, depth, torch.ones_like(depth))) - torch.log(mono)
        sigma2 = (self.log_sigma_scale.double().exp() * sigma_rel) ** 2
        reliable = reliability.clamp(0.0, 1.0) * valid
        own = reliable / sigma2
        sender = reliable / (sigma2 + reliable * self.log_shape_error.double().exp() ** 2)
        hop2 = (self.log_slope_error.double().exp() / focal.reshape(-1, 1, 1, 1).double()) ** 2
        tau = self.log_tau.double().exp()
        with torch.no_grad():
            first = self._fit(self._votes(scale, mono, valid, sender, tau), own, hop2)[2:]
        value, support = self._fit(self._votes(scale, mono, valid, sender, tau), own, hop2, first)[:2]
        gain = support / (own + support + EPS)
        update = gain * value / (1.0 + (value / (self.max_step * bin_rel)) ** 2) * valid
        result = {"depth": depth * torch.exp(update), "gain": gain * valid, "update": update}
        return {key: tensor.to(out_dtype) for key, tensor in result.items()}

    def forward(
        self,
        depth: Tensor,
        mono: Tensor,
        sigma_rel: Tensor,
        reliability: Tensor,
        focal: Tensor,
        bin_rel: Tensor,
        window: Optional[Tuple[int, int, int, int]] = None,
    ) -> Dict[str, Tensor]:
        """depth, mono, sigma_rel, reliability, bin_rel: [B,H,W] or [B,1,H,W]; focal: [B].

        Returns depth / gain / update as [B,H,W].  With `window` = (top, left, height, width) only
        that window is computed (it still sees its neighbours outside); see `training_window`.
        """
        maps = [_as_map(x).float() for x in (depth, mono, sigma_rel, reliability, bin_rel)]
        if window is not None:
            top, left, height, width = window
            y0, x0 = max(top - self.margin, 0), max(left - self.margin, 0)
            y1 = min(top + height + self.margin, maps[0].shape[-2])
            x1 = min(left + width + self.margin, maps[0].shape[-1])
            maps = [x[..., y0:y1, x0:x1] for x in maps]
        with torch.autocast(device_type=maps[0].device.type, enabled=False):
            result = self.fuse(*maps[:4], focal, maps[4])
        if window is not None:
            inner = (slice(None), slice(None), slice(top - y0, top - y0 + height), slice(left - x0, left - x0 + width))
            result = {key: value[inner] for key, value in result.items()}
        return {key: value.squeeze(1) for key, value in result.items()}

    def training_window(self, height: int, width: int) -> Tuple[int, int, int, int]:
        """Random loss window (top, left, height, width); the whole image if it is smaller."""
        rows, cols = min(self.loss_window[0], height), min(self.loss_window[1], width)
        top = int(torch.randint(0, height - rows + 1, (1,)))
        left = int(torch.randint(0, width - cols + 1, (1,)))
        return top, left, rows, cols
