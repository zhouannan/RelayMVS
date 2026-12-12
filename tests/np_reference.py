"""NumPy reference ("executable spec") for the three RelayMVS v2 modules.

Every function here mirrors one function in models/evidence.py,
models/consensus_fusion.py or models/consensus_refine.py, with the same name,
the same argument order and the same sequence of operations.  The PyTorch
versions are ports of this file; tests/test_v2_parity.py compares them.

Conventions
-----------
* Volumes are [B, D, H, W]; maps are [B, 1, H, W].
* Depth hypotheses of a pixel are uniform in a coordinate c: c = 1/d
  ("inverse") or c = d ("linear"); bin k has coordinate c0 + k * dc.
"""

import numpy as np

EPS = 1e-6


def take(volume, index):
    return np.take_along_axis(volume, index.astype(np.int64), axis=1)


# --------------------------------------------------------------------------
# Module 2: triangulation-calibrated evidence
# --------------------------------------------------------------------------
def epipolar_step(ref_proj, src_proj, depth_values):
    """Source-image displacement per depth bin.

    ref_proj, src_proj: [B,4,4] full projections (K @ E).
    depth_values: [B,D,H,W].
    Returns step [B,1,H,W] in source feature pixels per bin and a validity
    mask [B,1,H,W] (in front of the source camera and inside its image).
    """
    batch, bins, height, width = depth_values.shape
    proj = src_proj @ np.linalg.inv(ref_proj)
    rot, trans = proj[:, :3, :3], proj[:, :3, 3:4]
    ys, xs = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    xyz = np.stack([xs.ravel(), ys.ravel(), np.ones(height * width)]).astype(
        depth_values.dtype
    )
    rot_xyz = rot @ xyz[None]

    def project(depth):
        point = rot_xyz * depth.reshape(batch, 1, -1) + trans
        z = point[:, 2]
        return point[:, :2] / (z[:, None] + 1e-6), z

    uv_first, z_first = project(depth_values[:, 0])
    uv_last, z_last = project(depth_values[:, -1])
    uv_mid, z_mid = project(depth_values[:, bins // 2])
    step = np.linalg.norm(uv_last - uv_first, axis=1) / max(bins - 1, 1)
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


def view_peak_stats(prob):
    """Sub-bin peak location and excess peak mass of a per-pixel distribution.

    prob: [B,D,H,W], sums to one along D.
    Returns mu [B,1,H,W] (bins) and peak [B,1,H,W] in [0,1]: the mass in the
    three bins around the argmax, rescaled so a flat distribution gives 0.
    """
    bins = prob.shape[1]
    k = prob.argmax(1)[:, None]
    k_minus = np.clip(k - 1, 0, bins - 1)
    k_plus = np.clip(k + 1, 0, bins - 1)
    p0 = take(prob, k)
    pm = take(prob, k_minus) * (k > 0)
    pp = take(prob, k_plus) * (k < bins - 1)
    mass = p0 + pm + pp
    mu = (k * p0 + k_minus * pm + k_plus * pp) / (mass + EPS)
    base = min(3.0 / bins, 0.999)
    peak = np.clip((mass - base) / (1.0 - base), 0.0, 1.0)
    return mu, peak


def aggregate_evidence(steps, mus, peaks, valids, sigma_feat=1.0, quant=0.3, irls=1):
    """Fuse per-view statistics into the evidence triplet.

    steps/mus/peaks/valids: lists over source views of [B,1,H,W].
    sigma_obs   : geometric lower bound of the depth std, in bins.
    realization : fraction of the geometric information carried by views
                  whose matching curve is actually peaked (texture).
    agreement   : RMS of the per-view epipolar residual, normalised by the
                  residual expected for a Lambertian point (~1 if consistent).
    """
    g = np.stack(steps)
    mu = np.stack(mus)
    c = np.stack(peaks)
    v = np.stack(valids).astype(g.dtype)
    w = v * c
    lam_geo = (v * g**2).sum(0)
    info = w * g**2
    lam_eff = info.sum(0)
    tol = np.sqrt(sigma_feat**2 + (quant * g) ** 2)
    mu_bar = (info * mu).sum(0) / (lam_eff + EPS)
    for _ in range(irls):
        z = g * (mu - mu_bar) / tol
        robust = info / (1.0 + z**2)
        mu_bar = (robust * mu).sum(0) / (robust.sum(0) + EPS)
    z = g * (mu - mu_bar) / tol
    n_eff = w.sum(0)
    agreement = np.sqrt((w * z**2).sum(0) / (n_eff + EPS))
    return {
        "sigma_obs": sigma_feat / np.sqrt(lam_geo + EPS),
        "realization": lam_eff / (lam_geo + EPS),
        "agreement": agreement,
        "n_eff": n_eff,
        "mu_bar": mu_bar,
        "rms_step": np.sqrt(lam_eff / (n_eff + EPS)),
        "residuals": z,
    }


def distribution_stats(logits):
    """conf, normalised entropy, top-2 margin (all [B,1,H,W]) and probabilities."""
    shifted = logits - logits.max(1, keepdims=True)
    prob = np.exp(shifted)
    prob = prob / prob.sum(1, keepdims=True)
    bins = prob.shape[1]
    top = np.sort(prob, axis=1)[:, ::-1]
    conf = top[:, :1]
    margin = top[:, :1] - top[:, 1:2]
    entropy = -(prob * np.log(prob + EPS)).sum(1, keepdims=True) / np.log(bins)
    return conf, entropy, margin, prob


# --------------------------------------------------------------------------
# Module 1: structure-consensus prior
# --------------------------------------------------------------------------
def hyp_coords(depth_values, spacing="inverse"):
    """c0, dc [B,1,H,W] with coordinate(bin k) = c0 + k * dc."""
    coord = 1.0 / depth_values if spacing == "inverse" else depth_values
    bins = coord.shape[1]
    c0 = coord[:, :1]
    dc = (coord[:, -1:] - coord[:, :1]) / max(bins - 1, 1)
    dc = np.where(np.abs(dc) < 1e-12, 1e-12, dc)
    return c0, dc


def shift2d(x, dy, dx, fill=0.0):
    """out[..., i, j] = x[..., i + dy, j + dx]; `fill` outside the image."""
    height, width = x.shape[-2:]
    out = np.full_like(x, fill)
    ys = slice(max(0, -dy), min(height, height - dy))
    xs = slice(max(0, -dx), min(width, width - dx))
    yq = slice(max(0, dy), min(height, height + dy))
    xq = slice(max(0, dx), min(width, width + dx))
    out[..., ys, xs] = x[..., yq, xq]
    return out


def interp_edges(cdf, edge):
    """Linear interpolation of a CDF sampled at bin edges 0..D."""
    last = cdf.shape[1] - 1
    edge = np.clip(edge, 0.0, float(last))
    floor = np.clip(np.floor(edge), 0, last - 1)
    frac = edge - floor
    low = take(cdf, floor)
    high = take(cdf, floor + 1)
    return low * (1.0 - frac) + high * frac


def cdf_transport(cdf_q, a, b):
    """Mass-conserving transport of a neighbour's belief into this pixel's bins.

    cdf_q: [B,D+1,H,W] neighbour CDF at bin edges (already shifted onto the
    receiver grid).  The receiver bin k corresponds to the neighbour index
    a + b * k.  Returns [B,D,H,W].
    """
    bins = cdf_q.shape[1] - 1
    k = np.arange(bins, dtype=a.dtype).reshape(1, bins, 1, 1)
    low = a + b * (k - 0.5) + 0.5
    high = a + b * (k + 0.5) + 0.5
    low, high = np.minimum(low, high), np.maximum(low, high)
    return interp_edges(cdf_q, high) - interp_edges(cdf_q, low)


def log_gradients(log_mono, valid):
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


def trapezoid_affinity(log_mono, grad_y, grad_x, valid, dy, dx, tau):
    """Same-surface affinity between p and q = p + (dy, dx).

    For a smooth surface, log m(q) - log m(p) equals the trapezoid-rule
    integral of the gradient up to third order; a depth edge between the two
    pixels shows up as a mismatch of the size of the jump.
    """
    log_q = shift2d(log_mono, dy, dx)
    pred = 0.5 * (
        (grad_y + shift2d(grad_y, dy, dx)) * dy
        + (grad_x + shift2d(grad_x, dy, dx)) * dx
    )
    mismatch = np.abs(log_q - log_mono - pred)
    return np.exp(-mismatch / tau) * valid * shift2d(valid, dy, dx)


def ring_offsets(radius):
    r = int(radius)
    return [(-r, -r), (-r, 0), (-r, r), (0, -r), (0, r), (r, -r), (r, 0), (r, r)]


def consensus_votes(belief, c0, dc, mono, valid, sender_weight, offsets, tau, spacing="inverse"):
    """One round of monocular-structure belief transport.

    belief: [B,D,H,W]; mono: [B,1,H,W] (>0 where valid); valid: [B,1,H,W] float.
    sender_weight: [B,1,H,W] reliability of each pixel as a sender.
    Returns votes [B,D,H,W] (un-normalised), mass [B,1,H,W] and the first two
    weighted moments of the transported peak coordinate.
    """
    batch, bins, height, width = belief.shape
    zeros = np.zeros((batch, 1, height, width), dtype=belief.dtype)
    cdf = np.concatenate([zeros, np.cumsum(belief, axis=1)], axis=1)
    safe_mono = np.where(valid > 0, mono, 1.0)
    log_mono = np.log(safe_mono)
    grad_y, grad_x = log_gradients(log_mono, valid)
    peak_coord = c0 + belief.argmax(1)[:, None] * dc

    votes = np.zeros_like(belief)
    mass = zeros.copy()
    moment1 = zeros.copy()
    moment2 = zeros.copy()
    for dy, dx in offsets:
        affinity = trapezoid_affinity(log_mono, grad_y, grad_x, valid, dy, dx, tau)
        weight = affinity * shift2d(sender_weight, dy, dx)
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
        votes += weight * cdf_transport(shift2d(cdf, dy, dx), a, b)
        mass += weight
        moment1 += weight * moved
        moment2 += weight * moved**2
    return votes, mass, moment1, moment2


def weighted_median(values, weights):
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    cumulative = np.cumsum(weights)
    index = np.searchsorted(cumulative, 0.5 * cumulative[-1])
    return values[min(index, values.size - 1)]


def global_anchor(mono, valid, mvs_depth, weight, c0, dc, bins, spacing="inverse", min_points=16):
    """v1-style global voter: scale-only robust alignment, as a distribution.

    Returns anchor [B,D,H,W] (mass < 1 when the aligned depth is out of range)
    and the per-sample validity flag [B].
    """
    batch = mono.shape[0]
    anchor = np.zeros((batch, bins) + mono.shape[-2:], dtype=mono.dtype)
    ok = np.zeros(batch, dtype=bool)
    k = np.arange(bins, dtype=mono.dtype).reshape(bins, 1, 1)
    for index in range(batch):
        select = (valid[index, 0] > 0) & (weight[index, 0] > 1e-3) & (mvs_depth[index, 0] > 0)
        if select.sum() < min_points:
            continue
        residual = np.log(mvs_depth[index, 0][select]) - np.log(mono[index, 0][select])
        w = weight[index, 0][select]
        shift = weighted_median(residual, w)
        spread = 1.4826 * weighted_median(np.abs(residual - shift), w)
        aligned = np.where(valid[index, 0] > 0, mono[index, 0], 1.0) * np.exp(shift)
        coord = 1.0 / aligned if spacing == "inverse" else aligned
        center = (coord - c0[index, 0]) / dc[index, 0]
        sigma = np.clip(spread * np.abs(coord / dc[index, 0]), 0.5, bins / 2.0)
        gauss = np.exp(-((k - center[None]) ** 2) / (2.0 * sigma[None] ** 2))
        gauss = gauss / (sigma[None] * np.sqrt(2.0 * np.pi))
        anchor[index] = gauss * valid[index]
        ok[index] = True
    return anchor, ok


def blur_bins(volume, sigma, taps=3):
    """Per-pixel Gaussian blur along the depth axis (sigma [B,1,H,W] in bins)."""
    out = np.zeros_like(volume)
    norm = np.zeros_like(sigma)
    bins = volume.shape[1]
    for offset in range(-taps, taps + 1):
        weight = np.exp(-(offset**2) / (2.0 * sigma**2))
        shifted = np.zeros_like(volume)
        if offset >= 0:
            shifted[:, : bins - offset] = volume[:, offset:]
        else:
            shifted[:, -offset:] = volume[:, : bins + offset]
        out += weight * shifted
        norm += weight
    return out / norm


def bhattacharyya(p, q):
    q_norm = q / (q.sum(1, keepdims=True) + EPS)
    return np.sqrt(np.clip(p * q_norm, 0.0, None)).sum(1, keepdims=True)


def normalized_log_votes(votes, floor=1e-3):
    return (np.log(votes + floor) - np.log(floor)) / (-np.log(floor))


def consensus_fusion(
    logits,
    mono,
    depth_values,
    reliability,
    keep,
    beta,
    radii=(4, 2, 1),
    probe_radius=8,
    tau=0.02,
    hop_noise=0.005,
    anchor_weight=0.1,
    spacing="inverse",
):
    """Reference fusion loop.

    fused = keep * logits + beta * max|logits| * normalised_log(votes)

    `keep` tempers the multi-view evidence where it is unreliable and `beta`
    sets the strength of the consensus prior; in the PyTorch module both come
    from the learned gate, here they are given ([B,1,H,W] or scalars) so that
    the two implementations can be compared.
    """
    _, _, _, belief0 = distribution_stats(logits)
    bins = logits.shape[1]
    valid = (np.isfinite(mono) & (mono > 0)).astype(logits.dtype)
    mono = np.where(valid > 0, mono, 1.0)
    c0, dc = hyp_coords(depth_values, spacing)
    coord_star = c0 + belief0.argmax(1)[:, None] * dc
    mvs_depth = 1.0 / coord_star if spacing == "inverse" else coord_star
    hop_sigma = np.clip(hop_noise * np.abs(coord_star / dc), 0.3, 2.5)
    anchor, anchor_ok = global_anchor(
        mono, valid, mvs_depth, reliability * valid, c0, dc, bins, spacing
    )
    w_anchor = anchor_weight * anchor_ok.reshape(-1, 1, 1, 1).astype(logits.dtype) * valid
    logit_scale = np.abs(logits).max(1, keepdims=True)

    def gather(belief, trust, radius):
        _, sharp = view_peak_stats(belief)
        votes, mass, m1, m2 = consensus_votes(
            belief, c0, dc, mono, valid, trust * sharp, ring_offsets(radius), tau, spacing
        )
        normalised = (votes + w_anchor * anchor) / (mass + w_anchor + EPS)
        return blur_bins(normalised, hop_sigma), mass, m1, m2

    votes, mass, _, _ = gather(belief0, reliability, probe_radius)
    structure = bhattacharyya(belief0, votes)
    trust = reliability * structure
    belief = belief0
    fused = logits
    stats = {}
    for radius in radii:
        votes, mass, m1, m2 = gather(belief, trust, radius)
        in_range = votes.sum(1, keepdims=True)
        _, peak = view_peak_stats(votes / (in_range + EPS))
        saturation = mass / (mass + 1.0)
        fused = keep * logits + beta * logit_scale * normalized_log_votes(votes)
        _, _, _, belief = distribution_stats(fused)
        backed = saturation * in_range * peak * bhattacharyya(belief, votes)
        trust = np.maximum(trust, backed)
        mean_coord = m1 / (mass + EPS)
        var_coord = np.clip(m2 / (mass + EPS) - mean_coord**2, 0.0, None)
        stats = {
            "votes": votes,
            "mass": mass,
            "in_range": in_range,
            "peak": peak,
            "saturation": saturation,
            "structure": structure,
            "vote_coord": mean_coord,
            "vote_spread_bins": np.sqrt(var_coord) / np.abs(dc),
        }
    stats["trust"] = trust
    return fused, belief, stats


# --------------------------------------------------------------------------
# Module 3: consensus plane refinement (single reference view, no batch dim)
# --------------------------------------------------------------------------
def pixel_rays(height, width, intrinsics):
    ys, xs = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    pixels = np.stack([xs, ys, np.ones_like(xs)]).reshape(3, -1).astype(np.float64)
    return (np.linalg.inv(intrinsics) @ pixels).reshape(3, height, width)


def normals_from_depth(depth, intrinsics):
    """depth [H,W] -> unit normals [3,H,W] (camera frame), forward differences."""
    height, width = depth.shape
    points = pixel_rays(height, width, intrinsics) * depth[None]
    dx = np.zeros_like(points)
    dy = np.zeros_like(points)
    dx[:, :, :-1] = points[:, :, 1:] - points[:, :, :-1]
    dy[:, :-1, :] = points[:, 1:, :] - points[:, :-1, :]
    normal = np.cross(dx, dy, axis=0)
    return normal / (np.linalg.norm(normal, axis=0, keepdims=True) + 1e-12)


def bilinear(image, u, v):
    """image [C,H,W]; u, v [H,W] pixel coordinates -> [C,H,W] samples, inside mask."""
    _, height, width = image.shape
    inside = (u >= 0) & (u <= width - 1) & (v >= 0) & (v <= height - 1)
    u = np.clip(u, 0, width - 1)
    v = np.clip(v, 0, height - 1)
    u0 = np.clip(np.floor(u).astype(int), 0, width - 2)
    v0 = np.clip(np.floor(v).astype(int), 0, height - 2)
    fu, fv = u - u0, v - v0
    out = (
        image[:, v0, u0] * (1 - fu) * (1 - fv)
        + image[:, v0, u0 + 1] * fu * (1 - fv)
        + image[:, v0 + 1, u0] * (1 - fu) * fv
        + image[:, v0 + 1, u0 + 1] * fu * fv
    )
    return out, inside


def source_votes(depth, normal, rays, ref_E, src):
    """Residual and depth proposals of one source view for a candidate.

    residual : (z_src(X) - D_src(u)) / z_src, the forward depth difference.
               It is zero exactly when the candidate point lies on the surface
               the source view observed, whatever the viewing angle and
               whatever normal the candidate carries.
    plane    : depth at which the reference ray meets the plane through the
               source surface point with the candidate normal (exact for a
               locally planar surface however wrong the candidate depth is).
    ratio    : normal-free proposal depth * D_src(u) / z_src(X).
    Returns residual, plane, ratio, sigma_src, valid (all [H,W]).
    """
    height, width = depth.shape
    to_src = src["E"] @ np.linalg.inv(ref_E)
    to_ref = np.linalg.inv(to_src)
    points = (rays * depth[None]).reshape(3, -1)
    in_src = to_src[:3, :3] @ points + to_src[:3, 3:4]
    z_src = in_src[2].reshape(height, width)
    z_safe = np.where(np.abs(z_src) < 1e-9, 1e-9, z_src)
    pix = (src["K"] @ in_src).reshape(3, height, width)
    u, v = pix[0] / z_safe, pix[1] / z_safe
    sampled, inside = bilinear(np.stack([src["depth"], src["sigma"]]), u, v)
    d_src, s_src = sampled[0], sampled[1]
    homog = np.stack([u.ravel(), v.ravel(), np.ones(height * width)])
    surface = (np.linalg.inv(src["K"]) @ homog) * d_src.reshape(1, -1)
    back = (to_ref[:3, :3] @ surface + to_ref[:3, 3:4]).reshape(3, height, width)
    denom = (normal * rays).sum(0)
    denom = np.where(np.abs(denom) < 0.05, np.where(denom < 0, -0.05, 0.05), denom)
    plane = (normal * back).sum(0) / denom
    ratio = depth * d_src / z_safe
    residual = (z_src - d_src) / z_safe
    valid = inside & (z_src > 0) & (d_src > 0)
    return residual, plane, ratio, s_src, valid


def score_candidate(depth, normal, rays, ref_E, sources, weights, sigma_ref, cfg):
    """Robust, precision-normalised multi-view consistency of one candidate.

    Returns energy [H,W] (mean truncated squared residual over the views that
    see the point; cfg.trunc**2 when none does), support [H,W] and the stacked
    plane / ratio proposals with their weights.
    """
    cost_sum = np.zeros_like(depth)
    weight_sum = np.zeros_like(depth)
    inlier_sum = np.zeros_like(depth)
    planes, ratios, vote_weights = [], [], []
    for src, view_weight in zip(sources, weights):
        residual, plane, ratio, sigma_src, valid = source_votes(depth, normal, rays, ref_E, src)
        tol = np.sqrt(sigma_ref**2 + sigma_src**2 + cfg["floor"] ** 2)
        z = residual / tol
        w = view_weight * valid
        cost_sum += w * np.minimum(z**2, cfg["trunc"] ** 2)
        inlier_sum += w * (np.abs(z) < cfg["inlier"])
        weight_sum += w
        planes.append(np.where(valid & (plane > 0), plane, np.inf))
        ratios.append(np.where(valid, ratio, np.inf))
        vote_weights.append(w / tol**2)
    seen = weight_sum > 1e-6
    energy = np.where(seen, cost_sum / (weight_sum + EPS), cfg["trunc"] ** 2)
    support = inlier_sum / (weight_sum + EPS)
    return energy, support, np.stack(planes), np.stack(ratios), np.stack(vote_weights)


def median_vote(votes, weights, fallback):
    """Weighted median over views ([N,H,W]); `fallback` where nothing is valid."""
    weights = np.where(np.isfinite(votes), weights, 0.0)
    order = np.argsort(votes, axis=0)
    votes = np.take_along_axis(votes, order, axis=0)
    weights = np.take_along_axis(weights, order, axis=0)
    cumulative = np.cumsum(weights, axis=0)
    total = cumulative[-1]
    half = 0.5 * total[None]
    index = (cumulative < half - 4 * np.finfo(weights.dtype).eps * total).sum(0)
    index = np.clip(index, 0, votes.shape[0] - 1)
    median = np.take_along_axis(votes, index[None], axis=0)[0]
    return np.where((total > 1e-6) & np.isfinite(median), median, fallback)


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
}


def refine_depth(
    depth,
    ref_K,
    ref_E,
    sources,
    weights=None,
    sigma_ref=None,
    reliability=None,
    mono=None,
    cfg=None,
):
    """Evidence-anchored plane refinement of one reference depth map.

    depth [H,W]; sources: list of dicts (K, E, depth, sigma).
    sigma_ref [H,W] relative depth std, reliability [H,W] in [0,1],
    mono [H,W] monocular depth of the reference view (optional).
    Returns refined depth, support [H,W] and the final energy.
    """
    cfg = {**DEFAULT_REFINE, **(cfg or {})}
    rng = np.random.default_rng(cfg["seed"])
    height, width = depth.shape
    rays = pixel_rays(height, width, ref_K)
    weights = weights or [np.ones_like(depth) for _ in sources]
    sigma_ref = np.full_like(depth, cfg["floor"]) if sigma_ref is None else sigma_ref
    reliability = np.ones_like(depth) if reliability is None else reliability
    anchor = depth.copy()
    anchor_tol = cfg["anchor_scale"] * np.maximum(sigma_ref, cfg["floor"]) / np.clip(reliability, 0.1, 1.0)

    if mono is not None:
        mono_ok = np.isfinite(mono) & (mono > 0)
        mono_safe = np.where(mono_ok, mono, 1.0)
        mono_normal = normals_from_depth(mono_safe, ref_K)
        normal = np.where(mono_ok[None], mono_normal, normals_from_depth(depth, ref_K))
    else:
        mono_ok = mono_safe = mono_normal = None
        normal = normals_from_depth(depth, ref_K)

    def energy_of(cand_depth, cand_normal):
        bad = ~np.isfinite(cand_depth) | (cand_depth <= 0)
        safe = np.where(bad, 1.0, cand_depth)
        cons, support, planes, ratios, vote_w = score_candidate(
            safe, cand_normal, rays, ref_E, sources, weights, sigma_ref, cfg
        )
        z_anchor = (safe - anchor) / (anchor * anchor_tol)
        energy = cons + cfg["anchor_weight"] * np.minimum(z_anchor**2, cfg["anchor_trunc"] ** 2)
        return np.where(bad, np.inf, energy), support, planes, ratios, vote_w

    best_energy, best_support, planes, ratios, vote_w = energy_of(depth, normal)
    for iteration in range(cfg["iters"]):
        candidates = [
            (median_vote(planes, vote_w, depth), normal),
            (median_vote(ratios, vote_w, depth), normal),
        ]
        step = 1 if iteration % 2 == 0 else 3
        for dy, dx in ((-step, 0), (step, 0), (0, -step), (0, step)):
            n_q = shift2d(normal, dy, dx)
            d_q = shift2d(depth, dy, dx)
            offset = (n_q * shift2d(rays, dy, dx)).sum(0) * d_q
            denom = (n_q * rays).sum(0)
            denom = np.where(np.abs(denom) < 0.05, np.where(denom < 0, -0.05, 0.05), denom)
            candidates.append((np.where(d_q > 0, offset / denom, 0.0), n_q))
            if mono is not None:
                m_q = shift2d(mono_safe, dy, dx, fill=1.0)
                both = mono_ok & (shift2d(mono_ok.astype(float), dy, dx) > 0) & (d_q > 0)
                candidates.append((np.where(both, d_q * mono_safe / m_q, 0.0), mono_normal))
        if cfg["random_candidate"]:
            scale = cfg["perturb"] * np.maximum(sigma_ref, cfg["floor"])
            jitter = normal + 0.05 * rng.standard_normal(normal.shape)
            jitter = jitter / (np.linalg.norm(jitter, axis=0, keepdims=True) + 1e-12)
            candidates.append((depth * (1 + scale * rng.standard_normal(depth.shape)), jitter))

        for cand_depth, cand_normal in candidates:
            energy, support, cand_planes, cand_ratios, cand_w = energy_of(cand_depth, cand_normal)
            better = energy < best_energy
            depth = np.where(better, cand_depth, depth)
            normal = np.where(better[None], cand_normal, normal)
            best_energy = np.where(better, energy, best_energy)
            best_support = np.where(better, support, best_support)
            planes = np.where(better[None], cand_planes, planes)
            ratios = np.where(better[None], cand_ratios, ratios)
            vote_w = np.where(better[None], cand_w, vote_w)
    return depth, best_support, best_energy
