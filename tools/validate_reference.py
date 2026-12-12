"""Synthetic checks of the NumPy reference of the RelayMVS v2 modules.

Needs only NumPy:  python tools/validate_reference.py

These are toy scenes that test the mechanisms (does a transported belief land
on the right bin, does the agreement score separate consistent from
view-dependent matches, does the refinement converge); they say nothing about
benchmark numbers.
"""
import os
import sys

import numpy as np

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests")
)
import np_reference as ref  # noqa: E402

rng = np.random.default_rng(0)
np.seterr(divide="ignore", invalid="ignore")


def check(name, condition, detail=""):
    print(f"[{'ok' if condition else 'FAIL'}] {name} {detail}")
    return bool(condition)


# ---------------------------------------------------------------- transport
def test_transport(spacing):
    H = W = 40
    D = 16
    ys, xs = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    depth = 10 + 0.05 * xs + 0.03 * ys + 1.5 * np.exp(-((xs - 20) ** 2 + (ys - 20) ** 2) / 150.0)
    depth = depth[None, None]
    mono = 0.37 * depth                                   # unknown global scale
    coord = 1 / depth if spacing == "inverse" else depth
    # per-pixel hypothesis grids: different bin size and different centre
    dc = coord * 0.01 * rng.uniform(0.8, 1.2, depth.shape) * (1 if spacing == "linear" else -1)
    true_index = rng.uniform(3.0, D - 4.0, depth.shape)
    c0 = coord - true_index * dc
    k = np.arange(D).reshape(1, D, 1, 1)
    depth_values = 1 / (c0 + k * dc) if spacing == "inverse" else c0 + k * dc
    c0_r, dc_r = ref.hyp_coords(depth_values, spacing)
    # belief whose mean is exactly the true fractional index
    low = np.floor(true_index)
    frac = true_index - low
    belief = (k == low) * (1 - frac) + (k == low + 1) * frac
    valid = np.ones_like(depth)
    ok = True
    for radius in (1, 3, 6):
        votes, mass, m1, m2 = ref.consensus_votes(
            belief, c0_r, dc_r, mono, valid, np.ones_like(depth), ref.ring_offsets(radius), 0.02, spacing
        )
        norm = votes / (mass + 1e-6)
        inside = norm.sum(1, keepdims=True)
        mean = (norm * k).sum(1, keepdims=True) / (inside + 1e-6)
        crop = (slice(None), slice(None), slice(8, -8), slice(8, -8))
        err = np.abs(mean - true_index)[crop]
        ok &= check(
            f"transport[{spacing}] r={radius}",
            err.max() < 0.08 and inside[crop].min() > 0.98,
            f"max|E[k]-k_true|={err.max():.3f} bins, min in-range mass={inside[crop].min():.3f}, "
            f"mean affinity mass={mass[crop].mean():.2f}/8",
        )
    return ok


# ---------------------------------------------------------------- evidence
def test_evidence():
    D, H, W = 32, 1, 400
    steps_px = np.array([0.05, 0.8, 1.5, 3.0, 4.0])         # px per bin; view 0 has almost no parallax
    k = np.arange(D).reshape(1, D, 1, 1)
    true_bin = 15.3

    def run(peaks_per_view):
        steps, mus, peak_mass, valids, curves = [], [], [], [], []
        for g, centre in zip(steps_px, peaks_per_view):
            width = np.sqrt((1.0 / g) ** 2 + 0.4**2)       # 1 px matching blur seen in bins
            logit = -((k - centre) ** 2) / (2 * width**2)
            prob = np.exp(logit) / np.exp(logit).sum(1, keepdims=True)
            mu, peak = ref.view_peak_stats(prob)
            steps.append(np.full((1, 1, H, W), g))
            mus.append(mu)
            peak_mass.append(peak)
            valids.append(np.ones((1, 1, H, W), bool))
            curves.append(prob)
        evidence = ref.aggregate_evidence(steps, mus, peak_mass, valids)
        naive = np.stack(mus).std(0).mean()                # plain spread of the peaks, in bins
        return evidence["agreement"].mean(), naive, evidence

    noise = rng.normal(0, 0.5, (5, 1, 1, H, W))            # 0.5 px matching noise
    sign = rng.choice([-1.0, 1.0], (5, 1, 1, H, W))
    cases = {
        # every view matches the true point
        "lambertian": [true_bin + noise[i] / g for i, g in enumerate(steps_px)],
        # every view is wrong by the same depth (planar mirror: a consistent virtual surface)
        "consistent wrong": [true_bin + 5.0 + noise[i] / g for i, g in enumerate(steps_px)],
        # view-dependent appearance: each match slides 3 px along its epipolar line
        "view-dependent 3px": [true_bin + (3.0 * sign[i] + noise[i]) / g for i, g in enumerate(steps_px)],
        # only the no-parallax view is off (by 8 bins = 0.4 px): not a real conflict
        "no-parallax view off": [true_bin + (8.0 if g < 0.1 else 0.0) + noise[i] / g for i, g in enumerate(steps_px)],
    }
    out = {}
    print(f"    {'':24s} {'agreement':>10s} {'naive bin std':>14s}")
    for name, peaks in cases.items():
        a, naive, evidence = run(peaks)
        out[name] = (a, naive)
        print(f"    {name:24s} {a:10.2f} {naive:14.2f}")
    print(
        f"    sigma_obs={evidence['sigma_obs'].mean():.3f} bins, realization={evidence['realization'].mean():.2f}, "
        f"n_eff={evidence['n_eff'].mean():.2f} of 5"
    )
    ok = check("evidence: lambertian agreement < 1", out["lambertian"][0] < 1.0)
    ok &= check("evidence: view-dependent matches flagged", out["view-dependent 3px"][0] > 3 * out["lambertian"][0])
    ok &= check("evidence: an off peak in a no-parallax view is discounted",
                out["no-parallax view off"][0] < 1.0)
    ok &= check("evidence: separation is sharper than the plain spread of peaks",
                out["view-dependent 3px"][0] / out["lambertian"][0]
                > 2 * out["view-dependent 3px"][1] / out["lambertian"][1])
    ok &= check("evidence: consistent-wrong is invisible to agreement (known limit)",
                out["consistent wrong"][0] < 1.0)
    return ok


# ------------------------------------------------------------------ fusion
def make_scene(H=72, W=72, D=32):
    ys, xs = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    depth = 12.0 - 3.0 * np.exp(-((xs - 30) ** 2 + (ys - 36) ** 2) / 420.0) + 0.02 * xs
    depth = depth[None, None]
    inv = np.linspace(1 / 20.0, 1 / 6.0, D).reshape(1, D, 1, 1)       # index 0 = far
    depth_values = np.broadcast_to(1 / inv, (1, D, H, W)).copy()
    k = np.arange(D).reshape(1, D, 1, 1)
    true_index = (1 / depth - inv[:, :1]) / (inv[:, 1:2] - inv[:, :1])
    blob = ((xs - 16) ** 2 + (ys - 40) ** 2 < 11**2)[None, None]      # confident but wrong
    flat = ((np.abs(xs - 56) < 7) & (np.abs(ys - 20) < 9))[None, None]  # textureless
    wrong_index = (1 / 15.5 - inv[:, :1]) / (inv[:, 1:2] - inv[:, :1])  # collapses to a far plane
    peak_index = np.where(blob, wrong_index, true_index)
    logits = 8.0 * np.exp(-((k - peak_index) ** 2) / (2 * 0.7**2))
    logits = np.where(flat, 0.3 * rng.standard_normal(logits.shape), logits)
    # monocular depth: wrong global scale + smooth low-frequency distortion (+-8%)
    distortion = 1 + 0.08 * (xs - W / 2) / (W / 2) + 0.03 * np.sin(ys / 11.0)
    mono = 0.4 * depth * distortion[None, None]
    return dict(depth=depth, depth_values=depth_values, logits=logits, mono=mono,
                true_index=true_index, blob=blob, flat=flat, k=k)


def index_error(logits, scene, region):
    index = logits.argmax(1)[:, None]
    return np.abs(index - scene["true_index"])[region].mean()


def test_fusion():
    s = make_scene()
    conf, _, _, prob = ref.distribution_stats(s["logits"])
    clean = ~(s["blob"] | s["flat"])
    beta = 1.5
    results = {"mvs only": s["logits"]}

    # v1-like: one global alignment, a bump at the aligned monocular depth
    c0, dc = ref.hyp_coords(s["depth_values"], "inverse")
    mvs_depth = 1 / (c0 + prob.argmax(1)[:, None] * dc)
    anchor, _ = ref.global_anchor(s["mono"], np.ones_like(conf), mvs_depth, conf, c0, dc, 32, "inverse")
    scale = np.abs(s["logits"]).max(1, keepdims=True)
    results["global anchor only (v1-like)"] = s["logits"] + beta * scale * ref.normalized_log_votes(anchor)

    radii = (4, 4, 2, 2, 1, 1)
    for label, reliability in (
        ("consensus, reliability = max-prob", conf),
        ("consensus, reliability from evidence", np.where(s["blob"], 0.1, conf)),
    ):
        fused, _, stats = ref.consensus_fusion(
            s["logits"], s["mono"], s["depth_values"], reliability,
            keep=np.clip(reliability, 0.05, 1.0), beta=beta, radii=radii, probe_radius=8,
        )
        results[label] = fused
        if "max-prob" in label:
            print(
                f"    structure score (probe r=8): clean={stats['structure'][clean].mean():.2f} "
                f"blob={stats['structure'][s['blob']].mean():.2f}"
            )
    print(f"    {'':40s} {'clean':>7s} {'blob':>7s} {'flat':>7s}   (mean |bin error|)")
    table = {}
    for label, logits in results.items():
        row = [index_error(logits, s, region) for region in (clean, s["blob"], s["flat"])]
        table[label] = row
        print(f"    {label:40s} {row[0]:7.2f} {row[1]:7.2f} {row[2]:7.2f}")
    ok = check("fusion: clean region not degraded",
               table["consensus, reliability = max-prob"][0] <= table["mvs only"][0] + 0.05)
    ok &= check("fusion: blob corrected once evidence marks it unreliable",
                table["consensus, reliability from evidence"][1] < 0.3 * table["mvs only"][1])
    ok &= check("fusion: textureless filled better than global anchor",
                table["consensus, reliability = max-prob"][2] < table["global anchor only (v1-like)"][2])
    return ok


# -------------------------------------------------------------- refinement
def look_at(center, target):
    forward = target - center
    forward = forward / np.linalg.norm(forward)
    right = np.cross(np.array([0.0, 1.0, 0.0]), forward)
    right = right / np.linalg.norm(right)
    up = np.cross(forward, right)
    R = np.stack([right, up, forward])
    E = np.eye(4)
    E[:3, :3] = R
    E[:3, 3] = -R @ center
    return E


def render_sphere(K, E, H, W, center, radius):
    rays = ref.pixel_rays(H, W, K).reshape(3, -1)
    R, t = E[:3, :3], E[:3, 3]
    origin = -R.T @ t
    dirs = R.T @ rays                                    # world directions, z_cam = 1
    oc = origin - center
    a = (dirs**2).sum(0)
    b = 2 * (dirs * oc[:, None]).sum(0)
    c = (oc**2).sum() - radius**2
    disc = b**2 - 4 * a * c
    hit = disc > 0
    s = np.where(hit, (-b - np.sqrt(np.clip(disc, 0, None))) / (2 * a), 0.0)
    # background plane z_world = 3 behind the sphere
    s_plane = (3.0 - origin[2]) / dirs[2]
    depth = np.where(hit, s, s_plane)
    return depth.reshape(H, W), hit.reshape(H, W)


def test_refine():
    H, W = 60, 80
    K = np.array([[90.0, 0, W / 2 - 0.5], [0, 90.0, H / 2 - 0.5], [0, 0, 1]])
    target = np.array([0.0, 0.0, 0.0])
    centers = [np.array([0.0, 0.0, -6.0]), np.array([0.25, 0.0, -6.0]), np.array([-1.2, 0.1, -5.9]),
               np.array([1.4, -0.2, -5.8]), np.array([0.3, 1.1, -5.9]), np.array([-0.4, -1.3, -5.9])]
    views = []
    for c in centers:
        E = look_at(c, target)
        depth, hit = render_sphere(K, E, H, W, target, 2.0)
        views.append(dict(K=K, E=E, gt=depth, hit=hit))
    noise = 0.002
    for v in views:
        v["depth"] = v["gt"] * (1 + noise * rng.standard_normal(v["gt"].shape))
        v["sigma"] = np.full_like(v["gt"], noise)
    ref_view = views[0]
    ys, xs = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    blob = (xs - 44) ** 2 + (ys - 30) ** 2 < 8**2
    stripes = (np.round(ref_view["gt"] / 0.05) * 0.05)          # quantised depth -> stripes
    start = np.where(blob, ref_view["gt"] * 1.06, stripes)       # 6% too far inside the blob
    reliability = np.where(blob, 0.15, 0.9)
    sigma_ref = np.where(blob, 0.01, noise)
    mono = 0.4 * ref_view["gt"] * (1 + 0.05 * (xs - W / 2) / W)
    radius_px = np.sqrt((xs - (W / 2 - 0.5)) ** 2 + (ys - (H / 2 - 0.5)) ** 2)
    region_clean = (radius_px < 27) & ~blob
    region_blob = blob
    region_limb = (radius_px >= 29) & ref_view["hit"]

    def rel_err(depth, region):
        return (np.abs(depth - ref_view["gt"]) / ref_view["gt"])[region].mean() * 100

    print(f"    {'':34s} {'clean %':>8s} {'blob %':>8s} {'support(blob)':>14s}")
    print(f"    {'initial':34s} {rel_err(start, region_clean):8.3f} {rel_err(start, region_blob):8.3f}")
    out = {}
    for label, kwargs in (
        ("refine (no mono)", dict()),
        ("refine (+mono structure)", dict(mono=mono)),
    ):
        depth, support, _ = ref.refine_depth(
            start, K, ref_view["E"], views[1:], sigma_ref=sigma_ref, reliability=reliability, **kwargs
        )
        out[label] = (rel_err(depth, region_clean), rel_err(depth, region_blob), support[region_blob].mean())
        print(f"    {label:34s} {out[label][0]:8.3f} {out[label][1]:8.3f} {out[label][2]:14.2f}"
              f"   | support: clean {support[region_clean].mean():.2f}, silhouette {support[region_limb].mean():.2f}")
    # a wrong blob that every source shares cannot be fixed -> support must stay honest
    ok = check("refine: clean region improves", out["refine (no mono)"][0] < 0.7 * rel_err(start, region_clean))
    ok &= check("refine: blob pulled back to the surface", out["refine (+mono structure)"][1] < 0.5)
    return ok


if __name__ == "__main__":
    results = [
        test_transport("inverse"),
        test_transport("linear"),
        test_evidence(),
        test_fusion(),
        test_refine(),
    ]
    print("ALL OK" if all(results) else "SOME CHECKS FAILED")
    sys.exit(0 if all(results) else 1)
