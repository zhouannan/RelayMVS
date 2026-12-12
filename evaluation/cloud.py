"""Fixed-camera depth evidence and local shape diagnostics for fused point clouds."""

import hashlib
import os
import tempfile
from pathlib import Path

import numpy as np
from plyfile import PlyData
from scipy import ndimage
from scipy.spatial import cKDTree


def read_points(path, limit=None, seed=0):
    vertices = PlyData.read(str(path), mmap=True)["vertex"].data
    n = len(vertices)
    if not n or not {"x", "y", "z"}.issubset(vertices.dtype.names):
        raise ValueError(f"No XYZ vertices in {path}")
    if limit is not None and n > limit:
        # One uniform draw per stratum spans the entire file, including its tail.
        edges = np.arange(limit + 1, dtype=np.int64) * n // limit
        rng = np.random.default_rng(seed)
        vertices = vertices[edges[:-1] + (rng.random(limit) * np.diff(edges)).astype(np.int64)]
    xyz = np.column_stack([vertices[k] for k in ("x", "y", "z")]).astype(np.float64, copy=False)
    if not np.isfinite(xyz).all():
        raise ValueError(f"Non-finite coordinates in {path}")
    return xyz, n


def read_camera(path):
    lines = [s.strip() for s in path.read_text().splitlines()]
    ext = np.loadtxt(lines[lines.index("extrinsic") + 1:][:4])
    intr = np.loadtxt(lines[lines.index("intrinsic") + 1:][:3])
    if (ext.shape != (4, 4) or intr.shape != (3, 3) or not np.isfinite(ext).all()
            or not np.isfinite(intr).all() or not np.allclose(ext[3], [0, 0, 0, 1])
            or not np.allclose(intr[2], [0, 0, 1]) or min(intr[0, 0], intr[1, 1]) <= 0):
        raise ValueError(f"Invalid world-to-camera matrix or intrinsics in {path}")
    return intr, ext


def raw_depths(scene_dir, depth_folder, camera_folder, view_count, stride):
    paths = sorted((scene_dir / depth_folder).glob("*.npy"))
    if not paths:
        raise FileNotFoundError(f"No fixed reference depths under {scene_dir / depth_folder}")
    indices = np.linspace(0, len(paths) - 1, min(view_count, len(paths)), dtype=int)
    for i in indices:
        path = paths[i]
        raw = np.load(path, mmap_mode="r", allow_pickle=False)
        if raw.ndim != 2 or min(raw.shape) < stride:
            raise ValueError(f"Expected a 2-D depth map at least one tile wide: {path}")
        k, e = read_camera(scene_dir / camera_folder / (path.stem + "_cam.txt"))
        # Fusion backprojects pixel centres at (u+.5,v+.5). Use the same native
        # grid and tile boundaries for projection and sampling of reference Z.
        h, w = np.array(raw.shape) // stride
        offset = stride // 2
        depth = np.array(raw[offset:h*stride:stride, offset:w*stride:stride], dtype=np.float64)
        yield path.stem, k, e, depth, raw.shape


def prepare_views(samples):
    fingerprint = hashlib.sha256()
    views = []
    for name, k, e, depth, native_shape in samples:
        valid = np.isfinite(depth) & (depth > 0)
        if not valid.any():
            raise ValueError(f"No positive reference depths in sampled grid for view {name}")
        depth[~valid] = 0
        lo = ndimage.minimum_filter(np.where(valid, depth, np.inf), 3, mode="constant", cval=np.inf)
        hi = ndimage.maximum_filter(depth, 3, mode="constant", cval=0)
        smooth = ndimage.binary_erosion(valid, structure=np.ones((3, 3))) & ((hi - lo) < .02 * depth)
        for item in (name.encode() + b"\0", np.asarray(native_shape, dtype="<i8"),
                     k.astype("<f8"), e.astype("<f8"), depth.astype("<f8")):
            fingerprint.update(item)
        views.append((name, k, e, depth, valid, smooth))
    return views, fingerprint.hexdigest()


def fixed_views(scene_dir, depth_folder, camera_folder, view_count, stride):
    cache = scene_dir.with_name(scene_dir.name + ".npz")
    if not cache.is_file():
        return prepare_views(raw_depths(scene_dir, depth_folder, camera_folder, view_count, stride))
    with np.load(cache, allow_pickle=False) as data:
        if (str(data["format"]) != "fixed-depth-v1" or int(data["views"]) != view_count
                or int(data["stride"]) != stride or str(data["depth_folder"]) != depth_folder
                or str(data["camera_folder"]) != camera_folder):
            raise ValueError(f"Sampling settings differ from frozen evidence {cache}")
        views, digest = prepare_views((str(name), data["K"][i], data["E"][i], data[f"z{i}"], data["hw"][i])
                                      for i, name in enumerate(data["ids"]))
        if digest != str(data["sha256"]):
            raise ValueError(f"Reference fingerprint mismatch in {cache}")
        return views, digest


def freeze_scene(scene_dir, dest, depth_folder, camera_folder, view_count, stride):
    samples = list(raw_depths(scene_dir, depth_folder, camera_folder, view_count, stride))
    _, digest = prepare_views(samples)
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / (scene_dir.name + ".npz")
    if target.exists():
        _, old = fixed_views(dest / scene_dir.name, depth_folder, camera_folder, view_count, stride)
        if old != digest:
            raise FileExistsError(f"Reference changed. Choose a new evidence directory for {target}")
    else:
        with tempfile.NamedTemporaryFile(dir=dest, suffix=".npz", delete=False) as handle:
            tmp = Path(handle.name)
        try:
            np.savez_compressed(tmp, format="fixed-depth-v1", sha256=digest, stride=stride, views=view_count,
                                depth_folder=depth_folder, camera_folder=camera_folder,
                                ids=[s[0] for s in samples], K=[s[1] for s in samples], E=[s[2] for s in samples],
                                hw=[s[4] for s in samples], **{f"z{i}": s[3] for i, s in enumerate(samples)})
            if os.name == "posix":
                tmp.chmod(0o640)
            os.replace(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)
    return {"sha256": digest, "views": [s[0] for s in samples], "bytes": target.stat().st_size}


def ratio(a, b):
    return float(a / b) if b else None


def harmonic(p, r):
    return 2 * p * r / (p + r) if p + r else 0.0


def render_view(points, view, stride, visibility=None):
    view_id, k, e, target, valid, smooth = view
    h, w = target.shape
    cam = points @ e[:3, :3].T + e[:3, 3]
    positive = np.flatnonzero(cam[:, 2] > 0)
    cam = cam[positive]
    uvz = cam @ k.T
    uv = uvz[:, :2] / (uvz[:, 2:3] * stride)
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    tiles = uv[inside].astype(np.int64)
    pix = tiles[:, 1] * w + tiles[:, 0]
    z = cam[inside, 2]
    if visibility is not None:
        ids = positive[inside]
        measured = target.ravel()[pix]
        judged = valid.ravel()[pix]
        visible = judged & (z <= 1.01 * measured)
        # Occluded points may be supported from another camera. A point
        # in front of the fixed surface is a free-space contradiction.
        visibility[0, ids[judged]] += 1
        visibility[1, ids[visible]] += 1
        visibility[2, ids[visible & (z >= .99 * measured)]] += 1
    z1 = np.full(h*w, np.inf)
    np.minimum.at(z1, pix, z)
    behind = z > z1[pix] * 1.002
    z2 = np.full(h*w, np.inf)
    np.minimum.at(z2, pix[behind], z[behind])
    z1, z2 = z1.reshape(h, w), z2.reshape(h, w)
    overlap = valid & np.isfinite(z1)
    count = int(overlap.sum())
    eligible = int(valid.sum())
    agree = np.zeros_like(valid)
    row = {"view": view_id, "valid_pixels": eligible, "overlap_pixels": count,
           "visible_coverage": count / eligible}
    for tolerance, suffix in ((.005, "005"), (.02, "02"), (.01, "01")):
        agree = overlap & (np.abs(z1 - target) < tolerance * target)
        matches = int(agree.sum())
        p = matches / count if count else 0.0
        r = matches / eligible
        row.update({"matches_" + suffix: matches, "precision_" + suffix: p,
                    "recall_" + suffix: r, "f_" + suffix: harmonic(p, r)})
    smooth_hit = smooth & overlap
    # Only close layers on locally smooth reference surfaces near the first return.
    near_surface = smooth & agree
    close_double = near_surface & np.isfinite(z2) & (z2 <= 1.02 * z1)
    missing = smooth & ~agree
    components, number = ndimage.label(missing)
    largest = np.bincount(components.ravel())[1:].max() if number else 0
    row.update({
        "front_float_fraction": ratio((overlap & (z1 < .99 * target)).sum(), count),
        "smooth_double_layer_fraction": ratio(close_double.sum(), near_surface.sum()),
        "smooth_visible_coverage": ratio(smooth_hit.sum(), smooth.sum()),
        "largest_smooth_hole_fraction": ratio(largest, smooth.sum()),
    })
    return row


def reference_probes(views, stride, query_count, seed):
    rng = np.random.default_rng(seed)
    probes = []
    for i, (_, k, e, depth, _, smooth) in enumerate(views):
        count = query_count // len(views) + int(i < query_count % len(views))
        valid = np.flatnonzero(smooth)
        y, x = np.unravel_index(rng.choice(valid, size=min(count, len(valid)), replace=False), depth.shape)
        uv1 = np.column_stack([x*stride + stride//2 + .5, y*stride + stride//2 + .5, np.ones(len(x))])
        cam = (uv1 @ np.linalg.inv(k).T) * depth[y, x, None]
        probes.append((cam - e[:3, 3]) @ np.linalg.inv(e[:3, :3]).T)
    return np.concatenate(probes)


def shape_metrics(points, views, query_count, seed, stride, radius_px):
    if len(points) < 25:
        raise ValueError("Shape diagnostics need at least 25 points")
    rng = np.random.default_rng(seed)
    queries = points[rng.choice(len(points), min(query_count, len(points)), replace=False)]
    tree = cKDTree(points)
    distances = tree.query(queries, k=[25], workers=4)[0]
    radius = distances[:, -1]
    if not (radius > 0).any():
        raise ValueError("Degenerate point sample")
    log_radius = np.log(np.maximum(radius, np.finfo(float).tiny))
    median = np.median(log_radius)
    mad = np.median(np.abs(log_radius - median))
    footprint = np.median([np.median(z[valid]) / np.sqrt(k[0, 0] * k[1, 1])
                           for _, k, _, z, valid, _ in views])
    probes = reference_probes(views, stride, query_count, seed)
    # Every model is tested at the same surface locations and in spheres with
    # the same world radius. Count absent patches as lost coverage.
    eigenvalues = []
    for start in range(0, len(probes), 128):
        neighbours = tree.query_ball_point(probes[start:start + 128], r=footprint * radius_px, workers=4)
        for ids in neighbours:
            if len(ids) < 8:
                continue
            if len(ids) > 128:
                ids = rng.choice(ids, 128, replace=False)
            patch = points[ids]
            centred = patch - patch.mean(axis=0)
            ev = np.maximum(np.linalg.eigvalsh(centred.T @ centred / len(patch)), 0)
            if ev[2] > 0:
                eigenvalues.append(ev)
    eig = np.asarray(eigenvalues)
    thickness = float(np.quantile(np.sqrt(eig[:, 0]), .90)) if len(eig) else None
    return {
        "native_pixel_footprint_world": float(footprint),
        "patch_radius_world": float(footprint * radius_px),
        "reference_patches": len(probes), "covered_patches": len(eig),
        "patch_coverage": ratio(len(eig), len(probes)),
        "thickness_p90_world": thickness, "thickness_p90_native_px": thickness / footprint if len(eig) else None,
        "planarity_p50": float(np.median((eig[:, 1] - eig[:, 0]) / eig[:, 2])) if len(eig) else None,
        "surface_variation_p90": float(np.quantile(eig[:, 0] / eig.sum(axis=1), .9)) if len(eig) else None,
        "spacing_24nn_p90_native_px": float(np.quantile(radius, .9) / footprint),
        "isolated_fraction": float(np.mean(log_radius > median + 3 * 1.4826 * mad)),
    }


def evaluate_cloud(path, evidence, protocol):
    views, digest = fixed_views(evidence, protocol["depth_folder"], protocol["camera_folder"],
                                protocol["views"], protocol["stride"])
    points, total = read_points(path, protocol["sample_points"], protocol["seed"])
    visibility = np.zeros((3, len(points)), dtype=np.int32)
    rows = [render_view(points, v, protocol["stride"], visibility) for v in views]
    metrics = {}
    for key in rows[0]:
        if key != "view" and not key.startswith(("matches_", "valid_pixels", "overlap_pixels")):
            values = [r[key] for r in rows if r[key] is not None]
            metrics[key] = float(np.mean(values)) if values else None
    metrics.update(shape_metrics(points, views, protocol["pca_points"], protocol["seed"],
                                 protocol["stride"], protocol["radius_px"]))
    seen, testable, supported = visibility
    metrics.update({"point_support_any": ratio((supported > 0).sum(), (testable > 0).sum()),
                    "point_support_two_views": ratio((supported >= 2).sum(), (testable >= 2).sum()),
                    "unseen_point_fraction": float(np.mean(seen == 0)),
                    "untestable_point_fraction": float(np.mean(testable == 0))})
    cache = evidence.with_name(evidence.name + ".npz")
    return {"ply": str(Path(path).resolve()), "bytes": path.stat().st_size, "vertices": total,
            "sampled_vertices": len(points), "point_sample_sha256": hashlib.sha256(points.tobytes()).hexdigest(),
            "evidence": str((cache if cache.is_file() else evidence).resolve()),
            "evidence_sha256": digest, "metrics": metrics, "views": rows}
