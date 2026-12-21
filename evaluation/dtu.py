"""DTU Points protocol, matching PointCompareMain and ComputeStat_web."""

import numpy as np
from plyfile import PlyData
from scipy.io import loadmat
from scipy.spatial import cKDTree


def read_points(path):
    vertices = PlyData.read(str(path), mmap=True)["vertex"].data
    if not len(vertices) or not {"x", "y", "z"}.issubset(vertices.dtype.names):
        raise ValueError(f"No XYZ vertices in {path}")
    xyz = np.column_stack([vertices[k] for k in ("x", "y", "z")]).astype(np.float64, copy=False)
    if not np.isfinite(xyz).all():
        raise ValueError(f"Non-finite coordinates in {path}")
    return xyz, len(vertices)


def thin_points(xyz, seed):
    """Random-order greedy 0.2 mm suppression, as in reducePts_haa.m."""
    tree = cKDTree(xyz)
    order = np.random.default_rng(seed).permutation(len(xyz))
    keep = np.ones(len(xyz), dtype=bool)
    for start in range(0, len(order), 4096):
        ids = order[start:start + 4096]
        ids = ids[keep[ids]]
        if not len(ids):
            continue
        balls = tree.query_ball_point(xyz[ids], .2, workers=1, return_sorted=False)
        for i, neighbours in zip(ids, balls):
            if keep[i]:
                keep[neighbours] = False
                keep[i] = True
    return xyz[keep]


def observation_mask(points, bb, resolution, mask):
    # MATLAB round(x + 1) - 1, with half ties away from zero.
    v = (points - bb[0]) / resolution + 1
    idx = (np.sign(v) * np.floor(np.abs(v) + .5)).astype(np.int64) - 1
    inside = ((idx >= 0) & (idx < np.asarray(mask.shape))).all(axis=1)
    accepted = np.zeros(len(points), dtype=bool)
    accepted[inside] = mask[tuple(idx[inside].T)]
    return accepted


def directed_distances(query, target, bb, allowed):
    tree = cKDTree(target)
    # MaxDistCP evaluates query cells with 60 mm sides, beginning at BB(1,:).
    end = bb[0] + 60 * (np.floor((bb[1] - bb[0]) / 60) + 1)
    total, n, distance_sum = 0, 0, 0.0
    for start in range(0, len(query), 200000):
        q = query[start:start + 200000]
        mask = allowed(q)
        total += int(mask.sum())
        q = q[mask & ((q >= bb[0]) & (q < end)).all(axis=1)]
        if len(q):
            d = tree.query(q, k=1, distance_upper_bound=20., workers=4)[0]
            d = d[d < 20.]
            n += len(d)
            distance_sum += d.sum()
    if n == 0:
        raise ValueError("DTU has no inliers below 20 mm in an evaluated direction")
    return float(distance_sum / n), n, total


def result(acc, comp):
    return {"accuracy_mm": acc[0], "completeness_mm": comp[0], "overall_mm": (acc[0] + comp[0]) / 2,
            "data_kept": acc[1], "data_in_mask": acc[2], "stl_kept": comp[1], "stl_above_plane": comp[2]}


def evaluate_dtu(path, gt_root, scan, seed):
    data, raw_count = read_points(path)
    data = thin_points(data, seed)
    gt, _ = read_points(gt_root / "Points/stl" / f"stl{scan:03d}_total.ply")
    obs = loadmat(str(gt_root / "ObsMask" / f"ObsMask{scan}_10.mat"))
    bb, res, mask = obs["BB"], float(obs["Res"].item()), obs["ObsMask"].astype(bool)
    plane = loadmat(str(gt_root / "ObsMask" / f"Plane{scan}.mat"))["P"].ravel()
    if bb.shape != (2, 3) or res <= 0 or plane.size != 4:
        raise ValueError(f"Invalid DTU evaluation geometry for scan{scan}")
    acc = directed_distances(data, gt, bb, lambda q: observation_mask(q, bb, res, mask))
    comp = directed_distances(gt, data, bb, lambda q: (q @ plane[:3] + plane[3]) > 0)
    return dict(result(acc, comp), input_vertices=raw_count, thinned_vertices=len(data), input=str(path))


def from_mat(path, scan):
    data = loadmat(str(path), variable_names=["BaseEval"], squeeze_me=True, struct_as_record=False)["BaseEval"]
    if int(data.cSet) != scan:
        raise ValueError(f"Scan identifier mismatch in {path}")

    def subset(distances, mask):
        d = np.atleast_1d(distances)[np.atleast_1d(mask).astype(bool)]
        used = d[np.isfinite(d) & (d < 20.)]
        if not len(used):
            raise ValueError(f"Empty set below 20 mm in {path}")
        return float(used.mean(dtype=np.float64)), len(used), len(d)

    return dict(result(subset(data.Ddata, data.DataInMask), subset(data.Dstl, data.StlAbovePlane)),
                input=str(path))
