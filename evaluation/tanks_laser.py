"""Offline T&T P/R/F on public training laser scans in a registered frame."""

import numpy as np


PUBLIC_TAU_M = {"Barn": .010, "Caterpillar": .005, "Church": .025, "Courthouse": .025,
                "Ignatius": .003, "Meetingroom": .010, "Truck": .005}


def laser_score(ply, reference, scene, transform, refine):
    try:
        import open3d as o3d
    except ImportError as exc:
        raise ImportError("tanks-laser uses the optional open3d package") from exc
    tau = PUBLIC_TAU_M[scene]
    matrix = np.eye(4) if transform is None else np.loadtxt(transform)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all() or not np.allclose(matrix[3], [0, 0, 0, 1]):
        raise ValueError("Expected a 4x4 candidate-to-laser transform")
    a = matrix[:3, :3]
    scale_sq = np.trace(a.T @ a) / 3
    if np.linalg.det(a) <= 0 or not np.allclose(a.T @ a / scale_sq, np.eye(3), atol=2e-3):
        raise ValueError("Expected a similarity transform with positive scale")
    gt_file, crop_file = reference / (scene + ".ply"), reference / (scene + ".json")
    for p in (ply, gt_file, crop_file):
        if not p.is_file():
            raise FileNotFoundError(p)
    crop = o3d.visualization.read_selection_polygon_volume(str(crop_file))
    source = o3d.io.read_point_cloud(str(ply))
    gt = o3d.io.read_point_cloud(str(gt_file))
    if not len(source.points) or not np.isfinite(np.asarray(source.points)).all() or not np.isfinite(np.asarray(gt.points)).all():
        raise ValueError("Expected finite nonempty point clouds")
    source.transform(matrix)
    target = crop.crop_point_cloud(gt)
    if not len(target.points):
        raise ValueError("The laser crop is empty")

    def cropped():
        cloud = crop.crop_point_cloud(source)
        if not len(cloud.points):
            raise ValueError("No candidate points in the laser crop. Check pose frame, scale and transform.")
        return cloud

    if refine:
        reg = o3d.pipelines.registration
        for voxel, gate in ((tau, 80*tau), (tau/2, 20*tau), (None, 2*tau)):
            scene_cloud = cropped()
            if voxel:
                s, t = (x.voxel_down_sample(voxel) for x in (scene_cloud, target))
            else:
                s, t = (x.uniform_down_sample(max(1, round(len(x.points) / 4e6))) for x in (scene_cloud, target))
            fit = reg.registration_icp(s, t, gate, np.eye(4), reg.TransformationEstimationPointToPoint(True),
                                       reg.ICPConvergenceCriteria(max_iteration=20))
            if fit.fitness <= 0:
                raise ValueError("Similarity ICP found no correspondences; check the initial transform")
            source.transform(fit.transformation)
            matrix = fit.transformation @ matrix
    s, t = cropped().voxel_down_sample(tau/2), target.voxel_down_sample(tau/2)
    forward = np.asarray(s.compute_point_cloud_distance(t))
    reverse = np.asarray(t.compute_point_cloud_distance(s))
    p, r = float(np.mean(forward < tau)), float(np.mean(reverse < tau))
    fscore = 2 * p * r / (p + r) if p + r else 0.0
    return {"format": "tanks-public-laser-v1", "scene": scene, "threshold_m": tau,
            "voxel_m": tau/2, "precision_pct": 100*p, "recall_pct": 100*r, "fscore_pct": 100*fscore,
            "candidate_points_in_eval": len(forward), "laser_points_in_eval": len(reverse),
            "candidate": str(ply.resolve()), "gt": str(gt_file.resolve()), "crop": str(crop_file.resolve()),
            "input_transform": str(transform.resolve()) if transform else "identity",
            "refined_alignment": refine, "final_candidate_to_laser": matrix.tolist(),
            "open3d": o3d.__version__}
