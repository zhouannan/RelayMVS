import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.io import savemat
from scipy.spatial.distance import pdist

from evaluation.cloud import fixed_views, freeze_scene, prepare_views, reference_probes, render_view, shape_metrics
from evaluation.dtu import evaluate_dtu, from_mat, observation_mask, thin_points
from evaluation.screening import SIGNALS, backtest, compare
from evaluation.tanks_laser import laser_score


def write_ply(path, xyz):
    path.parent.mkdir(parents=True, exist_ok=True)
    pts = np.empty(len(xyz), dtype=[(c, "f4") for c in "xyz"])
    for i, c in enumerate("xyz"):
        pts[c] = np.asarray(xyz)[:, i]
    PlyData([PlyElement.describe(pts, "vertex")]).write(str(path))


def plane_scene():
    k = np.array([[100., 2., 12.], [0., 95., 11.], [0., 0., 1.]])
    e = np.array([[0., -1., 0., .2], [1., 0., 0., -.7], [0., 0., 1., .6], [0., 0., 0., 1.]])
    z = np.full((24, 24), 3.)
    y, x = np.indices(z.shape)
    rays = np.column_stack([x.ravel()+.5, y.ravel()+.5, np.ones(z.size)])
    xyz = (3 * rays @ np.linalg.inv(k).T - e[:3, 3]) @ e[:3, :3]
    return k, e, z, xyz


class GeometryTest(unittest.TestCase):
    def test_planes_crop_layers_and_camera_frame(self):
        k, e, z, xyz = plane_scene()
        views, _ = prepare_views([("0", k, e, z, z.shape)])
        good = render_view(xyz, views[0], 1)
        self.assertEqual(good["f_01"], 1)
        cut = render_view(xyz[:len(xyz)//2], views[0], 1)
        self.assertEqual(cut["precision_01"], 1)
        self.assertEqual(cut["recall_01"], .5)
        self.assertGreater(cut["largest_smooth_hole_fraction"], .4)
        toward = xyz @ e[:3, :3].T + e[:3, 3]
        second = (toward * 1.015 - e[:3, 3]) @ e[:3, :3]
        thick = np.vstack([xyz, second])
        counts = np.zeros((3, len(thick)), dtype=int)
        self.assertEqual(render_view(thick, views[0], 1, counts)["smooth_double_layer_fraction"], 1)
        self.assertTrue((counts[2, :len(xyz)] == 1).all())
        self.assertTrue((counts[1, len(xyz):] == 0).all())
        patches = reference_probes(views, 1, 60, 4)
        np.testing.assert_allclose((patches @ e[:3, :3].T + e[:3, 3])[:, 2], 3)
        flat = shape_metrics(xyz, views, 100, 0, 1, 5)
        self.assertLess(flat["thickness_p90_world"], 1e-8)
        self.assertGreater(shape_metrics(thick, views, 100, 0, 1, 5)["thickness_p90_world"], .015)

    def test_invalid_reference_pixels_and_no_overlap(self):
        k, e, z, xyz = plane_scene()
        z[:12, :] = np.nan
        v = prepare_views([("0", k, e, z, z.shape)])[0][0]
        self.assertEqual(render_view(xyz, v, 1)["visible_coverage"], 1)
        r = render_view(xyz + [0, 0, -10], v, 1)
        self.assertEqual(r["f_01"], 0)
        self.assertIsNone(r["front_float_fraction"])

    def test_frozen_and_raw_views_agree(self):
        k, e, z, _ = plane_scene()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); scene = root / "raw/X"; dest = root / "frozen"
            (scene / "depth_est").mkdir(parents=True); (scene / "cams_test").mkdir()
            np.save(scene / "depth_est/0000.npy", z)
            with (scene / "cams_test/0000_cam.txt").open("w") as f:
                f.write("extrinsic\n"); np.savetxt(f, e)
                f.write("\nintrinsic\n"); np.savetxt(f, k)
            _, expected = fixed_views(scene, "depth_est", "cams_test", 3, 2)
            entry = freeze_scene(scene, dest, "depth_est", "cams_test", 3, 2)
            self.assertEqual(expected, entry["sha256"])
            self.assertEqual(fixed_views(dest / "X", "depth_est", "cams_test", 3, 2)[1], expected)
            with self.assertRaises(ValueError):
                fixed_views(dest / "X", "depth_est", "cams_test", 3, 4)


class DtuTest(unittest.TestCase):
    def test_radius_and_matlab_half_rounding(self):
        x = np.array([[0., 0, 0], [.1, 0, 0], [.18, 0, 0], [.5, 0, 0]])
        p = thin_points(x, 12)
        np.testing.assert_array_equal(p, thin_points(x, 12))
        self.assertTrue((pdist(p) > .2).all())
        grid = np.zeros((3, 1, 1), dtype=bool)
        grid[1] = True
        self.assertEqual(observation_mask(np.array([[.5, 0, 0], [-.5, 0, 0]]),
                                          np.zeros((2, 3)), 1., grid).tolist(), [True, False])

    def test_directional_masks_plane_and_outliers(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = Path(tmp)
            write_ply(r / "Points/stl/stl001_total.ply", [[0,0,1], [2,0,1], [4,0,-1], [50,0,1]])
            write_ply(r / "candidate.ply", [[.5,0,1], [2.5,0,1], [4,0,-1]])
            (r / "ObsMask").mkdir()
            mask = np.zeros((62, 5, 5), bool)
            mask[[2,4], 2,3] = True
            savemat(r / "ObsMask/ObsMask1_10.mat", {"BB": [[-1,-2,-2],[60,2,2]], "Res": 1., "ObsMask": mask})
            savemat(r / "ObsMask/Plane1.mat", {"P": [0,0,1,0]})
            row = evaluate_dtu(r / "candidate.ply", r, 1, 3)
            self.assertEqual((row["data_kept"], row["stl_kept"], row["stl_above_plane"]), (2,2,3))
            self.assertAlmostEqual(row["overall_mm"], .5)
            savemat(r / "arch.mat", {"BaseEval": {"cSet": 1, "Ddata": [.5, 20., 3.],
                    "DataInMask": [1,1,0], "Dstl": [.5, .5, 55.], "StlAbovePlane": [1,1,1]}})
            self.assertEqual(from_mat(r / "arch.mat", 1)["overall_mm"], .5)


@unittest.skipUnless(importlib.util.find_spec("open3d"), "optional open3d dependency")
class PublicLaserTest(unittest.TestCase):
    def test_roi_registration_and_directional_coverage(self):
        y, x = np.indices((12, 16))
        xyz = np.column_stack([x.ravel()*.02, y.ravel()*.02,
                               .1 + .0023*np.sin(x.ravel()) + .0031*np.cos(y.ravel())])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_ply(root / "Ignatius.ply", np.vstack([xyz, [2, 2, .1]]))
            crop = {"class_name": "SelectionPolygonVolume", "version_major": 1, "version_minor": 0,
                    "orthogonal_axis": "Z", "axis_min": -1., "axis_max": 1.,
                    "bounding_polygon": [[-1.,-1.,0.],[1.,-1.,0.],[1.,1.,0.],[-1.,1.,0.]]}
            (root / "Ignatius.json").write_text(json.dumps(crop))
            frame = np.diag([2., 2., 2., 1.])
            frame[:3, 3] = [3., -2., 1.]
            np.savetxt(root / "frame.txt", frame)
            write_ply(root / "candidate.ply", (xyz[x.ravel() < 8] - frame[:3, 3]) / 2.)
            with self.assertRaisesRegex(ValueError, "crop"):
                laser_score(root / "candidate.ply", root, "Ignatius", None, False)
            report = laser_score(root / "candidate.ply", root, "Ignatius", root / "frame.txt", True)
            self.assertEqual(report["laser_points_in_eval"], len(xyz))
            self.assertAlmostEqual(report["precision_pct"], 100.)
            self.assertAlmostEqual(report["recall_pct"], 50.)
            self.assertAlmostEqual(report["fscore_pct"], 200./3)


def history(multiplier):
    reports = []
    labels = {"metric": "official_tanks_and_temples_fscore", "runs": {}}
    for j in range(3):
        run = f"r{j}"
        r = {"format":"tanks-depth-screen-v1", "run":run, "split":"advanced", "protocol":{},
             "full_split":False, "scenes":{}}
        labels["runs"][run] = {"directory": "/" + run, "scores": {}}
        for i in range(4):
            scene = f"s{i}"
            f = .2 + .04*i + .01*j
            entry = {"ply": f"/{run}/{scene}.ply", "evidence_sha256": scene, "point_sample_sha256": run,
                     "metrics": {k:f for k in SIGNALS},
                     "views": [dict(view=str(v), f_01=f, recall_01=f, precision_01=f) for v in range(8)]}
            r["scenes"][scene] = entry
            labels["runs"][run]["scores"][scene] = 50. - 9.*i + j*multiplier
        reports.append(r)
    return reports, labels


class ScreeningTest(unittest.TestCase):
    def test_labels_match_split_path_and_recorded_sample(self):
        reports, labels = history(1.)
        labels["split"] = "intermediate"
        with self.assertRaisesRegex(ValueError, "split"):
            backtest(reports, labels)
        labels["split"] = "advanced"
        labels["runs"]["r0"]["directory"] = "/historical/r0"
        labels["runs"]["r0"]["files"] = {"s0": "s0/depth_est.ply"}
        reports[0]["scenes"]["s0"]["ply"] = "/r0/s0/depth_est.ply"
        labels["runs"]["r0"]["sample_sha256"] = {"s0": "changed"}
        with self.assertRaisesRegex(ValueError, "point sample"):
            backtest(reports, labels, path_map=("/historical", "/"))
        labels["runs"]["r0"]["sample_sha256"]["s0"] = "r0"
        self.assertEqual(len(backtest(reports, labels, path_map=("/historical", "/"))["pairs"]), 12)

    def test_within_scene_delta_and_disjoint_holdouts(self):
        reports, labels = history(2.)
        for r in reports:
            r["full_split"] = True
        cal = backtest(reports, labels)
        self.assertEqual(cal["status"], "provisional_delta_supported")
        self.assertEqual(len(cal["complete_package_comparisons"]), 3)
        self.assertEqual(cal["complete_package_comparisons"][0]["official_delta_points"], 2.)
        self.assertEqual(cal["holdouts"]["leave_scene_and_run_out"]["pairs"], 12)
        self.assertAlmostEqual(cal["holdouts"]["leave_scene_and_run_out"]["mae_points"], 0.)
        result = compare(reports[2], reports[0], cal)
        self.assertAlmostEqual(result["estimated_server_delta_points"], 4.)
        self.assertAlmostEqual(result["scenes"]["s0"]["estimated_server_f"], 54.)
        cal["evidence"]["s0"] = "different"
        with self.assertRaises(ValueError):
            compare(reports[2], reports[0], cal)

    def test_failure_to_predict_suppresses_server_estimate(self):
        reports, labels = history(-2.)
        cal = backtest(reports, labels)
        self.assertEqual(cal["status"], "direction_unvalidated")
        self.assertIsNone(compare(reports[2], reports[0], cal)["estimated_server_f"])
        labels["runs"]["r2"]["directory"] = "/other"
        with self.assertRaises(ValueError):
            backtest(reports, labels)
