import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.io import savemat
from scipy.spatial.distance import pdist

from evaluation.dtu import evaluate_dtu, from_mat, observation_mask, thin_points
from evaluation.tanks_laser import laser_score
from tools.evaluate_fusion import markdown


def write_ply(path, xyz):
    path.parent.mkdir(parents=True, exist_ok=True)
    pts = np.empty(len(xyz), dtype=[(c, "f4") for c in "xyz"])
    for i, c in enumerate("xyz"):
        pts[c] = np.asarray(xyz)[:, i]
    PlyData([PlyElement.describe(pts, "vertex")]).write(str(path))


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
            write_ply(r / "reconstruction.ply", [[.5,0,1], [2.5,0,1], [4,0,-1]])
            (r / "ObsMask").mkdir()
            mask = np.zeros((62, 5, 5), bool)
            mask[[2,4], 2,3] = True
            savemat(r / "ObsMask/ObsMask1_10.mat", {"BB": [[-1,-2,-2],[60,2,2]], "Res": 1., "ObsMask": mask})
            savemat(r / "ObsMask/Plane1.mat", {"P": [0,0,1,0]})
            row = evaluate_dtu(r / "reconstruction.ply", r, 1, 3)
            self.assertEqual((row["data_kept"], row["stl_kept"], row["stl_above_plane"]), (2,2,3))
            self.assertAlmostEqual(row["overall_mm"], .5)
            table = markdown({"format": "dtu-points-v1", "scans": {"1": row}, "macro": row})
            self.assertIn("| Mean | 0.50000 | 0.50000 | 0.50000 |", table)
            savemat(r / "RelayMVS_Eval_IJCV_1.mat", {"BaseEval": {"cSet": 1, "Ddata": [.5, 20., 3.],
                    "DataInMask": [1,1,0], "Dstl": [.5, .5, 55.], "StlAbovePlane": [1,1,1]}})
            self.assertEqual(from_mat(r / "RelayMVS_Eval_IJCV_1.mat", 1)["overall_mm"], .5)

            tool = Path(__file__).resolve().parents[1] / "tools" / "evaluate_fusion.py"
            out = r / "result.json"
            subprocess.run([sys.executable, str(tool), "dtu", "--mat-dir", str(r),
                            "--method", "RelayMVS", "--scans", "1", "--out", str(out)],
                           check=True, capture_output=True)
            self.assertEqual(json.loads(out.read_text())["macro"]["overall_mm"], .5)
            self.assertEqual(out.with_suffix(".md").read_text(), table)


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
            write_ply(root / "reconstruction.ply", (xyz[x.ravel() < 8] - frame[:3, 3]) / 2.)
            with self.assertRaisesRegex(ValueError, "crop"):
                laser_score(root / "reconstruction.ply", root, "Ignatius", None, False)
            report = laser_score(root / "reconstruction.ply", root, "Ignatius", root / "frame.txt", True)
            self.assertEqual(report["laser_points_in_eval"], len(xyz))
            self.assertAlmostEqual(report["precision_pct"], 100.)
            self.assertAlmostEqual(report["recall_pct"], 50.)
            self.assertAlmostEqual(report["fscore_pct"], 200./3)
            self.assertIn("| 3 | 100.000 | 50.000 | 66.667 |", markdown(report))
