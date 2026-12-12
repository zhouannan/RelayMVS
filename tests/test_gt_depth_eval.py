"""tools/gt_depth_eval.py: which ground-truth pixels count, and the columns in ground-truth units."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

SPEC = importlib.util.spec_from_file_location(
    "gt_depth_eval", Path(__file__).resolve().parents[1] / "tools" / "gt_depth_eval.py")
gt_depth_eval = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gt_depth_eval)


class SurfaceTest(unittest.TestCase):
    def test_rendered_background_under_a_white_mask(self):
        # The Hunyuan3D renders: background at the largest float16 value, an RGBA mask that is white everywhere.
        truth = np.full((4, 4), 65504.0, np.float32)
        truth[1:3, 1:3] = 2.0
        truth[0, 0] = np.nan
        with tempfile.TemporaryDirectory() as folder:
            mask_path = Path(folder) / "00000000_mask.png"
            cv2.imwrite(str(mask_path), np.full((4, 4, 4), 255, np.uint8))
            surface = gt_depth_eval.surface(truth, mask_path)
        np.testing.assert_array_equal(surface, truth == 2.0)

    def test_mask_still_applies_and_is_optional(self):
        truth = np.full((2, 2), 2.0, np.float32)
        with tempfile.TemporaryDirectory() as folder:
            mask_path = Path(folder) / "00000000_mask.png"
            cv2.imwrite(str(mask_path), np.array([[255, 0], [0, 0]], np.uint8))
            self.assertEqual(gt_depth_eval.surface(truth, mask_path).sum(), 1)
            self.assertEqual(gt_depth_eval.surface(truth, Path(folder) / "missing.png").sum(), 4)


class UnitsTest(unittest.TestCase):
    def test_columns_in_ground_truth_units(self):
        table = {}
        # 0.5, 3 and 10 intervals of 12.5 mm: 6.25, 37.5 and 125 mm.
        gt_depth_eval.add(table, "key", np.array([0.5, 3.0, 10.0]), 0.0125)
        row = table["key"]
        start = len(gt_depth_eval.LIMITS)
        self.assertEqual(row[start:start + len(gt_depth_eval.UNITS)].tolist(), [2, 2, 3])
        self.assertAlmostEqual(row[-4], 13.5 * 0.0125)
        self.assertEqual(row[-2], 1)
        self.assertEqual(row[-1], 3)


if __name__ == "__main__":
    unittest.main()
