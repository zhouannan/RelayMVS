"""Multi-scale training windows (datasets/supervised.py: choose_window, window_points, source_window)."""

import random
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets.supervised import choose_window, source_window, window_points  # noqa: E402


def camera(tx):
    """Quarter-resolution intrinsics (the dataset convention) and a camera shifted along x."""
    intrinsics = np.array([[100.0, 0.0, 64.0], [0.0, 100.0, 48.0], [0.0, 0.0, 1.0]])
    intrinsics[:2] /= 4.0
    extrinsics = np.eye(4)
    extrinsics[0, 3] = tx
    return intrinsics, extrinsics


class WindowTest(unittest.TestCase):
    def test_reference_window_has_enough_ground_truth(self):
        random.seed(0)
        valid = np.zeros((192, 256), bool)
        valid[:, 192:] = True
        for _ in range(20):
            top, left = choose_window(valid, 64, 64, 0.5, 50)
            self.assertGreaterEqual(valid[top:top + 64, left:left + 64].mean(), 0.5)

    def test_best_try_without_enough_ground_truth(self):
        random.seed(0)
        valid = np.zeros((128, 128), bool)
        valid[:32, :32] = True  # at most a quarter of any window: 0.9 is out of reach
        top, left = choose_window(valid, 64, 64, 0.9, 200)
        self.assertTrue(valid[top:top + 64, left:left + 64].any())

    def test_source_window_follows_the_surface(self):
        random.seed(0)
        depth = np.full((96, 128), 10.0)
        valid = np.ones_like(depth, bool)
        ref_k, ref_e = camera(0.0)
        src_k, src_e = camera(-2.0)  # a plane at depth 10 moves by 100 * -2 / 10 = -20 px
        points = window_points(depth, valid, 16, 32, 64, 64, ref_k, ref_e)
        top, left = source_window(points, src_k, src_e, (96, 128), 64, 64, (0.5, 0.5), 0.0)
        self.assertAlmostEqual(top, 16, delta=1)
        self.assertAlmostEqual(left, 12, delta=1)

    def test_source_window_stays_in_the_frame(self):
        random.seed(0)
        depth = np.full((96, 128), 10.0)
        points = window_points(depth, np.ones_like(depth, bool), 16, 32, 64, 64, *camera(0.0))
        top, left = source_window(points, *camera(20.0), (96, 128), 64, 64, (0.5, 0.5), 0.1)
        self.assertEqual((top, left), (top, 128 - 64))
        self.assertTrue(0 <= top <= 96 - 64)

    def test_fallback_without_ground_truth(self):
        random.seed(0)
        top, left = source_window(np.zeros((4, 0)), *camera(0.0), (96, 128), 64, 64, (0.25, 0.75), 0.0)
        self.assertEqual((top, left), (0, 64))


if __name__ == "__main__":
    unittest.main()
