"""Tests of the reliability-adaptive cascade range, the training monitor and the photometric jitter.

Run from the repository root:  python -m unittest tests.test_adaptive_range -v
"""

import random
import unittest
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from datasets.supervised import IMAGENET_MEAN, IMAGENET_STD, photometric_jitter, resize_nearest
from models.adaptive_range import range_scale, schedule_adaptive_inverse_range
from models.module import init_inverse_range, schedule_inverse_range
from trainer.incremental import Monitor, module_stats, range_ramp


def previous_stage(batch=2, bins=8, height=6, width=10):
    torch.manual_seed(0)
    near = torch.full((batch, height, width), 2.0)
    far = torch.full((batch, height, width), 9.0)
    hypotheses = init_inverse_range(torch.stack((near, far), dim=-1), bins, "cpu", torch.float32, height, width)
    depth = 3.0 + 3.0 * torch.rand(batch, height, width)
    return depth, hypotheses


class AdaptiveRangeTest(unittest.TestCase):
    def test_unit_scale_is_the_fixed_schedule(self):
        depth, hypotheses = previous_stage()
        fixed = schedule_inverse_range(depth, hypotheses, 4, 1.5, 12, 20)
        for scale in (None, torch.ones_like(depth)):
            adaptive = schedule_adaptive_inverse_range(depth, hypotheses, 4, 1.5, 12, 20, scale=scale)
            self.assertTrue(torch.equal(fixed, adaptive))

    def test_scale_widens_around_the_same_centre(self):
        depth, hypotheses = previous_stage()
        depth = torch.full_like(depth, 4.0)
        fixed = 1.0 / schedule_inverse_range(depth, hypotheses, 4, 1.0, 12, 20)
        wide = 1.0 / schedule_adaptive_inverse_range(
            depth, hypotheses, 4, 1.0, 12, 20, scale=torch.full_like(depth, 2.0))
        torch.testing.assert_close((wide[:, 0] + wide[:, -1]) / 2, (fixed[:, 0] + fixed[:, -1]) / 2)
        torch.testing.assert_close(wide[:, -1] - wide[:, 0], 2.0 * (fixed[:, -1] - fixed[:, 0]), rtol=1e-4, atol=1e-7)

    def test_widening_stays_inside_the_scene(self):
        depth, hypotheses = previous_stage()
        depth = torch.full_like(depth, 2.1)  # close to the near end of the scene
        limits = (torch.full((2,), 1.0 / 9.0), torch.full((2,), 1.0 / 2.0))
        fixed = 1.0 / schedule_inverse_range(depth, hypotheses, 4, 1.0, 12, 20)
        wide = 1.0 / schedule_adaptive_inverse_range(
            depth, hypotheses, 4, 1.0, 12, 20, scale=torch.full_like(depth, 3.0), inverse_limits=limits)
        allowed = torch.maximum(fixed.amax(dim=1), limits[1].view(-1, 1, 1))
        self.assertTrue(bool((wide.amax(dim=1) <= allowed + 1e-6).all()))
        self.assertTrue(bool((wide.amin(dim=1) < fixed.amin(dim=1)).all()))

    def test_scale_follows_spread_and_reliability(self):
        sharp = torch.zeros(1, 8, 2, 2)
        sharp[:, 3] = 1.0
        flat = torch.full((1, 8, 2, 2), 1.0 / 8)
        sure, unsure = torch.ones(1, 2, 2), torch.zeros(1, 2, 2)
        self.assertTrue(torch.equal(range_scale(sharp, sure, 1.0), torch.ones(1, 2, 2)))
        torch.testing.assert_close(range_scale(sharp, unsure, 1.0, max_scale=3.0), torch.full((1, 2, 2), 3.0))
        self.assertTrue(bool((range_scale(flat, sure, 1.0) > 1.5).all()))
        half = range_scale(sharp, torch.full((1, 2, 2), 0.5), 1.0, max_scale=3.0)
        self.assertTrue(bool(((half > 1.0) & (half < 3.0)).all()))
        self.assertTrue(torch.equal(range_scale(sharp, unsure, 1.0, ramp=0.0), torch.ones(1, 2, 2)))
        torch.testing.assert_close(range_scale(sharp, unsure, 1.0, max_scale=3.0, ramp=0.5), torch.full((1, 2, 2), 2.0))

    def test_ramp(self):
        self.assertEqual([range_ramp((500, 1500), u) for u in (0, 500, 1000, 1500, 9000)], [0.0, 0.0, 0.5, 1.0, 1.0])
        self.assertEqual(range_ramp((0, 0), 0), 1.0)


class TrainingToolsTest(unittest.TestCase):
    def test_photometric_jitter_keeps_valid_normalised_images(self):
        random.seed(1)
        torch.manual_seed(1)
        mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        rgb = torch.rand(3, 3, 8, 8)
        out = photometric_jitter((rgb - mean) / std) * std + mean
        self.assertEqual(out.shape, rgb.shape)
        self.assertTrue(bool(torch.isfinite(out).all() and (out >= -1e-5).all() and (out <= 1 + 1e-5).all()))
        change = (out - rgb).abs().mean(dim=(1, 2, 3))
        self.assertTrue(bool((change > 1e-3).all()) and len({round(v, 4) for v in change.tolist()}) == 3)

    def test_centred_ground_truth_follows_the_area_resized_image(self):
        columns = np.tile(np.arange(1600, dtype=np.float32), (1200, 1))  # value = source column
        seen = cv2.resize(columns, (640, 512), interpolation=cv2.INTER_AREA)  # what the network sees
        centred = resize_nearest(columns, (640, 512), True)
        legacy = resize_nearest(columns, (640, 512), False)
        self.assertEqual(centred.shape, (512, 640))
        self.assertLess(float(np.abs(centred - seen).max()), 0.51)
        self.assertGreater(float(np.abs(legacy - seen).mean()), 0.7)
        self.assertTrue(np.array_equal(resize_nearest(columns, (1600, 1200), True), columns))

    def test_monitor_reports_both_modules(self):
        torch.manual_seed(2)
        depth_values = init_inverse_range(torch.tensor([[2.0, 9.0]]), 8, "cpu", torch.float32, 4, 6)
        truth = depth_values[:, 3].clone()
        raw = torch.zeros(1, 8, 4, 6)
        raw[:, 3] = 5.0
        raw[:, :, :2] = 0.0
        raw[:, 6, :2] = 5.0  # the upper half of the image is confidently wrong
        fused = torch.zeros(1, 8, 4, 6)
        fused[:, 3] = 5.0  # the prior repairs it
        reliability = torch.full((1, 4, 6), 0.9)
        reliability[:, :2] = 0.2
        gate = SimpleNamespace(beta=torch.full((1, 1, 4, 6), 0.5), keep=torch.full((1, 1, 4, 6), 0.9))
        stage = dict(raw_logits=raw, prob_volume_pre=fused, depth_values=depth_values, reliability=reliability,
                     consensus=gate, range_scale=torch.full((1, 2, 3), 1.5))
        sample = dict(depth={"stage2": truth}, mask={"stage2": torch.ones(1, 4, 6)})
        stats = module_stats({"stage2": stage}, sample, True)
        self.assertAlmostEqual(stats["s2_raw"], 0.5)
        self.assertAlmostEqual(stats["s2_fused"], 1.0)
        self.assertAlmostEqual(stats["s2_out"], 0.0)
        self.assertAlmostEqual(stats["s2_auc_rel"], 1.0)
        self.assertAlmostEqual(stats["s2_beta"], 0.5)
        self.assertAlmostEqual(stats["s2_keep"], 0.9, places=5)
        self.assertAlmostEqual(stats["s2_scale"], 1.5)
        monitor = Monitor()
        for value in (1.0, 3.0):
            monitor.add({"stage2": torch.tensor(value)}, {"stage2": stage}, sample, True)
        means = monitor.flush()
        self.assertEqual(means["stage2"], 2.0)
        self.assertEqual(means["s2_raw"], 0.5)
        self.assertEqual(monitor.flush(), {})


if __name__ == "__main__":
    unittest.main()
