"""Tests of the precision supervision: loss, ground-truth registration, parameter groups.

Run from the repository root:  python -m unittest tests.test_precision_training -v
"""

import unittest

import numpy as np
import torch

from datasets.supervised import resize_depth, resize_nearest
from models.checkpoint import V2_KEY
from models.losses import precision_losses
from models.module import peak_regression


def stage(height=12, width=16, bins=4, seed=0):
    """Last-stage outputs whose regressed depth is the truth plus a known error in intervals."""
    generator = torch.Generator().manual_seed(seed)
    truth = 600.0 + 40.0 * torch.rand(2, height, width, generator=generator)
    interval = torch.tensor([2.5, 3.0])
    error = 0.4 * torch.randn(2, height, width, generator=generator)
    error[0, :3] = 2.5                                  # another mode: no sub-interval supervision
    centre = truth + error * interval[:, None, None]
    offsets = (torch.arange(bins, dtype=torch.float32) - (bins - 1) / 2).view(1, bins, 1, 1)
    values = centre.unsqueeze(1) + offsets * interval[:, None, None, None]
    logits = torch.zeros(2, bins, height, width, requires_grad=True)   # uniform: expectation = centre
    return dict(prob_volume=torch.softmax(logits, dim=1), depth_values=values), logits, truth, interval, error


class PrecisionLossTest(unittest.TestCase):
    def test_inlier_l1_in_intervals(self):
        outputs, logits, truth, interval, error = stage()
        mask = torch.ones_like(truth)
        mask[1, :, :4] = 0
        losses = precision_losses("stage4", outputs, truth, mask, interval, {"regressed": 2.0, "clip": 1.0})
        self.assertEqual(set(losses), {"stage4_precision"})
        keep = (mask > 0.5) & (error.abs() < 1.0)
        self.assertAlmostEqual(losses["stage4_precision"].item(), 2.0 * error.abs()[keep].mean().item(), places=4)
        losses["stage4_precision"].backward()
        self.assertGreater(float(logits.grad[:, :, 4:, 4:].abs().sum()), 0.0)
        self.assertEqual(float(logits.grad[0, :, :3].abs().sum()), 0.0)      # the other mode
        self.assertEqual(float(logits.grad[1, :, :, :4].abs().sum()), 0.0)   # masked

    def test_surface_term_uses_the_window_and_the_inliers_of_the_input(self):
        outputs, _, truth, interval, error = stage()
        window = (2, 5, 6, 8)
        crop = (slice(None), slice(2, 8), slice(5, 13))
        scalar = torch.tensor(0.0, requires_grad=True)
        outputs["surface_window"] = window
        outputs["surface_depth"] = truth[crop] + (0.25 + scalar) * interval[:, None, None]
        losses = precision_losses("stage4", outputs, truth, torch.ones_like(truth), interval,
                                  {"regressed": 1.0, "surface": 1.0})
        self.assertEqual(set(losses), {"stage4_precision", "stage4_surface"})
        self.assertAlmostEqual(losses["stage4_surface"].item(), 0.25, places=4)
        losses["stage4_surface"].backward()
        self.assertGreater(float(scalar.grad.abs()), 0.0)

    def test_no_inlier_gives_an_attached_zero(self):
        outputs, logits, truth, interval, _ = stage()
        losses = precision_losses("stage4", outputs, truth, torch.zeros_like(truth), interval, {"regressed": 1.0})
        self.assertEqual(losses["stage4_precision"].item(), 0.0)
        losses["stage4_precision"].backward()
        self.assertEqual(float(logits.grad.abs().sum()), 0.0)


class GroundTruthRegistrationTest(unittest.TestCase):
    def check(self, source, target):
        (height, width), (rows, cols) = source, target
        ys, xs = np.meshgrid(np.arange(height, dtype=np.float64), np.arange(width, dtype=np.float64), indexing="ij")
        plane = lambda x, y: 700.0 + 0.21 * x + 0.13 * y
        depth = plane(xs, ys)
        depth[:, width // 2:] += 40.0                       # depth edge
        mask = np.ones(source, dtype=bool)
        mask[40:60, 80:120] = False                         # hole
        depth = np.where(mask, depth, 0).astype(np.float32)
        yo, xo = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
        cx, cy = (xo + 0.5) * width / cols - 0.5, (yo + 0.5) * height / rows - 0.5   # centre of the area an output pixel shows
        exact = plane(cx, cy) + 40.0 * (cx >= width // 2 - 0.5)
        smooth = (np.abs(cx - (width // 2 - 0.5)) > 3) & ~((cy > 36) & (cy < 64) & (cx > 76) & (cx < 124))
        out, out_mask = resize_depth(depth, mask, (cols, rows))
        self.assertEqual((out.dtype, out_mask.dtype, out.shape), (np.float32, np.float32, target))
        self.assertLess(np.abs(out - exact)[smooth].max(), 0.03)
        self.assertLess(abs(np.mean((out - exact)[smooth])), 1e-3)
        self.assertTrue((out_mask[smooth] == 1).all())
        self.assertTrue((out_mask[(cy > 44) & (cy < 56) & (cx > 84) & (cx < 116)] == 0).all())
        on_edge = (np.abs(cx - (width // 2 - 0.5)) <= 1.5) & (cy < 30)
        side = np.minimum(np.abs(out - plane(cx, cy)), np.abs(out - plane(cx, cy) - 40.0))
        self.assertTrue(on_edge.any())
        self.assertLess(side[on_edge].max(), 0.5)           # one side or the other, never a blend
        legacy = resize_nearest(depth, (cols, rows), False)
        return float(np.mean((legacy - exact)[smooth])), float(np.mean((resize_nearest(depth, (cols, rows), True) - exact)[smooth]))

    def test_area_mean_is_at_the_centre_for_both_training_scales(self):
        legacy, nearest = self.check((600, 800), (256, 320))     # 2.5x, as DTU 1200x1600 -> 512x640
        self.assertLess(legacy, -0.3)                            # one source pixel towards the origin
        self.assertLess(abs(nearest), 0.02)
        legacy, nearest = self.check((384, 512), (192, 256))     # 2x, as BlendedMVS 1536x2048 -> 768x1024
        self.assertLess(legacy, -0.15)                           # half a source pixel on one side ...
        self.assertGreater(nearest, 0.15)                        # ... or on the other

    def test_same_size_is_untouched(self):
        depth = np.random.default_rng(0).uniform(1, 2, (24, 32)).astype(np.float32)
        mask = depth > 1.2
        out, out_mask = resize_depth(np.where(mask, depth, 0).astype(np.float32), mask, (32, 24))
        np.testing.assert_array_equal(out, np.where(mask, depth, 0).astype(np.float32))
        np.testing.assert_array_equal(out_mask, mask.astype(np.float32))


class PeakReadoutTest(unittest.TestCase):
    def curve(self, scale, spacing="inverse"):
        """Gaussian matching curves of a given sharpness with the peak at a known sub-bin position."""
        generator = torch.Generator().manual_seed(1)
        position = 0.6 + 1.8 * torch.rand(2, 1, 8, 10, generator=generator)
        k = torch.arange(4, dtype=torch.float32).view(1, 4, 1, 1)
        start = 1 / 700.0 + 2e-6 * torch.rand(2, 1, 8, 10, generator=generator)
        step = -3e-6 * (1 + 0.2 * torch.rand(2, 1, 8, 10, generator=generator))
        coord, target = start + k * step, start + position * step
        if spacing == "inverse":
            values, truth = 1.0 / coord, (1.0 / target).squeeze(1)
        else:
            values, truth = 1e6 * coord, (1e6 * target).squeeze(1)
        return -scale * (k - position) ** 2, values, truth

    def test_peak_does_not_depend_on_the_sharpness_of_the_curve(self):
        for spacing in ("inverse", "linear"):
            for scale in (0.5, 2.0, 8.0, 30.0):
                logits, values, truth = self.curve(scale, spacing)
                width = (values[:, 1] - values[:, 0]).abs()
                error = (peak_regression(logits, values, spacing) - truth).abs() / width
                self.assertLess(float(error.max()), 2e-3, (spacing, scale))
        logits, values, truth = self.curve(30.0)
        width = (values[:, 1] - values[:, 0]).abs()
        expectation = (torch.softmax(logits, dim=1) * values).sum(dim=1)
        self.assertGreater(float(((expectation - truth).abs() / width).mean()), 0.15)   # snapped to the bin centre

    def test_range_ends_flat_curves_and_gradients(self):
        logits, values, truth = self.curve(4.0)
        logits = logits.clone()
        logits[0, :, 0, 0] = torch.tensor([9.0, 1.0, 0.0, 0.0])      # best bin at the near end
        logits[0, :, 0, 1] = torch.tensor([0.0, 0.0, 1.0, 9.0])      # best bin at the far end
        logits[0, :, 0, 2] = 0.0                                     # flat
        logits.requires_grad_(True)
        depth = peak_regression(logits, values)
        self.assertTrue(bool(torch.isfinite(depth).all()))
        low, high = values.amin(dim=1), values.amax(dim=1)
        self.assertTrue(bool(((depth >= low - 1e-3) & (depth <= high + 1e-3)).all()))
        ((depth - truth).abs() / truth).mean().backward()
        self.assertTrue(bool(torch.isfinite(logits.grad).all()))
        self.assertGreater(float(logits.grad.abs().sum()), 0.0)

    def test_loss_uses_the_depth_the_model_returns(self):
        outputs, _, truth, interval, _ = stage()
        outputs["depth_regressed"] = truth + 0.5 * interval[:, None, None]
        losses = precision_losses("stage4", outputs, truth, torch.ones_like(truth), interval, {"regressed": 1.0})
        self.assertAlmostEqual(losses["stage4_precision"].item(), 0.5, places=4)


class ParameterGroupTest(unittest.TestCase):
    def test_new_parameters_are_recognised_by_module(self):
        names = {"fusions.0.consensus.gate.body.0.weight": "consensus", "fusions.3.reliability_head.head.bias": "reliability_head",
                 "fusions.1.view_gate.net.0.weight": "view_gate", "surface_refine.log_tau": "surface_refine"}
        for name, module in names.items():
            self.assertEqual(V2_KEY.match(name).group(1), module)
        for name in ("fusions.0.cost_reg.conv1.weight", "vit.blocks.0.attn.qkv.weight", "fusions.0.alpha_net.head.weight",
                     "decoder.surface_refine.x"):
            self.assertIsNone(V2_KEY.match(name))


if __name__ == "__main__":
    unittest.main()
