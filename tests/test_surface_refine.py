"""Tests of the continuous form of the structure transport (models/surface_refine.py).

Run from the repository root:  python -m unittest tests.test_surface_refine -v
"""

import unittest

import torch

from models.surface_refine import SurfaceRefine, last_stage_bin, ring_offsets

BIN = 3.8e-3      # relative width of a last-stage bin on DTU


def scene(noise=6e-4, height=72, width=96, seed=0, step=0.0):
    """Slanted surface with a relief the monocular depth sees; noisy multi-view depth."""
    generator = torch.Generator().manual_seed(seed)
    ys, xs = torch.meshgrid(torch.arange(height, dtype=torch.float64), torch.arange(width, dtype=torch.float64), indexing="ij")
    truth = 700.0 * (1 + 9e-4 * (xs - width / 2) + 6e-4 * (ys - height / 2)) * (1 + 2e-3 * torch.sin(xs / 7.0) * torch.cos(ys / 5.0))
    truth = truth * (1 + step * (xs >= width // 2))
    mono = 0.37 * truth * (1 + 4e-5 * (xs - width / 2))                      # wrong scale, slightly wrong tilt
    depth = truth * (1 + noise * torch.randn(height, width, generator=generator, dtype=torch.float64))
    maps = dict(truth=truth, mono=mono, depth=depth, sigma=torch.full_like(truth, 2 * noise),
                reliability=torch.full_like(truth, 0.9), bin_rel=torch.full_like(truth, BIN))
    return {key: value.float().unsqueeze(0) for key, value in maps.items()}


def refine(module, s, **changes):
    s = dict(s, **changes)
    return module(s["depth"], s["mono"], s["sigma"], s["reliability"], torch.tensor([1150.0]), s["bin_rel"])


def error(depth, s):
    return ((depth.double() - s["truth"].double()).abs() / s["truth"].double())[..., 6:-6, 6:-6]


class SurfaceRefineTest(unittest.TestCase):
    def test_offsets_come_in_opposite_pairs(self):
        offsets = ring_offsets((1, 2, 4))
        self.assertEqual(len(offsets), 24)
        self.assertEqual(set(offsets), {(-dy, -dx) for dy, dx in offsets})

    def test_noise_on_a_slanted_curved_surface_is_reduced(self):
        s = scene()
        with torch.no_grad():
            out = refine(SurfaceRefine(), s)
        before, after = error(s["depth"], s), error(out["depth"], s)
        self.assertLess(float(after.mean()), 0.4 * float(before.mean()))
        self.assertGreater(float((after < BIN / 8).double().mean()), float((before < BIN / 8).double().mean()) + 0.1)
        self.assertGreater(float(out["gain"].mean()), 0.5)

    def test_without_monocular_depth_nothing_changes(self):
        s = scene()
        with torch.no_grad():
            out = refine(SurfaceRefine(), s, mono=torch.full_like(s["mono"], float("nan")))
        torch.testing.assert_close(out["depth"], s["depth"])
        self.assertEqual(float(out["gain"].abs().max()), 0.0)

    def test_a_precise_pixel_keeps_its_depth(self):
        s = scene()
        with torch.no_grad():
            out = refine(SurfaceRefine(init_shape_error=2e-3), s, sigma=torch.full_like(s["sigma"], 1e-6))
        self.assertLess(float(((out["depth"] - s["depth"]).abs() / s["depth"]).max()), 1e-5)

    def test_a_depth_edge_is_not_smeared(self):
        s = scene(step=0.07)
        with torch.no_grad():
            out = refine(SurfaceRefine(), s)
        band = slice(96 // 2 - 5, 96 // 2 + 5)
        before, after = error(s["depth"], s), error(out["depth"], s)
        columns = slice(band.start - 6, band.stop - 6)
        self.assertLess(float(after[..., columns].max()), 2.0 * float(before[..., columns].max()))
        self.assertLess(float(after[..., columns].mean()), float(before[..., columns].mean()))

    def test_a_pixel_in_another_mode_is_left_to_the_cost_volume(self):
        s = scene()
        depth = s["depth"].clone()
        depth[0, 30:34, 40:44] *= 1 + 3 * BIN           # three bins away from its neighbours
        with torch.no_grad():
            out = refine(SurfaceRefine(), s, depth=depth)
        moved = ((out["depth"] - depth).abs() / depth)[0, 30:34, 40:44]
        self.assertLess(float(moved.max()), 0.35 * BIN)
        around = error(out["depth"], s)[0, 20:24, 30:42]
        self.assertLess(float(around.mean()), float(error(s["depth"], s)[0, 20:24, 30:42].mean()))

    def test_window_matches_the_full_image(self):
        s = scene()
        module = SurfaceRefine(loss_window=(24, 40))
        with torch.no_grad():
            full = refine(module, s)
            for window in ((0, 0, 24, 40), (17, 31, 24, 40), (72 - 24, 96 - 40, 24, 40)):
                part = module(s["depth"], s["mono"], s["sigma"], s["reliability"], torch.tensor([1150.0]), s["bin_rel"], window=window)
                top, left, rows, cols = window
                for key in ("depth", "gain", "update"):
                    torch.testing.assert_close(part[key], full[key][:, top:top + rows, left:left + cols], rtol=1e-6, atol=1e-9)
        top, left, rows, cols = module.training_window(72, 96)
        self.assertTrue(0 <= top <= 72 - rows and 0 <= left <= 96 - cols and (rows, cols) == (24, 40))
        self.assertEqual(SurfaceRefine(loss_window=(256, 320)).training_window(72, 96)[2:], (72, 96))

    def test_gradients_reach_the_four_scalars(self):
        s = scene(step=0.07)
        module = SurfaceRefine()
        out = refine(module, s, reliability=0.3 + 0.6 * torch.rand_like(s["reliability"]))
        ((out["depth"] - s["truth"]).abs() / s["truth"]).mean().backward()
        for name in ("log_sigma_scale", "log_shape_error", "log_slope_error", "log_tau"):
            grad = getattr(module, name).grad
            self.assertIsNotNone(grad, name)
            self.assertTrue(bool(torch.isfinite(grad)), name)
            self.assertGreater(float(grad.abs()), 0.0, name)
        self.assertEqual(set(module.scalars()), {"sigma_scale", "shape_error", "slope_error", "tau"})

    def test_shape_error_switches_the_step_off(self):
        s = scene()
        with torch.no_grad():
            strong = refine(SurfaceRefine(init_shape_error=2e-4), s)
            weak = refine(SurfaceRefine(init_shape_error=1.0), s)
        self.assertGreater(float(strong["gain"].mean()), 0.8)
        self.assertLess(float(weak["gain"].mean()), 1e-4)
        self.assertLess(float(((weak["depth"] - s["depth"]).abs() / s["depth"]).max()), 1e-6)

    def test_last_stage_bin(self):
        values = torch.tensor([10.0, 10.2, 10.4, 10.6]).view(1, 4, 1, 1).expand(1, 4, 2, 3)
        width = last_stage_bin(values, torch.full((1, 2, 3), 10.0))
        torch.testing.assert_close(width, torch.full((1, 2, 3), 0.02))


if __name__ == "__main__":
    unittest.main()
