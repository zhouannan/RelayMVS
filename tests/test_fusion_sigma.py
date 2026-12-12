"""Uncertainty-aware dynamic fusion (misc/fusion.py: warp_src_maps, vis_filter_dynamic rel_scale)."""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import misc.fusion as fusion  # noqa: E402

H, W = 24, 32


def camera(tx):
    cam = torch.zeros(2, 4, 4)
    cam[0] = torch.eye(4)
    cam[0, 0, 3] = tx
    cam[1, :3, :3] = torch.tensor([[50.0, 0.0, 16.0], [0.0, 50.0, 12.0], [0.0, 0.0, 1.0]])
    cam[1, 3, 3] = 1.0
    return cam


class SigmaFusionTest(unittest.TestCase):
    def test_source_map_is_sampled_where_the_reference_lands(self):
        ref_depth = torch.full((1, 1, H, W), 2.0)
        source = torch.full((1, 1, 1, H, W), 3.0)
        warped = fusion.warp_src_maps(ref_depth, source, camera(0.0)[None], camera(0.1)[None, None])
        interior = warped[0, 0, 0, 1:-2, 6:-6]
        self.assertTrue(torch.allclose(interior, torch.full_like(interior, 3.0), atol=1e-4))

    def test_unit_scale_keeps_the_masks_and_a_smaller_one_removes_pixels(self):
        torch.manual_seed(0)
        ref_depth = torch.full((1, 1, H, W), 2.0)
        grid = fusion.get_pixel_grids(H, W).permute(3, 2, 0, 1)[:, :2]  # 1x2xHxW
        reproj = torch.cat([grid.expand(3, 2, H, W), 2.0 + 2e-4 * torch.randn(3, 1, H, W)], dim=1)[None]
        inverse_noise = 1.0 / 1e-4
        plain = fusion.vis_filter_dynamic(ref_depth, reproj, rel_diff_base=inverse_noise)[0]
        same = fusion.vis_filter_dynamic(ref_depth, reproj, rel_diff_base=inverse_noise, rel_scale=torch.ones(1, 1, 1, H, W))[0]
        tight = fusion.vis_filter_dynamic(ref_depth, reproj, rel_diff_base=inverse_noise,
                                          rel_scale=torch.full((1, 1, 1, H, W), 0.25))[0]
        self.assertTrue(torch.equal(plain, same))
        self.assertLess(int(tight.sum()), int(plain.sum()))


if __name__ == "__main__":
    unittest.main()
