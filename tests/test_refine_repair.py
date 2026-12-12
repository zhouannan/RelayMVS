"""Repair mode of module 3 (models/consensus_refine.py: freeze_support / freeze_reliability)."""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models import consensus_refine as cr  # noqa: E402


class RepairModeTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        height, width = 24, 32
        intrinsics = torch.tensor([[30.0, 0.0, 16.0], [0.0, 30.0, 12.0], [0.0, 0.0, 1.0]])
        source_pose = torch.eye(4)
        source_pose[0, 3] = -0.1
        self.depth = 2.0 + 0.05 * torch.randn(height, width)
        self.kwargs = dict(
            ref_K=intrinsics,
            ref_E=torch.eye(4),
            sources=[{"K": intrinsics, "E": source_pose, "depth": torch.full((height, width), 2.0),
                      "sigma": torch.full((height, width), 0.01)}],
            sigma_ref=torch.full((height, width), 0.02),
        )

    def test_default_moves_pixels_towards_the_source_surface(self):
        refined, _, _ = cr.refine_depth(self.depth, cfg={"iters": 2}, **self.kwargs)
        self.assertLess(float((refined - 2.0).abs().mean()), float((self.depth - 2.0).abs().mean()))

    def test_frozen_pixels_keep_the_network_depth(self):
        refined, _, _ = cr.refine_depth(self.depth, cfg={"iters": 2, "freeze_support": 0.0}, **self.kwargs)
        self.assertTrue(torch.equal(refined, self.depth))

    def test_untrusted_pixels_are_not_frozen(self):
        reliability = torch.zeros_like(self.depth)
        reliability[:, :16] = 1.0
        refined, _, _ = cr.refine_depth(
            self.depth, reliability=reliability,
            cfg={"iters": 2, "freeze_support": 0.0, "freeze_reliability": 0.5}, **self.kwargs)
        self.assertTrue(torch.equal(refined[:, :16], self.depth[:, :16]))
        self.assertFalse(torch.equal(refined[:, 16:], self.depth[:, 16:]))


if __name__ == "__main__":
    unittest.main()
