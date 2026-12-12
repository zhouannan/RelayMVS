import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from infer import configure, parse_args
from models.handoff import HandoffConfig


class ReleaseTests(unittest.TestCase):
    required = ["--testpath", ".", "--testlist", "test.txt", "--model", "model.pth", "--outdir", "outputs"]

    def test_e_profile_matches_the_model(self):
        args = parse_args(self.required + ["--dataset", "eth3d"])
        self.assertEqual(args.variant, "e")
        self.assertEqual((args.num_view, args.max_h, args.max_w), (11, 1600, 2432))
        self.assertEqual(args.refine_iters, 0)
        arch = json.loads(Path(args.config).read_text())["arch"]["args"]
        self.assertEqual(arch["ndepths"], [32, 16, 8, 4])
        self.assertTrue(arch["evidence"]["enabled"])
        self.assertTrue(arch["consensus_fusion"]["enabled"])
        self.assertEqual(arch["consensus_fusion"]["enabled_stages"], [1, 2, 3])
        self.assertFalse(arch["surface_refine"]["enabled"])

    @patch.dict(os.environ, {}, clear=False)
    def test_switching_variants(self):
        for variant, stages, spacing in [("e", (1, 2, 3), "0.5"), ("c", None, "0.5"), ("r3", None, "0")]:
            configure(variant)
            cfg = HandoffConfig.from_env()
            self.assertEqual(cfg.stages if cfg else None, stages)
            self.assertEqual(os.environ["MRMVS_REMEASURE"], spacing)

    def test_view_overrides(self):
        args = parse_args(self.required + ["--dataset", "tt", "--max_h", "768", "--num_view", "8"])
        self.assertEqual((args.num_view, args.max_h, args.max_w), (8, 768, 1920))
