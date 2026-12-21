import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from infer import configure, parse_args
from models.handoff import HandoffConfig


class ReleaseTests(unittest.TestCase):
    required = ["--testpath", ".", "--testlist", "test.txt", "--model", "model.pth", "--outdir", "outputs"]

    def test_default_inference_settings(self):
        args = parse_args(self.required + ["--dataset", "eth3d"])
        self.assertTrue(args.lsh)
        self.assertTrue(args.remeasurement)
        self.assertEqual((args.num_view, args.max_h, args.max_w), (11, 1600, 2432))
        self.assertEqual(args.refine_iters, 0)
        arch = json.loads(Path(args.config).read_text())["arch"]["args"]
        self.assertEqual(arch["ndepths"], [32, 16, 8, 4])
        self.assertTrue(arch["evidence"]["enabled"])
        self.assertTrue(arch["consensus_fusion"]["enabled"])
        self.assertEqual(arch["consensus_fusion"]["enabled_stages"], [1, 2, 3])
        self.assertFalse(arch["surface_refine"]["enabled"])

    @patch.dict(os.environ, {}, clear=False)
    def test_inference_options(self):
        for flags, stages, spacing in [
            ([], (1, 2, 3), "0.5"),
            (["--no-lsh"], None, "0.5"),
            (["--no-remeasurement"], (1, 2, 3), "0"),
            (["--no-lsh", "--no-remeasurement"], None, "0"),
        ]:
            with self.subTest(flags=flags):
                args = parse_args(self.required + flags)
                configure(lsh=args.lsh, remeasurement=args.remeasurement)
                cfg = HandoffConfig.from_env()
                self.assertEqual(cfg.stages if cfg else None, stages)
                self.assertEqual(os.environ["RELAYMVS_REMEASURE"], spacing)

    def test_input_sizes(self):
        for name, expected in [
            ("tt", (20, 1088, 1920)),
            ("dtu", (5, 1152, 1536)),
            ("eth3d", (11, 1600, 2432)),
        ]:
            with self.subTest(dataset=name):
                args = parse_args(self.required + ["--dataset", name])
                self.assertEqual((args.num_view, args.max_h, args.max_w), expected)
                self.assertTrue(args.lsh and args.remeasurement)

    def test_view_overrides(self):
        args = parse_args(self.required + ["--dataset", "tt", "--max_h", "768", "--num_view", "8"])
        self.assertEqual((args.num_view, args.max_h, args.max_w), (8, 768, 1920))
