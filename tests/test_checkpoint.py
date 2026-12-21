import tempfile
import unittest
from pathlib import Path

import torch

from models.alpha_fusion import AlphaNet
from models.checkpoint import alpha_keys, checkpoint_state, load_model_checkpoint


class CheckpointTest(unittest.TestCase):
    def test_base_initialization_and_trained_inference_are_distinct(self):
        model = torch.nn.Module()
        model.base = torch.nn.Linear(2, 2)
        stage = torch.nn.Module()
        stage.view_gate = torch.nn.Linear(2, 1)
        model.fusions = torch.nn.ModuleList([stage])
        base = {k: v for k, v in model.state_dict().items() if k.startswith("base.")}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights.pth"
            torch.save({"model": base, "epoch": 10}, path)
            fresh = model.fusions[0].view_gate.weight.clone()
            report = load_model_checkpoint(model, path, base_initialization=True)
            self.assertEqual(set(report["missing_keys"]), {"fusions.0.view_gate." + k for k in ("weight", "bias")})
            torch.testing.assert_close(model.fusions[0].view_gate.weight, fresh)
            with self.assertRaisesRegex(RuntimeError, "missing required"):
                load_model_checkpoint(model, path)
            torch.save({"model": model.state_dict()}, path)
            self.assertEqual(load_model_checkpoint(model, path)["missing_keys"], [])
            with self.assertRaisesRegex(ValueError, "plain MVSFormer"):
                load_model_checkpoint(model, path, base_initialization=True)
            torch.save({"model": {"base.weight": base["base.weight"]}}, path)
            with self.assertRaisesRegex(RuntimeError, "base.bias"):
                load_model_checkpoint(model, path, base_initialization=True)

    def test_extract_alpha_weights_and_strip_module_prefix(self) -> None:
        source = AlphaNet()
        synthetic_state = {}
        for stage_index in range(4):
            for key, value in source.state_dict().items():
                synthetic_state[
                    f"module.fusions.{stage_index}.alpha_net.{key}"
                ] = value.clone() + stage_index

        normalized = checkpoint_state({"state_dict": synthetic_state})
        extracted = alpha_keys(normalized, stages=(0, 1, 2))
        self.assertEqual(len(extracted), 24)
        for key, value in source.state_dict().items():
            torch.testing.assert_close(
                extracted[f"fusions.2.alpha_net.{key}"],
                value + 2,
            )


if __name__ == "__main__":
    unittest.main()
