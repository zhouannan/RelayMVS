"""Tests of the RelayMVS v2 modules.

Two kinds of test:

* parity  - the PyTorch functions against tests/np_reference.py, the NumPy
            reference that was validated on synthetic scenes
            (tools/validate_reference.py);
* behaviour - initial state, gradients, shapes and a small end-to-end
            refinement.

Run from the repository root:  python -m unittest tests.test_v2_modules -v
"""

import os
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import np_reference as ref  # noqa: E402

from models import consensus_fusion as cf  # noqa: E402
from models import consensus_refine as cr  # noqa: E402
from models import evidence as ev  # noqa: E402
from models.losses import evidence_losses, ground_truth_bin  # noqa: E402


def t(array, dtype=torch.float32):
    return torch.as_tensor(np.ascontiguousarray(array), dtype=dtype)


def close(test, tensor, array, atol=1e-4, rtol=1e-4):
    test.assertEqual(tuple(tensor.shape), tuple(np.shape(array)))
    np.testing.assert_allclose(
        tensor.detach().cpu().double().numpy(), np.asarray(array, dtype=np.float64),
        atol=atol, rtol=rtol,
    )


def make_fusion_scene(seed=0, height=28, width=32, bins=16):
    """Smooth surface, per-pixel inverse-depth hypothesis grids, noisy logits."""
    rng = np.random.default_rng(seed)
    ys, xs = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    depth = 10 + 0.06 * xs + 0.04 * ys + 1.5 * np.exp(-((xs - 16) ** 2 + (ys - 14) ** 2) / 60.0)
    depth = depth[None, None].astype(np.float32)
    coord = 1.0 / depth
    dc = (-coord * 0.01 * rng.uniform(0.8, 1.2, depth.shape)).astype(np.float32)
    true_index = rng.uniform(3.0, bins - 4.0, depth.shape).astype(np.float32)
    c0 = coord - true_index * dc
    k = np.arange(bins, dtype=np.float32).reshape(1, bins, 1, 1)
    depth_values = (1.0 / (c0 + k * dc)).astype(np.float32)
    logits = 6.0 * np.exp(-((k - true_index) ** 2) / 1.5) + 0.2 * rng.standard_normal(
        (1, bins, height, width)
    )
    mono = (0.37 * depth * (1 + 0.05 * (xs - width / 2) / width)[None, None]).astype(np.float32)
    mono[0, 0, :2, :3] = np.nan                       # a patch without monocular depth
    reliability = rng.uniform(0.2, 1.0, depth.shape).astype(np.float32)
    return dict(
        depth_values=depth_values, logits=logits.astype(np.float32), mono=mono,
        reliability=reliability, true_index=true_index,
    )


def make_cameras(count=4, height=24, width=30):
    """Reference at the origin plus translated/rotated sources looking at z=2."""
    K = np.array([[60.0, 0, width / 2 - 0.5], [0, 60.0, height / 2 - 0.5], [0, 0, 1]])
    extrinsics = [np.eye(4)]
    for index in range(1, count):
        angle = 0.05 * index
        E = np.eye(4)
        E[:3, :3] = np.array(
            [[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]]
        )
        E[:3, 3] = [-0.15 * index, 0.05 * (-1) ** index, 0.02 * index]
        extrinsics.append(E)
    return K, extrinsics


def render_plane(K, E, height, width, normal=(0.1, -0.05, 1.0), offset=2.0):
    """Depth of the world plane n.X = offset*|n_z| seen from camera (K, E)."""
    normal = np.asarray(normal, dtype=np.float64)
    rays = ref.pixel_rays(height, width, K).reshape(3, -1)
    R, trans = E[:3, :3], E[:3, 3]
    origin = -R.T @ trans
    dirs = R.T @ rays
    depth = (offset - normal @ origin) / (normal @ dirs)
    return depth.reshape(height, width)


class EvidenceTest(unittest.TestCase):
    def test_epipolar_step_matches_reference(self):
        rng = np.random.default_rng(1)
        K, extrinsics = make_cameras(count=2, height=10, width=12)
        full = [np.eye(4) for _ in extrinsics]
        for matrix, E in zip(full, extrinsics):
            matrix[:3, :4] = K @ E[:3, :4]
        inverse = np.linspace(1 / 4.0, 1 / 1.5, 8).reshape(1, 8, 1, 1)
        depth_values = np.broadcast_to(1 / inverse, (1, 8, 10, 12)).copy()
        depth_values *= rng.uniform(0.9, 1.1, (1, 1, 10, 12))
        step_ref, valid_ref = ref.epipolar_step(full[0][None], full[1][None], depth_values)
        step, valid = ev.epipolar_step(
            t(full[0][None]), t(full[1][None]), t(depth_values)
        )
        close(self, step, step_ref, atol=1e-3, rtol=1e-3)
        self.assertTrue(bool((valid.numpy() == valid_ref).all()))
        self.assertGreater(float(step.min()), 0.0)

    def test_step_grows_with_baseline(self):
        K, _ = make_cameras(count=1, height=8, width=8)
        ref_proj = np.eye(4)
        ref_proj[:3, :4] = K @ np.eye(4)[:3, :4]
        depth_values = t(np.broadcast_to(
            (1 / np.linspace(1 / 4.0, 1 / 1.5, 8)).reshape(1, 8, 1, 1), (1, 8, 8, 8)
        ).copy())
        steps = []
        for baseline in (0.05, 0.4):
            E = np.eye(4)
            E[0, 3] = -baseline
            src_proj = np.eye(4)
            src_proj[:3, :4] = K @ E[:3, :4]
            step, _ = ev.epipolar_step(t(ref_proj[None]), t(src_proj[None]), depth_values)
            steps.append(float(step.mean()))
        self.assertAlmostEqual(steps[1] / steps[0], 8.0, delta=0.05)

    def test_peak_stats_and_aggregation_match_reference(self):
        rng = np.random.default_rng(2)
        views, bins, height, width = 4, 12, 6, 7
        steps, mus, peaks, valids = [], [], [], []
        steps_t, mus_t, peaks_t, valids_t = [], [], [], []
        for _ in range(views):
            logits = 3.0 * rng.standard_normal((2, bins, height, width)).astype(np.float32)
            prob = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
            mu_ref, peak_ref = ref.view_peak_stats(prob)
            mu, peak = ev.view_peak_stats(t(prob))
            close(self, mu, mu_ref)
            close(self, peak, peak_ref)
            step = rng.uniform(0.05, 4.0, (2, 1, height, width)).astype(np.float32)
            valid = rng.uniform(size=(2, 1, height, width)) > 0.2
            steps.append(step); mus.append(mu_ref); peaks.append(peak_ref); valids.append(valid)
            steps_t.append(t(step)); mus_t.append(mu); peaks_t.append(peak)
            valids_t.append(torch.as_tensor(valid))
        expected = ref.aggregate_evidence(steps, mus, peaks, valids)
        actual = ev.aggregate_evidence(steps_t, mus_t, peaks_t, valids_t)
        for key in ("sigma_obs", "realization", "agreement", "n_eff", "mu_bar", "rms_step", "residuals"):
            close(self, actual[key], expected[key], atol=2e-3, rtol=2e-3)

    def test_reliability_head_starts_at_confidence(self):
        head = ev.ReliabilityHead()
        conf = torch.rand(2, 1, 5, 6) * 0.9 + 0.05
        features = torch.rand(2, ev.ReliabilityHead.FEATURES, 5, 6)
        logit = head(features, conf)
        torch.testing.assert_close(torch.sigmoid(logit), conf, atol=1e-5, rtol=1e-5)
        logit.sum().backward()
        self.assertGreater(float(head.head.weight.grad.abs().sum()), 0.0)

    def test_view_gate_starts_at_one(self):
        gate = ev.ViewGate()
        step = torch.rand(2, 1, 5, 6) * 3 + 0.01
        out = gate(step, torch.rand(2, 1, 5, 6), None)
        torch.testing.assert_close(out, torch.ones_like(out))

    def test_auroc(self):
        score = torch.tensor([0.1, 0.4, 0.35, 0.8])
        label = torch.tensor([0, 0, 1, 1])
        self.assertAlmostEqual(ev.binary_auroc(score, label), 0.75, places=6)


class ConsensusFusionTest(unittest.TestCase):
    def setUp(self):
        self.scene = make_fusion_scene()

    def test_transport_matches_reference(self):
        s = self.scene
        _, _, _, belief = ref.distribution_stats(s["logits"])
        valid = (np.isfinite(s["mono"]) & (s["mono"] > 0)).astype(np.float32)
        mono = np.where(valid > 0, s["mono"], 1.0).astype(np.float32)
        c0, dc = ref.hyp_coords(s["depth_values"], "inverse")
        expected = ref.consensus_votes(
            belief, c0, dc, mono, valid, s["reliability"], ref.ring_offsets(3), 0.02, "inverse"
        )
        c0_t, dc_t = cf.hyp_coords(t(s["depth_values"]), "inverse")
        actual = cf.consensus_votes(
            t(belief), c0_t, dc_t, t(mono), t(valid), t(s["reliability"]),
            cf.ring_offsets(3), 0.02, "inverse",
        )
        for got, want in zip(actual, expected):
            close(self, got, want, atol=2e-3, rtol=2e-3)

    def test_transport_conserves_mass_and_lands_on_the_surface(self):
        s = self.scene
        bins = s["logits"].shape[1]
        k = torch.arange(bins, dtype=torch.float32).view(1, bins, 1, 1)
        true_index = t(s["true_index"])
        low = true_index.floor()
        belief = (k == low).float() * (1 - (true_index - low)) + (k == low + 1).float() * (true_index - low)
        mono = torch.nan_to_num(t(s["mono"]), nan=1.0)
        # this test is about the transport alone: use an undistorted monocular depth
        c0, dc = cf.hyp_coords(t(s["depth_values"]), "inverse")
        true_depth = 1.0 / (c0 + true_index * dc)
        mono = 0.37 * true_depth
        ones = torch.ones_like(mono)
        votes, mass, _, _ = cf.consensus_votes(
            belief, c0, dc, mono, ones, ones, cf.ring_offsets(2), 0.02, "inverse"
        )
        normalised = votes / (mass + 1e-6)
        inner = (slice(None), slice(None), slice(4, -4), slice(4, -4))
        mean = (normalised * k).sum(1, keepdim=True)
        self.assertLess(float((mean - true_index)[inner].abs().max()), 0.1)
        self.assertGreater(float(normalised.sum(1, keepdim=True)[inner].min()), 0.98)

    def test_fusion_loop_matches_reference(self):
        s = self.scene
        module = cf.ConsensusFusion(cf.ConsensusConfig(radii=(3, 1), probe_radius=4))
        keep = np.clip(s["reliability"], 0.05, 1.0)
        expected, _, stats = ref.consensus_fusion(
            s["logits"], s["mono"], s["depth_values"], s["reliability"],
            keep=keep, beta=1.5, radii=(3, 1), probe_radius=4,
            tau=float(module.tau), hop_noise=float(module.hop_noise),
            anchor_weight=float(module.anchor_weight),
        )
        with torch.no_grad():
            out = module(
                t(s["logits"]), t(s["mono"]), t(s["depth_values"]),
                reliability=t(s["reliability"]), gate_override=(t(keep), 1.5),
            )
        close(self, out.logits, expected, atol=2e-2, rtol=2e-3)
        close(self, out.structure, stats["structure"], atol=5e-3, rtol=5e-3)
        close(self, out.trust, stats["trust"], atol=5e-3, rtol=5e-3)

    def test_untrained_gate_leaves_mvs_almost_unchanged(self):
        s = self.scene
        module = cf.ConsensusFusion()
        logits = t(s["logits"])
        out = module(logits, t(s["mono"]), t(s["depth_values"]))
        scale = logits.abs().amax(dim=1, keepdim=True)
        self.assertLess(float(((out.logits - logits).abs() / scale).max()), 0.1)
        same = (out.logits.argmax(1) == logits.argmax(1)).float().mean()
        self.assertGreater(float(same), 0.97)
        torch.testing.assert_close(
            out.probabilities.sum(dim=1), torch.ones(1, *logits.shape[-2:]), atol=1e-4, rtol=1e-4
        )

    def test_losses_reach_gate_affinity_and_logits(self):
        s = self.scene
        module = cf.ConsensusFusion()
        logits = t(s["logits"]).requires_grad_(True)
        out = module(logits, t(s["mono"]), t(s["depth_values"]))
        out.logits.square().mean().backward()
        self.assertGreater(float(logits.grad.abs().sum()), 0.0)
        for name in ("raw_tau", "raw_hop_noise", "raw_anchor_weight"):
            self.assertIsNotNone(getattr(module, name).grad, name)
            self.assertGreater(float(getattr(module, name).grad.abs()), 0.0, name)
        gate_grad = sum(float(p.grad.abs().sum()) for p in module.gate.parameters() if p.grad is not None)
        self.assertGreater(gate_grad, 0.0)

    def test_missing_mono_changes_nothing_structural(self):
        s = self.scene
        module = cf.ConsensusFusion()
        logits = t(s["logits"])
        nothing = torch.full_like(t(s["mono"]), float("nan"))
        out = module(logits, nothing, t(s["depth_values"]))
        self.assertTrue(bool(torch.isfinite(out.logits).all()))
        self.assertEqual(float(out.saturation.max()), 0.0)
        self.assertFalse(bool(out.escape_mask.any()))

    def test_evidence_losses(self):
        s = self.scene
        module = cf.ConsensusFusion()
        logits = t(s["logits"])
        depth_values = t(s["depth_values"])
        out = module(logits, t(s["mono"]), depth_values)
        head = ev.ReliabilityHead()
        conf = torch.softmax(logits, 1).amax(1, keepdim=True)
        reliability_logit = head(torch.rand(1, 8, *logits.shape[-2:]), conf)
        c0, dc = cf.hyp_coords(depth_values, "inverse")
        depth_gt = (1.0 / (c0 + t(s["true_index"]) * dc)).squeeze(1)
        index, in_range = ground_truth_bin(depth_values, depth_gt, inverse_depth=False)
        self.assertTrue(bool(in_range.all()))
        self.assertLessEqual(float((index.float() - t(s["true_index"]).squeeze(1)).abs().max()), 1.0)
        stage = {
            "raw_logits": logits, "depth_values": depth_values,
            "reliability_logit": reliability_logit, "consensus": out,
        }
        losses = evidence_losses(
            "stage1", stage, depth_gt, torch.ones_like(depth_gt), False,
            {"reliability": 0.5, "vote": 0.1, "gate": 0.1},
        )
        self.assertEqual(set(losses), {"stage1_reliability", "stage1_vote", "stage1_gate"})
        total = sum(losses.values())
        self.assertTrue(bool(torch.isfinite(total)))
        total.backward()
        self.assertGreater(float(head.head.weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(module.gate.head_temper.bias.grad.abs().sum()), 0.0)


class ConsensusRefineTest(unittest.TestCase):
    def setUp(self):
        self.height, self.width = 24, 30
        self.K, self.extrinsics = make_cameras(4, self.height, self.width)
        rng = np.random.default_rng(3)
        self.gt = [render_plane(self.K, E, self.height, self.width) for E in self.extrinsics]
        self.sources = [
            dict(K=self.K, E=E, depth=depth * (1 + 0.001 * rng.standard_normal(depth.shape)),
                 sigma=np.full_like(depth, 0.001))
            for E, depth in zip(self.extrinsics[1:], self.gt[1:])
        ]
        ys, xs = np.meshgrid(np.arange(self.height), np.arange(self.width), indexing="ij")
        self.blob = (xs - 15) ** 2 + (ys - 12) ** 2 < 25
        self.start = np.where(self.blob, self.gt[0] * 1.05, self.gt[0] * (1 + 0.003 * rng.standard_normal(self.gt[0].shape)))
        self.reliability = np.where(self.blob, 0.15, 0.9)
        self.sigma_ref = np.where(self.blob, 0.01, 0.003)
        self.mono = 0.4 * self.gt[0]

    def torch_sources(self, dtype=torch.float64):
        return [{key: t(value, dtype) for key, value in src.items()} for src in self.sources]

    def test_scoring_matches_reference(self):
        rays = ref.pixel_rays(self.height, self.width, self.K)
        normal = ref.normals_from_depth(self.start, self.K)
        weights = [np.ones_like(self.start) for _ in self.sources]
        cfg = ref.DEFAULT_REFINE
        expected = ref.score_candidate(
            self.start, normal, rays, self.extrinsics[0], self.sources, weights, self.sigma_ref, cfg
        )
        d = torch.float64
        rays_t = cr.pixel_rays(self.height, self.width, t(self.K, d))
        close(self, rays_t, rays, atol=1e-9)
        normal_t = cr.normals_from_depth(t(self.start, d), t(self.K, d))
        close(self, normal_t, normal, atol=1e-9)
        actual = cr.score_candidate(
            t(self.start, d), normal_t, rays_t, t(self.extrinsics[0], d), self.torch_sources(),
            [t(w, d) for w in weights], t(self.sigma_ref, d), cr.DEFAULT_REFINE,
        )
        close(self, actual[0], expected[0], atol=1e-6, rtol=1e-6)
        close(self, actual[1], expected[1], atol=1e-6, rtol=1e-6)
        for got, want in zip(actual[2:], expected[2:]):
            finite = np.isfinite(want)
            self.assertTrue(bool((torch.isfinite(got).numpy() == finite).all()))
            np.testing.assert_allclose(got.numpy()[finite], want[finite], atol=1e-6, rtol=1e-6)
        median = cr.median_vote(actual[3], actual[4], t(self.start, d))
        close(self, median, ref.median_vote(expected[3], expected[4], self.start), atol=1e-6, rtol=1e-6)

    def test_refinement_matches_reference_without_random_candidate(self):
        cfg = {"iters": 3, "random_candidate": False}
        expected, support_ref, _ = ref.refine_depth(
            self.start, self.K, self.extrinsics[0], self.sources,
            sigma_ref=self.sigma_ref, reliability=self.reliability, mono=self.mono, cfg=cfg,
        )
        d = torch.float64
        refined, support, _ = cr.refine_depth(
            t(self.start, d), t(self.K, d), t(self.extrinsics[0], d), self.torch_sources(),
            sigma_ref=t(self.sigma_ref, d), reliability=t(self.reliability, d),
            mono=t(self.mono, d), cfg=cfg,
        )
        close(self, refined, expected, atol=1e-6, rtol=1e-6)
        close(self, support, support_ref, atol=1e-6, rtol=1e-6)

    def test_refinement_fixes_the_unreliable_blob_and_keeps_the_rest(self):
        d = torch.float32
        refined, support, _ = cr.refine_depth(
            t(self.start, d), t(self.K, d), t(self.extrinsics[0], d), self.torch_sources(d),
            sigma_ref=t(self.sigma_ref, d), reliability=t(self.reliability, d), mono=t(self.mono, d),
        )
        error = (refined.numpy() - self.gt[0]) / self.gt[0]
        inner = np.zeros_like(self.blob)
        inner[3:-3, 3:-3] = True
        self.assertLess(np.abs(error[self.blob]).mean(), 0.005)
        start_error = np.abs((self.start - self.gt[0]) / self.gt[0])[inner & ~self.blob].mean()
        self.assertLess(np.abs(error[inner & ~self.blob]).mean(), start_error)
        self.assertGreater(float(support.numpy()[inner].mean()), 0.8)

    def test_wrapper_runs_on_v1_style_inputs(self):
        projections = torch.zeros(1, 4, 2, 4, 4)
        for index, E in enumerate(self.extrinsics):
            projections[0, index, 0] = t(E)
            projections[0, index, 1] = torch.eye(4)
            projections[0, index, 1, :3, :3] = t(self.K)
        depths = torch.stack([t(self.start)] + [t(src["depth"]) for src in self.sources])
        refined, support = cr.refine_stage_depth_with_consensus(
            imgs=torch.zeros(1, 4, 3, self.height, self.width),
            proj_matrices={"stage1": projections},
            depths=depths,
            pre_output={"vis_list": [torch.ones(1, 1, self.height, self.width)] * 3},
            depth_values=torch.tensor([[1.0, 4.0]]),
            stage_idx=0,
            cfg={"iters": 2},
        )
        self.assertEqual(tuple(refined.shape), (1, self.height, self.width))
        self.assertEqual(tuple(support.shape), (1, self.height, self.width))
        self.assertTrue(bool(torch.isfinite(refined).all()))


if __name__ == "__main__":
    unittest.main()
