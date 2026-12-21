import unittest
from unittest.mock import patch

from datasets.supervised import PairedBlendedResolutions
from trainer.incremental import datasets_for_split, sampling_settings


class Pairs:
    def __init__(self, source, refs):
        self.source = source
        self.metas = [("scene", ref, [8, 9]) for ref in refs]

    def __len__(self):
        return len(self.metas)

    def __getitem__(self, index):
        return self.source, self.metas[index][1]


class MixedFinetuneTest(unittest.TestCase):
    def test_pairing_across_epochs_and_restart(self):
        for size in (8, 9):
            high = Pairs("high", range(size))
            low = Pairs("low", range(size))
            pairs = PairedBlendedResolutions(high, low, 123)
            for epoch in (1, 3, 5):
                pairs.set_epoch(epoch)
                first = list(pairs)
                self.assertEqual([ref for _, ref in first], list(range(size)))
                self.assertEqual(sum(source == "low" for source, _ in first), size // 2)
                pairs.set_epoch(epoch + 1)
                second = list(pairs)
                for (s1, ref1), (s2, ref2) in zip(first, second):
                    self.assertEqual(ref1, ref2)
                    self.assertNotEqual(s1, s2)
                restored = PairedBlendedResolutions(high, low, 123)
                restored.set_epoch(epoch + 1)
                self.assertEqual(second, list(restored))

    def test_misaligned_or_duplicate_refs_are_rejected(self):
        for high, low in [([0, 1], [1, 0]), ([0, 1], [0]), ([0, 0], [0, 0])]:
            with self.assertRaises(ValueError):
                PairedBlendedResolutions(Pairs("high", high), Pairs("low", low), 123)

    def test_equal_budget_repeats_only_eligible_refs_and_swaps_resolutions(self):
        high, low = Pairs("high", range(7)), Pairs("low", range(7))
        pairs = PairedBlendedResolutions(high, low, 123, samples_per_epoch=10)
        first = list(pairs)
        self.assertEqual(len(first), 10)
        self.assertEqual(sum(name == "low" for name, _ in first), 5)
        self.assertEqual({ref for _, ref in first}, set(range(7)))
        self.assertEqual(len({ref for _, ref in first[7:]}), 3)
        self.assertEqual(pairs[-1], first[-1])
        pairs.set_epoch(2)
        for (name, ref), (other, paired_ref) in zip(first, pairs):
            self.assertEqual(ref, paired_ref)
            self.assertNotEqual(name, other)
        again = PairedBlendedResolutions(high, low, 123, samples_per_epoch=10)
        again.set_epoch(2)
        self.assertEqual(list(pairs), list(again))
        with self.assertRaises(ValueError):
            PairedBlendedResolutions(high, low, 123, samples_per_epoch=6)

    def test_nine_views_apply_only_to_blended_training(self):
        data = {"views": 5, "image_size": [576, 768], "num_depths": 192,
                "dtu": {}, "blended": {"train_views": 9}, "blended_low": {"train_views": 9}}
        with patch("trainer.incremental.SupervisedPairs", side_effect=lambda *args: args[4]):
            self.assertEqual(datasets_for_split({"data": data}, "train"), {"dtu": 5, "blended": 9, "blended_low": 9})
            self.assertEqual(datasets_for_split({"data": data}, "val"), {"dtu": 5, "blended": 5, "blended_low": 5})
        self.assertNotEqual(sampling_settings(data), sampling_settings(dict(data, blended_low={})))
