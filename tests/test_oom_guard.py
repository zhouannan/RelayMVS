"""Out-of-memory recovery of the training loop (trainer/incremental.py: guarded, out_of_memory)."""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trainer.incremental import guarded, out_of_memory  # noqa: E402


def failing(times, result="done"):
    """A step that runs out of memory `times` times, then returns `result`."""
    calls = []

    def step():
        calls.append(1)
        if len(calls) <= times:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 1.50 GiB")
        return result
    return step, calls


class GuardedTest(unittest.TestCase):
    def test_success_needs_no_release(self):
        step, calls = failing(0)
        releases = []
        self.assertEqual(guarded(step, lambda: releases.append(1)), ("done", 0))
        self.assertEqual((len(calls), len(releases)), (1, 0))

    def test_retried_after_one_failure(self):
        step, calls = failing(1)
        releases = []
        self.assertEqual(guarded(step, lambda: releases.append(1)), ("done", 1))
        self.assertEqual((len(calls), len(releases)), (2, 1))

    def test_skipped_after_every_attempt_failed(self):
        step, calls = failing(5)
        releases = []
        self.assertEqual(guarded(step, lambda: releases.append(1)), (None, 2))
        self.assertEqual((len(calls), len(releases)), (2, 2))

    def test_release_runs_after_the_handler(self):
        step, _ = failing(1)
        seen = []
        guarded(step, lambda: seen.append(sys.exc_info()[0]))
        self.assertEqual(seen, [None])

    def test_other_errors_propagate(self):
        def shape_error():
            raise RuntimeError("The size of tensor a (64) must match the size of tensor b (32)")
        with self.assertRaises(RuntimeError):
            guarded(shape_error, lambda: None)
        with self.assertRaises(FloatingPointError):
            guarded(lambda: (_ for _ in ()).throw(FloatingPointError("Non-finite loss")), lambda: None)

    def test_out_of_memory_errors(self):
        self.assertTrue(out_of_memory(torch.cuda.OutOfMemoryError("CUDA out of memory")))
        self.assertTrue(out_of_memory(RuntimeError("CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling cublasCreate(handle)")))
        self.assertFalse(out_of_memory(RuntimeError("CUDA error: an illegal memory access was encountered")))


if __name__ == "__main__":
    unittest.main()
