# Copyright (c) 2026-2027 zh
"""回归验证四步滑窗的起点、真实目标和重置边界。

用法：
    PYTHONPATH=. uv run --no-sync python -m unittest discover -s tests/training -p test_go2_round4_window_clock.py
"""

from types import SimpleNamespace
import unittest

import torch

from src.tasks.locomotion.go2_supermimic.rl.payload_round2_eval import _CausalWindows, replay_fixed_log


class RecordingEstimator:
    window_stride_steps = 1

    def __init__(self):
        self.model = SimpleNamespace(history_length=2)
        self.mean = torch.zeros(2)
        self.variance = torch.ones(2)
        self.calls = []

    def reset(self, mask):
        self.mean[mask] = 0.

    def update(self, history, actions, observations, valid, *, boundary_step):
        self.calls.append((boundary_step, history.clone(), actions.clone(), observations.clone(), valid.clone()))
        return {"accepted": valid}


class CausalWindowTest(unittest.TestCase):
    def test_stride_shifts_the_history_and_excludes_resets(self):
        estimator = RecordingEstimator()
        windows = _CausalWindows(estimator, torch.zeros(2, 30), torch.zeros(2, 12),
                                 timing=False, diagnostics=False)
        for boundary in range(1, 16):
            windows.advance(torch.full((2, 12), 100. + boundary), torch.full((2, 30), float(boundary)),
                            torch.tensor([boundary == 7, False]), boundary, torch.zeros(2, dtype=torch.bool))
        self.assertEqual([call[0] for call in estimator.calls], list(range(6, 16)))
        for boundary, history, actions, observations, valid in estimator.calls:
            torch.testing.assert_close(actions[1, :, 0], torch.arange(100. + boundary - 3, 101. + boundary))
            torch.testing.assert_close(observations[1, :, 0], torch.arange(boundary - 3., boundary + 1.))
            torch.testing.assert_close(history[1, :, 0], torch.arange(boundary - 5., boundary - 3.))
            self.assertEqual(valid.tolist(), [boundary == 6 or boundary >= 13, True])

    def test_replay_uses_no_event_or_mass_fields(self):
        model = SimpleNamespace(history_length=2, to=lambda device: model, eval=lambda: model)
        shape = (10, 2)
        run = {"steps": {"sensor": torch.zeros(*shape, 30), "world_history": torch.zeros(*shape, 2, 42),
                         "encoder_target_applied": torch.zeros(*shape, 12),
                         "reset": torch.zeros(*shape, dtype=torch.bool),
                         "reset_encoder_target": torch.zeros(*shape, 12), "time_s": torch.arange(10) * 0.02}}
        result = replay_fixed_log(run, model, estimator_factory=lambda *args, **kwargs: RecordingEstimator(),
                                  measure_timing=False, record_diagnostics=False)
        self.assertEqual(result["update_valid"][:, 0].nonzero().flatten().tolist(), [6, 7, 8, 9])


if __name__ == "__main__":
    unittest.main()
