# Copyright (c) 2026-2027 zh
"""在线质量辨识的窗口、可微质量方向导数及双窗口突变门控测试。"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

import torch
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.tasks.locomotion.go2_supermimic.rl.online_payload import (
    ObservationWorldModel,
    OnlineMassEstimator,
    constant_mass_seed_mask,
)


class _LinearMassModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.max_mass_kg = 6.0
        self.history_length = 20
        self.register_buffer("sensor_scale", torch.ones(30))

    def predict_window(self, history: Tensor, actions: Tensor, mass_kg: Tensor) -> Tensor:
        return mass_kg[:, None, None].expand(-1, actions.shape[1], 30)


class TestGo2OnlinePayloadWorldModel(unittest.TestCase):
    def test_four_step_model_has_finite_quality_gradient(self) -> None:
        model = ObservationWorldModel(hidden_dim=16)
        history = torch.randn(2, 20, 42)
        actions = torch.randn(2, 4, 12)
        mass = torch.tensor((0.0, 3.0))
        prediction, derivative = torch.func.jvp(
            lambda value: model.predict_window(history, actions, value),
            (mass,),
            (torch.ones_like(mass),),
        )
        self.assertEqual(prediction.shape, (2, 4, 30))
        self.assertTrue(torch.isfinite(derivative).all())
        self.assertGreater(float(derivative.detach().abs().sum()), 0.0)

    def test_structured_head_has_finite_mass_gradient(self) -> None:
        model = ObservationWorldModel(hidden_dim=16, physical_delta_dim=7)
        history = torch.randn(2, 20, 42)
        actions = torch.randn(2, 4, 12)
        mass = torch.tensor((0.2, 3.0))
        _, physical, _ = model(history, actions, mass)
        self.assertEqual(physical.shape, (2, 4, 7))
        _, derivative = torch.func.jvp(
            lambda value: model(history, actions, value)[1],
            (mass,),
            (torch.ones_like(mass),),
        )
        self.assertTrue(torch.isfinite(derivative).all())

    def test_mass_step_requires_two_independent_supporting_windows(self) -> None:
        model = _LinearMassModel()
        estimator = OnlineMassEstimator(model, 1, "cpu", initial_variance=9.0,
                                        minimum_information=1.0, large_change_kg=0.75)
        history = torch.zeros(1, 20, 42)
        actions = torch.zeros(1, 4, 12)
        observations = torch.full((1, 4, 30), 5.0)
        first = estimator.update(history, actions, observations)
        self.assertFalse(bool(first["accepted"][0]))
        self.assertEqual(float(estimator.mean[0]), 0.0)
        second = estimator.update(history, actions, observations)
        self.assertTrue(bool(second["accepted"][0]))
        self.assertGreater(float(estimator.mean[0]), 0.0)
        for _ in range(4):
            estimator.update(history, actions, observations)
        self.assertAlmostEqual(float(estimator.mean[0]), 5.0, places=2)

    def test_window_updates_only_after_full_history_and_four_transitions(self) -> None:
        from src.tasks.locomotion.go2_supermimic.rl.online_payload import OnlinePayloadWindow

        class _Recorder:
            def __init__(self):
                self.model = _LinearMassModel()
                self.mean = torch.zeros(1)
                self.variance = torch.ones(1)
                self.calls = []

            def reset(self, done):
                self.mean[done] = 0.0
                self.variance[done] = 1.0

            def update(self, history, actions, observations, valid):
                self.calls.append((history.clone(), actions.clone(), observations.clone(), valid.clone()))
                self.mean.add_(1.0)
                return {"accepted": valid}

        estimator = _Recorder()
        window = OnlinePayloadWindow(estimator, torch.zeros(1, 30), torch.zeros(1, 12))
        updates = []
        actor_means = []
        for step in range(28):
            actor_means.append(float(estimator.mean[0]))
            result = window.advance(torch.full((1, 12), 100.0 + step),
                                    torch.full((1, 30), float(step + 1)),
                                    torch.zeros(1, dtype=torch.bool))
            if result is not None:
                updates.append(step + 1)
        self.assertEqual(updates, [24, 28])
        self.assertEqual(len(estimator.calls), 2)
        history, actions, observations, valid = estimator.calls[0]
        self.assertEqual(float(history[0, -1, 0]), 20.0)
        self.assertEqual(actions[0, :, 0].tolist(), [120.0, 121.0, 122.0, 123.0])
        self.assertEqual(observations[0, :, 0].tolist(), [21.0, 22.0, 23.0, 24.0])
        self.assertTrue(bool(valid[0]))
        self.assertEqual(actor_means[23], 0.0)
        self.assertEqual(actor_means[24], 1.0)

    def test_constant_mass_imagination_filter_excludes_event_crossing_seeds(self) -> None:
        masses = torch.tensor(((0.0,), (0.0,), (0.0,), (5.0,), (5.0,), (5.0,), (5.0,), (5.0,)))
        valid = constant_mass_seed_mask(masses, horizon=4)
        self.assertEqual(valid[:, 0].tolist(), [False, False, False, True, False, False, False, False])

    def test_unexplained_residual_preserves_mass_mean(self) -> None:
        model = _LinearMassModel()
        estimator = OnlineMassEstimator(model, 1, "cpu", initial_variance=0.5,
                                        minimum_information=1.0, minimum_explained_fraction=0.1)
        history = torch.zeros(1, 20, 42)
        actions = torch.zeros(1, 4, 12)
        observations = torch.cat((torch.zeros(1, 4, 15), torch.full((1, 4, 15), 4.0)), dim=-1)
        estimator.mean.fill_(2.0)
        result = estimator.update(history, actions, observations)
        self.assertFalse(bool(result["accepted"][0]))
        self.assertEqual(float(estimator.mean[0]), 2.0)


@unittest.skipUnless(os.environ.get("RUN_GO2_ONLINE_PAYLOAD_TRAINING") == "1",
                     "Set RUN_GO2_ONLINE_PAYLOAD_TRAINING=1 to launch the full CUDA model run")
class TestGo2OnlinePayloadTraining(unittest.TestCase):
    def test_full_model_training(self) -> None:
        """运行真实仿真采集和长时训练，并检查模型、验证指标及训练墙钟。"""
        run_dir = ROOT / "logs/supermimic/go2_supermimic/online_payload_same_history_pair_20261125_s0_40k"
        console_log = ROOT / "logs/supermimic/training_tests/go2_online_payload_same_history_pair_s0_40k_console.log"
        self.assertFalse(run_dir.exists(), f"Training output already exists: {run_dir}")
        console_log.parent.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable, "scripts/train_go2_online_payload.py", "--device", "cuda:0",
            "--num-envs", "16", "--collection-steps", "800", "--shock-step", "120",
            "--paired-rollouts", "32", "--paired-steps", "160", "--updates", "40000",
            "--minimum-training-seconds", "600", "--batch-size", "256", "--hidden-dim", "128", "--seed", "31",
            "--output-dir", str(run_dir),
        ]
        with console_log.open("w", encoding="utf-8") as log:
            completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
        self.assertEqual(completed.returncode, 0, f"Training failed; inspect {console_log}")
        self.assertTrue((run_dir / "world_model.pt").is_file())
        self.assertTrue((run_dir / "world_model_best.pt").is_file())
        self.assertTrue((run_dir / "training_data.pt").is_file())
        self.assertTrue((run_dir / "training_metrics.csv").is_file())
        summary = json.loads((run_dir / "training_summary.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(summary["updates"], 40000)
        self.assertEqual(summary["requested_updates"], 40000)
        self.assertGreaterEqual(summary["duration_s"], 600.0)


if __name__ == "__main__":
    unittest.main()
