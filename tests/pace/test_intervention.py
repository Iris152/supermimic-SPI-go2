# Copyright (c) 2026-2027 zh
"""
内容：用合成数据验证干预学生的零修正可辨性、因果递推和可微支持集拟合。

用法：
    uv run --no-sync python -m unittest discover -s tests/pace -p 'test_intervention.py'
"""

import unittest
from types import SimpleNamespace

import torch

from agents.supermimic.intervention import InterventionModel, train_intervention_step
from agents.supermimic.interfaces import TaskState
from src.tasks.locomotion.go2_supermimic.mdp.reference_state import (
    GRAVITY,
    JOINT_TORQUE,
    body_planar_velocity,
)
from src.tasks.locomotion.go2_supermimic.rl.pace_round1 import _state_with_feedback_velocity
from src.tasks.locomotion.go2_supermimic.mdp.state_spec import JOINT_NAMES
from src.tasks.locomotion.go2_supermimic.rl.pace_controller import HistoryActionSelector


class InterventionModelTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        self.model = InterventionModel(hidden_dim=16).double()
        self.history = torch.randn(2, 20, 89, dtype=torch.float64)
        self.commands = torch.randn(2, 3, 3, dtype=torch.float64)
        self.corrections = 0.1 * torch.randn(2, 3, 12, dtype=torch.float64)

    def test_zero_correction_preserves_gain_prior(self):
        corrections = torch.zeros_like(self.corrections)
        nominal, basis = self.model.components(self.history, self.commands, corrections)
        torch.testing.assert_close(basis[..., 4:], torch.zeros_like(basis[..., 4:]), atol=0, rtol=0)
        targets = nominal.detach() + torch.randn_like(nominal)
        parameters, covariance = self.model.fit_local(
            self.history[:, None].expand(-1, 2, -1, -1),
            self.commands[:, None].expand(-1, 2, -1, -1),
            corrections[:, None].expand(-1, 2, -1, -1),
            targets[:, None].expand(-1, 2, -1, -1), prior_precision=3.0)
        torch.testing.assert_close(parameters[:, 4:], torch.zeros(2, 4, dtype=torch.float64), atol=0, rtol=0)
        torch.testing.assert_close(covariance[:, 4:, 4:], torch.eye(4, dtype=torch.float64)[None].expand(2, -1, -1) / 3)
        torch.testing.assert_close(covariance[:, :4, 4:], torch.zeros(2, 4, 4, dtype=torch.float64), atol=0, rtol=0)

    def test_action_gradient_matches_central_difference(self):
        parameters = torch.randn(2, 8, dtype=torch.float64)
        direction = torch.randn_like(self.corrections)
        direction /= direction.norm()
        corrections = self.corrections.detach().requires_grad_(True)
        weights = torch.randn(2, 3, 17, dtype=torch.float64)

        def objective(values):
            return (self.model.predict(self.history, self.commands, values, parameters) * weights).sum()

        derivative = (torch.autograd.grad(objective(corrections), corrections)[0] * direction).sum()
        epsilon = 1e-5
        difference = (objective(corrections + epsilon * direction)
                      - objective(corrections - epsilon * direction)) / (2 * epsilon)
        _, jvp = torch.func.jvp(objective, (corrections,), (direction,))
        torch.testing.assert_close(derivative, difference, atol=2e-8, rtol=2e-6)
        torch.testing.assert_close(jvp, derivative, atol=2e-8, rtol=2e-6)

    def test_rollout_is_causal(self):
        prediction = self.model(self.history, self.commands, self.corrections)
        commands = self.commands.clone()
        corrections = self.corrections.clone()
        commands[:, -1] += 10
        corrections[:, -1] -= 10
        changed = self.model(self.history, commands, corrections)
        torch.testing.assert_close(changed[:, :-1], prediction[:, :-1], atol=0, rtol=0)
        self.assertGreater(float((changed[:, -1] - prediction[:, -1]).detach().abs().sum()), 0)

    def test_local_fit_is_differentiable_and_recomputed(self):
        support_history = self.history[:, None].repeat(1, 2, 1, 1).requires_grad_(True)
        support_commands = self.commands[:, None].repeat(1, 2, 1, 1)
        support_corrections = self.corrections[:, None].repeat(1, 2, 1, 1)
        targets = torch.randn(2, 2, 3, 17, dtype=torch.float64)
        support = (support_history, support_commands, support_corrections, targets)
        parameters, covariance = self.model.fit_local(*support)
        repeated, repeated_covariance = self.model.fit_local(*support)
        torch.testing.assert_close(repeated, parameters, atol=0, rtol=0)
        torch.testing.assert_close(repeated_covariance, covariance, atol=0, rtol=0)
        (parameters.square().mean() + covariance.square().mean()).backward()
        self.assertTrue(torch.isfinite(support_history.grad).all())
        self.assertGreater(float(support_history.grad.abs().sum()), 0)
        self.assertTrue(torch.isfinite(self.model.head.weight.grad).all())
        self.assertGreater(float(self.model.head.weight.grad.abs().sum()), 0)

    def test_training_step_updates_parameters(self):
        support = (self.history[:, None], self.commands[:, None], self.corrections[:, None],
                   torch.randn(2, 1, 3, 17, dtype=torch.float64))
        branch_corrections = torch.stack((torch.zeros_like(self.corrections), self.corrections,
                                         -self.corrections), 1)
        targets = torch.randn(2, 3, 3, 17, dtype=torch.float64)
        self.model.update_statistics(self.history, self.commands, targets)
        query = (self.history, self.commands, branch_corrections, targets)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=3e-4)
        previous = self.model.head.weight.detach().clone()
        metrics = train_intervention_step(self.model, optimizer, support, query)
        self.assertTrue(torch.isfinite(metrics["loss"]))
        self.assertGreater(float(metrics["gradient_norm"]), 0)
        self.assertGreater(float((self.model.head.weight - previous).detach().abs().sum()), 0)

    def test_online_quadratic_cost_matches_model_cost_and_stays_bounded(self):
        control = SimpleNamespace(
            effort_limit={"hip": 23.7, "thigh": 23.7, "calf": 45.43},
            effort_limit_scale={name: 1.0 for name in JOINT_NAMES},
        )
        task = SimpleNamespace(device=self.history.device, cfg=SimpleNamespace(control=control))
        selector = HistoryActionSelector(task, self.model, horizon=3, pair_error=0.02)
        history = self.history
        command = torch.randn(2, 3, dtype=torch.float64)
        parameters = torch.randn(2, 8, dtype=torch.float64) * 0.1
        covariance = torch.eye(8, dtype=torch.float64)[None].expand(2, -1, -1) * 0.1
        correction = torch.randn(2, 12, dtype=torch.float64) * 0.05

        quadratic_cost, _, _ = selector._cost_quadratic(history, command, correction, parameters)
        direct_cost = selector._cost(history, command, correction, parameters)
        torch.testing.assert_close(quadratic_cost, direct_cost, atol=2e-5, rtol=1e-6)

        selection = selector.select(history, command, parameters, covariance)
        self.assertTrue(torch.isfinite(selection.gain_score).all())
        self.assertLessEqual(float(selection.correction.abs().max()), selector.correction_limit + 1e-7)

    def test_differentiable_selector_reports_causal_linear_tracking_rmse(self):
        from src.tasks.locomotion.go2_supermimic.rl.pace_controller import DifferentiableActionSelector
        batch = self.history.shape[0]

        def actor(history):
            return history.new_zeros(batch, 12)

        def observe(state, *, noisy=False):
            return state.physical.new_zeros(batch, 59)

        def tracking_velocity(state):
            return state.physical[:, :3]

        def world_model(state, action):
            physical = state.physical.clone()
            physical[:, :3] += 0.01 * action[:, :3]
            return TaskState(physical, state.memory, state.command, state.context)

        control = SimpleNamespace(effort_limit={"hip": 23.7, "thigh": 23.7, "calf": 45.43})
        task = SimpleNamespace(device=self.history.device, cfg=SimpleNamespace(control=control),
                               observe=observe, tracking_velocity=tracking_velocity)
        selector = DifferentiableActionSelector(task, actor, world_model, horizon=2)
        physical = torch.zeros(batch, JOINT_TORQUE.stop + 8, dtype=torch.float64)
        physical[:, :2] = 0.1
        state = TaskState(physical, torch.zeros(batch, 1, dtype=torch.float64),
                          torch.zeros(batch, 3, dtype=torch.float64),
                          torch.zeros(batch, 1, dtype=torch.float64))
        history = torch.zeros(batch, 5, 59, dtype=torch.float64)
        corrections = torch.zeros(batch, 2, 12, dtype=torch.float64)
        corrections[:, 1, 0] = 0.02
        predictions = selector.predict_linear_rmse(state, history, corrections)

        self.assertEqual(predictions.shape, (batch, 2))
        self.assertTrue(torch.isfinite(predictions).all())

    def test_teacher_velocity_state_uses_feedback_in_body_frame(self):
        physical = torch.randn(3, JOINT_TORQUE.stop + 8, dtype=torch.float64)
        gravity = torch.tensor(((0.18, 0.12, -0.97), (-0.11, -0.19, -0.96),
                                (0.08, -0.13, -0.98)), dtype=torch.float64)
        physical[:, GRAVITY] = gravity / gravity.norm(dim=-1, keepdim=True)
        state = TaskState(physical, torch.zeros(3, 1, dtype=torch.float64),
                          torch.zeros(3, 3, dtype=torch.float64), torch.zeros(3, 1, dtype=torch.float64))
        estimated_velocity = torch.tensor(((0.4, -0.2), (0.1, 0.3), (-0.5, 0.05)), dtype=torch.float64)
        corrected = _state_with_feedback_velocity(None, state, estimated_velocity)
        torch.testing.assert_close(body_planar_velocity(corrected.physical), estimated_velocity,
                                   atol=1e-10, rtol=1e-10)


if __name__ == "__main__":
    unittest.main()
