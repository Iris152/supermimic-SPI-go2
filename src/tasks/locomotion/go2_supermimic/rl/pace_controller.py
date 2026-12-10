# Copyright (c) 2026-2027 zh
"""
内容：
    用Go2 SuperMimic可微世界模型对名义Actor动作求短时速度跟踪改进。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from agents.supermimic.interfaces import TaskState, append_history
from agents.supermimic.intervention import InterventionModel
from ..mdp.reference_state import GRAVITY, JOINT_TORQUE
from ..mdp.state_spec import JOINT_NAMES


@dataclass
class ActionSelection:
    """当前动作、受限修正与同一模型下的预测任务代价。"""

    action: Tensor
    correction: Tensor
    baseline_cost: Tensor
    selected_cost: Tensor
    gradient_norm: Tensor
    gain_score: Tensor


class DifferentiableActionSelector:
    """未来Actor闭环继续运行，只对当前12维目标执行一次受限梯度候选。"""

    def __init__(self, task, actor, world_model, *, horizon=6, correction_limit=0.10):
        self.task = task
        self.actor = actor
        self.world_model = world_model
        self.horizon = horizon
        self.correction_limit = correction_limit
        self.velocity_scale = torch.tensor((0.2, 0.2, 0.4), device=task.device)
        self.effort_limit = torch.tensor(
            [task.cfg.control.effort_limit[name.split("_")[1]] for name in JOINT_NAMES],
            device=task.device,
        )

    def _cost(self, state: TaskState, history: Tensor, correction: Tensor) -> Tensor:
        total = torch.zeros(history.shape[0], device=history.device)
        discount = 1.0
        for step in range(self.horizon):
            nominal = self.actor(history)
            action = nominal + correction if step == 0 else nominal
            state = self.world_model(state, action)
            velocity = self.task.tracking_velocity(state)
            velocity_error = (velocity - state.command) / self.velocity_scale
            posture = state.physical[:, GRAVITY][:, :2].square().mean(-1) / 0.2**2
            load = (state.physical[:, JOINT_TORQUE] / self.effort_limit).square().mean(-1)
            total = total + discount * (velocity_error[:, :2].square().mean(-1)
                                        + 0.25 * velocity_error[:, 2].square()
                                        + 0.05 * posture + 0.05 * load)
            history = append_history(history, self.task.observe(state, noisy=False))
            discount *= 0.95
        normalized_correction = correction / self.correction_limit
        return total + 0.01 * normalized_correction.square().mean(-1)

    @torch.no_grad()
    def predict_costs(self, state: TaskState, history: Tensor, corrections: Tensor) -> Tensor:
        """在同一母状态上重算候选非线性代价，输入为[B,K,12]。"""
        return torch.stack(tuple(self._cost(state, history, corrections[:, index])
                                 for index in range(corrections.shape[1])), -1)

    @torch.no_grad()
    def predict_linear_rmse(self, state: TaskState, history: Tensor, corrections: Tensor) -> Tensor:
        """输出候选六步闭环的平面速度RMSE，供独立配对指标核验。"""
        values = []
        for index in range(corrections.shape[1]):
            branch_state = state
            branch_history = history
            squared_error = torch.zeros(history.shape[0], device=history.device)
            for step in range(self.horizon):
                nominal = self.actor(branch_history)
                action = nominal + corrections[:, index] if step == 0 else nominal
                branch_state = self.world_model(branch_state, action)
                velocity = self.task.tracking_velocity(branch_state)
                squared_error += (velocity[:, :2] - branch_state.command[:, :2]).square().sum(-1)
                branch_history = append_history(
                    branch_history, self.task.observe(branch_state, noisy=False))
            values.append((squared_error / (2 * self.horizon)).sqrt())
        return torch.stack(values, -1)

    @torch.enable_grad()
    def select(self, state: TaskState, history: Tensor) -> ActionSelection:
        """对同一初态作中心梯度与三档非线性复算，零动作始终为候选。"""
        nominal = self.actor(history)
        zero = torch.zeros_like(nominal)
        baseline_cost = self._cost(state, history, zero)
        variable = zero.detach().requires_grad_(True)
        variable_cost = self._cost(state, history, variable)
        gradient = torch.autograd.grad(variable_cost.sum(), variable)[0]
        direction = -gradient / gradient.abs().amax(-1, keepdim=True).clamp_min(1e-8)
        proposal = self.correction_limit * direction
        candidates = (proposal, 0.5 * proposal, 0.25 * proposal, zero)
        costs = torch.stack(tuple(self._cost(state, history, candidate) for candidate in candidates), -1)
        indices = costs.argmin(-1)
        candidate_matrix = torch.stack(candidates, 1)
        selected = candidate_matrix.gather(1, indices[:, None, None].expand(-1, 1, nominal.shape[-1])).squeeze(1)
        selected_cost = costs.gather(1, indices[:, None]).squeeze(1)
        return ActionSelection(nominal + selected, selected, baseline_cost, selected_cost, gradient.norm(dim=-1),
                               baseline_cost - selected_cost)


class HistoryActionSelector:
    """用只读20帧传感历史的成对干预学生在线优化当前动作。"""

    def __init__(self, task, model: InterventionModel, *, horizon=6, correction_limit=0.10,
                 pair_error=0.0, uncertainty_radius=1.96):
        self.task = task
        self.model = model
        self.horizon = horizon
        self.correction_limit = correction_limit
        self.pair_error = pair_error
        self.uncertainty_radius = uncertainty_radius
        self.velocity_scale = torch.tensor((0.2, 0.2, 0.4), device=task.device)
        self.effort_limit = torch.tensor(
            [task.cfg.control.effort_limit[name.split("_")[1]] for name in JOINT_NAMES],
            device=task.device,
        )

    def _cost(self, history: Tensor, command: Tensor, correction: Tensor, parameters: Tensor) -> Tensor:
        batch = history.shape[0]
        commands = command[:, None, :].expand(-1, self.horizon, -1)
        corrections = correction.new_zeros(batch, self.horizon, 12)
        corrections[:, 0] = correction
        outputs = self.model.predict(history, commands, corrections, parameters)
        velocity_error = (outputs[..., :3] - command[:, None]) / self.velocity_scale
        posture = outputs[..., 3:5].square().mean(-1) / 0.2**2
        load = (outputs[..., 5:] / self.effort_limit).square().mean(-1)
        discount = torch.tensor([0.95**step for step in range(self.horizon)], device=history.device)
        task_cost = (discount * (velocity_error[..., :2].square().mean(-1)
                                 + 0.25 * velocity_error[..., 2].square()
                                 + 0.05 * posture + 0.05 * load)).sum(-1)
        normalized_correction = correction / self.correction_limit
        return task_cost + 0.01 * normalized_correction.square().mean(-1)

    def _cost_quadratic(self, history: Tensor, command: Tensor, correction: Tensor,
                        parameters: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """返回局部系数上的代价、梯度与半Hessian。"""
        batch = history.shape[0]
        commands = command[:, None, :].expand(-1, self.horizon, -1)
        corrections = correction.new_zeros(batch, self.horizon, 12)
        corrections[:, 0] = correction
        nominal, basis = self.model.components(history, commands, corrections)
        target = nominal.new_zeros(nominal.shape)
        target[..., :3] = commands
        weights = nominal.new_zeros(nominal.shape)
        discount = nominal.new_tensor([0.95**step for step in range(self.horizon)])
        weights[..., :2] = discount[None, :, None] / (2 * self.velocity_scale[:2].square())
        weights[..., 2] = discount * 0.25 / self.velocity_scale[2].square()
        weights[..., 3:5] = (discount * (0.05 / (2 * 0.2**2)))[None, :, None]
        weights[..., 5:] = (discount[None, :, None] * 0.05
                            / (12 * self.effort_limit[None, None, :].square()))
        residual = nominal - target
        outputs = nominal + (basis * parameters[:, None, None, :]).sum(-1)
        fitted_residual = outputs - target
        value = (weights * fitted_residual.square()).sum(dim=(-1, -2))
        value = value + 0.01 * (correction / self.correction_limit).square().mean(-1)
        gradient = 2 * torch.einsum("bhop,bho,bho->bp", basis, weights, fitted_residual)
        half_hessian = torch.einsum("bhop,bho,bhoq->bpq", basis, weights, basis)
        return value, gradient, half_hessian

    @torch.no_grad()
    def predict_costs(self, history: Tensor, command: Tensor, parameters: Tensor,
                      corrections: Tensor) -> Tensor:
        """以同一在线参数估计重算一组当前修正候选。"""
        return torch.stack(tuple(self._cost(history, command, corrections[:, index], parameters)
                                 for index in range(corrections.shape[1])), -1)

    @torch.enable_grad()
    def select(self, history: Tensor, command: Tensor, parameters: Tensor,
               covariance: Tensor) -> ActionSelection:
        zero = torch.zeros(history.shape[0], 12, dtype=history.dtype, device=history.device)
        baseline_cost = self._cost(history, command, zero, parameters)
        variable = zero.detach().requires_grad_(True)
        gradient = torch.autograd.grad(self._cost(history, command, variable, parameters).sum(), variable)[0]
        direction = -gradient / gradient.abs().amax(-1, keepdim=True).clamp_min(1e-8)
        proposal = self.correction_limit * direction
        candidates = (proposal, 0.5 * proposal, 0.25 * proposal, zero)
        point_costs = torch.stack(tuple(self._cost(history, command, candidate, parameters)
                                        for candidate in candidates), -1)
        adjusted_scores = []
        _, zero_gradient, zero_curvature = self._cost_quadratic(history, command, zero, parameters)
        for candidate in candidates[:-1]:
            candidate_cost, candidate_gradient, candidate_curvature = self._cost_quadratic(
                history, command, candidate, parameters)
            gain = baseline_cost - candidate_cost
            parameter_gradient = zero_gradient - candidate_gradient
            variance = torch.einsum("bi,bij,bj->b", parameter_gradient, covariance, parameter_gradient)
            factor = torch.linalg.cholesky(covariance)
            gain_curvature = zero_curvature - candidate_curvature
            whitened = factor.transpose(-1, -2) @ gain_curvature @ factor
            worst_curvature = torch.linalg.eigvalsh(whitened)[..., 0].clamp_max(0).abs()
            adjusted_scores.append(
                gain - self.uncertainty_radius * variance.clamp_min(0).sqrt()
                - self.uncertainty_radius**2 * worst_curvature - self.pair_error
            )
        adjusted_scores.append(torch.zeros_like(baseline_cost))
        adjusted_scores = torch.stack(adjusted_scores, -1)
        indices = adjusted_scores.argmax(-1)
        candidate_matrix = torch.stack(candidates, 1)
        selected = candidate_matrix.gather(1, indices[:, None, None].expand(-1, 1, 12)).squeeze(1)
        selected_cost = point_costs.gather(1, indices[:, None]).squeeze(1)
        selected_score = adjusted_scores.gather(1, indices[:, None]).squeeze(1)
        return ActionSelection(selected, selected, baseline_cost, selected_cost, gradient.norm(dim=-1),
                               selected_score)
