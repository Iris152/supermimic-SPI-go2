# Copyright (c) 2026-2027 zh
"""内容：用本体历史学习配对动作响应，并以固定先验辨识局部闭环系数。"""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .world_model import RunningNorm


class AffinePrediction(NamedTuple):
    """物理单位的标称轨迹与八列局部响应基。"""

    nominal: Tensor
    basis: Tensor


class InterventionLoss(NamedTuple):
    """母快照的绝对预测、动作差分与基函数幅度损失。"""

    total: Tensor
    absolute: Tensor
    paired: Tensor
    basis: Tensor


class InterventionModel(nn.Module):
    """仅接收已到达的20×89历史、已知命令和外加归一化动作修正。

    输出为每步三维跟踪速度、二维投影重力与十二维关节周期峰值力矩。
    四个偏差系数和四个动作效果系数在一个支持窗口内共同拟合，不能解释为
    质量、外力或电机效率。未来动作仅经因果GRU递推影响其后的预测。
    """

    history_length = 20
    observation_dim = 89
    action_dim = 12
    output_dim = 17
    rank = 4
    parameter_dim = 2 * rank

    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        self.history_norm = RunningNorm(self.observation_dim)
        self.command_norm = RunningNorm(3)
        self.output_norm = RunningNorm(self.output_dim)
        self.pair_norm = RunningNorm(self.output_dim)
        self.encoder = nn.Sequential(
            nn.Linear(self.history_length * self.observation_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
        )
        self.recurrent = nn.GRUCell(3 + self.action_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, self.output_dim * (1 + 2 * self.rank))

    @torch.no_grad()
    def update_statistics(self, history: Tensor, commands: Tensor, targets: Tensor) -> None:
        """只在训练集上调用；targets为[B,K,H,17]，零修正分支位于K=0。"""
        self.history_norm.update(history)
        self.command_norm.update(commands)
        self.output_norm.update(targets)
        self.pair_norm.update(targets[:, 1:] - targets[:, :1])

    def _rollout(self, initial: Tensor, commands: Tensor, corrections: Tensor) -> Tensor:
        hidden = initial
        outputs = []
        for step in range(commands.shape[1]):
            inputs = torch.cat((commands[:, step], corrections[:, step]), -1)
            hidden = self.recurrent(inputs, hidden)
            outputs.append(self.head(hidden))
        return torch.stack(outputs, 1)

    def components(self, history: Tensor, commands: Tensor, corrections: Tensor) -> AffinePrediction:
        """返回f(X,C,U)和[B(X,C), T(X,C,U)-T(X,C,0)]。

        history、commands与corrections分别为[B,20,89]、[B,H,3]和[B,H,12]。
        两条GRU轨迹从同一历史编码出发，零修正时的动作效果列逐元素为零。
        """
        initial = self.encoder(self.history_norm(history).flatten(1))
        commands = self.command_norm(commands)
        intervention = self._rollout(initial, commands, corrections)
        baseline = self._rollout(initial, commands, torch.zeros_like(corrections))
        nominal = self.output_norm.unnormalize(intervention[..., :self.output_dim])
        bias_end = self.output_dim * (1 + self.rank)
        bias = baseline[..., self.output_dim:bias_end]
        response = intervention[..., bias_end:] - baseline[..., bias_end:]
        shape = (*corrections.shape[:2], self.output_dim, self.rank)
        normalized_basis = torch.cat((bias.reshape(shape), response.reshape(shape)), -1)
        scale = self.output_norm.var.sqrt() + 1e-6
        return AffinePrediction(nominal, normalized_basis * scale[:, None])

    def forward(self, history: Tensor, commands: Tensor, corrections: Tensor) -> Tensor:
        """先验中心z=0的预测；网络权重和归一化统计在在线调用时保持冻结。"""
        return self.components(history, commands, corrections).nominal

    def predict(self, history: Tensor, commands: Tensor, corrections: Tensor, parameters: Tensor) -> Tensor:
        """使用同一个[B,8]局部系数，返回物理单位[B,H,17]轨迹。"""
        nominal, basis = self.components(history, commands, corrections)
        return nominal + (basis * parameters[:, None, None, :]).sum(-1)

    def fit_local(self, history_blocks: Tensor, commands_blocks: Tensor, corrections_blocks: Tensor,
                  targets_blocks: Tensor, prior_precision: float = 1.0) -> tuple[Tensor, Tensor]:
        """以固定零均值先验和本次已完成支持块解八维岭回归。

        输入布局分别为[B,K,20,89]、[B,K,L,3]、[B,K,L,12]、[B,K,L,17]。
        返回z[B,8]和P[B,8,8]。每次重新建立正规方程，支持块不可含查询未来。
        本函数保留计算图，离线训练能通过Cholesky解反传到历史编码和响应基。
        """
        batch = history_blocks.shape[0]
        nominal, basis = self.components(
            history_blocks.flatten(0, 1), commands_blocks.flatten(0, 1), corrections_blocks.flatten(0, 1))
        scale = self.output_norm.var.sqrt() + 1e-6
        design = (basis / scale[:, None]).reshape(batch, -1, self.parameter_dim)
        residual = ((targets_blocks.detach().flatten(0, 1) - nominal) / scale).reshape(batch, -1, 1)
        identity = torch.eye(self.parameter_dim, dtype=design.dtype, device=design.device)
        precision = design.transpose(1, 2) @ design + prior_precision * identity
        right_hand_side = design.transpose(1, 2) @ residual
        factor = torch.linalg.cholesky(precision)
        parameters = torch.cholesky_solve(right_hand_side, factor).squeeze(-1)
        covariance = torch.cholesky_inverse(factor)
        return parameters, covariance

    @staticmethod
    def _group_huber(error: Tensor) -> Tensor:
        """速度、姿态和关节负荷各取通道均值，避免十二维负荷支配训练。"""
        values = F.huber_loss(error, torch.zeros_like(error), reduction="none", delta=1.0)
        return (values[..., :3].mean() + values[..., 3:5].mean() + values[..., 5:].mean()) / 3

    def paired_loss(self, history: Tensor, commands: Tensor, corrections: Tensor, targets: Tensor,
                    parameters: Tensor, *, beta: float = 1.0, basis_penalty: float = 1e-4) -> InterventionLoss:
        """同母快照各分支共享历史、命令和局部系数；K=0为零修正。

        history为[B,20,89]、commands为[B,H,3]，corrections与targets分别为
        [B,K,H,12]和[B,K,H,17]。parameters[B,8]由不重叠的支持块拟合。
        差分损失按训练集动作差分方差缩放，配对标签始终停止反传。
        """
        batch, branches, horizon = corrections.shape[:3]
        expanded_history = history[:, None].expand(-1, branches, -1, -1).flatten(0, 1)
        expanded_commands = commands[:, None].expand(-1, branches, -1, -1).flatten(0, 1)
        nominal, basis = self.components(expanded_history, expanded_commands, corrections.flatten(0, 1))
        basis = basis.reshape(batch, branches, horizon, self.output_dim, self.parameter_dim)
        prediction = nominal.reshape(batch, branches, horizon, self.output_dim)
        prediction = prediction + (basis * parameters[:, None, None, None, :]).sum(-1)
        targets = targets.detach()
        absolute = self._group_huber((prediction - targets) / (self.output_norm.var.sqrt() + 1e-6))
        differences = prediction[:, 1:] - prediction[:, :1]
        target_differences = targets[:, 1:] - targets[:, :1]
        paired = self._group_huber((differences - target_differences) / (self.pair_norm.var.sqrt() + 1e-6))
        basis_loss = (basis / (self.output_norm.var.sqrt() + 1e-6)[:, None]).square().mean()
        return InterventionLoss(absolute + beta * paired + basis_penalty * basis_loss,
                                absolute, paired, basis_loss)


def train_intervention_step(model: InterventionModel, optimizer: torch.optim.Optimizer,
                            support: tuple[Tensor, Tensor, Tensor, Tensor],
                            query: tuple[Tensor, Tensor, Tensor, Tensor], *, prior_precision: float = 1.0,
                            beta: float = 1.0, basis_penalty: float = 1e-4) -> dict[str, Tensor]:
    """固定窗口支持拟合后更新一次查询预测，调用方负责数据划分、排期和保存。"""
    optimizer.zero_grad(set_to_none=True)
    parameters, covariance = model.fit_local(*support, prior_precision=prior_precision)
    losses = model.paired_loss(*query, parameters, beta=beta, basis_penalty=basis_penalty)
    losses.total.backward()
    gradient_norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
    optimizer.step()
    return {"loss": losses.total.detach(), "absolute_loss": losses.absolute.detach(),
            "paired_loss": losses.paired.detach(), "basis_loss": losses.basis.detach(),
            "gradient_norm": gradient_norm.detach(), "parameter_rms": parameters.detach().square().mean().sqrt(),
            "gain_variance": covariance.detach()[:, model.rank:, model.rank:].diagonal(dim1=-2, dim2=-1).mean()}
