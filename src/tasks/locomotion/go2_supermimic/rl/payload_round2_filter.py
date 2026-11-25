# Copyright (c) 2026-2027 zh
"""内容：基于四步传感残差和质量 JVP 的在线滤波及发布诊断。"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .online_payload import OnlineMassEstimator


@dataclass(frozen=True)
class FilterConfig:
    process_variance: float = 0.08
    minimum_information: float = 0.01
    minimum_explained_fraction: float = 0.015
    residual_power: float = 1.0
    maximum_step_kg: float = 1.5
    variance_floor: float = 0.25
    likelihood_memory: float = 0.5
    prior_strength: float = 0.1


# 候选在运行标定集前固定。第一组复用旧门控超参，另三组验证历史证据与先验尺度。
FILTER_OPTIONS = {
    "legacy_gate": None,
    "local_low_q": FilterConfig(process_variance=0.02, likelihood_memory=0.0, maximum_step_kg=1.0),
    "accumulated": FilterConfig(),
    "wide_high_q": FilterConfig(process_variance=0.25, minimum_explained_fraction=0.025,
                                likelihood_memory=0.65, maximum_step_kg=2.0, variance_floor=0.5),
    "tempered_weights": FilterConfig(residual_power=0.5, likelihood_memory=0.65),
}


class Round2MassEstimator(OnlineMassEstimator):
    """归一化残差的局部 GN 提案结合有限网格与独立多窗证据。"""

    def __init__(self, model, num_envs: int, device: str, *, initial_mean: float = 0.0,
                 initial_variance: float = 1.0, config: FilterConfig):
        super().__init__(model, num_envs, device, initial_mean=initial_mean, initial_variance=initial_variance,
                         process_variance=config.process_variance, minimum_information=config.minimum_information,
                         minimum_explained_fraction=config.minimum_explained_fraction,
                         maximum_step_kg=config.maximum_step_kg)
        self.config = config
        self.grid = torch.arange(25, device=device, dtype=self.mean.dtype) * (model.max_mass_kg / 24.0)
        self.grid_cost = torch.zeros((num_envs, len(self.grid)), device=device)
        self.has_cost = torch.zeros_like(self.mean, dtype=torch.bool)
        sensor_scale = model.sensor_scale[None, :]
        residual_scale = getattr(model, "residual_scale", sensor_scale)
        self.scale = sensor_scale * (residual_scale / sensor_scale).pow(config.residual_power)

    @torch.no_grad()
    def reset(self, mask: Tensor | None = None) -> None:
        super().reset(mask)
        region = slice(None) if mask is None else mask
        self.grid_cost[region] = 0.0
        self.has_cost[region] = False

    @torch.no_grad()
    def update(self, history: Tensor, actions: Tensor, observations: Tensor, valid: Tensor | None = None):
        cfg = self.config
        if valid is None:
            valid = torch.ones_like(self.has_cost)
        mean = self.mean
        prior = (self.variance + cfg.process_variance).clamp(max=36.0)
        prediction, derivative = torch.func.jvp(
            lambda mass: self.model.predict_window(history, actions, mass),
            (mean,), (torch.ones_like(mean),),
        )
        residual = (observations - prediction) / self.scale
        jacobian = derivative / self.scale
        information = jacobian.square().sum(dim=(1, 2))
        numerator = (jacobian * residual).sum(dim=(1, 2))
        gn_delta = numerator / (information + prior.reciprocal() + self.ridge)
        gn_delta = gn_delta.clamp(-cfg.maximum_step_kg, cfg.maximum_step_kg)
        proposal = (mean + gn_delta).clamp(0, self.model.max_mass_kg)
        candidates = torch.cat((self.grid.expand(len(mean), -1), proposal[:, None], mean[:, None]), dim=1)
        count = candidates.shape[1]
        predictions = self.model.predict_window(
            history.repeat_interleave(count, dim=0), actions.repeat_interleave(count, dim=0), candidates.flatten(),
        ).reshape(len(mean), count, *observations.shape[1:])
        cost = ((observations[:, None] - predictions) / self.scale).square().mean(dim=(2, 3))
        accumulated = torch.where(self.has_cost[:, None],
                                  self.grid_cost * cfg.likelihood_memory + cost[:, :-2] * (1 - cfg.likelihood_memory),
                                  cost[:, :-2])
        self.grid_cost.copy_(torch.where(valid[:, None], accumulated, self.grid_cost))
        self.has_cost |= valid
        closest = (candidates[:, -2:] / (self.model.max_mass_kg / 24)).round().long().clamp(0, 24)
        recent_adjustment = cfg.likelihood_memory * (accumulated - cost[:, :-2])
        score = torch.cat((accumulated, cost[:, -2:] + recent_adjustment.gather(1, closest)), dim=1)
        offsets = candidates - mean[:, None]
        score = score + cfg.prior_strength * offsets.square() / (prior[:, None] * residual.shape[1] * residual.shape[2])
        score.masked_fill_(offsets.abs() > cfg.maximum_step_kg + 1e-6, float("inf"))
        index = score.argmin(dim=1, keepdim=True)
        candidate = candidates.gather(1, index).squeeze(1)
        change = candidate - mean
        old_mse, new_mse = cost[:, -1], cost.gather(1, index).squeeze(1)
        gain = (old_mse - new_mse) / old_mse.clamp_min(1e-8)
        supported = valid & (information >= cfg.minimum_information) & (gain >= cfg.minimum_explained_fraction)
        supported &= old_mse > 1e-6
        large = change.abs() >= self.large_change_kg
        sign = change.sign()
        confirmed = (self.pending_count > 0) & (self.pending_sign == sign)
        accept = supported & (~large | confirmed)
        self.pending_count.copy_(torch.where(valid, (supported & large & ~confirmed).long(), self.pending_count))
        self.pending_sign.copy_(torch.where(valid, sign, self.pending_sign))
        posterior = (information + prior.reciprocal()).reciprocal().clamp(cfg.variance_floor, 36.0)
        self.mean.copy_(torch.where(accept, candidate, mean))
        self.variance.copy_(torch.where(valid, torch.where(accept, posterior, prior), self.variance))
        return {"candidate_mass_kg": candidate, "gauss_newton_mass_kg": proposal, "delta_mass_kg": change,
                "information": information, "signed_jtr": numerator, "explained_fraction": gain,
                "residual_mse": old_mse, "candidate_mse": new_mse, "accepted": accept,
                "candidate_grid_kg": candidates, "candidate_grid_mse": cost,
                "candidate_grid_score": score, "whitened_residual": residual, "whitened_jacobian": jacobian}
