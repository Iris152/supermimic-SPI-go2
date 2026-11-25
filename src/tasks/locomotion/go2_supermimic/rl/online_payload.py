# Copyright (c) 2026-2027 zh
"""内容：提供可微观测世界模型与部署期在线质量后验校正。"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from agents.supermimic.policy import Mlp

from ..mdp.state_spec import CONTEXT_ENCODER_BIAS, JOINT_NAMES


class ObservationWorldModel(nn.Module):
    """从本体历史和候选质量预测四步传感器观测及结构化状态增量。"""

    def __init__(self, *, history_length: int = 20, hidden_dim: int = 128, max_mass_kg: float = 6.0,
                 physical_delta_dim: int = 0):
        super().__init__()
        self.history_length = history_length
        self.hidden_dim = hidden_dim
        self.max_mass_kg = float(max_mass_kg)
        self.physical_delta_dim = physical_delta_dim
        self.encoder = nn.Sequential(nn.Linear(history_length * 42, hidden_dim), nn.SiLU(),
                                     nn.Linear(hidden_dim, hidden_dim), nn.SiLU())
        self.transition = nn.Sequential(nn.Linear(hidden_dim + 13, hidden_dim), nn.SiLU(),
                                        nn.Linear(hidden_dim, hidden_dim))
        self.observation_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
                                              nn.Linear(hidden_dim, 30))
        self.delta_head = nn.Sequential(nn.Linear(hidden_dim + 13, hidden_dim), nn.SiLU(),
                                        nn.Linear(hidden_dim, 30))
        self.register_buffer("history_mean", torch.zeros(42))
        self.register_buffer("history_scale", torch.ones(42))
        self.register_buffer("action_mean", torch.zeros(12))
        self.register_buffer("action_scale", torch.ones(12))
        self.register_buffer("sensor_mean", torch.zeros(30))
        self.register_buffer("sensor_scale", torch.ones(30))
        if physical_delta_dim:
            self.physical_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
                                               nn.Linear(hidden_dim, physical_delta_dim))
            self.register_buffer("physical_mean", torch.zeros(physical_delta_dim))
            self.register_buffer("physical_scale", torch.ones(physical_delta_dim))
            self.register_buffer("residual_scale", torch.ones(4, 30))

    def encode(self, history: Tensor) -> Tensor:
        return self.encoder(((history - self.history_mean) / self.history_scale).flatten(1))

    def advance(self, latent: Tensor, sensor: Tensor, action: Tensor, mass_kg: Tensor):
        normalized_action = (action - self.action_mean) / self.action_scale
        normalized_mass = mass_kg.reshape(-1, 1) / self.max_mass_kg
        condition = torch.cat((normalized_action, normalized_mass), dim=-1)
        latent = latent + self.transition(torch.cat((latent, condition), dim=-1))
        direct = self.observation_head(latent)
        delta = self.delta_head(torch.cat((latent, condition), dim=-1))
        normalized_sensor = (sensor - self.sensor_mean) / self.sensor_scale
        prediction = self.sensor_mean + self.sensor_scale * (0.5 * (direct + normalized_sensor + delta))
        return latent, prediction, self.sensor_mean + self.sensor_scale * direct, self.sensor_scale * delta

    @torch.no_grad()
    def set_statistics(self, histories: Tensor, actions: Tensor, targets: Tensor,
                       physical_targets: Tensor | None = None) -> None:
        """仅用训练划分更新固定输入与观测归一化尺度。"""
        self.history_mean.copy_(histories.reshape(-1, 42).mean(0))
        self.history_scale.copy_(histories.reshape(-1, 42).std(0, unbiased=False).clamp_min(0.02))
        self.action_mean.copy_(actions.reshape(-1, 12).mean(0))
        self.action_scale.copy_(actions.reshape(-1, 12).std(0, unbiased=False).clamp_min(0.03))
        self.sensor_mean.copy_(targets.reshape(-1, 30).mean(0))
        self.sensor_scale.copy_(targets.reshape(-1, 30).std(0, unbiased=False).clamp_min(0.03))
        if self.physical_delta_dim:
            self.residual_scale.copy_(self.sensor_scale[None, :].expand_as(self.residual_scale))
        if physical_targets is not None:
            self.physical_mean.copy_(physical_targets.reshape(-1, self.physical_delta_dim).mean(0))
            self.physical_scale.copy_(physical_targets.reshape(-1, self.physical_delta_dim).std(
                0, unbiased=False).clamp_min(1e-4))

    def forward(self, history: Tensor, actions: Tensor, mass_kg: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """返回融合观测预测、直接观测头预测和结构化增量头预测。"""
        if history.ndim != 3 or history.shape[1:] != (self.history_length, 42):
            raise ValueError(f"History must have shape [B,{self.history_length},42]")
        if actions.ndim != 3 or actions.shape[0] != history.shape[0] or actions.shape[2] != 12:
            raise ValueError("Actions must have shape [B,H,12]")
        if mass_kg.shape not in ((history.shape[0],), (history.shape[0], 1)):
            raise ValueError("Candidate mass must have shape [B] or [B,1]")
        if actions.shape[1] < 1:
            raise ValueError("Prediction horizon must contain at least one action")

        latent = self.encode(history)
        sensor = history[:, -1, :30]
        predicted, direct_predictions, delta_predictions, physical_predictions = [], [], [], []
        for action in actions.unbind(1):
            latent, sensor, direct, delta = self.advance(latent, sensor, action, mass_kg)
            predicted.append(sensor)
            direct_predictions.append(direct)
            delta_predictions.append(delta)
            if self.physical_delta_dim:
                physical_predictions.append(self.physical_mean + self.physical_scale * self.physical_head(latent))
        if self.physical_delta_dim:
            return (torch.stack(predicted, dim=1), torch.stack(physical_predictions, dim=1),
                    torch.stack(delta_predictions, dim=1))
        return (torch.stack(predicted, dim=1), torch.stack(direct_predictions, dim=1),
                torch.stack(delta_predictions, dim=1))

    def predict_window(self, history: Tensor, actions: Tensor, mass_kg: Tensor) -> Tensor:
        """部署期滚动观测预测入口。"""
        latent, sensor = self.encode(history), history[:, -1, :30]
        predictions = []
        for action in actions.unbind(1):
            latent, sensor, _, _ = self.advance(latent, sensor, action, mass_kg)
            predictions.append(sensor)
        return torch.stack(predictions, dim=1)

    def imagine_step(self, task, state, history: Tensor, actor_action: Tensor, cfg):
        """用本体历史编码器、同一质量条件转移和结构头产生可微任务状态。"""
        if not self.physical_delta_dim:
            raise RuntimeError("The shared world model has no structured task-state head")
        scale = actor_action.new_tensor([cfg.control.action_scales[name.split("_")[1]] for name in JOINT_NAMES])
        bias = state.context[:, CONTEXT_ENCODER_BIAS]
        target = task.default_joint_pos + actor_action * scale - bias
        previous_action = history[:, :, 30:42]
        history_targets = task.default_joint_pos + previous_action * scale - bias[:, None]
        world_history = torch.cat((history[:, :, :30], history_targets), dim=-1)
        latent = self.encode(world_history)
        sensor = history[:, -1, :30]
        mass = task.embodiment_mass(state).detach()
        latent, predicted_sensor, _, _ = self.advance(latent, sensor, target, mass)
        delta = self.physical_mean + self.physical_scale * torch.tanh(self.physical_head(latent))
        physical = task.integrate(state, actor_action, delta)
        predicted = task.advance(state, actor_action, physical)
        frame = task.observe(predicted, noisy=False)
        return predicted, torch.cat((predicted_sensor, frame[:, 30:]), dim=-1)


class BeliefActorAdapter(nn.Module):
    """在已有质量条件 Actor 上增加均值与方差两个因果 belief 输入。"""

    def __init__(self, source_actor: nn.Module):
        super().__init__()
        required = ("encode", "frame_normalizer", "actor", "history_length", "observation_dim")
        if any(not hasattr(source_actor, name) for name in required):
            raise TypeError("Belief adapter requires a SuperMimic history actor")
        self.source_actor = source_actor
        self.history_length = source_actor.history_length
        self.observation_dim = source_actor.observation_dim
        source_network = source_actor.actor.network
        dimensions = [source_network[0].in_features + 1]
        for layer in source_network:
            if isinstance(layer, nn.Linear):
                dimensions.append(layer.out_features)
        self.actor = Mlp(dimensions).to(device=source_network[0].weight.device,
                                        dtype=source_network[0].weight.dtype)
        self._copy_source_head(source_network)
        for parameter in self.source_actor.parameters():
            parameter.requires_grad_(False)
        for parameter in self.source_actor.encoder.parameters():
            parameter.requires_grad_(True)

    @torch.no_grad()
    def _copy_source_head(self, source_network) -> None:
        target_layers = [layer for layer in self.actor.network if isinstance(layer, nn.Linear)]
        source_layers = [layer for layer in source_network if isinstance(layer, nn.Linear)]
        for target, source in zip(target_layers[1:], source_layers[1:], strict=True):
            target.weight.copy_(source.weight)
            target.bias.copy_(source.bias)
        target_layers[0].weight.zero_()
        target_layers[0].weight[:, :-2].copy_(source_layers[0].weight[:, :-1])
        target_layers[0].weight[:, -2].copy_(0.6 * source_layers[0].weight[:, -1])
        target_layers[0].bias.copy_(source_layers[0].bias)

    def _features(self, history: Tensor, mean: Tensor, variance: Tensor) -> Tensor:
        latent, velocity = self.source_actor.encode(history)
        current = self.source_actor.frame_normalizer(history[:, -1])
        belief_mean = mean.clamp(0.0, 6.0) / 6.0
        log_variance = variance.clamp(0.02, 36.0).log()
        return torch.cat((latent, velocity, current, belief_mean[:, None], log_variance[:, None]), dim=-1)

    def forward_belief(self, history: Tensor, mean: Tensor, variance: Tensor) -> Tensor:
        return self.actor(self._features(history, mean, variance))

    def encode(self, history: Tensor):
        return self.source_actor.encode(history)

    def policy_parameters(self):
        return (*self.source_actor.encoder.parameters(), *self.actor.parameters())

    def forward(self, history: Tensor) -> Tensor:
        mean = self.source_actor.estimate_embodiment(history)
        return self.forward_belief(history, mean, torch.ones_like(mean))


class OnlineMassEstimator:
    """用世界模型关于质量的导数递推标量质量均值与方差。"""

    def __init__(self, model: ObservationWorldModel, num_envs: int, device: torch.device | str, *,
                 initial_mean: float = 0.0, initial_variance: float = 1.0, process_variance: float = 0.02,
                 minimum_information: float = 1e-3, minimum_explained_fraction: float = 0.01,
                 large_change_kg: float = 0.75, maximum_step_kg: float = 5.0,
                 ridge: float = 1e-4):
        self.model = model
        self.device = torch.device(device)
        self.initial_mean, self.initial_variance = float(initial_mean), float(initial_variance)
        self.mean = torch.full((num_envs,), self.initial_mean, dtype=torch.float32, device=self.device)
        self.variance = torch.full_like(self.mean, initial_variance)
        self.pending_sign = torch.zeros_like(self.mean)
        self.pending_count = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.process_variance = float(process_variance)
        self.minimum_information = float(minimum_information)
        self.minimum_explained_fraction = float(minimum_explained_fraction)
        self.large_change_kg = float(large_change_kg)
        self.maximum_step_kg = float(maximum_step_kg)
        self.ridge = float(ridge)

    @torch.no_grad()
    def reset(self, mask: Tensor | None = None) -> None:
        """初始化全部或指定环境的 belief。"""
        if mask is None:
            self.mean.fill_(self.initial_mean)
            self.variance.fill_(self.initial_variance)
            self.pending_sign.zero_()
            self.pending_count.zero_()
            return
        self.mean[mask] = self.initial_mean
        self.variance[mask] = self.initial_variance
        self.pending_sign[mask] = 0.0
        self.pending_count[mask] = 0

    @torch.no_grad()
    def update(self, history: Tensor, actions: Tensor, observations: Tensor,
               valid: Tensor | None = None) -> dict[str, Tensor]:
        """以不重叠的四步观测窗口执行一次质量后验校正。"""
        if observations.shape != (history.shape[0], actions.shape[1], 30):
            raise ValueError("Observed window must have shape [B,H,30]")
        if actions.shape[1] != 4:
            raise ValueError("Online mass updates require the configured four-step window")
        prior_variance = (self.variance + self.process_variance).clamp(max=36.0)
        direction = torch.ones_like(self.mean)
        predict = lambda mass: self.model.predict_window(history, actions, mass)
        base_prediction, derivative = torch.func.jvp(predict, (self.mean,), (direction,))
        scale = getattr(self.model, "residual_scale", self.model.sensor_scale)
        scale = scale.unsqueeze(0) if scale.ndim == 2 else scale.view(1, 1, 30)
        residual = (observations - base_prediction) / scale
        whitened_derivative = derivative / scale
        numerator = (whitened_derivative * residual).sum(dim=(1, 2))
        information = whitened_derivative.square().sum(dim=(1, 2))
        change = numerator / (information + prior_variance.reciprocal() + self.ridge)
        change = change.clamp(-self.maximum_step_kg, self.maximum_step_kg)
        change = torch.where((self.mean <= 0.0) & (change < 0.0), torch.zeros_like(change), change)
        change = torch.where((self.mean >= self.model.max_mass_kg) & (change > 0.0),
                             torch.zeros_like(change), change)
        old_error = residual.square().mean(dim=(1, 2))
        # JVP 给出局部牛顿步，随后用固定质量网格做一次模型损失下降验证，
        # 避免局部线性近似在突变窗口中低估真实质量变化。
        local_candidates = torch.stack(
            [(self.mean + offset).clamp(0.0, self.model.max_mass_kg)
             for offset in torch.linspace(-1.0, 1.0, 9, device=self.device)], dim=1)
        local_candidates = torch.cat(((self.mean + change).clamp(0.0, self.model.max_mass_kg)[:, None],
                                      local_candidates), dim=1)
        candidate_history = history[:, None].expand(-1, local_candidates.shape[1], -1, -1)
        candidate_actions = actions[:, None].expand(-1, local_candidates.shape[1], -1, -1)
        candidate_predictions = self.model.predict_window(
            candidate_history.reshape(-1, history.shape[1], history.shape[2]),
            candidate_actions.reshape(-1, actions.shape[1], actions.shape[2]),
            local_candidates.reshape(-1),
        ).reshape(history.shape[0], local_candidates.shape[1], actions.shape[1], 30)
        candidate_errors = ((observations[:, None] - candidate_predictions) / scale).square().mean(dim=(2, 3))
        best = candidate_errors.argmin(dim=1)
        candidate = local_candidates.gather(1, best[:, None]).squeeze(1)
        change = candidate - self.mean
        new_error = candidate_errors.gather(1, best[:, None]).squeeze(1)
        explained_fraction = ((old_error - new_error) / old_error.clamp_min(1e-8)).clamp(-1.0, 1.0)
        informative = ((information >= self.minimum_information)
                       & (explained_fraction >= self.minimum_explained_fraction)
                       & (old_error > 1e-6))
        if valid is not None:
            informative &= valid

        large = change.abs() >= self.large_change_kg
        sign = change.sign()
        confirmed = (self.pending_count > 0) & (sign == self.pending_sign)
        accepted = informative & (~large | confirmed)
        posterior_variance = (information + prior_variance.reciprocal() + self.ridge).reciprocal()
        self.mean.copy_(torch.where(accepted, candidate, self.mean))
        self.variance.copy_(torch.where(accepted, posterior_variance.clamp(0.02, 36.0), prior_variance))

        pending = informative & large & ~confirmed
        self.pending_sign.copy_(torch.where(pending, sign, torch.where(accepted, 0.0, self.pending_sign)))
        self.pending_count.copy_(torch.where(pending, self.pending_count + 1,
                                             torch.where(accepted | ~informative, 0, self.pending_count)))
        return {
            "candidate_mass_kg": candidate,
            "delta_mass_kg": change,
            "information": information,
            "explained_fraction": explained_fraction,
            "residual_mse": old_error,
            "candidate_mse": new_error,
            "accepted": accepted,
            "mean_kg": self.mean.clone(),
            "variance_kg2": self.variance.clone(),
        }


class OnlinePayloadWindow:
    """仅消费实际发送的目标和随后观测，维护每行真实历史与四步边界。"""

    def __init__(self, estimator: OnlineMassEstimator, sensor: Tensor, previous_target: Tensor):
        self.estimator = estimator
        self.length = estimator.model.history_length
        token = torch.cat((sensor, previous_target), dim=-1)
        self.history = token[:, None].expand(-1, self.length, -1).clone()
        self.age = torch.zeros(sensor.shape[0], dtype=torch.long, device=sensor.device)
        self.actions, self.observations = [], []

    @torch.no_grad()
    def advance(self, target: Tensor, sensor: Tensor, done: Tensor):
        if not self.actions:
            self.start = self.history
            self.valid = self.age >= self.length
        self.valid &= ~done
        self.actions.append(target.clone())
        self.observations.append(sensor.clone())
        token = torch.cat((sensor, target), dim=-1)
        self.history = torch.cat((self.history[:, 1:], token[:, None]), dim=1)
        self.history[done] = token[done, None]
        self.age = torch.where(done, 0, self.age + 1)
        self.estimator.reset(done)
        if len(self.actions) == 4:
            update = None
            if self.valid.any():
                update = self.estimator.update(self.start, torch.stack(self.actions, dim=1),
                                               torch.stack(self.observations, dim=1), self.valid)
                update["valid"] = self.valid.clone()
            self.actions.clear()
            self.observations.clear()
            return update


def constant_mass_seed_mask(mass_history: Tensor, horizon: int = 4) -> Tensor:
    """起点及想象终点共 H+1 个采集状态质量恒定时才保留 H 步种子。"""
    if mass_history.ndim != 2 or horizon < 1:
        raise ValueError("Mass history must be [T,B] with a positive imagination horizon")
    valid = torch.zeros_like(mass_history, dtype=torch.bool)
    for start in range(max(0, mass_history.shape[0] - horizon)):
        segment = mass_history[start:start + horizon + 1]
        valid[start] = (segment.max(dim=0).values - segment.min(dim=0).values).abs() <= 1e-5
    return valid


@torch.no_grad()
def belief_conditioned_actions(actor: nn.Module, history: Tensor, mean_kg: Tensor,
                               variance_kg2: Tensor, *, maximum_mass_kg: float = 6.0) -> Tensor:
    """用三点高斯求积把质量 belief 映射为质量条件策略的动作期望。"""
    if not hasattr(actor, "forward_with_embodiment"):
        raise TypeError("Belief-conditioned actions require a mass-conditioned SuperMimic actor")
    spread = (3.0 * variance_kg2.clamp_min(0.0)).sqrt()
    center = mean_kg.clamp(0.0, maximum_mass_kg)
    lower = (center - spread).clamp(0.0, maximum_mass_kg)
    upper = (center + spread).clamp(0.0, maximum_mass_kg)
    return (2.0 / 3.0 * actor.forward_with_embodiment(history, center)
            + 1.0 / 6.0 * actor.forward_with_embodiment(history, lower)
            + 1.0 / 6.0 * actor.forward_with_embodiment(history, upper))


def sensor_observation(task, state) -> Tensor:
    """提取策略实际可读的 30 维本体传感器。"""
    return task.observe(state, noisy=False)[:, :30]


def low_level_joint_targets(task, state, actions: Tensor, cfg) -> Tensor:
    """按 ActionTerm 的 default + scale * action - encoder bias 还原已发目标。"""
    scales = actions.new_tensor([cfg.control.action_scales[name.split("_")[1]] for name in JOINT_NAMES])
    bias = state.context[:, CONTEXT_ENCODER_BIAS]
    return task.default_joint_pos + actions * scales - bias


def nominal_joint_targets(task, state, cfg) -> Tensor:
    """生成历史首帧对应的名义低层目标。"""
    zeros = torch.zeros((state.physical.shape[0], len(JOINT_NAMES)), device=state.physical.device)
    return low_level_joint_targets(task, state, zeros, cfg)
