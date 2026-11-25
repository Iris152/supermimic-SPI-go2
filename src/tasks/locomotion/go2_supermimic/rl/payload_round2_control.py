# Copyright (c) 2026-2027 zh
"""内容：对拍 Go2 同快照控制梯度，提供冻结教师上的有界动作残差。"""

from __future__ import annotations

import math
from typing import Callable

import torch
from torch import Tensor, nn

from agents.supermimic.interfaces import TaskState, append_history

from ..mdp.reference_state import (
    ANGULAR_BODY,
    ANGULAR_MOMENTUM,
    CONTACT_FOUND,
    FEET,
    FOOT_CONTACT_FORCE,
    FOOT_VELOCITY_XY,
    GRAVITY,
    HEIGHT,
    HIPS,
    JOINT_ACCELERATION,
    JOINT_OFFSET,
    JOINT_TORQUE,
    JOINT_VELOCITY,
    LEG_CONTACT_FORCE,
)
from ..mdp.state_spec import JOINT_NAMES
from .online_payload import ObservationWorldModel
from .payload_evaluation import _roll_pitch_degrees


_STRUCTURE_GROUPS = {
    "root_position_residual": slice(0, 3),
    "root_rotation_residual": slice(3, 6),
    "root_linear_velocity_increment": slice(6, 9),
    "root_angular_velocity_increment": slice(9, 12),
    "joint_position_residual": slice(12, 24),
    "joint_velocity_increment": slice(24, 36),
    "joint_acceleration": slice(36, 48),
    "foot_contact": slice(48, 52),
    "foot_contact_force": slice(52, 64),
    "joint_torque": slice(64, 76),
    "leg_contact_force": slice(76, 77),
    "angular_momentum": slice(77, 80),
}
_STATE_GROUPS = {
    "base_height_m": HEIGHT,
    "body_angular_velocity_rad_s": ANGULAR_BODY,
    "joint_position_rad": JOINT_OFFSET,
    "joint_velocity_rad_s": JOINT_VELOCITY,
    "joint_acceleration_rad_s2": JOINT_ACCELERATION,
    "foot_position_m": FEET,
    "foot_horizontal_velocity_m_s": FOOT_VELOCITY_XY,
    "foot_contact_force_N": FOOT_CONTACT_FORCE,
    "joint_torque_Nm": JOINT_TORQUE,
    "leg_contact_force_N": LEG_CONTACT_FORCE,
    "angular_momentum_kg_m2_s": ANGULAR_MOMENTUM,
}
_HORIZONS = (1, 2, 4, 8, 32)
_STATE_FIELDS = ("physical", "memory", "command", "context")


class BoundedResidualActor(nn.Module):
    """对冻结的五帧原始策略增加零初始化的关节目标修正。"""

    def __init__(self, teacher: nn.Module, *, residual_scale: float = 0.10, hidden_dim: int = 64,
                 history_length: int = 20):
        super().__init__()
        if teacher.history_length != 5 or teacher.action_dim != len(JOINT_NAMES):
            raise ValueError("The residual actor requires the original five-frame Go2 teacher")
        if (history_length < teacher.history_length or hidden_dim < 1 or not math.isfinite(residual_scale)
                or residual_scale <= 0.0):
            raise ValueError("Invalid residual network dimensions or scale")
        self.teacher = teacher.eval().requires_grad_(False)
        self.residual_scale = float(residual_scale)
        self.history_length = history_length
        self.observation_dim = teacher.observation_dim
        self.residual = nn.Sequential(
            nn.Linear(self.history_length * self.observation_dim + 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, teacher.action_dim),
        ).to(teacher.frame_normalizer.mean)
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def train(self, mode: bool = True):
        super().train(mode)
        self.teacher.eval()
        return self

    def action_components(self, history: Tensor, mass_mean: Tensor, mass_variance: Tensor) -> tuple[Tensor, Tensor]:
        if history.ndim != 3 or history.shape[1:] != (self.history_length, self.observation_dim):
            raise ValueError(f"Residual actor history must have shape [B,{self.history_length},{self.observation_dim}]")
        teacher_action = self.teacher(history[:, -self.teacher.history_length:])
        normalized_history = self.teacher.frame_normalizer(history).flatten(1)
        mean = mass_mean.reshape(-1, 1).to(history).clamp(0.0, 6.0) / 6.0
        log_variance = mass_variance.reshape(-1, 1).to(history).clamp(0.02, 36.0).log()
        correction = self.residual_scale * self.residual(torch.cat((normalized_history, mean, log_variance), -1)).tanh()
        return teacher_action, correction

    def forward(self, history: Tensor, mass_mean: Tensor, mass_variance: Tensor) -> Tensor:
        teacher_action, correction = self.action_components(history, mass_mean, mass_variance)
        # 原策略未裁剪归一化动作。残差限幅后沿用环境本身的动作缩放与执行器限位。
        return teacher_action + correction


# ---------- 可微展开 ----------


def _model_history(model: ObservationWorldModel, history: Tensor, bias: Tensor,
                   action_coordinates: str | None) -> tuple[Tensor, Tensor]:
    coordinates = action_coordinates or getattr(model, "action_coordinates", "physical")
    if coordinates == "encoder":
        return history, torch.zeros_like(bias)
    if coordinates == "physical":
        return torch.cat((history[:, :, :30], history[:, :, 30:] - bias[:, None]), -1), bias
    raise ValueError(f"Unknown world-model action coordinates: {coordinates}")


def _imagine_step(model, task, state: TaskState, history: Tensor, action: Tensor, target: Tensor,
                  mass: Tensor, bounded_head: bool) -> tuple[TaskState, Tensor, Tensor, Tensor]:
    latent, sensor, _, _ = model.advance(model.encode(history), history[:, -1, :30], target, mass)
    raw_head = model.physical_head(latent)
    delta = model.physical_mean + model.physical_scale * (raw_head.tanh() if bounded_head else raw_head)
    predicted = task.advance(state, action, task.integrate(state, action, delta))
    return predicted, append_history(history, torch.cat((sensor, target), -1)), sensor, raw_head


def _stack_states(states: list[TaskState]) -> TaskState:
    return TaskState(**{name: torch.stack([getattr(state, name) for state in states], dim=1)
                        for name in _STATE_FIELDS})


def _fixed_rollout(model, task, real: TaskState, history: Tensor, actions: Tensor, goals: Tensor, mass: Tensor,
                   bounded_head: bool) -> tuple[TaskState, Tensor, Tensor]:
    state = real.index((slice(None), 0))
    states, sensors, structure = [state], [], []
    for step in range(actions.shape[1]):
        predicted, history, sensor, raw_head = _imagine_step(
            model, task, state, history, actions[:, step], goals[:, step], mass, bounded_head,
        )
        # 对拍条件固定为当次记录的外部指令，模型不自行采样不同指令。
        state = TaskState(predicted.physical, predicted.memory, real.command[:, step + 1], predicted.context)
        states.append(state)
        sensors.append(sensor)
        structure.append(raw_head)
    return _stack_states(states), torch.stack(sensors, 1), torch.stack(structure, 1)


def _score_rollout(task, states: TaskState, actions: Tensor, gamma: float, *,
                   imagined: bool, critic: nn.Module | None) -> dict[str, Tensor | dict[str, Tensor]]:
    batch, horizon = actions.shape[:2]
    before = states.index((slice(None), slice(None, -1))).map(lambda value: value.flatten(0, 1))
    after = states.index((slice(None), slice(1, None))).map(lambda value: value.flatten(0, 1))
    acting = actions.flatten(0, 1)
    hard = task.hard_termination(after).reshape(batch, horizon)
    failure = task.soft_termination(after).reshape(batch, horizon) if imagined else hard.to(actions.dtype)
    terms = {name: value.reshape(batch, horizon) * task.dt * getattr(task.cfg.reward.scales, name)
             for name, value in task.reward_terms(before, acting, after, failure.flatten()).items()}
    rewards = sum(terms.values())
    survival = torch.cumprod(1.0 - failure, dim=1)
    starting_survival = torch.cat((torch.ones_like(survival[:, :1]), survival[:, :-1]), dim=1)
    discount = gamma ** torch.arange(horizon, dtype=actions.dtype, device=actions.device)
    cumulative_reward = (discount * starting_survival * rewards).cumsum(1)
    result = {
        "failure_probability": failure,
        "hard_termination": hard,
        "reward_terms": terms,
        "reward": rewards,
        "cumulative_reward": cumulative_reward,
    }
    if critic is not None:
        value = critic(task.privileged(after)).reshape(batch, horizon)
        result["bootstrap"] = discount * gamma * survival * value
        result["bootstrap_value"] = value
    return result


def _differentiate_prefixes(objective: Tensor, displacement: Tensor, horizons: tuple[int, ...]) -> Tensor:
    return torch.stack([torch.autograd.grad(objective[:, horizon - 1].sum(), displacement, retain_graph=True)[0]
                        for horizon in horizons], dim=1)


# ---------- 扰动、结构状态和回报统计 ----------


def _metric(value: Tensor, reduce: Callable[[Tensor], Tensor] = torch.mean) -> float | None:
    finite = value[torch.isfinite(value)]
    return float(reduce(finite)) if finite.numel() else None


def _paired_metric(predicted: Tensor, actual: Tensor) -> dict:
    predicted_f = predicted.float()
    actual_f = actual.float()
    finite = torch.isfinite(predicted_f) & torch.isfinite(actual_f)
    error = (predicted_f - actual_f)[finite]
    return {
        "predicted_mean": _metric(predicted_f[finite]),
        "actual_mean": _metric(actual_f[finite]),
        "rmse": _metric(error, lambda values: values.square().mean().sqrt()),
        "max_abs_error": _metric(error, lambda values: values.abs().amax()),
        "count": int(finite.sum()),
        "total": finite.numel(),
    }


def _direction_statistics(prediction: Tensor, reference: Tensor, groups: Tensor, threshold: float,
                          bootstrap_samples: int, seed: int) -> dict:
    finite = torch.isfinite(prediction) & torch.isfinite(reference)
    informative = finite & (reference.abs() > threshold)
    real = reference[informative]
    estimated = prediction[informative]
    same = ((real.sign() == estimated.sign()) & (estimated.abs() > threshold)).float()
    distinct, group_index = groups[informative].unique(return_inverse=True)
    interval = None
    if distinct.numel() > 1 and bootstrap_samples:
        same = same.cpu()
        group_index = group_index.cpu()
        sums = torch.zeros(distinct.numel()).scatter_add_(0, group_index, same)
        counts = group_index.bincount(minlength=distinct.numel())
        generator = torch.Generator().manual_seed(seed)
        resampled = torch.randint(distinct.numel(), (bootstrap_samples, distinct.numel()), generator=generator)
        distribution = sums[resampled].sum(-1) / counts[resampled].sum(-1)
        interval = distribution.quantile(torch.tensor([0.025, 0.975])).tolist()
    cosine = None
    if real.numel() and bool(estimated.norm() > 0):
        cosine = float(torch.dot(estimated, real) / (estimated.norm() * real.norm()))
    return {
        "count": reference.numel(),
        "nonfinite": int((~finite).sum()),
        "reference_near_zero": int((finite & ~informative).sum()),
        "reference_above_threshold": real.numel(),
        "prediction_near_zero_on_informative": int((estimated.abs() <= threshold).sum()),
        "mother_episode_count": distinct.numel(),
        "reference_positive_fraction": _metric(real.gt(0).float()),
        "direction_agreement": _metric(same),
        "direction_agreement_ci95": interval,
        "cosine_similarity": cosine,
        "effect_rmse": _metric(estimated - real, lambda values: values.square().mean().sqrt()),
        "actual_abs_effect_mean": _metric(real.abs()),
        "predicted_abs_effect_mean": _metric(estimated.abs()),
    }


def _motion_constraints(task, states: TaskState) -> dict[str, Tensor]:
    batch, steps = states.physical.shape[:2]
    flat = states.map(lambda value: value.flatten(0, 1))
    reference = flat.physical
    reconstructed = task.physical_state(task.generalized_state(flat), task.independent_auxiliary(flat))
    positions = reference[:, JOINT_OFFSET] + task.default_joint_pos
    lower, upper = task.joint_limits.unbind(-1)
    metrics = {
        "unit_gravity_error": (reference[:, GRAVITY].norm(dim=-1) - 1.0).abs(),
        "unit_quaternion_error": (reference[:, task.root_quat].norm(dim=-1) - 1.0).abs(),
        "limb_fk_rmse_m": (reconstructed[:, HIPS.start:FEET.stop] - reference[:, HIPS.start:FEET.stop])
        .square().mean(-1).sqrt(),
        "foot_velocity_fk_rmse_m_s": (reconstructed[:, FOOT_VELOCITY_XY] - reference[:, FOOT_VELOCITY_XY])
        .square().mean(-1).sqrt(),
        "soft_joint_limit_violation_rad": ((lower - positions).clamp_min(0) + (positions - upper).clamp_min(0)).sum(-1),
    }
    return {name: value.reshape(batch, steps) for name, value in metrics.items()}


def _structure_labels(task, states: TaskState, model: ObservationWorldModel) -> Tensor:
    before = states.index((slice(None), slice(None, -1))).map(lambda value: value.flatten(0, 1))
    after = states.index((slice(None), slice(1, None))).map(lambda value: value.flatten(0, 1))
    targets = task.model_target(before, after)
    return ((targets - model.physical_mean) / model.physical_scale).reshape(
        states.physical.shape[0], -1, model.physical_delta_dim,
    )


def _cpu(value):
    if isinstance(value, dict):
        return {key: _cpu(item) for key, item in value.items()}
    if isinstance(value, TaskState):
        return {name: _cpu(getattr(value, name)) for name in _STATE_FIELDS}
    return value.detach().cpu()


@torch.no_grad()
def diagnose_control_rollouts(
    model: ObservationWorldModel,
    task,
    probes: dict[str, Tensor],
    *,
    critic: nn.Module | None = None,
    horizons: tuple[int, ...] = _HORIZONS,
    gamma: float = 0.99,
    action_coordinates: str | None = None,
    bounded_head: bool = True,
    direction_threshold: float = 1e-6,
    bootstrap_samples: int = 2_000,
    seed: int = 101,
) -> tuple[dict, dict]:
    """对拍同物理快照的固定动作、动作方向和价值引导，返回统计和回放明细。

    探针含 [N,H+1,D] 起点和实测序列，正负分支使用相同归一化动作加减实际扰动。
    原 B/C 的想象按步重编码并对结构头应用 tanh。部署预测的连续滚动观测误差单独记录。
    """
    if not horizons or min(horizons) < 1 or max(horizons) > probes["normalized_actions"].shape[1]:
        raise ValueError("Diagnostic horizons must fit the replayed action sequence")
    if model.physical_delta_dim != task.spec.delta_dim:
        raise ValueError("The diagnostic model and task must share the structured-state layout")
    if critic is not None and critic.normalizer.mean.numel() != task.spec.privileged_dim:
        raise ValueError("The critic and diagnostic task have different privileged-state widths")
    if not 0.0 < gamma <= 1.0 or direction_threshold <= 0 or bootstrap_samples < 0:
        raise ValueError("Invalid discount, direction threshold or bootstrap sample count")

    horizon = max(horizons)
    device = model.action_mean.device
    real = {branch: TaskState(**{name: probes[f"{name}{branch}"][:, :horizon + 1].to(device)
                                for name in _STATE_FIELDS})
            for branch in ("", "_plus", "_minus")}
    start_match = {
        f"{name}{branch}": float((getattr(real[branch], name)[:, 0] - getattr(real[""], name)[:, 0]).abs().amax())
        for name in _STATE_FIELDS for branch in ("_plus", "_minus")
    }
    if any(not math.isfinite(value) or value > 1e-5 for value in start_match.values()):
        raise ValueError("The signed action probes must share the same recorded initial state")
    actions = probes["normalized_actions"][:, :horizon].to(device)
    perturbation = probes["action_perturbation"][:, :horizon].to(device)
    bias = probes["encoder_bias"].to(device)
    actuation = probes["action_scale"].to(device)
    goals = probes["actions"][:, :horizon].to(device)
    mass = probes["mass"].reshape(-1).to(device)
    groups = probes["group"].reshape(-1).to(device)
    history, target_bias = _model_history(model, probes["history"].to(device), bias, action_coordinates)
    goal = goals - target_bias[:, None]
    goal_perturbation = perturbation * actuation.reshape(-1, 1, actions.shape[-1])

    actual = {}
    for branch, displacement in (("", 0.0), ("_plus", 1.0), ("_minus", -1.0)):
        actual[branch] = _score_rollout(task, real[branch], actions + displacement * perturbation, gamma,
                                        imagined=False, critic=critic)
    # 每条轨迹独立的 α 用 u(α)=u₀+αΔu 参数化，方向导数单位等于半个正负扰动回报差。
    with torch.enable_grad():
        alpha = torch.zeros(len(actions), device=device, dtype=actions.dtype, requires_grad=True)
        predicted, sensor, raw_head = _fixed_rollout(
            model, task, real[""], history, actions + alpha[:, None, None] * perturbation,
            goal + alpha[:, None, None] * goal_perturbation, mass, bounded_head,
        )
        imagined = _score_rollout(task, predicted, actions + alpha[:, None, None] * perturbation,
                                   gamma, imagined=True, critic=critic)
        grad_reward = _differentiate_prefixes(imagined["cumulative_reward"], alpha, horizons).detach()
        grad_objective = None
        if critic is not None:
            grad_objective = _differentiate_prefixes(
                imagined["cumulative_reward"] + imagined["bootstrap"], alpha, horizons,
            ).detach()
    predicted = predicted.map(torch.Tensor.detach)
    sensor, raw_head = sensor.detach(), raw_head.detach()

    model_finite = {}
    for direction in (-1.0, 1.0):
        branch_actions = actions + direction * perturbation
        branch_goals = goal + direction * goal_perturbation
        branch, _, _ = _fixed_rollout(
            model, task, real[""], history, branch_actions, branch_goals, mass, bounded_head,
        )
        model_finite[direction] = _score_rollout(task, branch, branch_actions, gamma, imagined=True, critic=critic)
    actual_central = (actual["_plus"]["cumulative_reward"] - actual["_minus"]["cumulative_reward"]) * 0.5
    model_central = (model_finite[1.0]["cumulative_reward"] - model_finite[-1.0]["cumulative_reward"]) * 0.5

    predicted_physical = predicted.physical[:, 1:]
    true_physical = real[""].physical[:, 1:]
    predicted_after = predicted.index((slice(None), slice(1, None)))
    true_after = real[""].index((slice(None), slice(1, None)))
    imagined_velocity = task.tracking_velocity(predicted_after.map(lambda value: value.flatten(0, 1))).reshape(
        len(actions), horizon, 3,
    )
    actual_velocity = task.tracking_velocity(true_after.map(lambda value: value.flatten(0, 1))).reshape(
        len(actions), horizon, 3,
    )
    predicted_contact = predicted_physical[..., CONTACT_FOUND].ge(0.5)
    real_contact = real[""].physical[..., CONTACT_FOUND].ge(0.5)
    contact_switch = (real_contact[:, 1:] != real_contact[:, :-1]).any(dim=-1)
    observation = probes["targets"][:, :horizon].to(device)
    continuous_observation = model.predict_window(history, goal, mass)
    predicted_orientation = torch.stack(_roll_pitch_degrees(predicted_physical), dim=-1)
    actual_orientation = torch.stack(_roll_pitch_degrees(true_physical), dim=-1)
    predicted_constraints = _motion_constraints(task, predicted_after)
    actual_constraints = _motion_constraints(task, true_after)
    label_normalized = _structure_labels(task, real[""], model)
    true_body_contact = probes.get("body_contact")
    if true_body_contact is not None:
        true_body_contact = true_body_contact[:, 1:horizon + 1].to(device)
    true_env_termination = probes.get("terminated")
    if true_env_termination is not None:
        true_env_termination = true_env_termination[:, 1:horizon + 1].to(device)

    summary = {
        "samples": len(actions),
        "mother_episodes": groups.unique().numel(),
        "gamma": gamma,
        "action_coordinates": action_coordinates or getattr(model, "action_coordinates", "physical"),
        "structure_head": "one_std_tanh" if bounded_head else "linear",
        "structure_tanh_saturation_threshold": 0.95,
        "direction_reference_threshold": direction_threshold,
        "direction_interval": {"resamples": bootstrap_samples, "seed": seed, "cluster": "mother_episode"},
        "perturbation_rms": float(perturbation.square().mean().sqrt()),
        "perturbation_abs_max": float(perturbation.abs().amax()),
        "snapshot_initial_max_abs_difference": start_match,
        "simulated_failure": "observed tilt threshold",
        "predicted_failure": "soft termination for reward, tilt threshold for classification",
        "body_contact_estimated": False,
        "horizons": {},
    }
    raw = {
        "group": groups,
        "mass_kg": mass,
        "history": history,
        "issued_normalized_actions": actions,
        "issued_encoder_targets": goals,
        "normalized_action_perturbation": perturbation,
        "actual": real[""],
        "imagined": predicted,
        "actual_score": actual[""],
        "imagined_score": imagined,
        "actual_direction_reward": actual_central,
        "model_finite_difference_reward": model_central,
        "gradient_horizons": torch.as_tensor(horizons),
        "model_gradient_reward": grad_reward,
        "contact_switch": contact_switch,
        "simulated_foot_contact": real_contact,
        "observations": observation,
        "imagined_observations": sensor,
        "continuous_model_observations": continuous_observation,
        "structure_head_raw": raw_head,
        "physical_labels_normalized": label_normalized,
        "imagined_roll_pitch_deg": predicted_orientation,
        "actual_roll_pitch_deg": actual_orientation,
        "actual_constraints": actual_constraints,
        "imagined_constraints": predicted_constraints,
    }
    if true_body_contact is not None:
        raw["actual_body_contact"] = true_body_contact
    if true_env_termination is not None:
        raw["actual_recorded_termination"] = true_env_termination
    if "step" in probes:
        raw["snapshot_step"] = probes["step"]
    if critic is not None:
        actual_bootstrap_delta = (actual["_plus"]["bootstrap"] - actual["_minus"]["bootstrap"]) * 0.5
        predicted_bootstrap_delta = (model_finite[1.0]["bootstrap"] - model_finite[-1.0]["bootstrap"]) * 0.5
        raw["model_gradient_reward_plus_value"] = grad_objective
        raw["actual_direction_reward_plus_value"] = actual_central + actual_bootstrap_delta
        raw["model_finite_difference_reward_plus_value"] = model_central + predicted_bootstrap_delta

    for column, length in enumerate(horizons):
        prefix, endpoint = slice(length), length - 1
        has_switch = contact_switch[:, prefix].any(dim=1)
        actual_score, imagined_score = actual[""], imagined
        group_state = {
            name: _paired_metric(predicted_physical[:, prefix, index], true_physical[:, prefix, index])
            for name, index in _STATE_GROUPS.items() if index.stop <= task.physical_dim
        }
        group_state["tracking_linear_velocity_m_s"] = _paired_metric(
            imagined_velocity[:, prefix, :2], actual_velocity[:, prefix, :2],
        )
        group_state["tracking_yaw_rate_rad_s"] = _paired_metric(
            imagined_velocity[:, prefix, 2], actual_velocity[:, prefix, 2],
        )
        group_state.update({name: _paired_metric(predicted_orientation[:, prefix, axis],
                                                 actual_orientation[:, prefix, axis])
                            for axis, name in enumerate(("roll_deg", "pitch_deg"))})
        structure = {}
        for name, index in _STRUCTURE_GROUPS.items():
            if index.stop <= model.physical_delta_dim:
                normalized_prediction = raw_head[:, prefix, index]
                if bounded_head:
                    normalized_prediction = normalized_prediction.tanh()
                target = label_normalized[:, prefix, index]
                structure[name] = {
                    "score": _paired_metric(normalized_prediction, target),
                    "tanh_saturation_fraction": _metric(
                        raw_head[:, prefix, index].tanh().abs().ge(0.95).float(),
                    ) if bounded_head else None,
                    "recorded_outside_one_std_fraction": _metric(target.abs().gt(1).float()),
                }
        attribution = {}
        masks = {"all": torch.ones_like(has_switch), "contact_switch": has_switch, "no_contact_switch": ~has_switch}
        for name, select in masks.items():
            true_effect = actual_central[select, endpoint]
            measured_gradient = grad_reward[select, column]
            finite_effect = model_central[select, endpoint]
            direction_options = (groups[select], direction_threshold, bootstrap_samples, seed + column)
            entry = {
                "gradient_vs_simulation": _direction_statistics(measured_gradient, true_effect, *direction_options),
                "model_finite_difference_vs_simulation": _direction_statistics(finite_effect, true_effect,
                                                                                *direction_options),
                "gradient_vs_model_finite_difference": _direction_statistics(measured_gradient, finite_effect,
                                                                              *direction_options),
                "return": _paired_metric(imagined_score["cumulative_reward"][select, endpoint],
                                         actual_score["cumulative_reward"][select, endpoint]),
            }
            if critic is not None:
                entry["gradient_vs_simulation_with_value"] = _direction_statistics(
                    grad_objective[select, column],
                    raw["actual_direction_reward_plus_value"][select, endpoint], *direction_options,
                )
            attribution[name] = entry
        details = {
            "state_trajectory": group_state,
            "structure_head_by_group": structure,
            "reward_terms_weighted_per_step": {
                name: _paired_metric(values[:, prefix], actual_score["reward_terms"][name][:, prefix])
                for name, values in imagined_score["reward_terms"].items()
            },
            "reward_per_step": _paired_metric(imagined_score["reward"][:, prefix], actual_score["reward"][:, prefix]),
            "reencoded_observation": _paired_metric(sensor[:, prefix], observation[:, prefix]),
            "continuous_observation": _paired_metric(continuous_observation[:, prefix], observation[:, prefix]),
            "foot_contact_mismatch_rate": _metric((predicted_contact[:, prefix] != real_contact[:, 1:length + 1]).float()),
            "foot_contact_switch_probes": int(has_switch.sum()),
            "simulated_hard_termination_rate": _metric(actual_score["hard_termination"][:, prefix].any(-1).float()),
            "imagined_hard_termination_rate": _metric(imagined_score["hard_termination"][:, prefix].any(-1).float()),
            "imagined_max_soft_termination_probability": _metric(
                imagined_score["failure_probability"][:, prefix], torch.amax,
            ),
            "kinematic_constraints": {
                name: _paired_metric(values[:, prefix], actual_constraints[name][:, prefix])
                for name, values in predicted_constraints.items()
            },
            "perturbation_attribution": attribution,
        }
        if true_body_contact is not None:
            details["simulated_body_contact_rate"] = _metric(true_body_contact[:, prefix].bool().any(-1).float())
        if true_env_termination is not None:
            details["recorded_probe_termination_rate"] = _metric(true_env_termination[:, prefix].bool().any(-1).float())
        if task.leg_collision:
            contact_level = task.cfg.reward.leg_collision_force_threshold
            details["leg_contact_mismatch_rate"] = _metric(
                ((predicted_physical[:, prefix, LEG_CONTACT_FORCE] > contact_level)
                 != (true_physical[:, prefix, LEG_CONTACT_FORCE] > contact_level)).float(),
            )
        if critic is not None:
            actual_value = actual_score["bootstrap"][:, endpoint]
            imagined_value = imagined_score["bootstrap"][:, endpoint]
            actual_reward = actual_score["cumulative_reward"][:, endpoint]
            imagined_reward = imagined_score["cumulative_reward"][:, endpoint]
            details["bootstrap"] = {
                "discounted_value": _paired_metric(imagined_value, actual_value),
                "abs_fraction": _paired_metric(
                    imagined_value.abs() / (imagined_value.abs() + imagined_reward.abs()).clamp_min(1e-8),
                    actual_value.abs() / (actual_value.abs() + actual_reward.abs()).clamp_min(1e-8),
                ),
                "min_raw_value": {
                    "imagined": _metric(imagined_score["bootstrap_value"][:, endpoint], torch.amin),
                    "actual": _metric(actual_score["bootstrap_value"][:, endpoint], torch.amin),
                },
                "max_raw_value": {
                    "imagined": _metric(imagined_score["bootstrap_value"][:, endpoint], torch.amax),
                    "actual": _metric(actual_score["bootstrap_value"][:, endpoint], torch.amax),
                },
            }
        summary["horizons"][str(length)] = details
    return summary, _cpu(raw)


# ---------- 残差想象训练 ----------


def residual_imagination_loss(
    actor: BoundedResidualActor,
    model: ObservationWorldModel,
    task,
    batch: dict[str, Tensor],
    *,
    stage: str,
    horizon: int,
    gamma: float = 0.99,
    action_coordinates: str | None = None,
    bounded_head: bool = True,
    residual_penalty: float = 0.0,
    oracle_variance: float = 0.02,
    critic: nn.Module | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """以真实起点想象有界残差，B 用真质量，C 用已发布且保持到窗末的 belief。

    batch 可用探针或当前策略轨迹，包含真实状态、20 帧 actor/world 历史及真实质量标签。
    C 的物理标签不作为 actor 输入。调用者先冻结世界模型及 critic，并剔除跨质量变化的窗。
    """
    if stage not in ("B", "C") or horizon < 1:
        raise ValueError("Residual imagination requires stage B or C and a positive horizon")
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("Freeze the world model before optimizing the residual actor")
    if critic is not None and any(parameter.requires_grad for parameter in critic.parameters()):
        raise ValueError("Freeze the critic before optimizing the residual actor")

    device = model.action_mean.device
    state_fields = {name: batch[name].to(device) for name in _STATE_FIELDS}
    initial = TaskState(**{name: value[:, 0] if value.ndim == 3 else value for name, value in state_fields.items()})
    mass = batch["mass"].reshape(-1).to(device).detach()
    if stage == "B":
        mean, variance = mass, torch.full_like(mass, oracle_variance)
    else:
        mean = batch["belief_mean"].reshape(-1).to(device).detach()
        variance = batch["belief_variance"].reshape(-1).to(device).detach()
    actor_history = batch["actor_history"].to(device)
    history, bias = _model_history(model, batch["history"].to(device), batch["encoder_bias"].to(device),
                                   action_coordinates)
    actuation = batch["action_scale"].to(device)
    default_pos = batch["default_joint_pos"].to(device)
    state = initial
    states, actions, corrections = [state], [], []
    for _ in range(horizon):
        base_action, correction = actor.action_components(actor_history, mean, variance)
        action = base_action + correction
        target = default_pos + action * actuation - bias
        state, history, obs, _ = _imagine_step(model, task, state, history, action, target, mass, bounded_head)
        actor_frame = task.observe(state, noisy=False)
        actor_history = append_history(actor_history, torch.cat((obs, actor_frame[:, 30:]), dim=-1))
        states.append(state)
        actions.append(action)
        corrections.append(correction)
    score = _score_rollout(task, _stack_states(states), torch.stack(actions, 1), gamma, imagined=True, critic=critic)
    reward = score["cumulative_reward"][:, -1].mean()
    bootstrap = score["bootstrap"][:, -1].mean() if critic is not None else torch.zeros_like(reward)
    correction_mse = torch.stack(corrections, 1).square().mean()
    loss = -(reward + bootstrap) + residual_penalty * correction_mse
    return loss, {"imagined_reward": reward.detach(), "bootstrap": bootstrap.detach(),
                  "residual_action_rms": correction_mse.detach().sqrt()}
