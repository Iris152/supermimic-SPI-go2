# Copyright (c) 2026-2027 zh
"""内容：采集第二轮质量闭环与固定日志，统一因果时钟、扰动标签和全回合分母。"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time
from typing import Callable, Literal

import torch
from torch import Tensor, nn

from ..mdp.state_spec import CONTEXT_ENCODER_BIAS, CONTEXT_PAYLOAD_MASS, JOINT_NAMES
from .checkpoints import build_playback_policy, load_playback_source
from .online_payload import OnlineMassEstimator, belief_conditioned_actions, sensor_observation
from .playback import make_playback


@dataclass(frozen=True)
class Round2Event:
    """动作边界事件；env_ids为空表示全部行，offsets与所选行一一对应。"""

    step: int
    kind: Literal["mass_delta", "push_force", "friction", "delay"]
    value: float | tuple[float, float, float]
    duration_steps: int = 1
    env_ids: tuple[int, ...] | None = None
    offsets: tuple[int, ...] | None = None


@dataclass(frozen=True)
class Round2Scenario:
    """只改base质量的工况；默认保留旧播放器的startup随机化及物理步执行器延迟。"""

    name: str
    seconds: float = 8.0
    command: tuple[float, float, float] = (0.5, 0.0, 0.0)
    initial_mass_kg: float = 0.0
    events: tuple[Round2Event, ...] = ()
    physics_seed: int | None = None
    friction: float | None = None
    delay_steps: int = 0
    failure_height_m: float = 0.10
    base_contact_failure: bool = True


def standard_scenarios(*, seconds: float = 8.0, event_step: int = 150) -> tuple[Round2Scenario, ...]:
    """保留恒载、加载及卸载四个主工况；物理初始质量与估计先验没有共享参数。"""
    return (
        Round2Scenario("constant_0kg", seconds=seconds),
        Round2Scenario("constant_5kg", seconds=seconds, initial_mass_kg=5.0),
        Round2Scenario("step_0_to_5kg", seconds=seconds,
                       events=(Round2Event(event_step, "mass_delta", 5.0),)),
        Round2Scenario("step_5_to_0kg", seconds=seconds, initial_mass_kg=5.0,
                       events=(Round2Event(event_step, "mass_delta", -5.0),)),
    )


def _seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _timed(call: Callable, device: torch.device, enabled: bool):
    """同步墙钟是整个向量批次耗时，不冒充单环境或纯CUDA核耗时。"""
    if enabled and device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    value = call()
    if enabled and device.type == "cuda":
        torch.cuda.synchronize(device)
    return value, time.perf_counter() - started if enabled else float("nan")


def _event_steps(scenario: Round2Scenario, num_envs: int, count: int, device) -> Tensor:
    if not scenario.name or not math.isfinite(scenario.seconds) or scenario.seconds <= 0:
        raise ValueError("Scenario requires a name and a positive finite duration")
    if len(scenario.command) != 3 or not all(math.isfinite(value) for value in scenario.command):
        raise ValueError("Scenario command must contain three finite values")
    if not math.isfinite(scenario.initial_mass_kg) or scenario.initial_mass_kg < 0:
        raise ValueError("Initial added mass must be finite and nonnegative")
    if scenario.delay_steps < 0 or int(scenario.delay_steps) != scenario.delay_steps:
        raise ValueError("Extra action delay must be a nonnegative integer")
    if scenario.physics_seed is not None and (isinstance(scenario.physics_seed, bool) or scenario.physics_seed < 0
                                               or int(scenario.physics_seed) != scenario.physics_seed):
        raise ValueError("Physics seed must be a nonnegative integer")
    if scenario.friction is not None and (not math.isfinite(scenario.friction) or scenario.friction <= 0):
        raise ValueError("Foot friction must be positive and finite")
    if not math.isfinite(scenario.failure_height_m) or scenario.failure_height_m < 0:
        raise ValueError("Failure height must be finite and nonnegative")
    starts = torch.full((len(scenario.events), num_envs), -1, dtype=torch.long, device=device)
    for index, event in enumerate(scenario.events):
        ids = tuple(range(num_envs)) if event.env_ids is None else event.env_ids
        if len(set(ids)) != len(ids) or any(row < 0 or row >= num_envs for row in ids):
            raise ValueError("Event environment IDs must be distinct and in range")
        offsets = (0,) * len(ids) if event.offsets is None else event.offsets
        if len(offsets) != len(ids) or any(int(value) != value for value in offsets):
            raise ValueError("Event offsets must be integer steps for each selected environment")
        if (isinstance(event.step, bool) or int(event.step) != event.step or event.step < 0
                or isinstance(event.duration_steps, bool) or int(event.duration_steps) != event.duration_steps
                or event.duration_steps < 1):
            raise ValueError("Event steps must be nonnegative and duration must be positive")
        values = event.value if isinstance(event.value, tuple) else (event.value,)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Event values must be finite")
        if event.kind == "push_force":
            if len(values) != 3:
                raise ValueError("Push force must be a world-frame xyz vector in newtons")
        elif event.kind not in ("mass_delta", "friction", "delay") or len(values) != 1:
            raise ValueError("Unsupported event kind or scalar value")
        elif event.kind == "friction" and values[0] <= 0:
            raise ValueError("Friction event must be positive")
        elif event.kind == "delay" and (values[0] < 0 or int(values[0]) != values[0]):
            raise ValueError("Delay event must contain a nonnegative integer number of control steps")
        if ids:
            times = torch.tensor([event.step + value for value in offsets], device=device, dtype=torch.long)
            if (times < 0).any() or (times > count).any():
                raise ValueError("Every event must occur within the recorded episode")
            starts[index, list(ids)] = times
    return starts


def encoder_joint_targets(task, action: Tensor, cfg) -> Tensor:
    """实际发送的编码器坐标目标，不读取真实encoder bias。"""
    scales = action.new_tensor([cfg.control.action_scales[name.split("_")[1]] for name in JOINT_NAMES])
    return task.default_joint_pos + action * scales


def _policy_actions(actor, history: Tensor, mean: Tensor, variance: Tensor, rule: str) -> Tensor:
    history = history[:, -getattr(actor, "history_length", history.shape[1]):]
    if hasattr(actor, "forward_belief"):
        return actor.forward_belief(history, mean, variance)
    if hasattr(actor, "forward_with_embodiment"):
        return (belief_conditioned_actions(actor, history, mean, variance) if rule == "quadrature"
                else actor.forward_with_embodiment(history, mean))
    return actor(history)


def _base_contacts(adapter) -> tuple[Tensor, Tensor]:
    """直接检查本控制边界的base/头部几何体与机器人之外几何体的实际接触。"""
    model, data = adapter.raw_env.sim.mj_model, adapter.raw_env.sim.data
    geometry = data.contact.geom
    worlds = data.contact.worldid
    distances = data.contact.dist
    body_ids = torch.as_tensor(model.geom_bodyid.copy(), dtype=torch.long, device=adapter.device)
    robot_ids = adapter.robot.indexing.geom_ids.long()
    robot_geometry = torch.zeros(model.ngeom, dtype=torch.bool, device=adapter.device)
    robot_geometry[robot_ids] = True
    first, second = geometry[:, 0].long(), geometry[:, 1].long()
    first_safe, second_safe = first.clamp(0, model.ngeom - 1), second.clamp(0, model.ngeom - 1)
    base = adapter._payload_body_id
    base_pair = ((body_ids[first_safe] == base) & ~robot_geometry[second_safe]
                 | (body_ids[second_safe] == base) & ~robot_geometry[first_safe])
    active = ((torch.arange(first.numel(), device=adapter.device) < data.nacon[0])
              & (first >= 0) & (second >= 0) & (distances <= 0) & base_pair
              & (worlds >= 0) & (worlds < adapter.num_envs))
    counts = torch.zeros(adapter.num_envs, dtype=torch.long, device=adapter.device)
    counts.scatter_add_(0, worlds[active].long(), torch.ones_like(worlds[active], dtype=torch.long))
    penetration = torch.zeros(adapter.num_envs, device=adapter.device)
    penetration.scatter_reduce_(0, worlds[active].long(), (-distances[active]).clamp_min(0),
                                 reduce="amax", include_self=True)
    return counts, penetration


def _world_diagnostics(model, history: Tensor, actions: Tensor, observations: Tensor, mean: Tensor) -> dict[str, Tensor]:
    """评测额外量与滤波更新分开计时；全局质量网格是诊断网格，并非滤波器候选断言。"""
    prediction, derivative = torch.func.jvp(lambda mass: model.predict_window(history, actions, mass),
                                            (mean,), (torch.ones_like(mean),))
    scale = getattr(model, "residual_scale", model.sensor_scale)
    scale = scale.unsqueeze(0) if scale.ndim == 2 else scale.view(1, 1, 30)
    residual, jacobian = (observations - prediction) / scale, derivative / scale
    grid = torch.arange(0.0, model.max_mass_kg + 1e-6, 0.25, device=mean.device)
    masses = grid[None].expand(history.shape[0], -1)
    histories = history[:, None].expand(-1, grid.numel(), -1, -1)
    targets = actions[:, None].expand(-1, grid.numel(), -1, -1)
    predictions = model.predict_window(histories.flatten(0, 1), targets.flatten(0, 1),
                                       masses.flatten()).reshape(history.shape[0], grid.numel(), 4, 30)
    errors = ((observations[:, None] - predictions) / scale).square().mean((-1, -2))
    return {"whitened_residual": residual, "whitened_jacobian": jacobian,
            "signed_jtr": (jacobian * residual).sum((-1, -2)),
            "diagnostic_grid_kg": masses, "diagnostic_grid_mse": errors}


def _make_playback(source, *, num_envs: int, device: str, runtime_seed: int | None,
                   payload_context: bool):
    """可选地把复现 seed 放到播放器构造前，令startup DR与该回合初态一同可复现。"""
    if runtime_seed is None:
        env, _ = make_playback("Unitree-Go2-SuperMimic-Flat", checkpoint_file=source.path,
                               num_envs=num_envs, device=device, no_terminations=True,
                               payload_context=payload_context)
        return env, build_playback_policy(source, env.adapter)

    from dataclasses import asdict
    from agents.supermimic.config import SuperMimicConfig
    from agents.supermimic.interfaces import AlgorithmSpec
    from agents.supermimic.policy import make_actor
    from .playback import SuperMimicPlayEnv
    from .runner import algorithm_config
    from .transition_adapter import Go2TransitionAdapter
    from ..config.train_cfg import TASK_MODES
    from ..mdp.reference_task import Go2ReferenceTaskModel

    cfg = deepcopy(source.cfg)
    cfg.terrain.mode = TASK_MODES["Unitree-Go2-SuperMimic-Flat"]
    cfg.env.num_envs = num_envs
    cfg.env.seed = int(runtime_seed)
    adapter = Go2TransitionAdapter(cfg, device=device, play=True, no_terminations=True,
                                  payload_context=payload_context)
    try:
        if source.snapshot["geometry_hash"] != adapter.surface.geometry_hash:
            raise ValueError("Playback terrain geometry differs from the saved task")
        checkpoint = source.checkpoint
        spec = AlgorithmSpec(**checkpoint["spec"])
        policy_config = algorithm_config(source.cfg)
        if asdict(SuperMimicConfig(**checkpoint["config"])) != asdict(policy_config):
            raise ValueError("SuperMimic checkpoint algorithm configuration mismatch")
        terms = Go2ReferenceTaskModel.observation_term_dims + ((2,) if spec.observation_dim == 47 else ())
        actor = make_actor(spec, policy_config, observation_term_dims=terms).to(adapter.device)
        actor.load_state_dict(checkpoint["actor"], strict=True)
        actor.eval().requires_grad_(False)
        env = SuperMimicPlayEnv(adapter)
        env.reset()
        return env, actor
    except BaseException:
        adapter.close()
        raise


class _CausalWindows:
    """H_s、U_s..s+3、Y_s+1..s+4只在s+4发布；有效性不依赖质量或事件真值。"""

    def __init__(self, estimator, sensor: Tensor, previous_target: Tensor, *, timing: bool, diagnostics: bool):
        self.estimator = estimator
        self.length = int(estimator.model.history_length)
        self.stride = getattr(estimator, "window_stride_steps", 4)
        token = torch.cat((sensor, previous_target), -1)
        self.history = token[:, None].repeat(1, self.length, 1)
        self.age = torch.zeros(sensor.shape[0], dtype=torch.long, device=sensor.device)
        self.last_update = torch.zeros_like(self.age)
        self.last_accept = torch.zeros_like(self.age)
        self.actions, self.observations = [], []
        self.starts, self.transition_valid = [], []
        self.timing, self.diagnostics = timing, diagnostics
        self.latest: dict[str, Tensor] = {}

    def advance(self, target: Tensor, sensor: Tensor, done: Tensor, boundary_step: int, frozen: Tensor,
                reset_target: Tensor | None = None):
        finite = torch.isfinite(sensor).all(-1) & torch.isfinite(target).all(-1)
        self.starts.append((self.history, self.age >= self.length))
        self.transition_valid.append(~done & finite)
        self.actions.append(target.clone())
        self.observations.append(sensor.clone())
        token = torch.cat((sensor, target), -1)
        self.history = torch.cat((self.history[:, 1:], token[:, None]), 1)
        reset_token = token if reset_target is None else torch.cat((sensor, reset_target), -1)
        self.history[done] = reset_token[done, None].expand(-1, self.length, -1)
        restart = done | ~finite if self.stride == 1 else done
        self.age = torch.where(restart, 0, self.age + 1)
        self.estimator.reset(done)
        for value in self.latest.values():
            if isinstance(value, Tensor) and value.ndim > 0 and value.shape[0] == done.shape[0]:
                if value.dtype == torch.bool:
                    value[done] = False
                elif value.is_floating_point():
                    value[done] = float("nan")
                else:
                    value[done] = -1
        self.last_update[done] = boundary_step
        self.last_accept[done] = boundary_step
        if len(self.actions) != 4:
            return None
        actions, observations = torch.stack(self.actions, 1), torch.stack(self.observations, 1)
        start, ready = self.starts[0]
        available = ready & torch.stack(self.transition_valid).all(0)
        valid = available & ~frozen
        old_mean, old_variance = self.estimator.mean.clone(), self.estimator.variance.clone()
        update = {"valid": valid.clone(), "available": available, "frozen": frozen.clone(),
                  "prior_mean_kg": old_mean, "prior_variance_kg2": old_variance,
                  "window_start_step": torch.full_like(self.age, boundary_step - 4),
                  "window_end_step": torch.full_like(self.age, boundary_step)}
        if valid.any():
            if self.diagnostics:
                diagnostic, seconds = _timed(
                    lambda: _world_diagnostics(self.estimator.model, start, actions, observations, old_mean),
                    sensor.device, self.timing)
                update.update(diagnostic)
                update["diagnostics_batch_seconds"] = sensor.new_full((sensor.shape[0],), seconds)
            clock = {"boundary_step": boundary_step} if self.stride == 1 else {}
            result, seconds = _timed(lambda: self.estimator.update(start, actions, observations, valid=valid, **clock),
                                     sensor.device, self.timing)
            update.update(result)
            update["estimator_batch_seconds"] = sensor.new_full((sensor.shape[0],), seconds)
            # 未完整暖机、重置或显式冻结的行不应被同批其它行的校正改变。
            self.estimator.mean[~valid] = old_mean[~valid]
            self.estimator.variance[~valid] = old_variance[~valid]
            accepted = result["accepted"].bool() & valid
            self.last_update[valid] = boundary_step
            self.last_accept[accepted] = boundary_step
        else:
            invalidate = getattr(self.estimator, "invalidate_evidence", None)
            if invalidate is not None:
                invalidate(~valid)
            accepted = torch.zeros_like(valid)
            update["accepted"] = accepted
        reason = torch.full_like(self.age, 7)
        reason[~available] = 1
        reason[frozen] = 6
        if "information" in update:
            reason[valid & (update["information"] < getattr(self.estimator, "minimum_information", 0.0))] = 2
            reason[valid & (update["explained_fraction"]
                            < getattr(self.estimator, "minimum_explained_fraction", 0.0))] = 3
            reason[valid & (update["residual_mse"] <= 1e-6)] = 4
            waiting = valid & ~accepted & (reason == 7)
            reason[waiting] = 5
        reason[accepted] = 0
        update["reason_code"] = reason
        update["mean_kg"] = self.estimator.mean.clone()
        update["variance_kg2"] = self.estimator.variance.clone()
        self.latest = update
        del self.actions[:self.stride], self.observations[:self.stride]
        del self.starts[:self.stride], self.transition_valid[:self.stride]
        return update


def _store_update(log: dict[str, Tensor], update: dict[str, Tensor] | None, step: int,
                  count: int, num_envs: int, device) -> None:
    if update is None:
        return
    for name, value in update.items():
        if not isinstance(value, Tensor) or value.ndim == 0 or value.shape[0] != num_envs:
            continue
        key = "update_" + name
        if key not in log:
            fill = False if value.dtype == torch.bool else -1 if not value.is_floating_point() else float("nan")
            log[key] = torch.full((count + 1, *value.shape), fill, dtype=value.dtype, device=device)
        log[key][step] = value


def _physics_snapshot(adapter) -> dict[str, Tensor]:
    sim = adapter.raw_env.sim
    return {"body_mass": sim.model.body_mass.clone().cpu(), "body_ipos": sim.model.body_ipos.clone().cpu(),
            "body_inertia": sim.model.body_inertia.clone().cpu(), "body_iquat": sim.model.body_iquat.clone().cpu(),
            "geom_friction": sim.model.geom_friction.clone().cpu(),
            "encoder_bias": adapter.robot.data.encoder_bias.clone().cpu(),
            "initial_qpos": sim.data.qpos.clone().cpu(), "initial_qvel": sim.data.qvel.clone().cpu()}


def _store_native_delays(log: dict[str, Tensor], adapter, step: int, count: int) -> None:
    """物理步队列是native PD的状态；额外控制步FIFO单独记录，二者不混作已发动作。"""
    seen = set()
    group = 0
    for actuator in adapter.robot.actuators:
        buffer = actuator._delay_buffer
        if buffer is None or id(buffer) in seen:
            continue
        seen.add(id(buffer))
        stem = f"native_delay_{group}_"
        values = {"lags": buffer.current_lags, "age": buffer._buffer.current_length}
        if buffer.is_initialized:
            values["queue"] = buffer._buffer.buffer
        for name, value in values.items():
            key = stem + name
            if key not in log:
                fill = float("nan") if value.is_floating_point() else 0
                log[key] = torch.full((count + 1, *value.shape), fill, dtype=value.dtype, device=adapter.device)
            log[key][step] = value
        group += 1


def _episode_denominators(log: dict[str, Tensor]) -> dict[str, Tensor]:
    """不筛掉失败环境；这里仅汇总分母与失败，正式分段误差由调用方统一计算。"""
    failure = log["failure"]
    any_failure = failure.any(0)
    first = failure.long().argmax(0)
    first = torch.where(any_failure, first, torch.full_like(first, -1))
    return {"episode_id": torch.arange(failure.shape[1]),
            "denominator": torch.ones(failure.shape[1], dtype=torch.long),
            "failed": any_failure, "legacy_tilt_failed": log["legacy_tilt_failure"].any(0),
            "base_contact_failed": log["base_contact"].any(0),
            "low_height_failed": log["low_height_failure"].any(0),
            "early_terminated": log["terminated"].any(0), "truncated": log["truncated"].any(0),
            "first_failure_step": first,
            "first_failure_time_s": torch.where(any_failure, log["time_s"][first.clamp_min(0)],
                                                torch.full_like(log["time_s"][0].expand_as(first), float("nan"))),
            "valid_action_frames": (log["finite"] & log["has_action"]).sum(0),
            "alive_action_frames": (log["alive"] & log["finite"] & log["has_action"]).sum(0)}


@torch.no_grad()
def run_closed_loop(
    policy_checkpoint: str | Path, scenario: Round2Scenario, *, method: str, seed: int,
    num_envs: int = 16, device: str = "cuda:0", world_model: nn.Module | None = None,
    estimator_factory: Callable = OnlineMassEstimator, actor_override: nn.Module | Callable | None = None,
    gru_reference: nn.Module | None = None, confidence_selector: Callable[[dict[str, Tensor]], Tensor] | None = None,
    critic_override: Callable | None = None, fixed_mass_kg: float = 0.0, initial_belief_kg: float = 0.0,
    initial_variance_kg2: float = 1.0, variance_override: float | None = None,
    mass_action_rule: Literal["point", "quadrature"] = "point",
    world_target_coordinate: Literal["encoder", "physical"] = "encoder", record_histories: bool = True,
    record_diagnostics: bool = True, measure_timing: bool = True, payload_context: bool = False,
    control_family: str | None = None, record_qpos: bool = False,
) -> dict:
    """返回metadata、steps和episode；steps是含首尾边界的[T+1,N,...] CPU张量。

    method为baseline/fixed/oracle/gru/world_model/frozen。后两者仅通过
    estimator_factory(model,N,device,initial_mean=...,initial_variance=...)创建辨识器。
    工厂与confidence_selector不接事件或质量真值；selector只返回[N]布尔选择。
    actor_override优先调用forward_belief，普通callable则接(history,mean,variance)。
    critic_override仅接真实TaskState生成诊断值，绝不影响动作或辨识。

    时刻t的history仅截止t；已发encoder目标经过可选额外控制步FIFO后传给native PD，
    native执行器自己的物理步delay保持原设置。世界模型使用过去实际传入PD的目标。
    physical坐标只为旧模型复现保留；它扣除了仿真encoder bias并在metadata明确标注。
    record_qpos仅保存同一控制边界的MuJoCo位姿，供离屏渲染。
    """
    if method not in ("baseline", "fixed", "oracle", "gru", "world_model", "frozen"):
        raise ValueError("Unsupported Round 2 policy input method")
    if (isinstance(num_envs, bool) or int(num_envs) != num_envs or num_envs < 1
            or isinstance(seed, bool) or int(seed) != seed or seed < 0
            or mass_action_rule not in ("point", "quadrature")):
        raise ValueError("Invalid environment count, seed, or mass action rule")
    if world_target_coordinate not in ("encoder", "physical"):
        raise ValueError("World-model target coordinate must be encoder or physical")
    if not all(math.isfinite(value) for value in (fixed_mass_kg, initial_belief_kg, initial_variance_kg2)):
        raise ValueError("Mass prior and fixed mass must be finite")
    if fixed_mass_kg < 0 or initial_belief_kg < 0:
        raise ValueError("Mass input and belief prior must be nonnegative")
    if initial_variance_kg2 <= 0 or (variance_override is not None and
                                    (not math.isfinite(variance_override) or variance_override < 0)):
        raise ValueError("Belief variance must be nonnegative and the initial variance positive")
    if method in ("world_model", "frozen") and world_model is None:
        raise ValueError("Online methods require an explicit world model")
    if confidence_selector is not None and actor_override is None:
        raise ValueError("Confidence selection requires a candidate actor override")
    path = Path(policy_checkpoint).expanduser().resolve()
    source = load_playback_source("Unitree-Go2-SuperMimic-Flat", path)
    maximum_mass = (float(world_model.max_mass_kg) if world_model is not None else
                    float(source.checkpoint.get("config", {}).get("embodiment_max_kg", 6.0)))
    if fixed_mass_kg > maximum_mass or initial_belief_kg > maximum_mass:
        raise ValueError("Fixed mass and belief prior must fit the selected model mass range")
    runtime_seed = scenario.physics_seed if scenario.physics_seed is not None else int(source.cfg.env.seed)
    env, actor = _make_playback(source, num_envs=num_envs, device=device,
                                runtime_seed=runtime_seed, payload_context=payload_context)
    try:
        adapter, sim = env.adapter, env.adapter.raw_env.sim
        target_device = adapter.device
        actor_override = actor_override.to(target_device).eval() if isinstance(actor_override, nn.Module) else actor_override
        gru_reference = gru_reference.to(target_device).eval() if gru_reference is not None else actor
        world_model = world_model.to(target_device).eval() if world_model is not None else None
        count, dt = math.ceil(scenario.seconds / adapter.step_dt), float(adapter.step_dt)
        starts = _event_steps(scenario, num_envs, count, target_device)
        nominal_mass = adapter._payload_nominal_body_mass
        base_id = adapter._payload_body_id
        sim.model.body_mass[:, base_id] = nominal_mass + scenario.initial_mass_kg
        adapter._payload_initial_body_mass.copy_(sim.model.body_mass[:, base_id])
        adapter._payload_applied.zero_()
        adapter._payload_event_step.fill_(-1)
        from mjlab.managers.event_manager import RecomputeLevel
        sim.recompute_constants(RecomputeLevel.set_const)
        foot_ids = torch.tensor([sim.mj_model.geom(f"robot/{leg}_foot_collision").id
                                 for leg in ("FL", "FR", "RL", "RR")], device=target_device)
        if scenario.friction is not None or any(event.kind == "friction" for event in scenario.events):
            if "geom_friction" not in sim.expanded_fields:
                sim.expand_model_fields(("geom_friction",))
            if scenario.friction is not None:
                sim.model.geom_friction[:, foot_ids, 0] = scenario.friction
        base_foot_friction = sim.model.geom_friction[:, foot_ids, 0].clone()
        _seed(seed)
        adapter.set_play_commands(scenario.command)
        observations = env.reset()
        physics = _physics_snapshot(adapter)
        state = adapter.get_state()
        sensor = sensor_observation(adapter.task, state)
        previous_target = encoder_joint_targets(adapter.task, sensor.new_zeros((num_envs, 12)), adapter.cfg)
        bias = state.context[:, CONTEXT_ENCODER_BIAS]
        estimator = (estimator_factory(world_model, num_envs, target_device, initial_mean=initial_belief_kg,
                                       initial_variance=initial_variance_kg2)
                     if method in ("world_model", "frozen") else None)
        online_target = previous_target - bias if world_target_coordinate == "physical" else previous_target
        window = (_CausalWindows(estimator, sensor, online_target, timing=measure_timing,
                                  diagnostics=record_diagnostics) if estimator is not None else None)
        raw_history = torch.cat((sensor, previous_target), -1)[:, None].repeat(1, 20, 1)
        max_delay = max([scenario.delay_steps] + [int(event.value) for event in scenario.events if event.kind == "delay"])
        delay = torch.full((num_envs,), scenario.delay_steps, dtype=torch.long, device=target_device)
        queue = sensor.new_zeros((num_envs, max_delay + 1, 12))
        frozen = torch.zeros(num_envs, dtype=torch.bool, device=target_device)
        mass_events = [index for index, event in enumerate(scenario.events) if event.kind == "mass_delta"]
        first_event = torch.full((num_envs,), count + 1, dtype=torch.long, device=target_device)
        for index in mass_events:
            first_event = torch.minimum(first_event, torch.where(starts[index] >= 0, starts[index], count + 1))
        shape = (count + 1, num_envs)
        log: dict[str, Tensor] = {"time_s": torch.arange(count + 1, dtype=torch.float64, device=target_device) * dt}
        def allocate(name, tail=(), dtype=torch.float32, fill=float("nan")):
            log[name] = torch.full((*shape, *tail), fill, dtype=dtype, device=target_device)
        for name in ("true_mass_kg", "base_mass_kg", "mean_kg", "variance_kg2", "actor_variance_kg2",
                     "roll_deg", "pitch_deg", "yaw_deg", "yaw_error_deg", "tilt_deg", "height_m",
                     "base_penetration_m", "critic_value", "actor_batch_seconds", "gru_batch_seconds"):
            allocate(name)
        for name, tail in (("tracking_velocity", (3,)), ("velocity_error", (3,)), ("sensor", (30,)),
                           ("issued_action", (12,)), ("applied_action", (12,)), ("encoder_target_issued", (12,)),
                           ("encoder_target_applied", (12,)), ("physical_target_applied", (12,)),
                           ("reference_action", (12,)), ("candidate_action", (12,)), ("action_candidate_minus_reference", (12,)),
                           ("actuator_force", (12,)), ("joint_target_outside_limits", (12,)),
                           ("push_force_world_n", (3,)), ("foot_slide_friction", (4,))):
            allocate(name, tail)
        for name in ("has_action", "alive", "finite", "failure", "legacy_tilt_failure", "base_contact",
                     "low_height_failure", "terminated", "truncated", "reset", "candidate_selected", "frozen"):
            allocate(name, dtype=torch.bool, fill=False)
        for name in ("base_contact_count", "delay_steps", "estimate_age_steps", "update_age_steps"):
            allocate(name, dtype=torch.long, fill=0)
        allocate("event_started", (len(scenario.events),), dtype=torch.bool, fill=False)
        allocate("event_active", (len(scenario.events),), dtype=torch.bool, fill=False)
        allocate("delay_queue", (max_delay + 1, 12))
        allocate("command", (3,))
        if record_histories:
            allocate("world_history", (20, 42))
            allocate("actor_history", tuple(observations["history"].shape[1:]))
        if record_qpos:
            allocate("qpos", (sim.mj_model.nq,))
        allocate("reset_encoder_target", (12,))
        local_base, _ = adapter.robot.find_bodies(("base",), preserve_order=True)
        failed = torch.zeros(num_envs, dtype=torch.bool, device=target_device)
        initial_yaw = adapter.robot.data.heading_w.clone()
        for step in range(count + 1):
            if record_qpos:
                log["qpos"][step] = sim.data.qpos
            force = sensor.new_zeros((num_envs, 3))
            active_delay_values = torch.full_like(delay, scenario.delay_steps)
            active_friction = base_foot_friction.clone()
            mass_changed = False
            for index, event in enumerate(scenario.events):
                selected = starts[index] == step
                active = (starts[index] >= 0) & (step >= starts[index]) & (step < starts[index] + event.duration_steps)
                log["event_started"][step, :, index] = selected
                log["event_active"][step, :, index] = active
                ids = selected.nonzero().flatten()
                if event.kind == "mass_delta" and ids.numel():
                    updated = sim.model.body_mass[ids, base_id] + float(event.value)
                    if (updated < nominal_mass - 1e-6).any():
                        raise ValueError("Mass event would produce a negative added mass")
                    sim.model.body_mass[ids, base_id] = updated
                    adapter._payload_applied[ids] = True
                    mass_changed = True
                elif event.kind == "friction":
                    active_friction[active, :] = float(event.value)
                elif event.kind == "delay":
                    active_delay_values[active] = int(event.value)
                elif event.kind == "push_force":
                    force[active] += sensor.new_tensor(event.value)
            if scenario.friction is not None or any(event.kind == "friction" for event in scenario.events):
                sim.model.geom_friction[:, foot_ids, 0] = active_friction
            delay.copy_(active_delay_values)
            if mass_changed:
                sim.recompute_constants(RecomputeLevel.set_const)
                if adapter.cfg.payload.enabled:
                    adapter._state.context[:, CONTEXT_PAYLOAD_MASS] = sim.model.body_mass[:, base_id] - nominal_mass
            frozen |= (step >= first_event) if method == "frozen" else False
            state = adapter.get_state()
            history = observations["history"]
            sensor = sensor_observation(adapter.task, state)
            true_mass = sim.model.body_mass[:, base_id] - nominal_mass
            mean = sensor.new_full((num_envs,), initial_belief_kg)
            variance = sensor.new_full((num_envs,), float("nan"))
            actor_variance = sensor.new_full((num_envs,), initial_variance_kg2)
            if method in ("world_model", "frozen"):
                mean, variance = estimator.mean.clone(), estimator.variance.clone()
                actor_variance = variance
            elif method == "oracle":
                mean = true_mass.clone()
            elif method == "fixed":
                mean.fill_(fixed_mass_kg)
            elif method == "gru":
                if not hasattr(gru_reference, "estimate_embodiment"):
                    raise TypeError("GRU mode requires an explicit payload GRU reference")
                mean, seconds = _timed(lambda: gru_reference.estimate_embodiment(
                    history[:, -gru_reference.history_length:]), target_device, measure_timing)
                log["gru_batch_seconds"][step] = seconds
            if variance_override is not None:
                actor_variance.fill_(variance_override)
            gravity = state.physical[:, 1:4]
            gx, gy, gz = gravity.unbind(-1)
            counts, penetration = _base_contacts(adapter)
            legacy = adapter.task.hard_termination(state)
            low_height = adapter.task.base_height(state) < scenario.failure_height_m
            finite = torch.isfinite(state.physical).all(-1) & torch.isfinite(sensor).all(-1)
            failed |= legacy | low_height | ~finite | (counts > 0 if scenario.base_contact_failure else False)
            log["true_mass_kg"][step], log["base_mass_kg"][step] = true_mass, true_mass + nominal_mass
            log["mean_kg"][step], log["variance_kg2"][step] = mean, variance
            log["actor_variance_kg2"][step] = actor_variance
            log["roll_deg"][step] = torch.rad2deg(torch.atan2(-gy, -gz))
            log["pitch_deg"][step] = torch.rad2deg(torch.atan2(gx, torch.sqrt(gy.square() + gz.square()).clamp_min(1e-8)))
            log["tilt_deg"][step] = torch.rad2deg(torch.atan2(torch.sqrt(gx.square() + gy.square()), -gz))
            yaw = adapter.robot.data.heading_w
            log["yaw_deg"][step] = torch.rad2deg(yaw)
            target_yaw = initial_yaw + scenario.command[2] * step * dt
            log["yaw_error_deg"][step] = torch.rad2deg(torch.atan2((yaw - target_yaw).sin(), (yaw - target_yaw).cos()))
            velocity = adapter.task.tracking_velocity(state)
            log["tracking_velocity"][step] = velocity
            log["command"][step] = sensor.new_tensor(scenario.command)
            log["velocity_error"][step] = velocity - log["command"][step]
            log["sensor"][step], log["height_m"][step] = sensor, adapter.task.base_height(state)
            log["actuator_force"][step] = adapter.robot.data.actuator_force
            log["base_contact_count"][step], log["base_penetration_m"][step] = counts, penetration
            log["base_contact"][step], log["low_height_failure"][step] = counts > 0, low_height
            log["legacy_tilt_failure"][step], log["failure"][step] = legacy, failed
            log["alive"][step], log["finite"][step] = ~failed, finite
            log["delay_steps"][step], log["frozen"][step] = delay, frozen
            friction = sim.model.geom_friction
            log["foot_slide_friction"][step] = friction[:, foot_ids, 0] if friction.ndim == 3 else friction[foot_ids, 0]
            log["push_force_world_n"][step] = force
            if window is not None:
                log["estimate_age_steps"][step] = step - window.last_accept
                log["update_age_steps"][step] = step - window.last_update
            if record_histories:
                log["world_history"][step] = raw_history
                log["actor_history"][step] = history
            _store_native_delays(log, adapter, step, count)
            if critic_override is not None:
                log["critic_value"][step] = critic_override(state).reshape(num_envs)
            if step == count:
                log["delay_queue"][step] = queue
                break
            def choose_actions():
                if actor_override is None:
                    native = _policy_actions(actor, history, mean, actor_variance, mass_action_rule)
                    return native, torch.zeros(num_envs, dtype=torch.bool, device=target_device), native, native
                native = _policy_actions(actor, history, mean, actor_variance, mass_action_rule)
                candidate_history = history[:, -getattr(actor_override, "history_length", history.shape[1]):]
                candidate = (actor_override.forward_belief(candidate_history, mean, actor_variance)
                             if hasattr(actor_override, "forward_belief")
                             else actor_override(candidate_history, mean, actor_variance))
                selection = torch.ones(num_envs, dtype=torch.bool, device=target_device)
                if confidence_selector is not None:
                    readable = {"mean_kg": mean, "variance_kg2": variance,
                                "estimate_age_steps": log["estimate_age_steps"][step]}
                    if window is not None:
                        readable.update({name: value for name, value in window.latest.items()
                                         if name in ("information", "explained_fraction", "accepted", "valid", "residual_mse")})
                    selection = confidence_selector(readable)
                    if selection.shape != (num_envs,) or selection.dtype != torch.bool:
                        raise ValueError("Confidence selector must return one boolean per environment")
                return torch.where(selection[:, None], candidate, native), selection, native, candidate
            (issued, selection, reference_action, candidate_action), seconds = _timed(
                choose_actions, target_device, measure_timing)
            if issued.shape != (num_envs, 12) or not torch.isfinite(issued).all():
                raise FloatingPointError("Round 2 actor returned invalid actions")
            issued = issued.float()
            queue = torch.cat((queue[:, 1:], issued[:, None]), 1)
            applied = queue[torch.arange(num_envs, device=target_device), max_delay - delay]
            issued_target = encoder_joint_targets(adapter.task, issued, adapter.cfg)
            applied_target = encoder_joint_targets(adapter.task, applied, adapter.cfg)
            physical_target = applied_target - state.context[:, CONTEXT_ENCODER_BIAS]
            log["has_action"][step] = True
            log["issued_action"][step], log["applied_action"][step] = issued, applied
            log["reference_action"][step], log["candidate_action"][step] = reference_action, candidate_action
            log["action_candidate_minus_reference"][step] = candidate_action - reference_action
            log["encoder_target_issued"][step], log["encoder_target_applied"][step] = issued_target, applied_target
            log["physical_target_applied"][step] = physical_target
            limits = adapter.task.joint_limits
            log["joint_target_outside_limits"][step] = ((physical_target < limits[:, 0]) | (physical_target > limits[:, 1])).float()
            log["candidate_selected"][step], log["actor_batch_seconds"][step] = selection, seconds
            log["delay_queue"][step] = queue
            adapter.robot.write_external_wrench_to_sim(force[:, None], torch.zeros_like(force[:, None]),
                                                        body_ids=local_base)
            observations, _, terminated, truncated, _ = env.step(applied)
            done = terminated | truncated
            log["terminated"][step + 1], log["truncated"][step + 1], log["reset"][step + 1] = terminated, truncated, done
            failed |= done
            next_sensor = sensor_observation(adapter.task, adapter.get_state())
            reset_target = encoder_joint_targets(adapter.task, torch.zeros_like(applied), adapter.cfg)
            log["reset_encoder_target"][step + 1] = reset_target
            raw_token = torch.cat((next_sensor, applied_target), -1)
            raw_history = torch.cat((raw_history[:, 1:], raw_token[:, None]), 1)
            reset_token = torch.cat((next_sensor, reset_target), -1)
            raw_history[done] = reset_token[done, None].expand(-1, 20, -1)
            queue[done] = 0
            if window is not None:
                target = physical_target if world_target_coordinate == "physical" else applied_target
                reset_input = (reset_target - adapter.get_state().context[:, CONTEXT_ENCODER_BIAS]
                               if world_target_coordinate == "physical" else reset_target)
                update = window.advance(target, next_sensor, done, step + 1, frozen, reset_input)
                _store_update(log, update, step + 1, count, num_envs, target_device)
        adapter.robot.write_external_wrench_to_sim(sensor.new_zeros((num_envs, 1, 3)),
                                                    sensor.new_zeros((num_envs, 1, 3)), body_ids=local_base)
        cpu = {name: value.detach().cpu() for name, value in log.items()}
        return {"metadata": {
            "format": "go2_payload_round2_run_v1", "scenario": asdict(scenario), "method": method,
            "seed": seed, "num_envs": num_envs, "policy_checkpoint": str(path), "device": str(target_device),
            "episode_seed": seed, "physics_seed": runtime_seed,
            "mass_estimate_publish_period_steps": window.stride if window is not None else 1,
            "control_dt_s": dt, "steps": count, "world_target_coordinate": world_target_coordinate,
            "initial_belief_kg": initial_belief_kg, "initial_variance_kg2": initial_variance_kg2,
            "fixed_mass_kg": fixed_mass_kg, "variance_override": variance_override, "mass_action_rule": mass_action_rule,
            "actor_override_type": type(actor_override).__qualname__ if actor_override is not None else None,
            "comparison_role": None,
            "control_family": (control_family or
                               (type(actor_override).__qualname__ if actor_override is not None else
                                "payload_actor" if source.checkpoint["format"] == "supermimic_moe_payload_v1"
                                else "native_velocity")),
            "nominal_base_mass_kg": nominal_mass,
            "fall_angle_rad": float(source.cfg.reward.fall_angle),
            "event_start_steps": starts.cpu(), "first_mass_event_steps": first_event.cpu(),
            "physics": physics, "control_config": source.cfg.to_dict()["control"], "joint_names": JOINT_NAMES,
            "base_contact_definition": "Endpoint penetration contacts between robot/base geoms (including head) and non-robot geoms; no height proxy; no substep contact sensor",
            "base_contact_force_proxy_used": False,
            "actuator_force_definition": "Joint actuator forces; not base-ground contact force",
            "failure_definition": "Latched original tilt criterion, low base height, optional base contact, nonfinite state, or native termination/truncation; no failed episode is removed",
            "timing_definition": "Synchronized vector-batch wall seconds; diagnostics timed separately from estimator; no real-time transport emulation",
            "clock_definition": "Boundary t uses H through t; action[t] drives t->t+1; window s..s+3 publishes at s+4; final boundary has no action",
            "update_reason_codes": {0: "accepted", 1: "incomplete_history_or_reset", 2: "low_information",
                                      3: "low_explained_fraction", 4: "tiny_residual", 5: "confirmation_wait",
                                      6: "frozen", 7: "other"},
        }, "steps": cpu, "episode": _episode_denominators(cpu)}
    finally:
        env.close()


def collect_fixed_log(policy_checkpoint: str | Path, scenario: Round2Scenario, *, seed: int,
                      method: str = "gru", **kwargs) -> dict:
    """稳定载体只走一次；返回的H/U/Y与actor history供所有辨识器相同日志回放。"""
    kwargs.setdefault("record_histories", True)
    return run_closed_loop(policy_checkpoint, scenario, method=method, seed=seed, **kwargs)


@torch.no_grad()
def replay_fixed_log(run: dict, model: nn.Module, *, device: str = "cpu",
                     estimator_factory: Callable = OnlineMassEstimator, initial_belief_kg: float = 0.0,
                     initial_variance_kg2: float = 1.0, target_coordinate: str = "encoder",
                     measure_timing: bool = True, record_diagnostics: bool = True) -> dict[str, Tensor]:
    """只重放已发动作与随后传感器，不再调用actor或模拟器；输出仍含T+1动作边界。"""
    if target_coordinate not in ("encoder", "physical"):
        raise ValueError("Replay target coordinate must be encoder or physical")
    source = run["steps"]
    sensor = source["sensor"].to(device)
    count, num_envs = sensor.shape[0] - 1, sensor.shape[1]
    model = model.to(device).eval()
    estimator = estimator_factory(model, num_envs, device, initial_mean=initial_belief_kg,
                                   initial_variance=initial_variance_kg2)
    history = source["world_history"][0].to(device).clone()
    target = source["encoder_target_applied" if target_coordinate == "encoder" else "physical_target_applied"].to(device)
    if target_coordinate == "physical":
        history[:, :, 30:] -= run["metadata"]["physics"]["encoder_bias"].to(device)[:, None]
    previous = history[:, -1, 30:]
    windows = _CausalWindows(estimator, sensor[0], previous, timing=measure_timing, diagnostics=record_diagnostics)
    output = {"time_s": source["time_s"].clone(),
              "mean_kg": torch.zeros((count + 1, num_envs), device=device),
              "variance_kg2": torch.zeros((count + 1, num_envs), device=device),
              "estimate_age_steps": torch.zeros((count + 1, num_envs), dtype=torch.long, device=device),
              "update_age_steps": torch.zeros((count + 1, num_envs), dtype=torch.long, device=device)}
    frozen = torch.zeros(num_envs, dtype=torch.bool, device=device)
    output["mean_kg"][0], output["variance_kg2"][0] = estimator.mean, estimator.variance
    for step in range(count):
        reset_target = source["reset_encoder_target"][step + 1].to(device)
        if target_coordinate == "physical":
            reset_target = reset_target - run["metadata"]["physics"]["encoder_bias"].to(device)
        update = windows.advance(target[step], sensor[step + 1], source["reset"][step + 1].to(device),
                                 step + 1, frozen, reset_target)
        _store_update(output, update, step + 1, count, num_envs, device)
        output["mean_kg"][step + 1], output["variance_kg2"][step + 1] = estimator.mean, estimator.variance
        output["estimate_age_steps"][step + 1] = step + 1 - windows.last_accept
        output["update_age_steps"][step + 1] = step + 1 - windows.last_update
    return {name: value.detach().cpu() for name, value in output.items()}
