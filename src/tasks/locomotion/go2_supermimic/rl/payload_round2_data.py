# Copyright (c) 2026-2027 zh
"""从 Go2 行走轨迹采集同起点质量分叉、常规窗口和动作扰动轨迹。"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import Tensor
from mjlab.managers.event_manager import RecomputeLevel
from mjlab.sensor import ContactSensor

from agents.supermimic.interfaces import TaskState

from ..mdp.gait_rewards import gait_phase
from ..mdp.reference_state import LEG_CONTACT_FORCE
from ..mdp.state_spec import COMMAND_TIMER, CONTACT, CONTEXT_ENCODER_BIAS, CONTEXT_PAYLOAD_MASS
from .checkpoints import load_playback_source
from .deployment import checkpoint_actor
from .payload_round2_eval import _make_playback
from .playback import make_playback


_PAIR_STEPS = 4
_PROBE_STEPS = 32
_HISTORY_STEPS = 20
MATCHED_SCENARIOS = (
    "constant_0kg", "constant_5kg", "step_0_to_5kg", "step_5_to_0kg", "constant_sampled_mass",
)
_MATCHED_SCENARIO_WEIGHTS = (0, 1, 2, 3, 3, 4)
_STATE_FIELDS = ("physical", "memory", "command", "context")
_INTEGRATION_FIELDS = (
    "time", "qpos", "qvel", "act", "history", "qacc_warmstart", "ctrl", "qfrc_applied",
    "xfrc_applied", "eq_active", "mocap_pos", "mocap_quat", "userdata", "tree_asleep",
    "qacc", "sensordata",
)


class _WalkingBranches:
    """在同一 Warp 批次的独立世界中复制母轨迹，保留控制器与接触计时。"""

    def __init__(self, env, source_count):
        self.adapter = env.adapter
        self.sim = self.adapter.raw_env.sim
        self.source_count = source_count
        self.env = env
        self.device = self.adapter.device
        self.state_arrays = {
            name: getattr(self.sim.data, name)
            for name in _INTEGRATION_FIELDS if getattr(self.sim.wp_data, name).size
        }
        self.model_arrays = {name: getattr(self.sim.model, name) for name in sorted(self.sim.expanded_fields)}
        self.controller_arrays = {
            name: getattr(self.adapter.robot.data, name)
            for name in ("encoder_bias", "joint_pos_target", "joint_vel_target", "joint_effort_target")
        }
        self.delay_buffers = tuple({
            id(act._delay_buffer): act._delay_buffer
            for act in self.adapter.robot.actuators if act._delay_buffer is not None
        }.values())
        self.delay_draws = []
        self.contact_sensors = tuple(
            (name, sensor) for name, sensor in self.adapter.raw_env.scene.sensors.items()
            if isinstance(sensor, ContactSensor)
        )
        body_ids = torch.as_tensor(self.sim.mj_model.geom_bodyid.copy(), device=self.device)
        self.base_geoms = body_ids == self.adapter._payload_body_id
        self.ground_geoms = body_ids == self.sim.mj_model.body("terrain").id
        # 每次子步先按原规则生成随机滞后，再让各分叉读取母轨迹抽样结果。
        # 快照一并复制调度相位和计数，保证每个分叉的生效时刻相同。
        source_rows = torch.arange(self.adapter.num_envs, device=self.device) % self.source_count
        for index, buffer in enumerate(self.delay_buffers):
            original = buffer._sample_lags
            self.delay_draws.append([])

            def sample(mask, original=original, index=index):
                draw = original(mask).index_select(0, source_rows)
                self.delay_draws[index].append(draw[: self.source_count].clone())
                return draw

            buffer._sample_lags = sample

    def write_mass(self, rows: Tensor, mass: Tensor):
        body = self.adapter._payload_body_id
        model_mass = self.sim.model.body_mass
        nominal = self.adapter._payload_nominal_body_mass
        model_mass[rows, body] = nominal + mass
        self.adapter._state.context[rows, CONTEXT_PAYLOAD_MASS] = model_mass[rows, body] - nominal

    def refresh_mass(self):
        self.sim.recompute_constants(RecomputeLevel.set_const)

    def clone(self, sources: Tensor, banks: tuple[int, ...], fork_masses: Tensor | None = None, *, save_snapshot=False):
        """复制积分边界和低层缓存，随后按目标分叉质量重算派生常量。"""
        parents = sources.repeat(len(banks))
        rows = torch.cat([sources + bank * self.source_count for bank in banks])
        snapshot = {}
        for prefix, arrays in (("sim", self.state_arrays), ("model", self.model_arrays),
                               ("control", self.controller_arrays)):
            for name, array in arrays.items():
                array[rows] = array[parents]
                if save_snapshot:
                    snapshot[f"snapshot_{prefix}_{name}"] = array[sources].clone()

        for index, buffer in enumerate(self.delay_buffers):
            for field in ("_step_count", "_phase_offsets", "_current_lags"):
                values = getattr(buffer, field)
                values[rows] = values[parents]
                if save_snapshot:
                    snapshot[f"snapshot_delay{index}{field}"] = values[sources].clone()
            ring = buffer._buffer
            ring._buffer[:, rows] = ring._buffer[:, parents]
            ring._num_pushes[rows] = ring._num_pushes[parents]
            if save_snapshot:
                snapshot[f"snapshot_delay{index}_frames"] = ring.buffer[sources].clone()
                snapshot[f"snapshot_delay{index}_num_pushes"] = ring._num_pushes[sources].clone()

        for sensor_name, sensor in self.contact_sensors:
            if sensor._air_time_state is not None:
                for name, values in vars(sensor._air_time_state).items():
                    values[rows] = values[parents]
                    if save_snapshot:
                        snapshot[f"snapshot_{sensor_name}_{name}"] = values[sources].clone()
            if sensor._history_state is not None:
                for name, values in sensor._history_state.items():
                    values[rows] = values[parents]
                    if save_snapshot:
                        snapshot[f"snapshot_{sensor_name}_{name}_history"] = values[sources].clone()

        state = self.adapter._state
        for name in _STATE_FIELDS:
            values = getattr(state, name)
            values[rows] = values[parents]
            if save_snapshot:
                snapshot[f"snapshot_{name}"] = values[sources].clone()
        self.adapter._payload_episode_steps[rows] = self.adapter._payload_episode_steps[parents]
        self.adapter._payload_event_step[rows] = -1
        self.adapter._payload_applied[rows] = False
        self.adapter.raw_env.episode_length_buf[rows] = self.adapter.raw_env.episode_length_buf[parents]
        self.env._history[rows] = self.env._history[parents]
        self.env._observation[rows] = self.env._observation[parents]
        # 留出足够的命令计时，固定速度覆盖期间不存在分叉独立重采样。
        if not (state.memory[rows, COMMAND_TIMER] > self.adapter.step_dt * _PROBE_STEPS).all():
            raise RuntimeError("Force fixed commands with an unexpired timer before branching")
        snapshot["snapshot_error"] = torch.maximum(
            (self.sim.data.qpos[rows] - self.sim.data.qpos[parents]).abs().amax(-1),
            (self.sim.data.qvel[rows] - self.sim.data.qvel[parents]).abs().amax(-1),
        ).reshape(len(banks), -1).amax(0)
        if fork_masses is not None:
            self.write_mass(rows, fork_masses.flatten())
        self.refresh_mass()
        return snapshot

    def step(self, actions: Tensor):
        for draws in self.delay_draws:
            draws.clear()
        result = self.env.step(actions)
        delays = [torch.stack(draws, dim=1) for draws in self.delay_draws]
        delay_schedule = (torch.stack(delays, -1) if delays else
                          actions.new_empty((self.source_count, self.adapter.cfg.control.decimation, 0), dtype=torch.long))
        return result, delay_schedule

    def body_ground_contact(self):
        """读取本控制边界进入约束求解的机身与地面接触。"""
        data = self.sim.data
        end = min(int(data.nacon[0].item()), self.sim.wp_data.naconmax)
        contact = data.contact
        first, second = contact.geom[:end].long().unbind(-1)
        involves_base = (self.base_geoms[first] & self.ground_geoms[second]
                         | self.ground_geoms[first] & self.base_geoms[second])
        active = involves_base & (contact.efc_address[:end, 0] >= 0)
        counts = torch.zeros(self.adapter.num_envs, dtype=torch.int32, device=self.device)
        return counts.index_add_(0, contact.worldid[:end].long(), active.int()) > 0


def _history_inputs(history: Tensor, nominal: Tensor, scales: Tensor) -> Tensor:
    """使用编码器坐标中的位置目标，PD 内部处理零偏。"""
    return torch.cat((history[..., :30], nominal + history[..., 30:42] * scales), dim=-1)


def _fork_masses(parent_mass: Tensor, variant: Tensor):
    """轮换 0→5 kg 大跨度和局部中心差分，边界使用单侧点。"""
    wide = variant == 0
    radius = torch.where(variant % 2 == 0, 0.25, 0.5)
    low = (parent_mass - radius).clamp_min(0)
    high = (parent_mass + radius).clamp_max(6)
    return torch.where(wide, 0.0, low), torch.where(wide, 5.0, high)


def _matched_fork_masses(parent_mass: Tensor, variant: Tensor):
    """加入包含母质量的单侧配对，同时保留大跨度和局部中心差分。"""
    low, high = _fork_masses(parent_mass, variant % 4)
    step = torch.where(variant == 5, -0.25, 0.5)
    step = torch.where((parent_mass + step < 0) | (parent_mass + step > 6), -step, step)
    alternative = parent_mass + step
    one_sided = (variant == 5) | (variant == 7)
    return (torch.where(one_sided, parent_mass.minimum(alternative), low),
            torch.where(one_sided, parent_mass.maximum(alternative), high))


def _matched_scenarios(rows: Tensor, steps: int, generator: torch.Generator):
    """给独立母回合分配恒载、加载和较多卸载，事件边界在约四成处浮动。"""
    size, device = rows.numel(), rows.device
    scenario = rows.new_tensor(_MATCHED_SCENARIO_WEIGHTS)[rows % len(_MATCHED_SCENARIO_WEIGHTS)]
    scenario = scenario[torch.randperm(size, generator=generator, device=device)]
    perturb = (scenario == 4) & (rows % 3 != 0)
    mode = torch.where(perturb, rows % 3, 0)
    event_jitter = min(10, max(1, steps // 40))
    event_step = int(0.4 * steps) + torch.randint(
        -event_jitter, event_jitter + 1, (size,), generator=generator, device=device,
    )
    event_step = torch.where((scenario == 2) | (scenario == 3), event_step, -1)
    mass = 6 * torch.rand(size, generator=generator, device=device)
    mass = torch.where(scenario == 4, mass, torch.where((scenario == 1) | (scenario == 3), 5.0, 0.0))
    event_mass = torch.where(scenario == 2, 5.0, 0.0)
    return scenario, mode, event_step, mass, event_mass


def _stack_state(sequence: list[TaskState], dim: int) -> TaskState:
    return TaskState(*(torch.stack([getattr(state, field) for state in sequence], dim) for field in _STATE_FIELDS))


def _window_metadata(task, state, rows, start, mode, event_step):
    age = start - event_step[rows]
    return {
        "group": rows.clone(),
        "step": torch.full_like(rows, start),
        "command": state.command[rows].clone(),
        "mode": mode[rows].clone(),
        "event_age": torch.where((age < 0) | (event_step[rows] < 0), -1, age),
        "phase": gait_phase(state.index(rows), task.dt, task.cfg.reward.gait.period),
        "contact": state.memory[rows, CONTACT].clone(),
        "encoder_bias": state.context[rows, CONTEXT_ENCODER_BIAS].clone(),
    }


def _merge_windows(windows, count, generator, *, name, device, matched=False):
    if not windows:
        raise RuntimeError(f"No valid walking {name} were collected")
    batch = {field: torch.cat([window[field] for window in windows]) for field in windows[0]}
    if count is not None:
        total = batch["history"].shape[0]
        if total < count:
            raise RuntimeError(f"Collected {total}/{count} walking {name}; increase steps or source worlds")
        if matched:
            # 在全部有效快照中提高事件后第一秒的抽样概率，同时覆盖恒载与晚期状态。
            early = (batch["event_age"] >= 0) & (batch["event_age"] < 50)
            priority = torch.where(early & (batch["scenario"] == 3), 4.0, torch.where(early, 2.0, 1.0))
            indices = torch.multinomial(priority, count, replacement=False, generator=generator)
        else:
            indices = torch.randperm(total, device=device, generator=generator)[:count]
        batch = {field: value[indices] for field, value in batch.items()}
    return {field: value.cpu() for field, value in batch.items()}


@torch.no_grad()
def _collect(env, policy, num_envs, steps, pairs, probes, seed, *, matched=False):
    adapter = env.adapter
    task = adapter.task
    device = adapter.device
    rows = torch.arange(num_envs, device=device)
    generator = torch.Generator(device=device).manual_seed(seed)
    branches = _WalkingBranches(env, num_envs)
    nominal = task.default_joint_pos
    action_term = adapter.raw_env.action_manager.get_term("joint_pos")
    scales = torch.as_tensor(action_term.scale, device=device).expand(adapter.num_envs, 12)[0]
    if action_term.cfg.clip is not None:
        raise ValueError("Walking-state data assumes the Go2 affine position action without clipping")

    # 每个世界对应独立母回合。直行、变速与转向分配在不同世界，事件有加载、卸载和恒载。
    mode = rows % 3
    event_kind = (rows // 3) % 4
    event_step = (steps * torch.where(event_kind % 2 == 0, 0.42, 0.60)).long()
    event_step = torch.where(event_kind < 2, event_step, -1)
    mass = torch.linspace(0, 6, num_envs, device=device)[torch.randperm(num_envs, generator=generator, device=device)]
    mass = torch.where(event_kind == 0, 0.0, torch.where(event_kind == 1, 5.0, mass))
    event_mass = torch.where(event_kind == 0, 5.0, 0.0)
    if matched:
        scenario, mode, event_step, mass, event_mass = _matched_scenarios(rows, steps, generator)
        first_failure = torch.full_like(rows, steps + 1)
        initial_versions = adapter.context_version.clone()
    mother_map = torch.arange(adapter.num_envs, device=device) % num_envs
    branches.write_mass(torch.arange(adapter.num_envs, device=device), mass[mother_map])
    branches.refresh_mass()
    # 命令始终由实验给定。保留真实计时推进，但在采集期间不会重采样。
    adapter._state.memory[:, COMMAND_TIMER] = (steps + _PROBE_STEPS + 1) * adapter.step_dt
    adapter._payload_event_step.fill_(-1)

    pair_stride = max(_PAIR_STEPS, (steps - _HISTORY_STEPS - _PAIR_STEPS) // math.ceil(1.35 * pairs / num_envs))
    if matched:
        pair_stride = _PAIR_STEPS
    probe_stride = max(_PROBE_STEPS, (steps - _HISTORY_STEPS - _PROBE_STEPS) // max(1, math.ceil(1.35 * probes / num_envs)))
    pair_windows, probe_windows = [], []
    history_seq, state_seq, sensor_seq, action_seq, walk_seq, delay_seq = [], [], [], [], [], []
    pending_pair = pending_probe = None
    previously_fallen = torch.zeros_like(rows, dtype=torch.bool)
    mode_sign = torch.where((rows // 3) % 2 == 0, 1.0, -1.0)
    speed_jitter = 0.10 * torch.rand(num_envs, generator=generator, device=device) - 0.05
    if matched:
        speed_jitter.zero_()

    for step in range(steps):
        event_now = event_step == step
        if event_now.any():
            event_rows = rows[event_now]
            mass[event_rows] = event_mass[event_rows]
            branches.write_mass(event_rows, mass[event_rows])
            branches.refresh_mass()
        speed_profile = 0.50 + 0.18 * math.sin(step * 2 * math.pi / max(80, steps // 3))
        command_x = torch.where(mode == 1, speed_profile, 0.50) + speed_jitter
        command_yaw = torch.where(mode == 2, mode_sign * 0.35, 0.0)
        commands = torch.stack((command_x, torch.zeros_like(command_x), command_yaw), dim=-1)
        adapter.set_play_commands(commands[mother_map])
        state = adapter._state
        env._observation = task.observe(state, noisy=False)
        env._history[:, -1] = env._observation
        actor_history = env._history[:num_envs].clone()
        history_seq.append(actor_history)
        state_seq.append(state.index(rows))
        sensor_seq.append(env._observation[:num_envs, :30].clone())
        previously_fallen |= task.hard_termination(state_seq[-1])
        walking = (~previously_fallen & (state.physical[:num_envs, 0] > 0.17)
                   & (task.tracking_velocity(state_seq[-1])[:, :2].norm(dim=-1) > 0.15))
        walk_seq.append(walking)
        action = policy({"history": actor_history})
        action_seq.append(action)
        batch_action = action[mother_map].clone()

        if step >= _HISTORY_STEPS and step <= steps - _PAIR_STEPS and (step - _HISTORY_STEPS) % pair_stride == 0:
            stayed = (event_step <= step) | (event_step >= step + _PAIR_STEPS)
            sources = rows[walking & stayed]
            if len(sources):
                variant = sources + step // pair_stride
                branch_mass = state.context[sources, CONTEXT_PAYLOAD_MASS] if matched else mass[sources]
                low, high = (_matched_fork_masses(branch_mass, variant % 8) if matched
                             else _fork_masses(branch_mass, variant % 4))
                meta = _window_metadata(task, state, sources, step, mode, event_step)
                meta["contact_transition"] = (meta["contact"] != state_seq[-2].memory[sources, CONTACT]).any(-1)
                if matched:
                    meta["scenario"] = scenario[sources]
                    meta["event_step"] = event_step[sources]
                    meta["collection_seed"] = torch.full_like(sources, seed)
                snapshot = branches.clone(sources, (1, 2, 3), torch.stack((low, high, low)), save_snapshot=True)
                pending_pair = (step, sources, meta, snapshot, low, high, branch_mass, [], [])
        if (probes and step >= _HISTORY_STEPS and step <= steps - _PROBE_STEPS
                and (step - _HISTORY_STEPS) % probe_stride == 0):
            stayed = (event_step <= step) | (event_step >= step + _PROBE_STEPS)
            sources = rows[walking & stayed]
            if len(sources):
                meta = _window_metadata(task, state, sources, step, mode, event_step)
                meta["command_start"] = meta.pop("command")
                initial_body_contact = branches.body_ground_contact()[sources]
                branches.clone(sources, (4, 5))
                # 在前四条策略指令上施加同一组小扰动，后续继续开环重放原动作。
                direction = 2 * torch.randint(0, 2, (len(sources), 12), generator=generator, device=device) - 1
                direction = direction.to(action.dtype) * 0.05
                probe_rows = torch.stack((sources, sources + 4 * num_envs, sources + 5 * num_envs))
                initial = state.index(probe_rows)
                pending_probe = (step, sources, probe_rows, meta, direction, [], [initial],
                                 [initial_body_contact.expand(3, -1)])
        if pending_probe is not None:
            start, sources, probe_rows, _, direction, perturbations, trajectory, _ = pending_probe
            # 变速回合在动作前刷新指令。轨迹内存储的决策态需读本次指令。
            trajectory[-1].command.copy_(state.command[probe_rows])
            delta = direction if step < start + _PAIR_STEPS else torch.zeros_like(direction)
            perturbations.append(delta)
            batch_action[probe_rows[1]] += delta
            batch_action[probe_rows[2]] -= delta

        (_, _, _, _, info), delays = branches.step(batch_action)
        delay_seq.append(delays)
        final = info["final_state"]
        if matched:
            failed = (task.hard_termination(final) | (final.physical[:, 0] < 0.10)
                      | branches.body_ground_contact())
            first_failure = torch.where(failed[:num_envs] & ~previously_fallen, step + 1, first_failure)
            previously_fallen |= failed[:num_envs]
        if pending_pair is not None:
            start, sources, meta, snapshot, low, high, parent_mass, targets, invalid = pending_pair
            fork_rows = sources + num_envs * torch.arange(1, 4, device=device)[:, None]
            targets.append(task.observe(final.index(fork_rows.flatten()), noisy=False)[:, :30].reshape(3, -1, 30))
            if matched:
                invalid.append(failed[fork_rows].any(0) | failed[sources])
            if step == start + _PAIR_STEPS - 1:
                replay = torch.stack(targets, dim=2)
                actions = nominal + torch.stack(action_seq[start:step + 1], dim=1)[sources] * scales
                history = _history_inputs(history_seq[start][sources], nominal, scales)
                window = {
                    **meta, **snapshot, "history": history, "actions": actions,
                    "default_joint_pos": nominal.expand(len(sources), -1),
                    "mass_low": low, "mass_high": high, "parent_mass": parent_mass,
                    "targets_low": replay[0], "targets_high": replay[1], "targets_repeat": replay[2],
                    "delay_schedule": torch.stack(delay_seq[start:step + 1], dim=1)[sources],
                }
                if matched:
                    valid = ~torch.stack(invalid).any(0)
                    window = {name: value[valid] for name, value in window.items()}
                pair_windows.append(window)
                pending_pair = None
        if pending_probe is not None:
            start, sources, probe_rows, meta, _, perturbations, trajectory, body_contacts = pending_probe
            trajectory.append(final.index(probe_rows))
            body_contacts.append(branches.body_ground_contact()[probe_rows])
            if step == start + _PROBE_STEPS - 1:
                states = _stack_state(trajectory, dim=2)
                body_contacts = torch.stack(body_contacts, dim=2)
                actions = torch.stack(action_seq[start:step + 1], dim=1)[sources]
                actor_history = history_seq[start][sources]
                probe = {
                    **meta, "history": _history_inputs(actor_history, nominal, scales),
                    "actor_history": actor_history, "normalized_actions": actions,
                    "actions": nominal + actions * scales, "action_perturbation": torch.stack(perturbations, dim=1),
                    "mass": states.context[0, :, 0, CONTEXT_PAYLOAD_MASS],
                    "default_joint_pos": nominal.expand(len(sources), -1),
                    "action_scale": scales.expand(len(sources), -1),
                    "encoder_bias": states.context[0, :, 0, CONTEXT_ENCODER_BIAS],
                    "delay_schedule": torch.stack(delay_seq[start:step + 1], dim=1)[sources],
                }
                for bank, suffix in enumerate(("", "_plus", "_minus")):
                    path = states.index(bank)
                    for field in _STATE_FIELDS:
                        probe[field + suffix] = getattr(path, field)
                    flat = path.map(lambda value: value.flatten(0, 1))
                    probe["terminated" + suffix] = task.hard_termination(flat).reshape(len(sources), -1)
                    probe["body_contact" + suffix] = body_contacts[bank]
                    threshold = task.cfg.reward.leg_collision_force_threshold
                    probe["leg_contact" + suffix] = (path.physical[:, :, LEG_CONTACT_FORCE].squeeze(-1) > threshold
                                                     if task.leg_collision else torch.zeros_like(body_contacts[bank]))
                    probe["targets" + suffix] = task.observe(flat, noisy=False)[:, :30].reshape(
                        len(sources), _PROBE_STEPS + 1, 30
                    )[:, 1:]
                probe_windows.append(probe)
                pending_probe = None

    state_seq.append(final.index(rows))
    sensor_seq.append(task.observe(state_seq[-1], noisy=False)[:, :30])
    states = _stack_state(state_seq, dim=0)
    walking = torch.stack(walk_seq)
    starts, sources = walking[_HISTORY_STEPS:steps - _PAIR_STEPS + 1].nonzero(as_tuple=True)
    starts += _HISTORY_STEPS
    kept = (event_step[sources] <= starts) | (event_step[sources] >= starts + _PAIR_STEPS)
    if matched:
        if not torch.equal(adapter.context_version, initial_versions):
            raise RuntimeError("The walking collection unexpectedly reset simulation worlds")
        kept &= starts + _PAIR_STEPS < first_failure[sources]
    starts, sources = starts[kept], sources[kept]
    window = starts[:, None] + torch.arange(_PAIR_STEPS, device=device)[None]
    previous = states.index((window, sources[:, None])).map(lambda value: value.flatten(0, 1))
    following = states.index((window + 1, sources[:, None])).map(lambda value: value.flatten(0, 1))
    regular = {
        "history": _history_inputs(torch.stack(history_seq)[starts, sources], nominal, scales),
        "actions": nominal + torch.stack(action_seq)[window, sources[:, None]] * scales,
        "targets": torch.stack(sensor_seq)[window + 1, sources[:, None]],
        "physical_targets": task.model_target(previous, following).reshape(len(starts), _PAIR_STEPS, -1),
        "mass": states.context[starts, sources, CONTEXT_PAYLOAD_MASS],
        "group": sources,
        "step": starts,
        "command": states.command[starts, sources],
        "mode": mode[sources],
        "default_joint_pos": nominal.expand(len(sources), -1),
        "encoder_bias": states.context[starts, sources, CONTEXT_ENCODER_BIAS],
    }
    if matched:
        age = starts - event_step[sources]
        regular.update(
            scenario=scenario[sources],
            event_step=event_step[sources],
            event_age=torch.where((age >= 0) & (event_step[sources] >= 0), age, -1),
            collection_seed=torch.full_like(starts, seed),
        )
    paired = _merge_windows(pair_windows, pairs, generator, name="mass pairs", device=device, matched=matched)
    probe = _merge_windows(probe_windows, probes, generator, name="action probes", device=device) if probes else {}
    return {name: value.cpu() for name, value in regular.items()}, paired, probe


@torch.no_grad()
def collect_round2_data(
    checkpoint: Path, *, device: str, pairs: int = 1024, num_envs: int = 32, steps: int = 400,
    probes: int = 64, seed: int = 31,
) -> tuple[dict[str, Tensor], dict[str, Tensor], dict[str, Tensor]]:
    """用冻结行走策略采集 CPU 张量字典，质量只由采集器设置与标注。"""
    if pairs < 1 or num_envs < 4 or probes < 0 or steps < _HISTORY_STEPS + (_PROBE_STEPS if probes else _PAIR_STEPS):
        raise ValueError("Collect with positive pair count, four source worlds, and enough steps for the requested horizon")
    env, policy = make_playback(
        "Unitree-Go2-SuperMimic-Flat", checkpoint_file=checkpoint, num_envs=num_envs * (6 if probes else 4),
        device=device, no_terminations=True, payload_context=True,
    )
    try:
        torch.manual_seed(seed)
        env.reset()
        return _collect(env, policy, num_envs, steps, pairs, probes, seed)
    finally:
        env.close()


@torch.no_grad()
def collect_matched_payload_data(
    environment_checkpoint: Path, actor_checkpoint: Path, *, device: str,
    num_envs: int = 64, steps: int = 400, pairs: int = 3072, seed: int = 401, physics_seed: int = 40401,
) -> tuple[dict[str, Tensor], dict[str, Tensor], dict[str, Tensor]]:
    """在原版平地物理中以真值 Actor 采集一批独立母回合。"""
    if num_envs < len(_MATCHED_SCENARIO_WEIGHTS) or steps < 2 * _HISTORY_STEPS + _PAIR_STEPS or pairs < 1:
        raise ValueError("Matched collection requires at least six source worlds, 44 steps, and a positive pair count")
    source = load_playback_source("Unitree-Go2-SuperMimic-Flat", environment_checkpoint)
    checkpoint = torch.load(actor_checkpoint, map_location="cpu", weights_only=True)
    if not checkpoint["config"].pop("train_with_true_mass", False):
        raise ValueError("Matched collection requires a true-mass Actor checkpoint")
    # 显式质量推理不使用训练开关，兼容训练开关加入前的策略装配代码。
    actor, _ = checkpoint_actor(checkpoint)
    if actor.history_length != _HISTORY_STEPS:
        raise ValueError("Matched collection requires a twenty-frame Actor")
    env, _ = _make_playback(source, num_envs=num_envs * 4, device=device, runtime_seed=physics_seed,
                            payload_context=True)
    try:
        adapter = env.adapter
        actor = actor.to(adapter.device)
        if actor.observation_dim != env.get_observations()["history"].shape[-1]:
            raise ValueError("Actor and environment observation layouts differ")

        def policy(observations):
            mass = adapter._state.context[:num_envs, CONTEXT_PAYLOAD_MASS]
            return actor.forward_with_embodiment(observations["history"], mass)

        torch.manual_seed(seed)
        env.reset()
        return _collect(env, policy, num_envs, steps, pairs, 0, seed, matched=True)
    finally:
        env.close()
