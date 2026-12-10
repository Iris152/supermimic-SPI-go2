# Copyright (c) 2026-2027 zh
"""
内容：
    在严格配对的平地仿真分支中采集PACE × SuperMimic第一轮动作响应。
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor

from agents.supermimic.interfaces import TaskState, append_history
from src.tasks.locomotion.go2_supermimic.mdp.reference_state import (
    GRAVITY,
    VELOCITY_HEADING,
    body_vertical_velocity,
    normalized_gravity,
)
from src.tasks.locomotion.go2_supermimic.mdp.state_spec import JOINT_NAMES, PACE_DISTURBANCE
from .checkpoints import load_playback_source
from .deployment import checkpoint_actor
from .pace_controller import DifferentiableActionSelector, HistoryActionSelector
from .pace_feedback import PaceFeedback
from .pace_snapshot import PaceSnapshot
from .playback import SuperMimicPlayEnv
from .transition_adapter import Go2TransitionAdapter
from .world_model import Go2WorldModel
from agents.supermimic.intervention import InterventionModel


@dataclass(frozen=True)
class DisturbanceCase:
    """固定且只在仿真初始化时设置的平地工况。"""

    name: str
    payload_mass_kg: float = 0.0
    payload_position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    effort_joint: str = ""
    effort_scale: float = 1.0
    foot_friction: tuple[float, float, float] = (1.0, 0.005, 0.0005)
    pulse_force_n: float = 0.0
    pulse_duration_s: float = 0.12


ROUND1_CASES = (
    DisturbanceCase("no_disturbance"),
    DisturbanceCase("center_payload_2kg", 2.0, (0.0, 0.0, 0.10)),
    DisturbanceCase("side_payload_2kg", 2.0, (0.0, 0.12, 0.10)),
    DisturbanceCase("front_left_effort_25pct", effort_joint="FL_calf_joint", effort_scale=0.25),
    DisturbanceCase("forward_pulse_20N", pulse_force_n=20.0),
    DisturbanceCase("low_friction_flat", foot_friction=(0.25, 0.005, 0.0005)),
)

HORIZON = 6
ACTION_ARM_NAMES = ("baseline", "+0.04", "-0.04", "+0.10", "-0.10")
BASELINE_ARMS = (0, 2, 3, 4, 5)


def _make_configuration(source, case: DisturbanceCase, num_envs: int):
    cfg = deepcopy(source.cfg)
    cfg.terrain.mode = "flat"
    cfg.terrain.curriculum = False
    cfg.env.num_envs = num_envs
    cfg.domain_randomization.enabled = False
    cfg.noise.add_noise = False
    cfg.experiment.pace_enabled = True
    cfg.experiment.payload_mass_kg = case.payload_mass_kg
    cfg.experiment.payload_position = case.payload_position
    cfg.collision.foot_friction = case.foot_friction
    cfg.control.delay_min_lag = 0
    cfg.control.delay_max_lag = 0
    cfg.control.delay_hold_prob = 0.0
    if case.effort_joint:
        cfg.control.effort_limit_scale[case.effort_joint] = case.effort_scale
    cfg.reset.base_offset["pose_range"] = {
        "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0), "yaw": (0.0, 0.0),
    }
    cfg.reset.base_offset["velocity_range"] = {}
    cfg.reset.joint_offset = {"position_range": (0.0, 0.0), "velocity_range": (0.0, 0.0)}
    return cfg


def _intervention_frame(adapter, feedback, state, actor_frame, previous_correction):
    frame = torch.cat((
        actor_frame[:, :47],
        state.memory[:, PACE_DISTURBANCE],
        adapter.raw_env.pace_torque_peak,
        feedback.specific_force,
        feedback.velocity_xy,
        feedback.reliability,
        previous_correction,
    ), -1)
    return frame


def _output(task, adapter, state):
    return torch.cat((task.tracking_velocity(state), state.physical[:, GRAVITY][:, :2],
                      adapter.raw_env.pace_torque_peak), -1)


def _state_with_feedback_velocity(task, state: TaskState, velocity_xy: Tensor) -> TaskState:
    """以独立本体反馈替换平面速度，其余状态保留给仿真教师模型。"""
    physical = state.physical.clone()
    gravity = normalized_gravity(physical)
    gx, gy, gz = gravity.unbind(-1)
    cosine_pitch = gravity[..., 1:].norm(dim=-1).clamp_min(1e-6)
    vertical_velocity = body_vertical_velocity(physical)
    matrix = physical.new_zeros(physical.shape[0], 3, 3)
    matrix[:, 0, 0] = cosine_pitch
    matrix[:, 0, 2] = -gx
    matrix[:, 1, 0] = -gx * gy / cosine_pitch
    matrix[:, 1, 1] = -gz / cosine_pitch
    matrix[:, 1, 2] = -gy
    matrix[:, 2, 0] = -gx * gz / cosine_pitch
    matrix[:, 2, 1] = gy / cosine_pitch
    matrix[:, 2, 2] = -gz
    target = torch.cat((velocity_xy, vertical_velocity[:, None]), -1)
    physical[:, VELOCITY_HEADING] = torch.linalg.solve(matrix, target.unsqueeze(-1)).squeeze(-1)
    return TaskState(physical, state.memory, state.command, state.context)


@torch.no_grad()
def _synchronize_mother_snapshots(env, adapter, commands):
    """重置后复制MuJoCo完整积分起点、任务记忆与Actor历史，形成同状态反事实。"""
    raw = adapter.raw_env
    data = raw.sim.data
    for values in (data.qpos, data.qvel, data.act, data.ctrl, data.qacc, data.qacc_warmstart,
                   data.qfrc_actuator, data.qfrc_constraint, data.qfrc_inverse,
                   data.mocap_pos, data.mocap_quat):
        values.copy_(values[:1].expand_as(values))
    data.time.copy_(data.time[:1].expand_as(data.time))
    data.xfrc_applied.zero_()
    raw.sim.forward()
    raw.scene.update(dt=0.0)
    physical = adapter.task.read_physical(raw)
    memory = adapter._state.memory[:1].expand_as(adapter._state.memory).clone()
    context = adapter._state.context[:1].expand_as(adapter._state.context).clone()
    adapter._state.data.copy_(
        torch.cat((physical, memory, commands, context), -1)
    )
    adapter._state.memory[:, adapter.task.pace_slice] = 0
    adapter.pace.reset(
        torch.arange(adapter.num_envs, device=adapter.device),
        adapter.robot.data.joint_vel[:, adapter.task.joint_ids],
    )
    adapter._state.memory[:, adapter.task.pace_slice] = adapter.pace.disturbance
    target = adapter.raw_env.scene["robot"].data.joint_pos_target
    target.copy_(target[:1].expand_as(target))
    frame = adapter.task.observe(adapter._state, noisy=False)
    env._observation = frame
    env._history = frame[:, None].expand(-1, adapter.task.spec.history_length, -1).clone()


def _task_cost(outputs: Tensor, commands: Tensor, corrections: Tensor, effort_limit: Tensor) -> Tensor:
    """与实时候选选择器相同的平移、偏航、姿态与负荷尺度。"""
    velocity_scale = outputs.new_tensor((0.2, 0.2, 0.4))
    linear_error = (outputs[..., :2] - commands[..., :2]) / velocity_scale[:2]
    yaw_error = (outputs[..., 2] - commands[..., 2]) / velocity_scale[2]
    posture = outputs[..., 3:5].square().mean(-1) / 0.2**2
    load = (outputs[..., 5:] / effort_limit).square().mean(-1)
    discount = outputs.new_tensor([0.95**step for step in range(outputs.shape[-2])])
    task_cost = (discount * (linear_error.square().mean(-1) + 0.25 * yaw_error.square()
                             + 0.05 * posture + 0.05 * load)).sum(-1)
    normalized_correction = corrections[..., 0, :] / 0.10
    return task_cost + 0.01 * normalized_correction.square().mean(-1)


def collect_case(checkpoint: str | Path, case: DisturbanceCase, *, device="cuda:0", groups=20, seed=0,
                 student_file: str | Path | None = None, post_fork_steps=50) -> dict:
    """同一母状态运行5个一次修正分支、PACE基线与滚动外环。"""
    if groups < 1:
        raise ValueError("groups must be positive")
    source = load_playback_source(checkpoint)
    has_student = student_file is not None
    arms = 9 if has_student else 8
    excitation_arm = arms - 1
    adapter = Go2TransitionAdapter(
        _make_configuration(source, case, groups * arms), device=device, play=True, no_terminations=True,
    )
    try:
        actor, _ = checkpoint_actor(source.checkpoint)
        actor = actor.to(adapter.device)
        if actor.observation_dim != adapter.task.spec.observation_dim:
            raise ValueError("Checkpoint Actor observation width does not match the PACE task")
        world_model = Go2WorldModel(adapter.task, adapter.cfg.algo.wm_hidden).to(adapter.device)
        world_model.load_state_dict(source.checkpoint["world_model"], strict=True)
        world_model.eval().requires_grad_(False)
        world_model.use_bf16 = False
        actor.eval().requires_grad_(False)
        teacher = DifferentiableActionSelector(adapter.task, actor, world_model, horizon=HORIZON)
        student_selector = None
        pair_error = 0.0
        uncertainty_radius = 1.96
        if has_student:
            student = InterventionModel().to(adapter.device)
            student_checkpoint = torch.load(Path(student_file), map_location=adapter.device, weights_only=False)
            student.load_state_dict(student_checkpoint["model"], strict=True)
            student.eval().requires_grad_(False)
            pair_error = student_checkpoint["pair_error_groupmax_95"]
            uncertainty_radius = student_checkpoint["uncertainty_radius"]
            student_selector = HistoryActionSelector(
                adapter.task, student, horizon=HORIZON, correction_limit=0.02, pair_error=pair_error,
                uncertainty_radius=uncertainty_radius)

        generator = torch.Generator(device="cpu").manual_seed(seed)
        command_rows = torch.zeros(groups, 3)
        command_rows[:, 0] = 0.25 + 0.55 * torch.rand(groups, generator=generator)
        command_rows[:, 1] = -0.20 + 0.40 * torch.rand(groups, generator=generator)
        command_rows[:, 2] = -0.30 + 0.60 * torch.rand(groups, generator=generator)
        directions = torch.randn(groups, 12, generator=generator)
        directions = directions / directions.abs().amax(dim=-1, keepdim=True)
        excitation_directions = torch.randn(groups, 8, 12, generator=generator)
        excitation_directions = excitation_directions / excitation_directions.abs().amax(dim=-1, keepdim=True)
        excitation_magnitude = torch.where(
            torch.rand(groups, 8, 1, generator=generator) < 0.5, 0.04, 0.10)
        fork_steps = torch.randint(25, 46, (groups,), generator=generator)
        commands = command_rows.to(adapter.device)
        directions = directions.to(adapter.device)
        excitation_directions = excitation_directions.to(adapter.device)
        excitation_magnitude = excitation_magnitude.to(adapter.device)
        fork_steps = fork_steps.to(adapter.device)
        row_groups = torch.arange(groups, device=adapter.device).repeat_interleave(arms)
        row_arms = torch.arange(arms, device=adapter.device).repeat(groups)
        env_commands = commands[row_groups]
        env = SuperMimicPlayEnv(adapter)
        adapter.set_play_commands(env_commands)
        observations = env.reset()
        _synchronize_mother_snapshots(env, adapter, env_commands)
        feedback = PaceFeedback(adapter)
        feedback.reset()
        observations = env.get_observations()
        state = adapter.get_state()
        previous_correction = torch.zeros(groups * arms, 12, device=adapter.device)
        frame = _intervention_frame(adapter, feedback, state, observations["observation"], previous_correction)
        intervention_history = frame[:, None].expand(-1, 20, -1).clone()
        support_steps = 24
        support_history_ring = torch.zeros(groups * arms, support_steps, 20, 89, device=adapter.device)
        support_command_ring = torch.zeros(groups * arms, support_steps, 3, device=adapter.device)
        support_correction_ring = torch.zeros(groups * arms, support_steps, 12, device=adapter.device)
        support_target_ring = torch.zeros(groups * arms, support_steps, 17, device=adapter.device)
        support_history = torch.zeros(groups, 8, 20, 89, device=adapter.device)
        support_commands = torch.zeros(groups, 8, 3, 3, device=adapter.device)
        support_corrections = torch.zeros(groups, 8, 3, 12, device=adapter.device)
        support_targets = torch.zeros(groups, 8, 3, 17, device=adapter.device)
        mother_history = torch.zeros(groups, 20, 89, device=adapter.device)
        mother_state_error = torch.zeros(groups, device=adapter.device)
        state_pair_components = torch.zeros(groups, 4, device=adapter.device)
        history_pair_error = torch.zeros(groups, device=adapter.device)
        snapshot_integration_error = torch.zeros(groups, device=adapter.device)
        snapshot_physical_error = torch.zeros(groups, device=adapter.device)
        physical_width = adapter.task.physical_dim + 4
        snapshot_physical_delta = torch.zeros(groups, arms - 1, physical_width,
                                              device=adapter.device)
        snapshot_dynamic_error = torch.zeros(groups, arms - 1, len(PaceSnapshot.dynamic_field_names),
                                             device=adapter.device)
        branch_count = len(BASELINE_ARMS)
        branch_targets = torch.zeros(groups, branch_count, HORIZON, 17, device=adapter.device)
        duplicate_baseline_targets = torch.zeros(groups, HORIZON, 17, device=adapter.device)
        branch_corrections = torch.zeros(groups, branch_count, HORIZON, 12, device=adapter.device)
        teacher_predicted_cost = torch.zeros(groups, branch_count, device=adapter.device)
        teacher_predicted_linear_rmse = torch.zeros(groups, branch_count, device=adapter.device)
        branch_fallen = torch.zeros(groups, branch_count, dtype=torch.bool, device=adapter.device)
        support_fallen = torch.zeros(groups, dtype=torch.bool, device=adapter.device)
        branch_indices = {arm: index for index, arm in enumerate(BASELINE_ARMS)}
        mpc_arms = (0, 6, 7) if has_student else (0, 6)
        mpc_error_trace = torch.zeros(groups, len(mpc_arms), post_fork_steps, 3, device=adapter.device)
        mpc_torque_trace = torch.zeros(groups, len(mpc_arms), post_fork_steps, device=adapter.device)
        mpc_decisions = torch.zeros(groups, len(mpc_arms), device=adapter.device)
        mpc_gate_count = torch.zeros_like(mpc_decisions)
        mpc_gain_sum = torch.zeros_like(mpc_decisions)
        mpc_fallen = torch.zeros(groups, len(mpc_arms), dtype=torch.bool, device=adapter.device)
        student_correction_trace = torch.zeros(groups, post_fork_steps, 12, device=adapter.device)
        student_parameter_rms = torch.zeros(groups, post_fork_steps, device=adapter.device)
        feedback_velocity_error_trace = torch.zeros(groups, post_fork_steps, 2, device=adapter.device)
        feedback_reliability_trace = torch.zeros(groups, post_fork_steps, device=adapter.device)
        pulse_steps = round(case.pulse_duration_s / adapter.step_dt)
        total_steps = int(fork_steps.max()) + post_fork_steps
        base_body_id = adapter.base_body_id
        force = adapter.raw_env.sim.data.xfrc_applied
        effort_limit = teacher.effort_limit
        actual_effort_limit = torch.tensor(
            [adapter.cfg.control.effort_limit[name.split("_")[1]]
             * adapter.cfg.control.effort_limit_scale[name] for name in JOINT_NAMES],
            device=adapter.device,
        )
        torque_saturation_steps = torch.zeros(groups * arms, 12, device=adapter.device)
        torque_peak_max = torch.zeros_like(torque_saturation_steps)
        snapshot = PaceSnapshot(adapter)

        for step in range(total_steps):
            ring_index = step % support_steps
            state = adapter.get_state()
            with torch.no_grad():
                actions = actor(observations["history"])
            corrections_this_step = torch.zeros(groups * arms, 12, device=adapter.device)
            relative = step - fork_steps[row_groups]
            started = relative >= 0
            at_fork = relative == 0

            if (fork_steps == step).any():
                active_groups = (fork_steps == step).nonzero().flatten()
                baseline_rows = active_groups * arms
                source_rows = baseline_rows + excitation_arm
                target_rows = torch.stack(tuple(
                    active_groups * arms + arm for arm in range(arms) if arm != excitation_arm
                ), dim=1).reshape(-1)
                repeated_sources = source_rows[:, None].expand(-1, arms - 1).reshape(-1)
                integration_error, physical_error = snapshot.fork(repeated_sources, target_rows)
                for arm in range(arms):
                    if arm == excitation_arm:
                        continue
                    target_arm_rows = active_groups * arms + arm
                    observations["observation"][target_arm_rows] = observations["observation"][source_rows]
                    observations["history"][target_arm_rows] = observations["history"][source_rows]
                    intervention_history[target_arm_rows] = intervention_history[source_rows]
                    feedback.copy_rows(source_rows, target_arm_rows)
                    support_history_ring[target_arm_rows] = support_history_ring[source_rows]
                    support_command_ring[target_arm_rows] = support_command_ring[source_rows]
                    support_correction_ring[target_arm_rows] = support_correction_ring[source_rows]
                    support_target_ring[target_arm_rows] = support_target_ring[source_rows]
                snapshot_integration_error[active_groups] = integration_error.reshape(-1, arms - 1).amax(-1)
                snapshot_physical_error[active_groups] = physical_error.reshape(-1, arms - 1).amax(-1)
                snapshot_physical_delta[active_groups] = snapshot.last_physical_delta.reshape(
                    -1, arms - 1, physical_width)
                snapshot_dynamic_error[active_groups] = snapshot.last_dynamic_error.reshape(
                    -1, arms - 1, len(PaceSnapshot.dynamic_field_names))
                state = adapter.get_state()
                actions = actor(observations["history"])
                mother_history[active_groups] = intervention_history[source_rows]
                mother_state = state.index(source_rows)
                reference = state.data[source_rows]
                for arm in range(arms):
                    if arm == excitation_arm:
                        continue
                    rows = active_groups * arms + arm
                    baseline_state = state.index(baseline_rows)
                    branch_state = state.index(rows)
                    components = torch.stack((
                        (baseline_state.physical - branch_state.physical).abs().amax(-1),
                        (baseline_state.memory - branch_state.memory).abs().amax(-1),
                        (baseline_state.command - branch_state.command).abs().amax(-1),
                        (baseline_state.context - branch_state.context).abs().amax(-1),
                    ), -1)
                    state_pair_components[active_groups] = torch.maximum(
                        state_pair_components[active_groups], components)
                    difference = (state.data[rows] - reference).abs().amax(-1)
                    mother_state_error[active_groups] = torch.maximum(
                        mother_state_error[active_groups], difference)
                    history_difference = (intervention_history[rows]
                                          - intervention_history[source_rows]).abs().amax(dim=(1, 2))
                    history_pair_error[active_groups] = torch.maximum(
                        history_pair_error[active_groups], history_difference)
                chronology = (step - support_steps + torch.arange(support_steps, device=adapter.device)) % support_steps
                support_history[active_groups] = support_history_ring[source_rows][:, chronology].reshape(
                    -1, 8, 3, 20, 89)[:, :, 0]
                support_commands[active_groups] = support_command_ring[source_rows][:, chronology].reshape(
                    -1, 8, 3, 3)
                support_corrections[active_groups] = support_correction_ring[source_rows][:, chronology].reshape(
                    -1, 8, 3, 12)
                support_targets[active_groups] = support_target_ring[source_rows][:, chronology].reshape(
                    -1, 8, 3, 17)
                candidate = torch.stack((
                    torch.zeros_like(directions[active_groups]),
                    0.04 * directions[active_groups], -0.04 * directions[active_groups],
                    0.10 * directions[active_groups], -0.10 * directions[active_groups],
                ), 1)
                teacher_state = _state_with_feedback_velocity(
                    adapter.task, mother_state, feedback.velocity_xy[source_rows])
                teacher_predicted_cost[active_groups] = teacher.predict_costs(
                    teacher_state, observations["history"][source_rows], candidate)
                teacher_predicted_linear_rmse[active_groups] = teacher.predict_linear_rmse(
                    teacher_state, observations["history"][source_rows], candidate)

            for arm, magnitude, sign in ((2, 0.04, 1.0), (3, 0.04, -1.0),
                                         (4, 0.10, 1.0), (5, 0.10, -1.0)):
                rows = (at_fork & (row_arms == arm)).nonzero().flatten()
                correction = magnitude * sign * directions[row_groups[rows]]
                corrections_this_step[rows] = correction
                actions[rows] += correction

            excitation_start = fork_steps[row_groups] - support_steps
            excitation_rows = ((step >= excitation_start) & (row_arms == excitation_arm)).nonzero().flatten()
            if excitation_rows.numel():
                source_groups = row_groups[excitation_rows]
                phase = ((step - (fork_steps[source_groups] - support_steps)).remainder(support_steps) // 3)
                excitation = (excitation_directions[source_groups, phase]
                              * excitation_magnitude[source_groups, phase])
                corrections_this_step[excitation_rows] = excitation
                actions[excitation_rows] += excitation

            active_teacher_rows = (started & (relative < post_fork_steps)
                                   & (row_arms == 6)).nonzero().flatten()
            if active_teacher_rows.numel():
                selection = teacher.select(
                    _state_with_feedback_velocity(
                        adapter.task, state.index(active_teacher_rows),
                        feedback.velocity_xy[active_teacher_rows]),
                    observations["history"][active_teacher_rows])
                actions[active_teacher_rows] = selection.action
                corrections_this_step[active_teacher_rows] = selection.correction
                groups_selected = row_groups[active_teacher_rows]
                teacher_index = mpc_arms.index(6)
                mpc_decisions[groups_selected, teacher_index] += 1
                mpc_gate_count[groups_selected, teacher_index] += selection.correction.norm(dim=-1) > 0
                mpc_gain_sum[groups_selected, teacher_index] += selection.gain_score

            if has_student:
                active_student_rows = (started & (relative < post_fork_steps)
                                       & (row_arms == 7)).nonzero().flatten()
                if active_student_rows.numel():
                    chronology = (step - support_steps
                                  + torch.arange(support_steps, device=adapter.device)) % support_steps
                    student_groups = row_groups[active_student_rows]
                    support_source_rows = active_student_rows
                    support_history[student_groups] = support_history_ring[support_source_rows][
                        :, chronology].reshape(-1, 8, 3, 20, 89)[:, :, 0]
                    support_commands[student_groups] = support_command_ring[support_source_rows][
                        :, chronology].reshape(-1, 8, 3, 3)
                    support_corrections[student_groups] = support_correction_ring[support_source_rows][
                        :, chronology].reshape(-1, 8, 3, 12)
                    support_targets[student_groups] = support_target_ring[support_source_rows][
                        :, chronology].reshape(-1, 8, 3, 17)
                    with torch.no_grad():
                        parameters, covariance = student.fit_local(
                            support_history[student_groups],
                            support_commands[student_groups],
                            support_corrections[student_groups],
                            support_targets[student_groups],
                        )
                    selection = student_selector.select(
                        intervention_history[active_student_rows], env_commands[active_student_rows],
                        parameters, covariance)
                    actions[active_student_rows] += selection.action
                    corrections_this_step[active_student_rows] = selection.correction
                    groups_selected = row_groups[active_student_rows]
                    student_offsets = step - fork_steps[groups_selected]
                    student_correction_trace[groups_selected, student_offsets] = selection.correction
                    student_parameter_rms[groups_selected, student_offsets] = (
                        parameters.square().mean(-1).sqrt())
                    student_index = mpc_arms.index(7)
                    mpc_decisions[groups_selected, student_index] += 1
                    mpc_gate_count[groups_selected, student_index] += selection.correction.norm(dim=-1) > 0
                    mpc_gain_sum[groups_selected, student_index] += selection.gain_score

            force.zero_()
            if case.pulse_force_n:
                elapsed = step - fork_steps
                pulse_groups = ((elapsed >= 0) & (elapsed < pulse_steps)).nonzero().flatten()
                pulse_rows = (pulse_groups[:, None] * arms
                              + torch.arange(arms, device=adapter.device)).flatten()
                force[pulse_rows, base_body_id, 0] = case.pulse_force_n

            observations, _, _, _, info = env.step(actions)
            final = info["final_state"]
            output = _output(adapter.task, adapter, final)
            failed_now = adapter.task.hard_termination(final)
            feedback.update(adapter.get_state())
            current_state = adapter.get_state()
            feedback_error_now = feedback.velocity_xy - adapter.task.body_linear_velocity(current_state)[:, :2]
            torque_peak = adapter.raw_env.pace_torque_peak
            torque_peak_max = torch.maximum(torque_peak_max, torque_peak)
            torque_saturation_steps += (torque_peak >= actual_effort_limit - 1e-3)
            support_rows = ((row_arms == excitation_arm)
                            & (step >= fork_steps[row_groups] - support_steps)
                            & (step < fork_steps[row_groups])).nonzero().flatten()
            support_fallen[row_groups[support_rows]] |= failed_now[support_rows]
            support_history_ring[:, ring_index] = intervention_history
            support_command_ring[:, ring_index] = env_commands
            support_correction_ring[:, ring_index] = corrections_this_step
            support_target_ring[:, ring_index] = output

            for arm in BASELINE_ARMS:
                rows = (row_arms == arm).nonzero().flatten()
                group = row_groups[rows]
                offset = step - fork_steps[group]
                active = (offset >= 0) & (offset < HORIZON)
                active_rows = rows[active]
                active_groups = group[active]
                active_offsets = offset[active]
                branch = branch_indices[arm]
                if active_rows.numel():
                    branch_targets[active_groups, branch, active_offsets] = output[active_rows]
                    branch_corrections[active_groups, branch, active_offsets] = corrections_this_step[active_rows]
                    branch_fallen[active_groups, branch] |= failed_now[active_rows]

            duplicate_rows = (row_arms == 1).nonzero().flatten()
            duplicate_groups = row_groups[duplicate_rows]
            duplicate_offsets = step - fork_steps[duplicate_groups]
            duplicate_active = (duplicate_offsets >= 0) & (duplicate_offsets < HORIZON)
            duplicate_rows = duplicate_rows[duplicate_active]
            duplicate_groups = duplicate_groups[duplicate_active]
            duplicate_offsets = duplicate_offsets[duplicate_active]
            duplicate_baseline_targets[duplicate_groups, duplicate_offsets] = output[duplicate_rows]

            for metric_index, arm in enumerate(mpc_arms):
                rows = (row_arms == arm).nonzero().flatten()
                group = row_groups[rows]
                offset = step - fork_steps[group]
                active = (offset >= 0) & (offset < post_fork_steps)
                active_rows, active_groups = rows[active], group[active]
                active_offsets = offset[active]
                if active_rows.numel():
                    velocity_error = (adapter.task.tracking_velocity(final.index(active_rows))
                                      - env_commands[active_rows])
                    mpc_error_trace[active_groups, metric_index, active_offsets] = velocity_error
                    mpc_torque_trace[active_groups, metric_index, active_offsets] = adapter.raw_env.pace_torque_peak[
                        active_rows].square().mean(-1)
                    if arm == 0:
                        feedback_velocity_error_trace[active_groups, active_offsets] = feedback_error_now[active_rows]
                        feedback_reliability_trace[active_groups, active_offsets] = feedback.reliability[
                            active_rows, 0]
                    mpc_fallen[active_groups, metric_index] |= failed_now[active_rows]

            state = adapter.get_state()
            frame = _intervention_frame(adapter, feedback, state, observations["observation"],
                                        corrections_this_step)
            intervention_history = append_history(intervention_history, frame)

        expanded_commands = commands[:, None, None, :].expand(-1, branch_count, HORIZON, -1)
        actual_cost = _task_cost(branch_targets, expanded_commands, branch_corrections, effort_limit)
        actual_cost = actual_cost + 100.0 * branch_fallen
        duplicate_noise = (branch_targets[:, 0] - duplicate_baseline_targets).abs()
        duplicate_linear_noise = duplicate_noise[..., :2].square().mean(dim=(-1, -2)).sqrt()
        branch_linear_rmse = (
            (branch_targets[..., :2] - commands[:, None, None, :2]).square().mean(dim=(-1, -2)).sqrt()
        )
        branch_linear_gain = branch_linear_rmse[:, :1] - branch_linear_rmse[:, 1:]
        mpc_metrics = {}
        common_survivors = ~mpc_fallen.any(dim=1)
        for metric_index, arm in enumerate(mpc_arms):
            error = mpc_error_trace[:, metric_index]
            torque = mpc_torque_trace[:, metric_index]
            group_rmse = error[..., :2].square().mean(dim=(-1, -2)).sqrt()
            mpc_metrics[str(arm)] = {
                "linear_rmse_mps": group_rmse.detach().cpu(),
                "yaw_rmse_radps": error[..., 2].square().mean(-1).sqrt().detach().cpu(),
                "joint_torque_rms_nm": torque.mean(-1).sqrt().detach().cpu(),
                "common_survivor_linear_rmse_mps": group_rmse[common_survivors].detach().cpu(),
                "common_survivor_joint_torque_rms_nm": torque[common_survivors].mean(-1).sqrt().detach().cpu(),
                "fall": mpc_fallen[:, metric_index].detach().cpu(),
                "valid_steps": torch.full((groups,), post_fork_steps, device=adapter.device).cpu(),
                "gate_fraction": (mpc_gate_count[:, metric_index]
                                  / mpc_decisions[:, metric_index].clamp_min(1)).detach().cpu(),
                "mean_gain_score": (mpc_gain_sum[:, metric_index]
                                    / mpc_decisions[:, metric_index].clamp_min(1)).detach().cpu(),
                "common_survivor_fraction": common_survivors.float().mean().detach().cpu(),
            }
        return {
            "case": asdict(case),
            "checkpoint": str(Path(checkpoint).resolve()),
            "seed": seed,
            "groups": groups,
            "horizon_steps": HORIZON,
            "control_dt_seconds": adapter.step_dt,
            "commands": commands.detach().cpu(),
            "directions": directions.detach().cpu(),
            "fork_steps": fork_steps.detach().cpu(),
            "histories": mother_history.detach().cpu(),
            "support_history": support_history.detach().cpu(),
            "support_commands": support_commands.detach().cpu(),
            "support_corrections": support_corrections.detach().cpu(),
            "support_targets": support_targets.detach().cpu(),
            "student_correction_trace": student_correction_trace.detach().cpu(),
            "student_parameter_rms": student_parameter_rms.detach().cpu(),
            "feedback_velocity_error_mps": feedback_velocity_error_trace.detach().cpu(),
            "feedback_reliability": feedback_reliability_trace.detach().cpu(),
            "state_pair_max_abs": mother_state_error.detach().cpu(),
            "state_pair_components": state_pair_components.detach().cpu(),
            "snapshot_integration_error": snapshot_integration_error.detach().cpu(),
            "snapshot_physical_error": snapshot_physical_error.detach().cpu(),
            "snapshot_physical_delta": snapshot_physical_delta.detach().cpu(),
            "snapshot_dynamic_error": snapshot_dynamic_error.detach().cpu(),
            "snapshot_dynamic_field_names": PaceSnapshot.dynamic_field_names,
            "history_pair_max_abs": history_pair_error.detach().cpu(),
            "corrections": branch_corrections.detach().cpu(),
            "targets": branch_targets.detach().cpu(),
            "duplicate_baseline_targets": duplicate_baseline_targets.detach().cpu(),
            "teacher_predicted_cost": teacher_predicted_cost.detach().cpu(),
            "teacher_predicted_linear_rmse_mps": teacher_predicted_linear_rmse.detach().cpu(),
            "actual_cost": actual_cost.detach().cpu(),
            "linear_rmse_by_arm_mps": branch_linear_rmse.detach().cpu(),
            "linear_rmse_gain_mps": branch_linear_gain.detach().cpu(),
            "duplicate_baseline_noise_abs": duplicate_noise.detach().cpu(),
            "duplicate_baseline_linear_noise_mps": duplicate_linear_noise.detach().cpu(),
            "one_shot_fall": branch_fallen.detach().cpu(),
            "support_fall": support_fallen.detach().cpu(),
            "torque_saturation_steps": torque_saturation_steps.detach().cpu(),
            "torque_saturation_duty": (torque_saturation_steps / max(total_steps, 1)).detach().cpu(),
            "torque_peak_max_nm": torque_peak_max.detach().cpu(),
            "actual_effort_limit_nm": actual_effort_limit.detach().cpu(),
            "closed_loop": mpc_metrics,
            "arm_names": ACTION_ARM_NAMES,
            "pace_observer_bandwidth": adapter.cfg.experiment.pace_observer_bandwidth,
            "pace_compensation_gain": adapter.cfg.experiment.pace_compensation_gain,
            "action_limit": adapter.cfg.experiment.pace_action_limit,
            "student_pair_error_95": pair_error,
            "student_uncertainty_radius": uncertainty_radius,
            "effort_limit_nm": effort_limit.detach().cpu(),
        }
    finally:
        adapter.close()


def collect_all(checkpoint: str | Path, *, device="cuda:0", groups=20, seed=0,
                output_directory: str | Path, student_file: str | Path | None = None):
    """连续采集六种全部平地响应组，检查点与数据分开保留。"""
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, case in enumerate(ROUND1_CASES):
        result = collect_case(checkpoint, case, device=device, groups=groups, seed=seed + index,
                              student_file=student_file)
        path = output / f"{case.name}.pt"
        torch.save(result, path)
        paths.append(path)
    return paths
