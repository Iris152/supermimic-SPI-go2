# Copyright (c) 2026-2027 zh
"""内容：在同一平地仿真中精确复制Go2的PACE母状态与环境行缓存。"""

from __future__ import annotations

import dataclasses

import mujoco
import mujoco_warp as mjwarp
import torch
import warp as wp
from torch import Tensor


class PaceSnapshot:
    """用MuJoCo Warp官方积分状态接口建立可重复的同母状态分支。"""

    dynamic_field_names = ("qpos", "qvel", "ctrl", "qacc_warmstart", "qacc", "qfrc_actuator",
                           "qfrc_applied", "qfrc_constraint", "xfrc_applied")

    def __init__(self, adapter):
        cfg = adapter.cfg
        if not cfg.experiment.pace_enabled:
            raise ValueError("PACE snapshots require the PACE observer to be enabled")
        if cfg.domain_randomization.enabled:
            raise ValueError("PACE snapshots require domain randomization to be disabled")
        if cfg.noise.add_noise:
            raise ValueError("PACE snapshots require stochastic observation noise to be disabled")
        if cfg.control.delay_min_lag != 0 or cfg.control.delay_max_lag != 0 or cfg.control.delay_hold_prob != 0:
            raise ValueError("PACE snapshots require deterministic zero-delay actuators")

        self.adapter = adapter
        self.raw = adapter.raw_env
        self.device = adapter.device
        self.signature = int(mujoco.mjtState.mjSTATE_INTEGRATION)
        self.state_width = mujoco.mj_stateSize(self.raw.sim.mj_model, self.signature)
        self.state_buffer = torch.zeros(adapter.num_envs, self.state_width, device=self.device)
        self.state_buffer_wp = wp.from_torch(self.state_buffer)
        self.source_mask = torch.zeros(adapter.num_envs, dtype=torch.bool, device=self.device)
        self.target_mask = torch.zeros_like(self.source_mask)
        self.source_mask_wp = wp.from_torch(self.source_mask)
        self.target_mask_wp = wp.from_torch(self.target_mask)

        self.action_manager = self.raw.action_manager
        self.action_term = self.action_manager.get_term("joint_pos")
        self.robot_data = self.raw.scene["robot"].data
        self.foot_contact = self.raw.scene["feet_ground_contact"]
        self.leg_contact = self.raw.scene["leg_ground_contact"]

    @torch.no_grad()
    def fork(self, source_rows: Tensor, target_rows: Tensor) -> tuple[Tensor, Tensor]:
        """将source_rows的积分状态复制给target_rows并返回真实复制误差。

        source_rows可重复以将一个母环境复制到多个分支，target_rows必须唯一，
        且两者不能重叠。返回的两个[B]张量分别是官方积分状态和重算物理观测的
        最大绝对误差，行顺序与target_rows一致。
        """
        source_rows = torch.as_tensor(source_rows, dtype=torch.long, device=self.device).flatten()
        target_rows = torch.as_tensor(target_rows, dtype=torch.long, device=self.device).flatten()
        if source_rows.shape != target_rows.shape:
            raise ValueError("Snapshot source and target rows must have equal lengths")
        if target_rows.numel() == 0:
            raise ValueError("PACE snapshot forks require at least one target row")
        if target_rows.unique().numel() != target_rows.numel():
            raise ValueError("Snapshot target rows must be unique")
        if torch.isin(source_rows, target_rows).any():
            raise ValueError("Snapshot source and target rows must not overlap")
        if ((source_rows < 0) | (source_rows >= self.adapter.num_envs)).any():
            raise IndexError("Snapshot source row is outside the environment batch")
        if ((target_rows < 0) | (target_rows >= self.adapter.num_envs)).any():
            raise IndexError("Snapshot target row is outside the environment batch")

        self.source_mask.zero_()
        self.target_mask.zero_()
        self.source_mask[source_rows] = True
        self.target_mask[target_rows] = True

        with wp.ScopedDevice(str(self.device)):
            mjwarp.get_state(
                self.raw.sim.wp_model, self.raw.sim.wp_data, self.state_buffer_wp,
                self.signature, active=self.source_mask_wp,
            )
            source_state = self.state_buffer[source_rows].clone()
            self.state_buffer[target_rows] = source_state
            mjwarp.set_state(
                self.raw.sim.wp_model, self.raw.sim.wp_data, self.state_buffer_wp,
                self.signature, active=self.target_mask_wp,
            )

        self._copy_tensor_rows(self.adapter._state.data, source_rows, target_rows)
        self._copy_tensor_rows(self.adapter.context_version, source_rows, target_rows)
        self._copy_tensor_rows(self.raw.episode_length_buf, source_rows, target_rows)
        self._copy_tensor_rows(self.raw._manual_reset_pending, source_rows, target_rows)
        self._copy_tensor_rows(self.raw._command_dt, source_rows, target_rows)
        for values in self.raw.termination_manager._term_dones.values():
            self._copy_tensor_rows(values, source_rows, target_rows)
        self._copy_tensor_rows(self.raw.termination_manager._truncated_buf, source_rows, target_rows)
        self._copy_tensor_rows(self.raw.termination_manager._terminated_buf, source_rows, target_rows)
        if "interval" in self.raw.event_manager._mode_term_cfgs:
            for values, event_cfg in zip(
                self.raw.event_manager._interval_term_time_left,
                self.raw.event_manager._mode_term_cfgs["interval"], strict=True,
            ):
                if not event_cfg.is_global_time:
                    self._copy_tensor_rows(values, source_rows, target_rows)
        for values in self.raw.event_manager._reset_term_last_triggered_step_id:
            self._copy_tensor_rows(values, source_rows, target_rows)
        for values in self.raw.event_manager._reset_term_last_triggered_once:
            self._copy_tensor_rows(values, source_rows, target_rows)
        for values in self.adapter._episode_reward_sums.values():
            self._copy_tensor_rows(values, source_rows, target_rows)
        for name in ("family_ids", "levels", "episode_start_pos_w", "commanded_displacement_w"):
            values = getattr(self.adapter.terrain_curriculum, name)
            self._copy_tensor_rows(values, source_rows, target_rows)
        origins = self.raw.scene.env_origins
        self._copy_tensor_rows(origins, source_rows, target_rows)
        terrain = self.raw.scene.terrain
        if not self.adapter.map.plane:
            for name in ("terrain_levels", "terrain_types"):
                values = getattr(terrain, name)
                self._copy_tensor_rows(values, source_rows, target_rows)
        if self.adapter._play_commands is not None:
            self._copy_tensor_rows(self.adapter._play_commands, source_rows, target_rows)

        for name in ("_action", "_prev_action", "_prev_prev_action"):
            self._copy_tensor_rows(getattr(self.action_manager, name), source_rows, target_rows)
        for name in ("_raw_actions", "_processed_actions"):
            self._copy_tensor_rows(getattr(self.action_term, name), source_rows, target_rows)

        for name in (
            "joint_pos_target", "joint_vel_target", "joint_effort_target",
            "tendon_len_target", "tendon_vel_target", "tendon_effort_target", "site_effort_target",
            "encoder_bias",
        ):
            self._copy_tensor_rows(getattr(self.robot_data, name), source_rows, target_rows)

        self.adapter.pace.eta[target_rows] = self.adapter.pace.eta[source_rows]
        self.adapter.pace.disturbance[target_rows] = self.adapter.pace.disturbance[source_rows]
        self.adapter.pace.command_torque[target_rows] = self.adapter.pace.command_torque[source_rows]
        self.raw.pace_torque_peak[target_rows] = self.raw.pace_torque_peak[source_rows]

        for name in ("current_air_time", "last_air_time", "current_contact_time", "last_contact_time"):
            values = getattr(self.foot_contact._air_time_state, name)
            self._copy_tensor_rows(values, source_rows, target_rows)
        for values in self.leg_contact._history_state.values():
            self._copy_tensor_rows(values, source_rows, target_rows)

        self.raw.sim.forward()
        self._copy_simulation_data_rows(self.raw.sim._wp_data, source_rows, target_rows)
        for sensor in self.raw.scene.sensors.values():
            sensor._invalidate_cache()

        self.last_dynamic_error = torch.stack(tuple(
            (getattr(self.raw.sim.data, name)[target_rows]
             - getattr(self.raw.sim.data, name)[source_rows]).abs().flatten(1).amax(-1)
            for name in self.dynamic_field_names
        ), -1)

        physical = self.adapter.task.read_physical(self.raw)
        self.last_physical_delta = physical[target_rows] - physical[source_rows]
        physical_error = self.last_physical_delta.abs().amax(-1)
        self.adapter._state.physical[source_rows] = physical[source_rows]
        self.adapter._state.physical[target_rows] = physical[target_rows]

        with wp.ScopedDevice(str(self.device)):
            mjwarp.get_state(
                self.raw.sim.wp_model, self.raw.sim.wp_data, self.state_buffer_wp,
                self.signature, active=self.target_mask_wp,
            )
        copied_state = self.state_buffer[target_rows]
        integration_error = (copied_state - source_state).abs().amax(-1)
        return integration_error, physical_error

    @staticmethod
    def _copy_tensor_rows(target: Tensor, source_rows: Tensor, target_rows: Tensor) -> None:
        target[target_rows] = target[source_rows]

    def _copy_simulation_data_rows(self, value, source_rows: Tensor, target_rows: Tensor) -> None:
        """复制forward生成的环境分片动力学与约束求解缓存。"""
        if dataclasses.is_dataclass(value):
            for field in dataclasses.fields(value):
                self._copy_simulation_data_rows(getattr(value, field.name), source_rows, target_rows)
        elif type(value) is wp.array and len(value.shape) and value.shape[0] == self.adapter.num_envs:
            values = wp.to_torch(value)
            values[target_rows] = values[source_rows]
