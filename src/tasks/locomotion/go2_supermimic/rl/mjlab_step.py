# Copyright (c) 2026-2027 zh
"""
内容：
    基于MjLab1.6.0原生step，手动reset路径只保留设备pending掩码更新。
    仅由Go2 adapter调用，其每步结尾处理全部raw_truncated；独立raw_env漏reset诊断不在此路径提供。
    物理积分、forward、事件与观测顺序沿用上游，重置由adapter统一执行。
来源：
    mujocolab/mjlab v1.6.0，mjlab/envs/manager_based_rl_env.py::ManagerBasedRlEnv.step。
    上游Apache-2.0许可见同目录LICENSE_mjlab；安装包本身未修改。
"""
from __future__ import annotations

import torch
from mjlab.envs import types


def step_manual_reset(self, action: torch.Tensor) -> types.VecEnvStepReturn:
    """仅供Go2 adapter已保证本步reset的内部路径；保留上游物理与manager时序。"""
    self.extras['log'] = dict()
    self.action_manager.process_action(action.to(self.device))
    if self.pace_enabled:
        self.pace_torque_peak.zero_()
        task = self.pace_task
        robot = self.scene["robot"]
    for _ in range(self.cfg.decimation):
        self._sim_step_counter += 1
        self.action_manager.apply_action()
        if self.pace_enabled:
            nominal_target = robot.data.joint_pos_target[:, task.joint_ids].clone()
            joint_pos = robot.data.joint_pos[:, task.joint_ids]
            joint_vel = robot.data.joint_vel[:, task.joint_ids]
            correction = (-task.cfg.experiment.pace_compensation_gain * self.pace.disturbance
                          / (task.pace_kp * task.pace_action_scale))
            limit = task.cfg.experiment.pace_action_limit
            robot.data.joint_pos_target[:, task.joint_ids] = nominal_target + (
                correction.clamp(-limit, limit) * task.pace_action_scale)
            target = robot.data.joint_pos_target[:, task.joint_ids]
            self.pace.command_torque.copy_(task.pace_kp * (target - joint_pos) - task.pace_kd * joint_vel)
        self.scene.write_data_to_sim()
        self.sim.step()
        self.scene.update(dt=self.physics_dt)
        if self.pace_enabled:
            self.pace.update(self)
            torque = self.sim.data.actuator_force[:, self.pace_task.actuator_ids].abs()
            self.pace_torque_peak.copy_(torch.maximum(self.pace_torque_peak, torque))
        self.metrics_manager.compute_substep()
    self.episode_length_buf += 1
    self.common_step_counter += 1
    self.reset_buf = self.termination_manager.compute()
    self.reset_terminated = self.termination_manager.terminated
    self.reset_time_outs = self.termination_manager.time_outs
    self.reward_buf = self.reward_manager.compute(dt=self.step_dt)
    self.metrics_manager.compute()
    if 'step' in self.event_manager.available_modes:
        self.event_manager.apply(mode='step', dt=self.step_dt)
    if 'interval' in self.event_manager.available_modes:
        self.event_manager.apply(mode='interval', dt=self.step_dt)
    self.sim.forward()
    self.command_manager.compute(dt=self.step_dt)
    self.sim.sense()
    self.obs_buf = self.observation_manager.compute(update_history=True)
    self.recorder_manager.record_post_step()
    return (self.obs_buf, self.reward_buf, self.reset_terminated, self.reset_time_outs, self.extras)
