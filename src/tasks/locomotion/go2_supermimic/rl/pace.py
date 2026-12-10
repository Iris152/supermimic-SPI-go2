# Copyright (c) 2026-2027 zh
"""内容：以独立名义Go2动力学实现PACE式关节扰动观测及受限位置目标补偿。"""

from __future__ import annotations

import mujoco
import mujoco_warp as mjwarp
from mujoco_warp._src.forward import fwd_position, fwd_velocity
import numpy as np
import torch
import warp as wp

from src.assets.robots.go2.go2_reference import get_spec
from ..mdp.state_spec import JOINT_NAMES


class PaceObserver:
    """原方程中的固定正对角M0与名义h0；仿真接触约束力仅在观测器前端使用。"""

    def __init__(self, adapter):
        self.device = adapter.device
        self.ids = adapter.task.dof_ids
        self.joint_ids = adapter.task.joint_ids
        self.bandwidth = adapter.cfg.experiment.pace_observer_bandwidth
        self.dt = adapter.cfg.sim.timestep
        model = get_spec().compile()
        host = mujoco.MjData(model)
        for name in JOINT_NAMES:
            host.qpos[model.joint(name).qposadr[0]] = adapter.cfg.init_state.default_joint[name]
        host.qpos[2] = 0.4
        mujoco.mj_forward(model, host)
        mass = np.zeros((model.nv, model.nv), dtype=np.float64)
        mujoco.mj_fullM(model, host, mass)
        self.inertia = torch.tensor(np.diag(mass)[self.ids.cpu().numpy()].copy(),
                                    dtype=torch.float32, device=self.device)
        with wp.ScopedDevice(str(self.device)):
            self.model = mjwarp.put_model(model)
            self.data = mjwarp.put_data(model, host, nworld=adapter.num_envs, nconmax=8, nccdmax=8, njmax=64)
        self.qpos = wp.to_torch(self.data.qpos)
        self.qvel = wp.to_torch(self.data.qvel)
        self.bias = wp.to_torch(self.data.qfrc_bias)
        self.eta = torch.zeros(adapter.num_envs, 12, device=self.device)
        self.disturbance = torch.zeros_like(self.eta)
        self.command_torque = torch.zeros_like(self.eta)

    @torch.no_grad()
    def reset(self, ids, velocity):
        self.disturbance[ids] = 0
        self.command_torque[ids] = 0
        self.eta[ids] = -self.bandwidth * self.inertia * velocity

    @torch.no_grad()
    def update(self, raw):
        """以本分支已完成区间的端点读数推进，避免未来力矩或真实参数输入。"""
        data = raw.sim.data
        self.qpos.copy_(data.qpos)
        self.qvel.copy_(data.qvel)
        with wp.ScopedDevice(str(self.device)):
            fwd_position(self.model, self.data, factorize=False)
            fwd_velocity(self.model, self.data)
        velocity = data.qvel[:, self.ids]
        rho = self.bandwidth * self.inertia * velocity
        residual = (self.bias[:, self.ids] - data.qfrc_constraint[:, self.ids]
                    - self.command_torque - rho)
        # 常值区间的精确一阶积分，避免Euler带宽稳定性依赖。
        decay = np.exp(-self.bandwidth * self.dt)
        self.eta.mul_(decay).add_(residual, alpha=1 - decay)
        self.disturbance.copy_(self.eta + rho)
