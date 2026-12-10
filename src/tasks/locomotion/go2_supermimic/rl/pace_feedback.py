# Copyright (c) 2026-2027 zh
"""内容：由虚拟IMU、编码器和支撑足约束估计Go2平地机身速度。"""

from __future__ import annotations

from math import exp

import torch

from ..mdp.reference_rotations import mv3, quat_to_mat
from ..mdp.state_spec import FOOT_NAMES


class PaceFeedback:
    """在仿真策略边界使用已到达的本体读数更新速度。

    姿态为理想IMU姿态，平面法向载荷来自虚拟足力。世界系积分的状态是
    IMU安装点速度，使用陀螺仪和安装偏置运输至机身参考点，避免差分角加速度。
    """

    def __init__(self, adapter):
        self.adapter = adapter
        self.task = adapter.task
        self.encoders = adapter.robot.data
        self.joint_indices = adapter.task.joint_ids
        sim = adapter.raw_env.sim
        self.sensor_data = sim.data.sensordata
        model = sim.mj_model
        accelerometer = model.sensor("robot/imu_lin_acc")
        gyroscope = model.sensor("robot/imu_ang_vel")
        self.acceleration_slice = slice(int(accelerometer.adr[0]), int(accelerometer.adr[0] + accelerometer.dim[0]))
        self.gyroscope_slice = slice(int(gyroscope.adr[0]), int(gyroscope.adr[0] + gyroscope.dim[0]))
        imu = model.site("robot/imu")
        self.imu_position = self.sensor_data.new_tensor(imu.pos.copy())
        self.imu_rotation = quat_to_mat(self.sensor_data.new_tensor(imu.quat.copy()))
        self.gravity = self.sensor_data.new_tensor(model.opt.gravity.copy())
        self.contacts = adapter.raw_env.scene["feet_ground_contact"]
        names = self.contacts.primary_names
        self.contact_indices = [names.index(f"{leg}_foot_collision") for leg in FOOT_NAMES]
        radius = self.sensor_data.new_tensor([model.geom(f"robot/{leg}_foot_collision").size[0] for leg in FOOT_NAMES])
        self.contact_offset = -radius[None, :, None] * self.sensor_data.new_tensor((0.0, 0.0, 1.0))
        self.velocity_xy = self.sensor_data.new_zeros((adapter.num_envs, 2))
        self.reliability = self.sensor_data.new_zeros((adapter.num_envs, 1))
        self.specific_force = self.sensor_data.new_zeros((adapter.num_envs, 3))
        self._imu_velocity = torch.zeros_like(self.specific_force)
        self._previous_acceleration = torch.zeros_like(self.specific_force)
        self._zero_base = torch.zeros_like(self.specific_force)
        self.dt = adapter.step_dt
        self.contact_gain = 1 - exp(-self.dt / 0.025)

    def _inertial_readings(self, rotation):
        """读IMU安装坐标系的比力和角速度，返回重力补偿及安装杆臂速度。"""
        force = mv3(self.imu_rotation, self.sensor_data[:, self.acceleration_slice])
        gyro = mv3(self.imu_rotation, self.sensor_data[:, self.gyroscope_slice])
        acceleration_world = mv3(rotation, force) + self.gravity
        lever_velocity_world = mv3(rotation, torch.cross(gyro, self.imu_position.expand_as(gyro), dim=-1))
        return force, gyro, acceleration_world, lever_velocity_world

    @torch.no_grad()
    def reset(self):
        """同步重置后以机身参考点静止作为积分初值。"""
        rotation = quat_to_mat(self.adapter.get_state().physical[:, self.task.root_quat])
        force, _, acceleration, lever_velocity = self._inertial_readings(rotation)
        self._imu_velocity.copy_(lever_velocity)
        self._previous_acceleration.copy_(acceleration)
        self.specific_force.copy_(force)
        self.velocity_xy.zero_()
        self.reliability.zero_()

    @torch.no_grad()
    def update(self, next_state):
        """在一个已完成的20 ms周期后，用接触点零速度约束校正IMU传播。"""
        physical = next_state.physical
        rotation = quat_to_mat(physical[:, self.task.root_quat])
        force, gyro, acceleration, lever_velocity = self._inertial_readings(rotation)
        propagation = self._imu_velocity + 0.5 * self.dt * (self._previous_acceleration + acceleration)
        joints = self.encoders.joint_pos_biased[:, self.joint_indices]
        rates = self.encoders.joint_vel[:, self.joint_indices]
        _, relative_foot_velocity = self.task.kinematics(
            self._zero_base, rotation, self._zero_base, mv3(rotation, gyro), joints, rates)

        # 球足site在球心，纯滚动时应约束球面接触点；平地偏移为世界系-r·ez。
        leg_rates = rates.reshape(-1, 4, 3)
        hip_angle = joints.reshape(-1, 4, 3)[..., 0]
        pitch_rate = leg_rates[..., 1] + leg_rates[..., 2]
        joint_omega = torch.stack((leg_rates[..., 0], pitch_rate * hip_angle.cos(), pitch_rate * hip_angle.sin()), -1)
        foot_omega = mv3(rotation[:, None], gyro[:, None] + joint_omega)
        contact_velocity = relative_foot_velocity + torch.cross(foot_omega, self.contact_offset, dim=-1)
        candidates = lever_velocity[:, None] - contact_velocity

        contacts = self.contacts.data
        normal_force = contacts.force[:, self.contact_indices, 2].abs()
        supporting = contacts.found[:, self.contact_indices] > 0
        load = ((normal_force - 5.0) / 15.0).clamp(0, 1) * supporting
        # 共识误差与惯导新息增大时降低接触增益，避免让摆腿和滑动足硬约束积分状态。
        innovation = candidates[..., :2] - propagation[:, None, :2]
        weights = load / (1 + innovation.square().sum(-1) / 0.35**2)
        weight_sum = weights.sum(-1, keepdim=True)
        measured = (weights[..., None] * candidates).sum(1) / weight_sum.clamp_min(1e-6)
        spread = (weights * (candidates[..., :2] - measured[:, None, :2]).square().sum(-1)).sum(-1, keepdim=True)
        spread = spread / weight_sum.clamp_min(1e-6)
        reliability = (weight_sum / 2).clamp(max=1) / (1 + spread / 0.20**2)
        estimate = propagation + self.contact_gain * reliability * (measured - propagation)
        velocity_body = mv3(rotation.transpose(-1, -2), estimate - lever_velocity)

        self._imu_velocity.copy_(estimate)
        self._previous_acceleration.copy_(acceleration)
        self.specific_force.copy_(force)
        self.velocity_xy.copy_(velocity_body[:, :2])
        self.reliability.copy_(reliability)

    @torch.no_grad()
    def copy_rows(self, source_rows, target_rows):
        """在物理母快照复制时同步对应分支的全部积分状态及输出。"""
        for values in (self._imu_velocity, self._previous_acceleration, self.specific_force,
                       self.velocity_xy, self.reliability):
            values[target_rows] = values[source_rows]
