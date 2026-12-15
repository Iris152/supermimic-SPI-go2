# Copyright (c) 2026-2027 zh
"""
内容：
    原生 MuJoCo 到首轮结构世界模型的特权桥，仅用于离线标注与仿真教师对照。
    传感器控制器不导入本模块，不使用教师状态、参数或动作。
"""

from pathlib import Path

import mujoco
import numpy as np
import torch

from agents.supermimic.interfaces import TaskState
from src.assets.robots.go2.go2_reference import GO2_XML
from src.tasks.locomotion.go2_supermimic.mdp.reference_rotations import mv3, quat_to_mat
from src.tasks.locomotion.go2_supermimic.mdp.reference_state import CONTEXT_COM, yaw_rotate_inverse
from src.tasks.locomotion.go2_supermimic.mdp.reference_task import Go2ReferenceTaskModel
from src.tasks.locomotion.go2_supermimic.mdp.state_spec import (
    COMMAND_OVERRIDE, COMMAND_TIMER, CONTACT, CONTEXT_DIM, CONTEXT_DYNAMICS,
    CONTEXT_FRICTION, ELAPSED_TIME, JOINT_NAMES, PACE_DISTURBANCE, PREVIOUS_ACTION,
    PREVIOUS_PREVIOUS_ACTION,
)
from src.tasks.locomotion.go2_supermimic.rl.checkpoints import load_playback_source
from src.tasks.locomotion.go2_supermimic.rl.deployment import checkpoint_actor
from src.tasks.locomotion.go2_supermimic.rl.pace_controller import DifferentiableActionSelector
from src.tasks.locomotion.go2_supermimic.rl.world_model import Go2WorldModel


CHECKPOINT = (Path(__file__).resolve().parents[2] / "logs/pace_flat_round1_v2/pace_go2_flat"
              / "2026-12-10_11-42-12_460746_seed42_cmd_torque_v2/model_10000.pt")


class _Plane:
    @staticmethod
    def height_unchecked(xy):
        return torch.zeros_like(xy[..., 0])


class Teacher:
    """六步可微预测；用真实速度、足力及负载条件建立有特权参考。"""

    def __init__(self, device="cuda:0"):
        self.device = torch.device(device)
        source = load_playback_source(CHECKPOINT)
        nominal = mujoco.MjModel.from_xml_path(str(GO2_XML))
        neutral = [source.cfg.init_state.default_joint[name] for name in JOINT_NAMES]
        limits = np.stack([nominal.jnt_range[nominal.joint(name).id] for name in JOINT_NAMES])
        self.task = Go2ReferenceTaskModel(source.cfg, neutral, limits, _Plane(), self.device)
        self.base_mass = float(nominal.body("base").mass[0])
        self.base_com = torch.tensor(nominal.body("base").ipos, dtype=torch.float32, device=self.device)
        actor, _ = checkpoint_actor(source.checkpoint)
        world = Go2WorldModel(self.task, source.cfg.algo.wm_hidden)
        world.load_state_dict(source.checkpoint["world_model"], strict=True)
        self.selector = DifferentiableActionSelector(
            self.task, actor.to(self.device), world.to(self.device).eval().requires_grad_(False),
            horizon=6, correction_limit=0.10,
        )
        self.batch = -1

    def _state(self, physical, history, params, clock):
        rotation = quat_to_mat(physical[:, 3:7])
        generalized = (physical[:, :3], rotation, physical[:, 19:22],
                       mv3(rotation, physical[:, 22:25]), physical[:, 7:19], physical[:, 25:37])
        yaw = torch.atan2(rotation[:, 1, 0], rotation[:, 0, 0])
        force = physical[:, 61:73]
        contacts = (force.reshape(-1, 4, 3).norm(dim=-1) > 0).to(physical.dtype)
        # 原始状态未记录小腿碰撞历史；该通道置零，角动量按旧网络约定转至航向系。
        auxiliary = torch.cat((physical[:, 37:49], contacts, force, physical[:, 49:61],
                               physical.new_zeros(len(physical), 1),
                               yaw_rotate_inverse(physical[:, 73:76], yaw)), -1)
        frame = self.task.physical_state(generalized, auxiliary)
        memory = physical.new_zeros(len(physical), self.task.memory_dim)
        memory[:, PREVIOUS_ACTION] = history[:, -1, 30:42]
        memory[:, PREVIOUS_PREVIOUS_ACTION] = history[:, -2, 30:42]
        memory[:, PACE_DISTURBANCE] = 10 * history[:, -1, 47:59]
        memory[:, ELAPSED_TIME] = clock
        memory[:, COMMAND_OVERRIDE] = 1
        memory[:, COMMAND_TIMER] = 1
        memory[:, CONTACT] = contacts
        context = physical.new_zeros(len(physical), CONTEXT_DIM)
        context[:, CONTEXT_FRICTION] = params[:, 4]
        # 以合成基座近似焊接货物。额外限力不是 PD 增益，不填入旧增益槽。
        mass = params[:, :1]
        position = torch.cat((params[:, 1:3], torch.full_like(mass, 0.1)), -1)
        context[:, CONTEXT_COM] = (position - self.base_com) * (mass / (mass + self.base_mass))
        context[:, CONTEXT_DYNAMICS.start] = mass[:, 0] / 1.5
        return TaskState(frame, memory, history[:, -1, 42:45], context)

    @torch.enable_grad()
    def _correct(self, physical, history, params, clock):
        """沿原教师的梯度提议；四档候选共享一次批量非线性复算。"""
        state = self._state(physical, history, params, clock)
        variable = physical.new_zeros((len(physical), 12), requires_grad=True)
        cost = self.selector._cost(state, history, variable)
        gradient, = torch.autograd.grad(cost.sum(), variable)
        with torch.no_grad():
            one = -self.selector.correction_limit * gradient / gradient.abs().amax(-1, keepdim=True).clamp_min(1e-8)
            candidates = torch.stack((one, one * 0.5, one * 0.25, torch.zeros_like(one)), 1)
            branches = state.map(lambda x: x.repeat_interleave(4, 0))
            values = self.selector._cost(branches, history.repeat_interleave(4, 0), candidates.flatten(0, 1))
            choice = values.reshape(-1, 4).argmin(1)
            return candidates.gather(1, choice[:, None, None].expand(-1, 1, 12)).squeeze(1)

    def _capture(self, inputs):
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        self.inputs = inputs
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._correct(*self.inputs)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.result = self._correct(*self.inputs)
        self.batch = len(inputs[0])

    @torch.inference_mode(False)
    def select(self, physical, history, params, step):
        """输入 [B,80]、[B,5,59]、[B,5] 及策略时钟，返回当前归一化关节修正。"""
        inputs = [torch.as_tensor(value, dtype=torch.float32, device=self.device) for value in
                  (physical, history, params, np.float32(step) * self.task.dt)]
        if self.device.type == "cpu":
            return self._correct(*inputs).numpy()
        if len(physical) != self.batch:
            self._capture(inputs)
        else:
            for source, target in zip(inputs, self.inputs, strict=True):
                target.copy_(source)
        self.graph.replay()
        return self.result.cpu().numpy()
