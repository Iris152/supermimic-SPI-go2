# Copyright (c) 2026-2027 zh
"""分离 Actor 扰动输入和低层补偿，保留传感器响应模型的原始帧。"""

import torch

from src.round2.control import Go2DeploymentObservation, Policy, executed, frame, push


class ActorPolicy(Policy):
    """第一位控制策略直接观测，第二位须与仿真器的低层补偿开关一致。"""

    def __init__(self, actor, augment=True, compensate=True, selector=None):
        super().__init__(actor, selector)
        self.augment = augment
        self.compensate = compensate

    @torch.no_grad()
    def propose(self, observation: Go2DeploymentObservation):
        x, cmd = observation.instruments, observation.command
        if self.t == 0:
            self.previous = self.delta = x.new_zeros(len(x), 12)
            self.current = torch.zeros_like(x)
            self.current[:, 5] = -1.
            self.current[:, 6:18] = x.new_tensor([.1,.9,-1.8,-.1,.9,-1.8]*2)
            self.command = torch.zeros_like(cmd)
        # 无效包不能污染策略历史。锁存最近完整帧，并在当前帧标明无可信接触。
        valid = (x.isfinite().all(-1) & cmd.isfinite().all(-1))[:, None]
        x = torch.where(valid, x, self.current)
        x[:, 56:59] = torch.where(valid, x[:, 56:59], x.new_tensor([0., 1., 0.]))
        cmd = torch.where(valid, cmd, self.command)
        self.command = cmd
        f = frame(x, cmd, self.previous, self.t)
        if not self.augment:
            f[:, 47:59] = 0
        self.history = push(self.history, f, self.t, 5)
        self.base = self.actor(self.history[:, :, :self.actor.observation_dim])
        # 扰动遮蔽只作用于五帧 Actor，不改动下一阶段可读取的传感器。
        wf = torch.cat((x, cmd, f[:, 45:47], self.previous, self.delta, self.base), 1)
        self.h = push(self.h, wf, self.t, 8)
        self.current = x
        return self.base

    @torch.no_grad()
    def commit(self, delta):
        self.delta = delta.detach()
        action = self.base + self.delta
        # 策略边界下发的目标，下一次低层反馈到达之前不预写后续子步。
        self.previous = executed(self.current, action) if self.compensate else action
        self.t += 1
        return action
