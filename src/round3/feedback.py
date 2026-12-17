# Copyright (c) 2026-2027 zh
"""简单速度反馈。通过冻结策略的指令通道计算可实现的动作偏差。"""
import torch
from src.round2.control import push


class Feedback:
    def __init__(self, policy, gain):
        self.policy, self.gain = policy, gain
        self.index = 0
        self.memory = None

    @torch.no_grad()
    def step(self, history):
        x = history[:, -1]
        speed = torch.cat((x[:, 54:56], -(x[:, :3]*x[:, 3:6]).sum(-1, keepdim=True)), 1)
        error = x[:, 62:65]-speed
        if self.index == 0:
            self.integral = torch.zeros_like(error)
        trusted = (x[:, 56]!=0.) | (x[:, 57]!=1.) | (x[:, 58]!=0.)
        error = torch.where(trusted[:, None], error, 0.)
        self.integral = (.97*self.integral+.02*error).clamp(-.08, .08)
        v = (self.gain*(error+2*self.integral)).clamp(-.18, .18)
        self.memory = push(self.memory, v, self.index, 5)
        actor_input = self.policy.history.clone()
        actor_input[:, :, 42:45] += self.memory
        u = self.policy.actor(actor_input)-self.policy.base
        r = .084*(.6+.4*(x[:, 56]*(1-.6*x[:, 57])).clamp(0, 1))
        u *= (r/u.abs().amax(-1).clamp_min(1.e-7)).clamp(max=1.)[:, None]
        valid = (x[:, 56]>.10) & (x[:, 57]<.65) & (x[:, 58]>.10) & (x[:, 5]<-.9)
        valid &= (x[:, :3].norm(dim=1)<4.) & (self.index>=8)
        self.index += 1
        return torch.where(valid[:, None], u, 0.), dict(radius=r)
