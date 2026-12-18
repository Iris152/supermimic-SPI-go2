# Copyright (c) 2026-2027 zh
"""在零航向规范下用延迟传感帧和名义几何重建原网络输入。不接收仿真状态。"""
import torch
from torch import nn

from src.tasks.locomotion.go2_supermimic.mdp.reference_kinematics import Go2Kinematics


class SensorPort(nn.Module):
    def __init__(self):
        super().__init__()
        self.fk = Go2Kinematics()
        self.register_buffer('q0',torch.tensor([.1,.9,-1.8,-.1,.9,-1.8]*2))
        self.register_buffer('gain',torch.tensor([5.,10.,20.]*4))
        self.register_buffer('nominal',torch.zeros(77))
        self.nominal[0] = 1.

    @torch.no_grad()
    def forward(self, h, vertical):
        # 批量重建最后四个控制边界。前一目标只引用实际已发动作。
        f, prev = h[:, -4:], h[:, -5:-1]
        g, gyro = f[..., 3:6], f[..., :3]
        gx, gy, gz = g.unbind(-1)
        cp = torch.sqrt(gy.square()+gz.square()).clamp_min(.1)
        R = torch.stack((cp,-gx*gy/cp,-gx*gz/cp,0.*gx,-gz/cp,gy/cp,-gx,-gy,-gz),-1).unflatten(-1,(3,3))
        dq = f[..., 18:30]
        q = f[..., 6:18]+.005*dq
        w = (R @ gyro.unsqueeze(-1)).squeeze(-1)
        zero = torch.zeros_like(g)
        limbs, relative = self.fk(zero, R, zero, w, q, dq)
        normal = vertical[:, -4:]
        support = (normal/18).clamp(0,1)
        weight = support/support.sum(-1,keepdim=True).clamp_min(1.)
        height = (.021-limbs[..., -4:,2].amin(-1,keepdim=True)).clamp(.21,.36)
        xy = f[...,54:56]
        vz = -(relative[...,2]*weight).sum(-1,keepdim=True).clamp(-.25,.25)
        local_z = (vz-(R[...,2,:2]*xy).sum(-1,keepdim=True))/(-gz[...,None]).clamp_min(.4)
        vel = (R @ torch.cat((xy,local_z),-1).unsqueeze(-1)).squeeze(-1)
        foot = relative[...,:2]+vel[...,None,:2]
        force = torch.stack((normal*0.,normal*0.,-normal),-1).flatten(-2)
        ddq = (dq-prev[...,18:30])*50.
        # 无法可靠观测的腿部碰撞、角动量、偏置和当前参数以固定名义量代替。
        return torch.cat((height,g,vel,gyro,q-self.q0,dq,limbs.flatten(-2),ddq,foot.flatten(-2),
                          support,force,f[...,42:54],torch.zeros_like(normal),f[...,91:]+(-f[...,30:42]/self.gain).clamp(-.1,.1),
                          f[...,67:79], self.nominal.expand(*f.shape[:-1],-1),height.expand(*height.shape[:-1],77),
                          f[...,30:42]),-1)


def observation(f):
    """下一传感帧的可观测部分，共 29 维。"""
    return torch.cat((f[...,54:56],f[..., :3],f[...,18:30],f[...,42:54]),-1)
