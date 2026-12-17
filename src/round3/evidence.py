# Copyright (c) 2026-2027 zh
"""由已执行命令和带误差反馈估计饱和上限与支撑载荷，部署中不接收物理对象。"""
import torch


class Evidence:
    """每拍含四个 5ms 采样。以有限记忆估计饱和区间，传感证据不足时撤回先验。"""

    def __init__(self, batch, device, window=20):
        self.limit = torch.tensor([23.7, 23.7, 45.43]*4, device=device)
        self.ring = torch.zeros(batch, window, 4, 28, device=device)
        self.window = window
        self.offset = 0
        self.clear = torch.ones(batch, dtype=torch.bool, device=device)
        self.valid = torch.zeros(batch, window, dtype=torch.bool, device=device)

    @torch.no_grad()
    def observe(self, sample):
        self.clear = sample.isfinite().all((1, 2))
        self.valid[:, self.offset] = self.clear
        self.ring[:, self.offset] = torch.where(self.clear[:, None, None], sample, 0.)
        self.offset = (self.offset + 1) % self.window

    @torch.no_grad()
    def estimate(self):
        # 过驱动样本的电机读数给出饱和上限；实际更高的测量迅速撤回过期上限。
        packet = self.ring.flatten(1, 2)
        demand, motor, vertical = packet.split([12, 12, 4], -1)
        force = motor.abs()
        over = (demand.abs() - force > 1.15) & (motor*demand > 0)
        count = over.sum(1)
        cap = (force*over).sum(1)/count.clamp_min(1)
        # 不能用突变前的大力矩否定新上限，冲突核验只看最后一拍。
        recent = self.ring[:, self.offset-1, :, 12:24].abs().amax(1)
        valid = (count >= 3) & (cap > 2) & (recent < cap + 1.25)
        confidence = (count / 6).clamp(max=1.) * valid
        loss = (1 - cap/self.limit).clamp(0., .92) * confidence
        duration = self.valid.sum(1, keepdim=True)
        # 低频法向冲量，含步态和惯性混杂，不等同真实载荷或固定质心。
        support = vertical.sum(1)/(4*duration.clamp_min(1))
        load = (support.sum(-1, keepdim=True)-150.)/100.
        offset = (support-support.mean(-1, keepdim=True))/40.
        z = torch.cat((loss, torch.cat((load, offset), -1).clamp(-2, 2)*(duration/15.).clamp(max=1.)), -1)
        return z, count, confidence
