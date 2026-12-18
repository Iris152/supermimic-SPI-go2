# Copyright (c) 2026-2027 zh
"""部署证据只统计新到的已完成子步，采用第三轮的支撑代理和过驱动门限。"""
import torch


class Evidence:
    def __init__(self, batch, device, window=20):
        self.t = 0
        self.window = window
        self.packet = torch.zeros(batch, window, 4, 28, device=device)
        self.count = torch.zeros(batch, window, device=device)
        self.limit = torch.tensor([23.7,23.7,45.43]*4, device=device)
        self.vertical = torch.zeros(batch, 8, 4, device=device)

    @torch.no_grad()
    def observe(self, packet, fresh):
        use = fresh & packet.isfinite().all(-1)
        self.clear = use[:, -1] & (use.sum(1) >= 2)
        s = self.t % self.window
        new = torch.where(use[..., None], packet, 0.)
        self.packet[:, s] = new
        self.count[:, s] = use.sum(1)
        self.vertical = torch.cat((self.vertical[:, 1:], new[:, -1:, 24:]), 1)
        self.t += 1

    def estimate(self):
        demand, motor, support = self.packet.flatten(1, 2).split([12, 12, 4], -1)
        over = (demand.abs()-motor.abs() > 1.15) & (demand*motor > 0)
        count = over.sum(1)
        cap = (motor.abs()*over).sum(1)/count.clamp_min(1)
        recent = self.packet[:, (self.t-1)%self.window, :, 12:24].abs().amax(1)
        valid = (count >= 3) & (cap > 2) & (recent < cap+1.25)
        loss = (1.-cap/self.limit).clamp(0.,.92)*(count/6).clamp(max=1.)*valid
        size = self.count.sum(1, keepdim=True)
        normal = support.sum(1)/size.clamp_min(1)
        load = (normal.sum(-1, keepdim=True)-150.)/100.
        moment = (normal-normal.mean(-1, keepdim=True))/40.
        z = torch.cat((loss, torch.cat((load,moment),-1).clamp(-2,2)*(size/60.).clamp(max=1.)), -1)
        return z, count
