# Copyright (c) 2026-2027 zh
"""六拍可递推闭环世界模型。状态递推与连续干预共享权重，估计值只来自传感器。"""
import time

import torch
from torch import nn
from torch.nn import functional as F

from src.round3.evidence import Evidence


class World(nn.Module):
    """冻结 Actor 的局部转移。名义隐状态和动作引起的偏离分别迭代，零干预严格保持零偏离。"""
    def __init__(self, variant):
        super().__init__()
        self.with_d = variant != 'blind_d'
        self.history = variant != 'frame'
        self.encoder = nn.Sequential(nn.Linear(824, 256), nn.SiLU(), nn.Linear(256, 192), nn.SiLU())
        self.condition = nn.Linear(30, 192)
        self.init = nn.Linear(192, 128)
        self.transition = nn.Linear(128, 128)
        self.drive = nn.Linear(192, 128)
        self.base = nn.Linear(128, 17)
        self.action = nn.Linear(128, 12*48)
        self.gate = nn.Linear(128, 48)
        self.propagate = nn.Linear(48, 48, bias=False)
        self.read = nn.Linear(48, 17, bias=False)
        self.register_buffer('center', torch.zeros(103))
        self.register_buffer('scale', torch.ones(103))
        self.register_buffer('limit', torch.tensor([23.7, 23.7, 45.43]*4))
        self.register_buffer('gain', torch.tensor([5., 10., 20.]*4))
        self.register_buffer('kp', torch.tensor([20., 20., 40.]*4))
        self.register_buffer('q0', torch.tensor([.1, .9, -1.8, -.1, .9, -1.8]*2))
        self.register_buffer('spread', torch.tensor([.04, .03, .14, .04, .04]+[3., 5., 9.]*4))
        self.register_buffer('delta', torch.tensor([.005, .004, .025, .0016, .0016]+[.17, .32, .6]*4))
        self.register_buffer('discount', .95**torch.arange(6.))
        self.register_buffer('price', torch.cat((torch.tensor([12.5, 12.5, 1.5625, .625, .625]),
                                                 .05/(12*self.limit.square()))))

    @staticmethod
    def inputs(h):
        # 不把含补偿的上一目标与前一名义动作相减来间接恢复扰动。
        a = torch.cat((h[:, :1, 91:], h[:, :-1, 91:]), 1) + h[:, :, 79:91]
        return torch.cat((h[:, :, :67], a, h[:, :, 79:]), -1)

    def encode(self, h):
        x = ((self.inputs(h)-self.center)/self.scale).clamp(-6, 6)
        # 扰动通过实际补偿位置和条件支路影响转移，不在普通编码器重复提供。
        d = x[:, -1, 30:42] * float(self.with_d)
        x = torch.cat((x[:, :, :30], torch.zeros_like(x[:, :, 30:42]), x[:, :, 42:]), -1)
        if not self.history:
            x = x[:, -1:].expand(-1, 8, -1)
        f = h[:, -1]
        dq = f[:, 18:30]
        offset = (-f[:, 30:42]/self.gain).clamp(-.1, .1)*float(self.with_d)
        requested = (self.kp*(self.q0-f[:, 6:18]) + self.gain*(f[:, 91:]+offset)
                     - self.kp*.05*dq)
        return self.encoder(x.flatten(1)), d, requested, f[:, 62:65]

    def dynamics(self, encoded, z):
        code, d, demand, command = encoded
        # 条件项同时改变动作输入矩阵及多拍耦合；各腿只用同一套饱和近似。
        mod = self.condition(torch.cat((d, z, z[:, :12].amax(-1, keepdim=True)), 1))
        code = code*(1. + .4*mod.tanh()) + mod
        s = self.init(code)
        drive = self.drive(code)
        path = []
        for _ in range(6):
            s = .4*s + F.silu(self.transition(s)+drive)
            path.append(s)
        st = torch.stack(path, 1)
        base = self.base(st)*self.spread + F.pad(command, (0, 14))[:, None]
        matrix = self.action(st).reshape(-1, 6, 12, 48)
        gate = 1.4*torch.sigmoid(self.gate(st))
        cap = self.limit*(1-z[:, :12])
        # 预测首子步请求与最后子步负荷，近似同一目标的平均有效斜率。
        request = torch.cat((.6*demand[:, None]+.4*base[:, :1, 5:], base[:, 1:, 5:]), 1)
        slope = torch.sigmoid((cap[:, None]-request.abs())/.85)
        active = (z[:, None, :12]*3).clamp(max=1)
        transfer = 1.-active*(1.-slope)
        return base, matrix, gate, transfer

    def rollout(self, parts, sequence):
        """序列 [批,候选,6,12] 是相对于各分支后续 Actor 的连续命令偏移。"""
        base, matrix, gate, transfer = parts
        u = sequence*transfer[:, None]*20.
        injected = torch.einsum('bkti,btim->bktm', u, matrix)
        r = injected[:, :, 0]
        path = [r]
        for j in range(1, 6):
            r = self.propagate(r)*gate[:, None, j]+injected[:, :, j]
            r = r + .15*r*torch.tanh(r)
            path.append(r)
        output = self.read(torch.stack(path, 2))*self.delta
        return base[:, None]+output

    def single(self, parts, u):
        return self.rollout(parts, F.pad(u.unsqueeze(-2), (0, 0, 0, 5)))

    def cost(self, y, command, u, last):
        e = y-F.pad(command, (0, 14))[:, None, None]
        return (((e.square()*self.price).sum(-1)*self.discount).sum(-1) + .32*u.square().mean(-1)
                + .12*(u-last[:, None]).square().mean(-1))


class Controller:
    """在线更新证据，固定模型权重。所有因果对照共用完全相同的安全边界和候选预算。"""
    def __init__(self, path, batch, device, mode, radius=.084, weight=1., window=20):
        state = torch.load(path, map_location='cpu', weights_only=True)
        self.model = World(state['variant'])
        self.model.load_state_dict(state['weights'])
        self.model.to(device).eval().requires_grad_(False)
        self.device = torch.device(device)
        self.evidence = Evidence(batch, device, window)
        self.mode = mode
        self.weight = weight
        self.radius = radius
        self.steps = 0
        self.scales = torch.tensor([1., .5, .25], device=device)
        self.timing = False
        self.ms = {}

    def observe(self, packet):
        self.evidence.observe(packet)

    def predict(self, u):
        return self.model.single(self.parts, u)

    def clock(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    def gradient(self, parts, goal, last):
        with torch.enable_grad():
            u = torch.zeros_like(last, requires_grad=True)
            y = self.model.single(parts, u[:, None])
            cost = self.model.cost(y, goal, u[:, None], last)
            xy = ((y[..., :2]-goal[:, None, None, :2]).square().sum(-1)*self.model.discount).sum(-1)
            grad = torch.autograd.grad(cost.sum(), u, retain_graph=True)[0]
            planar = grad + 50*torch.autograd.grad(xy.sum(), u)[0]
        return torch.stack((grad, planar), 1)

    @torch.no_grad()
    def step(self, history):
        if self.timing:
            start = self.clock()
        valid = history.isfinite().all((1, 2)) & self.evidence.clear
        h = torch.where(valid[:, None, None], history, 0.)
        z, count, confidence = self.evidence.estimate()
        f = h[:, -1]
        goal, last = f[:, 62:65], f[:, 79:91]
        if self.timing:
            identified = self.clock()
        enc = self.model.encode(h)
        fixed = self.model.dynamics(enc, torch.zeros_like(z))
        actual = z*self.weight
        if self.mode == 'motor':
            actual[:, 12:] = 0
        if self.mode == 'load':
            actual[:, :12] = 0
        adapted = self.model.dynamics(enc, actual)
        nominal = fixed[0] if self.mode in ('fixed', 'response') else adapted[0]
        response = fixed[1:] if self.mode in ('fixed', 'bias') else adapted[1:]
        self.parts = (nominal, *response)
        direction_parts = (nominal, *fixed[1:]) if self.mode == 'old_grad' else self.parts
        if self.timing:
            forecast = self.clock()
        grads = self.gradient(direction_parts, goal, last)
        if self.timing:
            bptt = self.clock()
        rel, slip, support = f[:, 56:59].unbind(-1)
        trust = (rel*(1-.6*slip)).clamp(0., 1.)
        radius = self.radius*(.6+.4*trust)
        directions = -grads/grads.abs().amax(-1, keepdim=True).clamp_min(1.e-7)
        choices = radius[:, None, None, None]*directions[:, :, None]*self.scales[None, None, :, None]
        choices = torch.cat((torch.zeros_like(last[:, None]), choices.flatten(1, 2)), 1)
        y = self.predict(choices)
        costs = self.model.cost(y, goal, choices, last)
        gains = costs[:, :1]-costs
        # 固定风险扣分只由幅度和共同传感条件决定，不依赖各方案对自身参数的估计方差。
        score = gains - (.004+.03*(1.-trust[:, None]))*choices.square().mean(-1).sqrt()
        idx = score[:, 1:].argmax(-1)+1
        row = torch.arange(len(f), device=h.device)
        best = score[row, idx]
        reason = torch.zeros_like(idx)
        reason[best <= 1.e-6] = 1
        if self.steps < 8:
            reason[:] = 2
        good = grads.isfinite().all((1, 2)) & costs.isfinite().all(1)
        reason[~good | ~self.evidence.clear] = 3
        reason[(slip >= .65) | (support <= .1) | (rel <= .1)] = 5
        reason[(f[:, 5] >= -.90) | (f[:, :3].norm(dim=-1) >= 4.) | ~valid] = 6
        idx = torch.where(reason == 0, idx, 0)
        du = choices[row, idx]
        selected = y[row, idx]
        speed = (y[..., :2]-goal[:, None, None, :2]).square().mean((-1, -2)).sqrt()
        stats = dict(reason=reason, z=z, count=count, confidence=confidence, radius=radius, grad=grads[:, 0],
                     gain=gains[row, idx], best_gain=gains[:, 1:].amax(1), pred1=selected[:, 0],
                     pred6=selected[:, -1, :3], linear_gain=speed[:, 0]-speed[row, idx])
        self.steps += 1
        if self.timing:
            end = self.clock()
            self.ms = {key: (b-a)*1000 for key, a, b in (
                ('identify', start, identified), ('model', identified, forecast), ('autograd', forecast, bptt),
                ('candidates', bptt, end), ('total', start, end))}
        return du, stats
