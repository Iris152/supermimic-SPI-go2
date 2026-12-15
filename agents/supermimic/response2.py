# Copyright (c) 2026-2027 zh
"""第二轮历史条件局部轨迹模型和纯传感器闭环。输出顺序为速度、重力投影与有符号力矩。"""

import time

import torch
from torch import nn


class Response(nn.Module):
    """预测冻结 Actor 继续闭环六步时的标称项和局部动作导数，输入在第零步干预。"""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Linear(824, 256), nn.SiLU(), nn.Linear(256, 192), nn.SiLU())
        self.base = nn.Linear(192, 102)
        self.derivative = nn.Linear(192, 102 * 12)
        self.instrument = nn.Linear(192, 15 * 13)
        self.register_buffer("sensor_mean", torch.zeros(15))
        self.register_buffer("sensor_std", torch.ones(15))
        self.register_buffer("sensor_slope", torch.ones(15))
        # 有界二次曲率，局部预测在零修正处严格回到标称轨迹。
        self.curvature = nn.Linear(192, 102)
        self.register_buffer("center", torch.zeros(103))
        self.register_buffer("scale", torch.ones(103))
        self.register_buffer("offset", torch.zeros(6, 17))
        self.register_buffer("spread", torch.ones(6, 17))
        self.register_buffer("sensitivity", torch.ones(6, 17))
        self.register_buffer("limit", torch.tensor([23.7, 23.7, 45.43] * 4))
        self.register_buffer("price", torch.cat((torch.tensor([12.5, 12.5, 1.5625, .625, .625]),
                                                .05 / (12 * self.limit.square()))))
        self.register_buffer("discount", .95 ** torch.arange(6.))
        self.register_buffer("calibration", torch.tensor([.05, .05, .12] + [1.] * 12))
        self.register_buffer("margin", torch.tensor(0.001))

    @staticmethod
    def goal(history):
        return torch.nn.functional.pad(history[:, -1, 62:65], (0, 14))

    def forward(self, history):
        x = ((history - self.center) / self.scale).clamp(-6, 6).flatten(1)
        code = self.features(x)
        base = self.base(code).reshape(-1, 6, 17) * self.spread + self.offset + self.goal(history)[:, None]
        jac = self.derivative(code).reshape(-1, 102, 12) * self.sensitivity.reshape(1, 102, 1)
        bend = .20 * self.curvature(code).tanh().reshape(-1, 102) * self.sensitivity.reshape(1, 102)
        measured = self.instrument(code).reshape(-1, 15, 13)
        sensor_ref = torch.nn.functional.pad(history[:, -1, 62:65], (0, 12))
        sensor_base = measured[..., 0] * self.sensor_std + self.sensor_mean + sensor_ref
        sensor_jac = measured[..., 1:] * self.sensor_slope[None, :, None]
        return base, jac, bend, sensor_base, sensor_jac

    @staticmethod
    def predict(parts, correction):
        base, jac, bend = parts[:3]
        delta = torch.bmm(correction, jac.transpose(1, 2))
        delta = delta + correction.square().mean(-1, keepdim=True) * 10 * bend[:, None]
        return base[:, None] + delta.reshape(*correction.shape[:2], 6, 17)

    def cost(self, trajectory, goal, u, last):
        error = trajectory - goal[:, None, None]
        stage = (error.square() * self.price).sum(-1)
        return ((stage * self.discount).sum(-1) + .32 * u.square().mean(-1)
                + .12 * (u - last[:, None]).square().mean(-1))


def feedback(frame):
    """机身平面速度、绕重力反方向角速度和电机估计，仅消费本周期已到达的帧。"""
    yaw = -(frame[:, :3] * frame[:, 3:6]).sum(-1, keepdim=True)
    return torch.cat((frame[:, 54:56], yaw, frame[:, 42:54]), -1)


class Adaptation:
    """指数遗忘的分块岭回归。偏差取三项跟踪速度，分腿增益由对应电机响应识别。"""

    def __init__(self, batch, device):
        self.info = torch.zeros(batch, 7, device=device)
        self.rhs = torch.zeros_like(self.info)
        self.nominal = torch.zeros(batch, 15, device=device)
        self.slope = torch.zeros(batch, 12, 12, device=device)
        self.speed_slope = torch.zeros(batch, 3, 12, device=device)
        self.error = torch.ones(batch, device=device)
        self.alarm = torch.ones_like(self.error)
        self.ready = torch.zeros(batch, dtype=torch.bool, device=device)
        self.innovation = torch.zeros(batch, 3, device=device)
        self.robust = False
        self.prior = torch.tensor([6., 6., 8.] + [2.] * 4, device=device)

    def update(self, frame, trust, valid, calibration):
        """t−1 保存模型，t 到达后核对实际执行修正和运动响应，不用未来分支。"""
        u = frame[:, 79:91]
        dx = torch.bmm(self.slope, u.unsqueeze(-1)).squeeze(-1)

        residual = feedback(frame) - self.nominal
        residual[:, 3:] -= dx
        residual[:, :3] -= torch.bmm(self.speed_slope, u.unsqueeze(-1)).squeeze(-1)
        standardized = (residual / calibration).clamp(-4, 4)
        # 每腿仅对本腿有实际激励的子块纳入信息，防止串扰引起伪可辨。
        support = (u.reshape(-1, 4, 3).abs().amax(-1) >= .003)
        diagonal = self.slope.reshape(-1, 4, 3, 4, 3).diagonal(dim1=1, dim2=3).movedim(-1, 1)
        local = (diagonal * u.reshape(-1, 4, 1, 3)).sum(-1)
        gain_design = local / calibration[3:].reshape(4, 3) * support[..., None]
        weight = ((self.ready & valid).float() * trust)[:, None]
        self.innovation = weight * standardized[:, :3] * calibration[:3]
        # 异常检测独立于稳健回归；重加权不可掩盖连续大偏差。
        self.alarm.lerp_(standardized.square().mean(-1).sqrt(), weight[:, 0] * .2)
        if self.robust:
            # 力矩残差远超独立校准尺度时，按块增大观测方差，避免误差被误判为腿部效能。
            inflation = (1 + standardized[:, 3:].reshape(-1, 4, 3).square().mean(-1)).sqrt()
            gain_design = gain_design / inflation[..., None]
            standardized[:, 3:] = (standardized[:, 3:].reshape(-1, 4, 3) / inflation[..., None]).flatten(1)
        v_info = torch.ones_like(standardized[:, :3])
        inc = torch.cat((v_info, gain_design.square().sum(-1)), -1)
        rhs = torch.cat((standardized[:, :3], (standardized[:, 3:].reshape(-1, 4, 3) * gain_design).sum(-1)), -1)
        self.info.mul_(.93).add_(weight * inc)
        self.rhs.mul_(.93).add_(weight * rhs)
        err = standardized.square().mean(-1).sqrt()
        self.error.lerp_(err, weight[:, 0] * .20)
        precision = self.info + self.prior
        condition = precision.amax(-1) / precision.amin(-1)
        cov = precision.reciprocal()
        excited = (self.info[:, 3:] >= .025) & (condition[:, None] < 150)
        z = self.rhs * cov
        # 传感速度有系统偏差，限制辨识量对真值监督轨迹的影响。
        z[:, :3] = z[:, :3].clamp(-1, 1) * calibration[:3] * .4
        z[:, 3:] = z[:, 3:].clamp(-.45, .35) * excited
        return z, cov, condition, excited, err

    def seal(self, parts, valid):
        self.nominal = parts[3]
        self.slope = parts[4][:, 3:]
        self.speed_slope = parts[4][:, :3]
        self.ready = valid


class Controller:
    """历史末帧含本次 Actor 名义动作。step 返回加性修正和只写日志，不接受评测状态。"""

    def __init__(self, path, batch, device, mode, probe, *, margin_scale=1., max_delta=.10, bias_scale=1., fast=0., planar=1., robust=False, gain_scale=1., guarded=False):
        if not 0 <= probe <= max_delta <= .10 or margin_scale <= 0:
            raise ValueError("Invalid probe, trust radius or margin")
        self.margin_scale, self.max_delta, self.bias_scale = margin_scale, max_delta, bias_scale
        self.model = Response()
        self.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.model.to(device).eval().requires_grad_(False)
        self.state = Adaptation(batch, device)
        self.state.robust = robust
        self.fast = fast
        self.planar = planar
        self.gain_scale = gain_scale
        self.kernel = torch.tensor([1., .42, .18, .12, .10, .05], device=device)
        self.online = mode != "fixed"
        self.optimize = mode != "identify"
        self.guarded = guarded
        self.slip_window = torch.ones(batch,32,device=device)
        self.started_pair = torch.zeros(batch,dtype=torch.bool,device=device)
        self.probe = probe
        self.index = 0
        self.timing = False
        self.ms = {}
        self.device = torch.device(device)
        self.ratios = torch.tensor([0., 1., .5, .25], device=device)
        # 独立于物理随机数流，相邻两拍反号，任何一次重新检查支撑条件。
        self.directions = (2 * torch.randint(2, (127, 12), generator=torch.Generator().manual_seed(233)) - 1).to(device)

    def _time(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    @torch.no_grad()
    def step(self, history):
        if self.timing:
            begin = self._time()
        good = history.isfinite().all(dim=(1, 2))
        history = torch.where(good[:, None, None], history, 0.)
        frame = history[:, -1]
        rel, slip, load = frame[:, 56:59].unbind(-1)
        valid = good & (rel > .10) & (load > .10) & (slip < .65)
        trust = (rel * (1 - .6 * slip)).clamp(0, 1)
        z, cov, condition, excited, err = self.state.update(frame, trust, valid, self.model.calibration)
        if not self.online:
            z.zero_()
            cov[:] = self.state.prior.reciprocal()
            excited.zero_()
        if self.timing:
            fitted = self._time()
        parts = self.model(history)
        self.state.seal(parts, valid)
        base, jac, bend = parts[:3]
        base = base.clone()
        base[..., :3] += self.bias_scale * z[:, None, :3]
        if self.fast and self.online:
            base[..., :3] += self.fast * self.kernel[None, :, None] * self.state.innovation[:, None]
        adjusted = base, jac * (1 + self.gain_scale * z[:, 3:].repeat_interleave(3, -1))[:, None], bend
        goal, last = self.model.goal(history), frame[:, 79:91]
        if self.timing:
            predicted = self._time()
        if self.optimize:
            with torch.enable_grad():
                x = torch.zeros_like(last, requires_grad=True)
                y = self.model.predict(adjusted, x[:, None])
                objective = self.model.cost(y, goal, x[:, None], last)
                grad = torch.autograd.grad(objective.sum(), x)[0]
        else:
            grad = torch.zeros_like(last)
        if self.timing:
            differentiated = self._time()
        # 校准代价误差依候选幅度及状态风险缩放，避免全局最坏常数掩没小修正。
        uncertainty = cov[:, 3:].mean(-1).sqrt()
        mismatch = self.state.error
        radius = (self.max_delta * (.60 + .40 * trust) / (1 + .42 * (mismatch - .8).clamp_min(0)
                                               + .20 * uncertainty)).clamp(0., self.max_delta)
        direction = -grad / grad.abs().amax(-1, keepdim=True).clamp_min(1e-7)
        choices = radius[:, None, None] * self.ratios[None, :, None] * direction[:, None]
        if self.optimize and self.planar != 1.:
            # 额外生成更重视平移的下降候选，仍按共同的完整代价复算并保留原候选。
            xy = (base[:, :, :2] - goal[:, None, :2]) * self.model.discount[None, :, None]
            block = adjusted[1].reshape(len(base), 6, 17, 12)[:, :, :2]
            planar_grad = grad + (self.planar - 1.) * 25 * (xy[..., None] * block).sum((1, 2))
            second = -planar_grad / planar_grad.abs().amax(-1, keepdim=True).clamp_min(1e-7)
            extra = radius[:, None, None] * self.ratios[None, 1:, None] * second[:, None]
            choices = torch.cat((choices, extra), 1)
        trajectories = self.model.predict(adjusted, choices)
        costs = self.model.cost(trajectories, goal, choices, last)
        gains = costs[:, :1] - costs
        size = choices.square().mean(-1).sqrt()
        tangent = -(choices * grad[:, None]).sum(-1)
        risk = self.margin_scale * self.model.margin * size * (.15 + .22 * mismatch + .20 * uncertainty + .25 * (1 - trust))[:, None]
        score = gains - risk - .06 * (gains - tangent).abs()
        best = score[:, 1:].argmax(-1) + 1
        du = choices.gather(1, best[:, None, None].expand(-1, 1, 12)).squeeze(1)
        margin = score.gather(1, best[:, None]).squeeze(1)
        level = frame[:, 5] < -.90
        stable = level & (frame[:, :3].norm(dim=-1) < 4)
        contact = (slip < .65) & (load > .10) & (rel > .10)
        bounded = (du.abs().amax(-1) <= radius + 1e-6)
        confident = (self.state.alarm < 3.1) & (mismatch < 3.1) & grad.isfinite().all(-1) & costs.isfinite().all(-1)
        # 无激励时固定相应响应参数，仍可用带先验的模型提案。病态或未热身才整体回退。
        reason = torch.zeros_like(best)
        reason[(margin <= 0) | (gains.amax(-1) < 1e-6)] = 1
        reason[(condition > 150) | (self.index < 8)] = 2
        reason[~confident] = 3
        reason[~bounded] = 4
        reason[~contact] = 5
        reason[~stable | ~good] = 6
        if not self.optimize:
            reason[valid & stable] = 7
        du = torch.where((reason == 0)[:, None], du, 0.)
        probe = torch.zeros_like(valid)
        if self.guarded:
            self.slip_window[:,self.index % 32] = torch.where(valid,slip,1.)
        if self.probe and self.index >= 8 and self.index % 16 < 2:
            probe = (valid & stable & confident & (rel > .67) & (load > .75)
                     & (history[:, :, 57].mean(-1) < .03) & (slip < .05) & (frame[:, 5] < -.97) & (condition < 150))
            delta = self.directions[(self.index // 16) % 127] * self.probe * (1 - 2 * (self.index % 2))
            probe &= self.probe <= radius
            if self.guarded:
                # 连续 0.64 s 证据同时约束峰值和均值。第二拍不得在第一拍拒绝后单独执行。
                probe &= (self.slip_window.amax(-1)<.10) & (self.slip_window.mean(-1)<.022)
                if self.index % 2:
                    probe &= self.started_pair
                else:
                    self.started_pair = probe.clone()
            du = torch.where(probe[:, None], delta, du)
            reason[probe] = 8
        self.index += 1
        chosen = self.model.predict(adjusted, du[:, None])
        gain = costs[:, 0] - self.model.cost(chosen, goal, du[:, None], last)[:, 0]
        pair = torch.cat((trajectories[:, :1], chosen), 1)
        linear = (pair[..., :2] - goal[:, None, None, :2]).square().mean((-1, -2)).sqrt()
        stats = dict(z=z, cov=cov, condition=condition, excited=excited, pred1=chosen[:, 0, 0],
                     gain=gain, linear_gain=linear[:, 0] - linear[:, 1], best_gain=gains[:, 1:].amax(-1),
                     reason=reason, grad_norm=grad.norm(dim=-1), residual=err, radius=radius, probe=probe,
                     score=margin, pred6=chosen[:, 0, -1, :3], zero_cost=costs[:, 0], mismatch=mismatch.clone(), alarm=self.state.alarm.clone())
        if self.timing:
            end = self._time()
            self.ms = {key: (t1 - t0) * 1000 for key, t0, t1 in (
                ("identify", begin, fitted), ("model", fitted, predicted), ("autograd", predicted, differentiated),
                ("candidates", differentiated, end), ("total", begin, end))}
        return du, stats
