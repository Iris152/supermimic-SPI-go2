# Copyright (c) 2026-2027 zh
"""多种子联合训练、分离选模与校准。
用法：PYTHONPATH=. .venv/bin/python scripts/train_response2.py --data logs/round2/data --out logs/round2/models
"""

import argparse
import csv
import json
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from agents.supermimic.response2 import Response, feedback


def rows(raw, teacher):
    """对照移除教师动作及其物理分支，标称和随机干预保持不变。"""
    h, u, y = raw["h"], raw["u"], raw["y"]
    observed = feedback(raw["obs"].flatten(0, 1)).reshape(*u.shape[:2], 15)
    if teacher:
        return h, u, y, observed, raw["teacher"]
    return (h, *[torch.cat((v[:, :1], v[:, 3:]), 1) for v in (u, y, observed)],
            torch.zeros_like(raw["teacher"]))


def subset(data, index):
    return tuple(x[index] for x in data)


def centered(v):
    return v[:, 1:] - v[:, :1]


@torch.no_grad()
def normalize(model, data):
    h, u, y, observed, _ = data
    y0 = y[:, 0] - model.goal(h)[:, None]
    obs0 = observed[:, 0] - F.pad(h[:, -1, 62:65], (0, 12))
    # 峰值在摔倒等稀有工况下会支配方差，按分位数估计稳健尺度，不删除样本。
    for tensor, mu, sigma in ((h.flatten(0, 1), model.center, model.scale),
                              (y0, model.offset, model.spread), (obs0, model.sensor_mean, model.sensor_std)):
        mu.copy_(tensor.median(0).values)
        scale = torch.quantile((tensor - mu).abs(), .80, dim=0) / 1.28
        sigma.copy_(scale.clamp_min(.005))
    norm = u[:, 1:].norm(dim=-1).clamp_min(.01)
    for values, scale in ((y, model.sensitivity), (observed, model.sensor_slope)):
        d = centered(values).abs().flatten(2) / norm[..., None]
        scale.copy_((torch.quantile(d.flatten(0, 1), .85, dim=0) / 1.44).reshape_as(scale).clamp_min(.001))


def huber(v):
    return F.smooth_l1_loss(v, torch.zeros_like(v), reduction="none")


def grouped(v):
    return .45 * v[..., :2].mean() + .22 * v[..., 2].mean() + .10 * v[..., 3:5].mean() + .23 * v[..., 5:].mean()


def relative_cost(model, y, h, u):
    return -centered(model.cost(y, model.goal(h), u, h[:, -1, 79:91]))


def objective(model, data, distill):
    h, u, y, observed, teacher = data
    parts = model(h)
    p = model.predict(parts, u)
    s = parts[3][:, None] + torch.bmm(u, parts[4].transpose(1, 2))
    amp = u[:, 1:].norm(dim=-1).clamp_min(.04)
    absolute = grouped(huber((p - y) / model.spread))
    paired = grouped(huber((centered(p) - centered(y)) / (amp[..., None, None] * model.sensitivity)))
    sensor = huber((s - observed) / model.sensor_std).mean()
    sensor_pair = huber((centered(s) - centered(observed)) / (amp[..., None] * model.sensor_slope)).mean()
    real = relative_cost(model, y, h, u)
    pred = relative_cost(model, p, h, u)
    # 以有物理分叉证据的差值监督候选相对原动作排序，小扰动降低权重。
    importance = (real.abs() / .008).clamp(max=1.)
    ranked = (importance * F.softplus(-real.sign() * pred / (.005 + real.abs()))).mean()
    magnitude = huber((pred - real) / (.006 + real.abs())).mean()
    # 在零动作处，局部世界模型梯度有解析式；教师仅提供方向，未将动作作为输出头。
    mismatch = (parts[0] - model.goal(h)[:, None]) * model.price * model.discount[None, :, None]
    grad = 2 * torch.bmm(mismatch.flatten(1)[:, None], parts[1]).squeeze(1) - .02 * h[:, -1, 79:91]
    align = 1 - F.cosine_similarity(-grad, teacher, dim=-1)
    weight = (real[:, 0] / .008).clamp(0, 1) * (teacher.norm(dim=-1) > .001)
    imitation = (align * weight).mean()
    reg = (parts[1] / model.sensitivity.reshape(1, -1, 1)).square().mean()
    loss = (absolute + .75 * paired + .25 * (sensor + sensor_pair) + .15 * ranked +
            .09 * magnitude + .0002 * reg + .24 * imitation * distill)
    return loss, torch.stack((absolute, paired, sensor, sensor_pair, ranked, magnitude, imitation)).detach()


@torch.no_grad()
def validate(model, data):
    h, u, y, observed, _ = data
    chunks = [model(hh) for hh in h.split(512)]
    parts = tuple(torch.cat(values) for values in zip(*chunks))
    p = model.predict(parts, u)
    pred = relative_cost(model, p, h, u)
    real = relative_cost(model, y, h, u)
    err = p - y
    rmse = err.square().mean((0, 1, 2)).sqrt()
    pnorm = grouped(huber(err / model.spread))
    pdelta = grouped(huber(centered(err) / (u[:, 1:].norm(dim=-1).clamp_min(.04)[..., None, None] * model.sensitivity)))
    corr = ((pred - pred.mean()) * (real - real.mean())).mean() / (
        pred.std(correction=0) * real.std(correction=0)).clamp_min(1e-9)
    sign = (pred.sign() == real.sign()).float().mean()
    chosen = torch.cat((torch.zeros_like(pred[:, :1]), pred), 1).argmax(-1, keepdim=True)
    realized = torch.cat((torch.zeros_like(real[:, :1]), real), 1).gather(1, chosen).mean()
    score = pnorm + .7 * pdelta + .3 * (1 - sign) + .05 * (1 - corr) - realized.clamp(-.05, .05)
    values = dict(world_score=pnorm, student_score=score, linear_rmse=rmse[:2].square().mean().sqrt(),
                  yaw_rmse=rmse[2], torque_rmse=rmse[5:].square().mean().sqrt(), paired=pdelta,
                  gain_pearson=corr, sign_hit=sign, selected_gain=realized,
                  gain_rmse=(real - pred).square().mean().sqrt())
    return {key: float(value) for key, value in values.items()}


@torch.no_grad()
def calibrate(model, data):
    h, u, y, observed, _ = data
    parts = model(h)
    pred = relative_cost(model, model.predict(parts, u), h, u)
    real = relative_cost(model, y, h, u)
    # 对非零候选按振幅归一化的过度乐观量。仅是经验风险刻度，不声称覆盖率保证。
    amp = u[:, 1:].square().mean(-1).sqrt()
    excess = ((pred - real).clamp_min(0) / amp.clamp_min(.005))[amp > 1e-4]
    model.margin.copy_(torch.quantile(excess, .70).clamp_min(.001))
    residual = (parts[3] - observed[:, 0]).abs()
    floor = h.new_tensor([.01, .01, .03] + [.3] * 12)
    model.calibration.copy_(torch.maximum(torch.quantile(residual, .75, dim=0) / 1.15, floor))


class Run:
    def __init__(self, args, seed, teach, training):
        self.name = "distill" if teach else "plain"
        self.seed, self.teach = seed, teach
        self.path = args.out / str(seed) / self.name
        self.path.mkdir(parents=True)
        torch.manual_seed(seed)
        self.gen = torch.Generator(device=args.device).manual_seed(seed + 701)
        self.model = Response().to(args.device)
        normalize(self.model, training)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=.0008, weight_decay=.001, fused=True)
        self.best = {"world": float("inf"), "student": float("inf")}
        self.hist = self.path / "curve.csv"

    def step(self, data, batch):
        self.model.train()
        ids = torch.randint(len(data[0]), (batch,), device=data[0].device, generator=self.gen)
        loss, terms = objective(self.model, subset(data, ids), self.teach)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2)
        self.opt.step()
        return torch.cat((loss.detach()[None], terms))

    def evaluate(self, step, elapsed, losses, val, cal):
        self.model.eval()
        details = validate(self.model, val)
        names = ["loss", "absolute", "difference", "instrument", "instrument_pair", "ranking", "magnitude", "cosine"]
        result = dict(step=step, train_seconds=elapsed, **dict(zip(names, losses.tolist())), **details)
        if not torch.tensor(list(result.values())).isfinite().all():
            raise FloatingPointError(result)
        with self.hist.open("a") as stream:
            writer = csv.DictWriter(stream, result.keys())
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerow(result)
        for kind, best in self.best.items():
            score = result[kind + "_score"]
            if score < best:
                self.best[kind] = score
                calibrate(self.model, cal)
                torch.save(self.model.state_dict(), self.path / (kind + ".pt"))
                meta = dict(**result, margin=float(self.model.margin), calibration=self.model.calibration.tolist())
                (self.path / (kind + ".json")).write_text(json.dumps(meta, indent=2))
        print(self.seed, self.name, step, round(elapsed, 2), details, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seconds", type=float, default=620)
    p.add_argument("--steps", type=int, default=0, help="复现一次已记录的联合训练步数")
    p.add_argument("--interval", type=int, default=200)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--seeds", type=int, nargs="+", default=[31, 41, 51])
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    args.out.mkdir(parents=True, exist_ok=True)
    train, val = [torch.load(args.data / (name + ".pt"), weights_only=True, map_location=args.device)
                  for name in ("train", "val")]
    training = [rows(train, teach) for teach in (False, True)]
    valid = [rows(val, teach) for teach in (False, True)]
    # 上游保证不同轨迹独立。按固定分组切分，校准片段不参与选择。
    group = val["source"][:, 0].long()
    assert not torch.isin(group.unique(), train["source"][:, 0].long().unique()).any()
    unique = group.unique(sorted=True)
    boundary = unique[len(unique) * 2 // 3]
    selection, calibration = group < boundary, group >= boundary
    checked = [subset(v, selection) for v in valid]
    calibration = [subset(v, calibration) for v in valid]
    runs = [Run(args, seed, teach, training[teach]) for seed in args.seeds for teach in (True, False)]
    metadata = dict(vars(args), train_count=len(train["h"]), selection_count=len(checked[0][0]),
                    calibration_source_min=int(boundary), selection_groups=int(group[selection].unique().numel()),
                    calibration_count=len(calibration[0][0]), torch=torch.__version__)
    (args.out / "training.json").write_text(json.dumps(metadata, indent=2, default=str))
    print(metadata, flush=True)
    elapsed = step = 0
    while (step < args.steps if args.steps else elapsed < args.seconds):
        interval = min(args.interval, args.steps - step) if args.steps else args.interval
        start = time.monotonic()
        logs = []
        for _ in range(interval):
            logs.append(torch.stack([r.step(training[r.teach], args.batch) for r in runs]))
        losses = torch.stack(logs).mean(0).cpu()
        elapsed += time.monotonic() - start
        step += interval
        for run, loss in zip(runs, losses):
            run.evaluate(step, elapsed, loss, checked[run.teach], calibration[run.teach])
    print(json.dumps(dict(steps_per_arm=step, train_seconds=elapsed)), flush=True)


if __name__ == "__main__":
    main()
