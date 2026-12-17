# Copyright (c) 2026-2027 zh
"""训练九个独立世界模型，同种子各组共用母轨迹、批次和证据遮蔽。
用法：PYTHONPATH=. .venv/bin/python scripts/train_response3.py --seconds 630
"""
import argparse
import csv
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from agents.supermimic.response3 import World
from src.round3.protocol import SEEDS

ARMS = ('pace', 'blind_d', 'frame')
BATCH = 256


def dataset(folder, name):
    rows = []
    ids = []
    for file in sorted(folder.glob(name+'_*.pt')):
        d = torch.load(file, map_location='cpu', weights_only=True)
        ids.append(d['source'][:, 0].unique())
        rows.append(tuple(d[k] for k in ('h','z','u','y')))
    ids = torch.cat(ids)
    assert ids.unique().numel() == len(ids)
    return tuple(torch.cat(v).cuda() for v in zip(*rows)), ids


def scaled(error):
    e = F.smooth_l1_loss(error, torch.zeros_like(error), reduction='none')
    return .45*e[..., :2].mean()+.22*e[..., 2].mean()+.10*e[..., 3:5].mean()+.23*e[..., 5:].mean()


def improvements(m, h, y, u):
    # 只有零、前两组首拍冲击及反向样本符合单拍决策协议。
    a = torch.cat((u[:, :3, 0], u[:, 5:7, 0]), 1)
    out = torch.cat((y[:, :3], y[:, 5:7]), 1)
    j = m.cost(out, h[:, -1, 62:65], a, h[:, -1, 79:91])
    return j[:, :1]-j[:, 1:]


def objective(m, data, mask):
    h, z, u, y = data
    p = m.rollout(m.dynamics(m.encode(h), z*mask), u)
    absolute = scaled((p-y)/m.spread)
    error = (p[:, 1:]-p[:, :1])-(y[:, 1:]-y[:, :1])
    delta = scaled(error/m.delta)
    pred, true = improvements(m, h, p, u), improvements(m, h, y, u)
    # 反对称有限步长差分约束沿物理探测方向的代价导数。
    difference = (pred[:, :2]-pred[:, 2:])-(true[:, :2]-true[:, 2:])
    slope = F.smooth_l1_loss(difference/(.01+(true[:, :2]-true[:, 2:]).abs()), torch.zeros_like(difference))
    rank = ((true.abs()/.008).clamp(max=1)*F.softplus(-pred*true.sign()/(.005+true.abs()))).mean()
    loss = 2*absolute + delta + .09*rank + .06*slope
    return loss, torch.stack((loss, absolute, delta, rank, slope)).detach()


@torch.no_grad()
def score(model, val):
    h, z, u, y = val
    p = torch.cat([model.rollout(model.dynamics(model.encode(x), b), a)
                   for x, b, a in zip(h.split(768), z.split(768), u.split(768))])
    abs_err = scaled((p-y)/model.spread)
    paired = scaled(((p[:, 1:]-p[:, :1])-(y[:, 1:]-y[:, :1]))/model.delta)
    truth = improvements(model, h, y, u).flatten()
    pred = improvements(model, h, p, u).flatten()
    r = torch.corrcoef(torch.stack((truth, pred)))[0, 1]
    hit = ((truth*pred)>0).float().mean()
    distance = (p-y).square().mean((0, 1, 2)).sqrt()
    metric = 2*abs_err+paired+.15*(1.-hit)
    return dict(selection=float(metric), val_abs=float(abs_err), val_delta=float(paired), hit=float(hit),
                pearson=float(r), rmse=float(distance[:2].square().mean().sqrt()), yaw=float(distance[2]))


class Fit:
    def __init__(self, seed, arm, center, scale, root):
        self.seed, self.variant = seed, arm
        self.base = root/str(seed)/arm
        self.base.parent.mkdir(exist_ok=True)
        torch.manual_seed(seed)
        self.m = World(arm).cuda()
        self.m.center.copy_(center)
        self.m.scale.copy_(scale)
        self.optimizer = torch.optim.AdamW(self.m.parameters(), lr=.00065, weight_decay=.001,
                                           fused=True, capturable=True)
        self.best = float('inf')

    def step(self, batch, mask):
        self.optimizer.zero_grad(set_to_none=True)
        loss, metrics = objective(self.m, batch, mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.m.parameters(), 2.)
        self.optimizer.step()
        return metrics

    def evaluate(self, val, losses, step, seconds):
        metrics = score(self.m, val)
        row = dict(step=step, seconds=seconds, **dict(zip(('loss','absolute','paired','rank','slope'), losses)),
                   **metrics)
        if not torch.isfinite(torch.tensor(list(row.values()))).all():
            raise FloatingPointError(row)
        with self.base.with_suffix('.csv').open('a') as stream:
            out = csv.DictWriter(stream, row)
            if stream.tell() == 0:
                out.writeheader()
            out.writerow(row)
        if self.best > row['selection']:
            self.best = row['selection']
            torch.save(dict(seed=self.seed, variant=self.variant, step=step, weights=self.m.state_dict()),
                       self.base.with_suffix('.pt'))
            self.base.with_suffix('.json').write_text(json.dumps(row, indent=2))
        print(self.seed, self.variant, row, flush=True)


def train(args):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    torch.cuda.set_per_process_memory_fraction(.55)
    root = args.output
    root.mkdir(parents=True)
    data, ids = dataset(args.data, 'train')
    val, check = dataset(args.data, 'val')
    assert not torch.isin(check, ids).any()
    h = World.inputs(data[0][::4]).flatten(0, 1)
    center = h.median(0).values
    scale = (torch.quantile((h-center).abs(), .80, dim=0)/1.28).clamp_min(.005)
    runs = [[Fit(s, arm, center, scale, root) for arm in ARMS] for s in SEEDS]
    metadata = dict(args=vars(args), seeds=SEEDS, arms=ARMS, torch=str(torch.__version__),
                    train=len(data[0]), validation=len(val[0]), trajectories=len(ids), heldout=len(check),
                    batch=BATCH, active=.65, interval=400, lr=.00065, init_steps=4)
    (root/'config.json').write_text(json.dumps(metadata, default=str, indent=2))
    print(metadata, flush=True)
    indices = torch.empty(len(runs), BATCH, device='cuda', dtype=torch.long)
    masks = torch.empty(len(runs), BATCH, 1, device='cuda')
    generator = torch.Generator(device='cuda').manual_seed(3612)

    def draw():
        indices.random_(len(data[0]), generator=generator)
        masks.bernoulli_(.65, generator=generator)

    def iteration():
        stats = []
        for i, group in enumerate(runs):
            batch = tuple(v.index_select(0, indices[i]) for v in data)
            stats.extend(run.step(batch, masks[i]) for run in group)
        return torch.stack(stats)

    # 先预热优化器，再捕获整组反向与参数更新，抽样在图外执行。
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            draw()
            iteration()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        losses = iteration()
    step, elapsed = 4, 0.
    while (step < args.steps if args.steps else elapsed < args.seconds):
        stride = min(400, args.steps-step) if args.steps else 400
        acc = torch.zeros_like(losses)
        torch.cuda.synchronize()
        start = time.monotonic()
        for _ in range(stride):
            draw()
            graph.replay()
            acc.add_(losses)
        rows = (acc/stride).cpu().tolist()
        elapsed += time.monotonic()-start
        step += stride
        for run, row in zip((a for group in runs for a in group), rows, strict=True):
            run.evaluate(val, row, step, elapsed)
    result = dict(steps=step, seconds=elapsed, peak_bytes=torch.cuda.max_memory_reserved())
    (root/'summary.json').write_text(json.dumps(result, indent=2))
    print(result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seconds', type=float, default=630)
    parser.add_argument('--steps', type=int, default=0)
    parser.add_argument('--output', type=Path, default=Path('logs/round3/world'))
    parser.add_argument('--data', type=Path, default=Path('logs/round3/data'))
    train(parser.parse_args())
