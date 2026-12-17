# Copyright (c) 2026-2027 zh
"""四组等预算的传感器策略再适配，第一位为观测增强，第二位为低层补偿。
运行 PYTHONPATH=. .venv/bin/python -B scripts/round3_actor_train.py --seconds 620
"""

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch

from src.round2.control import executed, frame, push
from src.round2.protocol import design, load_actor, R1
from src.round3.actor import ActorPolicy, Go2DeploymentObservation
from src.round3.physics import Pool, LOG
from src.round3.protocol import SEEDS, expand

FACTORS = ("00", "01", "10", "11")
CONFIG = dict(train_n=160, val_n=96, horizon=155, levels=[.65, 1., 1.5], lr=2e-5,
              batch=512, clip=1., interval=200, teacher="round1", seeds=SEEDS, factors=FACTORS,
              label="ideal motion + sensor PACE first commanded target", start="round1",
              lower_cap=.1, bandwidth=1., threads=6, selection="held-out target MSE")


def split(seed):
    return [610000 + 10 * seed + i for i in range(4)]


def target(ideal_action, instruments, compensate):
    """对齐教师在当前策略边界的物理目标，避免关闭补偿后仍只学补偿前动作。"""
    return ideal_action if compensate else executed(instruments, ideal_action)


@torch.no_grad()
def samples(teacher, factor, n, source_seed, noise, steps):
    """只在离线标签中还原无延迟运动学。各策略均使用自己的连续观测和执行历史。"""
    augment, compensate = (bit == "1" for bit in factor)
    cmd, seeds, spec, event = design(n, source_seed, steps=steps, train=True)
    specs = expand(spec)
    pool = Pool(n, threads=CONFIG["threads"], comp=CONFIG["lower_cap"] * compensate)
    obs, metrics, physical = pool.advance(specs[0], seeds=seeds, noise=noise, teacher=True)
    policy = ActorPolicy(teacher, augment, compensate)
    device = next(teacher.parameters()).device
    commands = torch.tensor(cmd, device=device)
    xdata, labels = [], []
    ideal = None
    for step in range(steps):
        x = torch.tensor(obs, device=device)
        base = policy.propose(Go2DeploymentObservation(x, commands))
        motion = np.c_[physical[:, 22:25], metrics[:, [3, 4, 22]], physical[:, 7:19], physical[:, 25:37]]
        truth = x.clone()
        truth[:, :30] = torch.as_tensor(motion, device=device)
        ideal = push(ideal, frame(truth, commands, policy.previous, step), step, 5)
        xdata.append(policy.history)
        labels.append(target(teacher(ideal), x, compensate))
        action = policy.commit(torch.zeros_like(base))
        obs, metrics, physical = pool.advance(specs[step], action.cpu().numpy(), teacher=True)
    pool.close()
    source = np.c_[seeds, event, cmd, specs[-1]]
    return torch.cat(xdata), torch.cat(labels), source


def dataset(teacher, factor, seed, directory):
    seeds = split(seed)
    train = [samples(teacher, factor, CONFIG["train_n"], s, level, CONFIG["horizon"])
             for s, level in zip(seeds[:3], CONFIG["levels"], strict=True)]
    xv, yv, val_source = samples(teacher, factor, CONFIG["val_n"], seeds[-1], 1., CONFIG["horizon"])
    x, y = (torch.cat(columns) for columns in list(zip(*train))[:2])
    source = np.concatenate([values[2] for values in train])
    assert not np.intersect1d(source[:, 0], val_source[:, 0]).size
    tensors = dict(x=x, y=y, xv=xv, yv=yv)
    assert all(t.isfinite().all() for t in tensors.values())
    torch.save({k: v.cpu() for k, v in tensors.items()}, directory / f"{factor}_data.pt")
    np.savez(directory / f"{factor}_sources.npz", train=source, val=val_source)
    print("sampled", seed, factor, x.shape, xv.shape, flush=True)
    return x, y, xv, yv


def update(actor, optimizer, x, y):
    optimizer.zero_grad(set_to_none=True)
    loss = (actor(x) - y).square().mean()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(actor.parameters(), CONFIG["clip"])
    optimizer.step()
    return torch.stack((loss.detach(), norm.detach()))


class Arm:
    def __init__(self, teacher, factor, seed, directory):
        self.path = directory / f"{factor}.pt"
        self.actor = load_actor(next(teacher.parameters()).device).requires_grad_(True)
        self.optim = torch.optim.AdamW(self.actor.parameters(), lr=CONFIG["lr"], fused=True)
        self.factor = factor
        self.seed = seed
        self.x, self.y, self.xv, self.yv = dataset(teacher, factor, seed, directory)
        self.best = float("inf")

    def step(self, ids):
        return update(self.actor, self.optim, self.x[ids], self.y[ids])

    @torch.no_grad()
    def evaluate(self, step, train_seconds, metrics, meta):
        error = torch.cat([self.actor(batch) for batch in self.xv.split(1024)]) - self.yv
        mse = error.square().mean().item()
        if not np.isfinite([mse, *metrics]).all():
            raise FloatingPointError((self.seed, self.factor, step))
        if mse < self.best:
            self.best, self.best_step = mse, step
            torch.save(dict(meta, actor={k: v.cpu() for k, v in self.actor.state_dict().items()},
                            factor=self.factor, seed=self.seed, step=step, val_mse=mse), self.path)
        row = dict(step=step, optimization_s=train_seconds, train_mse=metrics[0], grad_norm=metrics[1],
                   val_mse=mse, best_mse=self.best, best_step=self.best_step)
        with self.path.with_suffix(".csv").open("a") as out:
            writer = csv.DictWriter(out, row.keys())
            if out.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        print(self.seed, self.factor, row, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=620.)
    parser.add_argument("--steps", type=int, default=0, help="复现已完成训练的每组实际优化步数")
    parser.add_argument("--output", type=Path, default=LOG / "actors")
    args = parser.parse_args()
    if args.seconds < 610 or args.steps < 0:
        parser.error("Joint optimization must last at least 610 seconds, or use a recorded step count.")
    root = args.output
    torch.set_num_threads(1)
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(.18, device)
    torch.manual_seed(301)
    raw = torch.load(R1, map_location="cpu", weights_only=False)
    meta = {k: raw[k] for k in ("spec", "config")}
    teacher = load_actor(device)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "config.json").open("x") as out:
        json.dump(dict(CONFIG, train_seconds=args.seconds, replay_steps=args.steps,
                       schedule={s: split(s) for s in SEEDS}, torch=torch.__version__), out, indent=2)
    print("Initializing paired trajectories", flush=True)
    arms = {}
    generators = {}
    for seed in SEEDS:
        directory = root / str(seed)
        directory.mkdir()
        generators[seed] = torch.Generator(device=device).manual_seed(seed)
        arms[seed] = [Arm(teacher, code, seed, directory) for code in FACTORS]
    # 每一周期三个种子各采一次索引，四个独立优化器使用对应的同轨迹、同一拍样本。
    all_arms = [arm for group in arms.values() for arm in group]
    elapsed, step = 0., 0
    while step < args.steps if args.steps else elapsed < args.seconds:
        stride = min(CONFIG["interval"], args.steps-step) if args.steps else CONFIG["interval"]
        torch.cuda.synchronize()
        start = time.perf_counter()
        results = []
        for _ in range(stride):
            batch = []
            for seed in SEEDS:
                ids = torch.randint(len(arms[seed][0].x), (CONFIG["batch"],), device=device, generator=generators[seed])
                batch.extend(a.step(ids) for a in arms[seed])
            results.append(torch.stack(batch))
        metrics = torch.stack(results).mean(0).cpu().tolist()
        elapsed += time.perf_counter() - start
        step += stride
        for arm, values in zip(all_arms, metrics, strict=True):
            arm.evaluate(step, elapsed, values, meta)
    summary = dict(optimization_s=elapsed, steps_per_arm=step, peak_bytes=torch.cuda.max_memory_reserved(device),
                   best=[dict(seed=a.seed, code=a.factor, step=a.best_step, val_mse=a.best) for a in all_arms])
    (root / "summary.json").write_text(json.dumps(summary, indent=2))
    print("Completed", summary, flush=True)


if __name__ == "__main__":
    main()
