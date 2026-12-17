# Copyright (c) 2026-2027 zh
"""第三轮九臂动作序列干预，独立母轨迹采样。
用法：PYTHONPATH=. .venv/bin/python scripts/round3_collect.py logs/round3/data
"""
import sys
import json
import time
from pathlib import Path
import numpy as np
import torch

from src.round2.control import Go2DeploymentObservation, push, frame, executed
from src.round2.protocol import design, load_actor
from src.round3.actor import ActorPolicy
from src.round3.protocol import expand
from src.round3.physics import Pool
from src.round3.evidence import Evidence
from agents.supermimic.response2 import Controller

R2 = Path('logs/round2/v1')
DEV = 'cuda'
K = 9


def directions(rng, proposal):
    # 一次首拍随机冲击、既有策略方向、延后单拍、六拍随机序列，各带反向。
    n = len(proposal)
    r = rng.normal(size=(n, 4, 6, 12))
    r *= rng.uniform(.03, .10, size=(n, 4, 6, 1))/np.abs(r).max(-1, keepdims=True)
    r[:, :2, 1:] = 0.
    r[:, 2] *= (rng.integers(1, 6, (n, 1, 1)) == np.arange(6)[None, :, None])
    r[:, 3] *= .66
    r = torch.as_tensor(r, device=DEV, dtype=torch.float32)
    r[:, 1, 0] = torch.where(proposal.abs().amax(-1, keepdim=True) > .005, proposal, r[:, 1, 0])
    return torch.cat((torch.zeros_like(r[:, :1]), r, -r), 1)


def branch(pool, policy, c, spec, t, u):
    n = len(c)
    pool.fork(np.tile(np.arange(n), K), np.arange(n, (K+1)*n))
    history = policy.history.repeat(K, 1, 1)
    command = c.repeat(K, 1)
    x = policy.current.repeat(K, 1)
    ys, sensors = [], []
    for j in range(6):
        action = policy.actor(history)+u[:, :, j].transpose(0, 1).reshape(K*n, 12)
        o, y, _ = pool.advance(np.tile(spec[t+j], (K, 1)), action.cpu().numpy())
        ys.append(y[:, :17].reshape(K, n, 17).transpose(1, 0, 2))
        prev = executed(x, action) if policy.compensate else action
        x = torch.as_tensor(o, device=DEV)
        if j == 0:
            sensors = x.reshape(K, n, 62).transpose(0, 1).cpu()
        f = frame(x, command, prev, t+j+1)
        if not policy.augment:
            f[:, 47:] = 0.
        history = push(history, f, t+j+1, 5)
    pool.fork(np.arange(n)+K*n, np.arange(n))
    return torch.from_numpy(np.stack(ys, 2)), sensors


@torch.no_grad()
def collect(pool, model, n, seed, noise, pace):
    c, ids, specs, events = design(n, seed, 180, train=True)
    p = expand(specs)
    policy = ActorPolicy(model, pace, pace)
    opt = json.loads((R2/'blind/lock.json').read_text())['locked']['kwargs']
    selector = Controller(R2/'models/31/plain/student.pt', n, DEV, 'full', 0., **opt)
    evidence = Evidence(n, DEV)
    command = torch.as_tensor(c, device=DEV)
    rng = np.random.default_rng(seed+7400)
    obs, _, _ = pool.advance(p[0], seeds=ids, noise=noise)
    records = []
    for t in range(172):
        x = torch.as_tensor(obs, device=DEV)
        policy.propose(Go2DeploymentObservation(x, command))
        du, _ = selector.step(policy.h)
        if t >= 12 and (t-12) % 5 == 0:
            z, count, _ = evidence.estimate()
            u = directions(rng, du)
            y, sensed = branch(pool, policy, command, p, t, u)
            origin = np.c_[ids, np.full(n, t), events, p[t], np.full(n, pace)]
            records.append((policy.h.cpu(), z.cpu(), count.cpu(), u.cpu(), y, sensed, torch.from_numpy(origin)))
        # 母轨迹覆盖纯 Actor、已有闭环优化与轻度随机探索。
        r = torch.as_tensor(rng.uniform(-.055, .055, (n, 12)), device=DEV, dtype=x.dtype)
        use = torch.arange(n, device=DEV)[:, None] % 5
        perturb = torch.where(use < 3, du, torch.where(use == 3, r, 0.))
        a = policy.commit(perturb)
        obs, _, _ = pool.advance(p[t], a.cpu().numpy())
        evidence.observe(torch.as_tensor(pool.telemetry(n), device=DEV))
    return {k: torch.cat(v) for k, v in zip(['h', 'z', 'count', 'u', 'y', 'obs', 'source'], zip(*records))}


def main(target):
    target.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    actor = load_actor(DEV, R2/'actor.pt')
    n = 192
    for pace, blocks in ((True, 12), (False, 4)):
        pool = Pool(n*(K+1), comp=.1 if pace else 0.)
        for b in range(-2 if pace else -1, blocks):
            seed = (47100 if pace else 47200)+b
            level = 1. if b < 0 else (1., .65, 1.35, 1.)[b % 4]
            start = time.monotonic()
            data = collect(pool, actor, n, seed, level, pace)
            assert all(v.isfinite().all() for v in data.values())
            name = 'val' if b < 0 else 'train'
            torch.save(data, target/f'{name}_{seed}.pt')
            print(name, seed, pace, level, len(data['h']), 'seconds', round(time.monotonic()-start, 3),
                  'loss_est', data['z'][:, :12].mean().item(), flush=True)
        pool.close()


if __name__ == '__main__':
    main(Path(sys.argv[1]))
