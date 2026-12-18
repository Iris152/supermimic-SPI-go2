# Copyright (c) 2026-2027 zh
"""同传感 Actor 的独立六拍闭环动作干预。
用法：PYTHONPATH=. .venv/bin/python scripts/round4_collect.py
"""
import json
from pathlib import Path
import time

import numpy as np
import torch

from src.round2.control import Go2DeploymentObservation, executed, frame, push
from src.round3.evaluation import setup, arr
from src.round4.protocol import TRAIN, VAL, train_schedule
from src.round4.physics import Pool
from src.round4.evidence import Evidence

B, K, STEPS = 160, 7, 190
OUT = Path('logs/round4/phases')


def interventions(rng, proposal):
    # 两个随机方向和一个现有优化方向，一次正反干预，后续五拍均由冻结策略重算。
    a = rng.normal(size=(len(proposal), 3, 12))
    a *= rng.uniform(.021, .084, size=(len(a), 3, 1))/np.abs(a).max(-1, keepdims=True)
    u = torch.as_tensor(a, device=proposal.device, dtype=torch.float32)
    u[:, 2] = torch.where(proposal.abs().amax(-1, keepdim=True) > .003, proposal, u[:, 2])
    return torch.cat((torch.zeros_like(u[:, :1]), u, -u), 1)


def branch(pool, policy, cmd, spec, t, u):
    n = len(cmd)
    backup = np.arange(n)+K*n
    pool.fork(np.tile(np.arange(n), K), np.arange(n, (K+1)*n))
    hist = policy.history.repeat(K, 1, 1)
    command = cmd.repeat(K, 1)
    x = policy.current.repeat(K, 1)
    act = (policy.base[None]+u.transpose(0, 1)).flatten(0, 1)
    ys = []
    for j in range(6):
        o, y, _ = pool.advance(np.tile(spec[t+j], (K, 1)), arr(act))
        ys.append(y[:, :17].reshape(K,n,17).transpose(1,0,2))
        if j == 0:
            measured = torch.from_numpy(o.reshape(K,n,62).transpose(1,0,2))
        if j < 5:
            prev = executed(x, act)
            x = torch.as_tensor(o, device=cmd.device)
            hist = push(hist, frame(x, command, prev, t+j+1), t+j+1, 5)
            act = policy.actor(hist)
    pool.fork(backup, np.arange(n))
    return torch.from_numpy(np.stack(ys, 2)), measured


@torch.no_grad()
def collect(pool, seed, noise):
    cmd, ids, spec = train_schedule(B, seed, STEPS)
    policy, selector, _ = setup('full', 301, B, 'cuda', json.loads(Path('logs/round3/lock.json').read_text())['cfg'])
    rng = np.random.default_rng(52211+seed)
    command = torch.as_tensor(cmd, device='cuda')
    obs, _, _ = pool.advance(spec[0], seeds=ids, noise=noise)
    ev = Evidence(B, 'cuda')
    fresh_log = torch.zeros(B, 8, device='cuda', dtype=torch.bool)
    records = []
    for t in range(STEPS-6):
        policy.propose(Go2DeploymentObservation(torch.as_tensor(obs, device='cuda'), command))
        packet = torch.as_tensor(pool.telemetry(B), device='cuda')
        fresh = torch.as_tensor(pool.fresh(B), device='cuda')
        selector.observe(packet)
        ev.observe(packet, fresh)
        fresh_log = torch.cat((fresh_log[:,1:],ev.clear[:,None]),1)
        du, _ = selector.step(policy.h)
        if t>=24 and (t-24)%5 == (seed+(t-24)//30)%5:
            u = interventions(rng, du)
            y, measured = branch(pool, policy, command, spec, t, u)
            source = torch.from_numpy(np.column_stack([ids, np.full(B,t), np.arange(B)%10]))
            records.append((policy.h.cpu(), ev.vertical.cpu(), fresh_log.cpu(), ev.estimate()[0].cpu(),
                            u.cpu(), y, measured, source))
        explore = torch.as_tensor(rng.uniform(-.05,.05,(B,12)), device='cuda', dtype=torch.float32)
        mode = (torch.arange(B, device='cuda')//10+t//32)%5
        delta = torch.where((mode<3)[:,None],du,torch.where((mode==3)[:,None],explore,0.))
        obs, _, _ = pool.advance(spec[t], arr(policy.commit(delta)))
    return {k:torch.cat(v) for k,v in zip(('h','vertical','fresh','z','u','y','obs','source'),zip(*records))}


if __name__=='__main__':
    torch.set_num_threads(1)
    OUT.mkdir()
    plant = Pool(B*(K+1),threads=10)
    for i,seed in enumerate(VAL+TRAIN):
        level = 1. if seed in VAL else (1., .65, 1.35, 1.)[i%4]
        start=time.monotonic()
        data=collect(plant,seed,level)
        assert all(v.isfinite().all() for v in data.values())
        assert (data['source'][:,1]%30).unique().numel() == 30
        torch.save(data,OUT/f'{seed}.pt')
        print(seed,level,len(data['h']),len(data['source'][:,0].unique()),'seconds',time.monotonic()-start,flush=True)
    plant.close()
