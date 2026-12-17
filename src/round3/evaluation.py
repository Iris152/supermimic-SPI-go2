# Copyright (c) 2026-2027 zh
"""物理闭环评测。真值和未来日程仅在外层推进和离线计分，不向控制器传递。"""
import json
import time
from pathlib import Path
import numpy as np
import torch

from src.round2.control import Go2DeploymentObservation
from src.round2.protocol import load_actor
from src.round2.evaluation import arr
from agents.supermimic.response2 import Controller as Previous
from agents.supermimic.response3 import Controller
from .actor import ActorPolicy
from .physics import Pool
from .protocol import START, SEEDS
from .feedback import Feedback

R2 = Path('logs/round2/v1')
R3 = Path('logs/round3')
ARMS = ('fixed','bias','response','old_grad','full','motor','load','blind_d','blind_fixed','blind_bias','frame')
LEGACY = ('r2_fixed','r2_equal','r2_bias','r2_full')
FACTORS = ('00','01','10','11')


def previous(name, seed, b, device):
    ck = json.loads((R2/'blind/lock.json').read_text())['locked']
    s = [31, 41, 51][SEEDS.index(seed)]
    mode = 'fixed' if name == 'r2_fixed' else 'full'
    kw = ck['kwargs']
    if name in ('r2_equal','r2_bias'):
        kw['gain_scale'] = 0.
    if name == 'r2_equal':
        kw.update(bias_scale=0., fast=0.)
    return Previous(R2/'models'/str(s)/'plain/student.pt', b, device, mode, 0., **kw)


def setup(name, seed, b, device, cfg):
    # 四象限的第一位表示 Actor 是否直接接收扰动，第二位表示低层补偿。
    code = name.split('_')[0]
    matched = code in FACTORS
    raw = name.startswith('raw')
    bits = name[3:] if raw else code if matched else '11'
    a, c = (v == '1' for v in bits)
    path = R3/'actors'/str(seed)/(code+'.pt') if matched else R2/'actor.pt'
    policy = ActorPolicy(load_actor(device, path), a, c)
    recurrent = name in ARMS or (matched and '_' in name and name != '01_feedback')
    selector = None
    if name in LEGACY:
        selector = previous(name, seed, b, device)
    if name in ('feedback','01_feedback'):
        selector = Feedback(policy, cfg['pi'])
    if recurrent:
        arm = name[3:] if matched else name
        variant = 'blind_d' if arm.startswith('blind_') else 'frame' if arm == 'frame' else 'pace'
        mode = {'blind_d':'full', 'frame':'full', 'blind_fixed':'fixed', 'blind_bias':'bias'}[arm] if arm.startswith('blind_') or arm == 'frame' else arm
        selector = Controller(R3/'world'/str(seed)/(variant+'.pt'), b, device, mode, **cfg['wm'])
    return policy, selector, recurrent


def summaries(out, commands, du, n):
    y = out.astype(np.float64)
    err = y[:, :, :3]-commands
    grouped = lambda x: x.reshape(-1, n).mean(-1).tolist()
    return dict(xy=grouped(np.sqrt(np.square(err[:, :, :2]).mean((0, 2)))),
                yaw=grouped(np.sqrt(np.square(err[:, :, 2]).mean(0))),
                torque=grouped(np.sqrt(y[:, :, 17].mean(0))), peak=grouped(y[:, :, 18].max(0)),
                duty=grouped(y[:, :, 19].mean(0)), fall=grouped(y[:, :, 20].max(0)),
                release=grouped((abs(du).max(-1)>1.e-7).mean(0)), magnitude=grouped(abs(du).max(-1).mean(0)))


def evaluate(folder, name, seed, n, schedule, cfg, *, save=True, device='cuda', noise=1.):
    begin = time.monotonic()
    cmd, ids, params, event = schedule
    b = len(ids)
    policy, selector, recurrent = setup(name, seed, b, device, cfg)
    pool = Pool(b, threads=12, comp=.1*policy.compensate)
    obs, score, _ = pool.advance(params[0], seeds=ids, noise=noise)
    initial = np.c_[obs, score]
    log = {}
    commands = torch.as_tensor(cmd, device=device)
    for t in range(len(cmd)):
        if t == START:
            policy.selector = selector
            mother = np.c_[obs, score, arr(policy.history).reshape(b, -1), arr(policy.h).reshape(b, -1)]
        if t >= START and recurrent:
            telemetry = pool.telemetry(b)
            selector.observe(torch.as_tensor(telemetry, device=device))
        a, details = policy.act(Go2DeploymentObservation(torch.as_tensor(obs, device=device), commands[t]))
        x, y, _ = pool.advance(params[t], arr(a))
        if t >= START:
            values = dict(out=y, du=arr(policy.delta))
            if save:
                values.update(obs=obs, base=arr(policy.base))
                for k in ('reason','z','radius','count','gain','linear_gain','grad','pred1','pred6','best_gain'):
                    if k in details:
                        values[k] = arr(details[k])
                if recurrent and name == 'full':
                    values['packet'] = telemetry
            for k, v in values.items():
                log.setdefault(k, []).append(v)
        obs = x
    pool.close()
    data = {k: np.stack(v) for k, v in log.items()}
    assert all(np.isfinite(v).all() for v in data.values())
    assert abs(data['du']).max() <= .10001
    stats = summaries(data['out'], cmd[START:], data['du'], n)
    stats.update(name=name, seed=seed, n=n, cfg=cfg, seconds=time.monotonic()-begin)
    base = folder/f'{name}-{seed}'
    with base.with_suffix('.json').open('x') as out:
        json.dump(stats, out)
    if save:
        np.savez(base.with_suffix('.npz'), **data, cmd=cmd[START:], params=params[START:], event=event,
                 ids=ids, initial=initial, mother=mother)
    print(folder.name, name, seed, *[round(float(np.mean(stats[k])), 6)
                                    for k in ('xy','yaw','torque','fall','magnitude','seconds')], flush=True)
    return stats
