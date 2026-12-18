# Copyright (c) 2026-2027 zh
"""闭环与计分程序。物理状态和真实干预表只存在于此评测层。"""
from pathlib import Path
import json
import time
import numpy as np
import torch

from src.round2.control import Go2DeploymentObservation
from src.round2.protocol import ORIG, load_actor
from src.round3.actor import ActorPolicy
from src.round3.evaluation import setup as previous, arr, summaries
from src.round4.controller import Controller
from src.round4.physics import Pool
from src.round4.protocol import START

ROOT = Path('logs/round4')
REPEAT_ONCE = ('original','pace','feedback')
BASELINES = (*REPEAT_ONCE,'00','01','10','11','01_feedback','01_blind_d','r3_fixed','r3_full')
ARMS = ('full','fixed','prior','bias','response','old_grad','scratch','frozen','blind_d',
        'no_z','frame','static','short','no_gate','joint','tangent','pi_bank','hybrid',
        'global_gate','double','strict','tune1','tune4','scratch1','scratch4')


def setup(name,seed,b,device,cfg):
    if name=='original':
        return ActorPolicy(load_actor(device,ORIG),False,False),None,False
    if name in BASELINES:
        key = 'baseline' if name=='pace' else name.removeprefix('r3_')
        return previous(key,seed-100,b,device,cfg)
    assert name in ARMS
    policy = ActorPolicy(load_actor(device,Path('logs/round2/v1/actor.pt')))
    arm = name if name in ('frozen','scratch','blind_d','tune1','tune4','scratch1','scratch4') else 'tune'
    data = torch.load(ROOT/'world'/str(seed)/(arm+'.pt'),map_location='cpu',weights_only=True)
    assert data['arm']==arm and data['seed']==seed
    return policy,Controller(policy,data,b,device,name,cfg),True


def observe(selector,pool,b,device,r4):
    packet = torch.as_tensor(pool.telemetry(b),device=device)
    if r4:
        selector.observe(packet,torch.as_tensor(pool.fresh(b),device=device))
    else:
        selector.observe(packet)


def evaluate(folder,name,seed,n,schedule,cfg,save=True,device='cuda',threads=12):
    now = time.monotonic()
    cmd,ids,spec,events = schedule
    b = len(ids)
    policy,selector,active = setup(name,seed,b,device,cfg)
    pool = Pool(b,threads=threads,comp=.1*policy.compensate)
    obs,y,_ = pool.advance(spec[0],seeds=ids)
    initial = np.c_[obs,y]
    sent = torch.as_tensor(cmd,device=device)
    log = {}
    boundary = {}
    for t in range(len(cmd)):
        if t==START:
            policy.selector = selector
            mother = np.c_[obs,y,arr(policy.h).reshape(b,-1)]
            if name=='full':
                boundary.update(initial_packet=pool.telemetry(b),initial_fresh=pool.fresh(b))
        if t>=START and active:
            observe(selector,pool,b,device,name in ARMS)
        a,stats = policy.act(Go2DeploymentObservation(torch.as_tensor(obs,device=device),sent[t]))
        x,y,_ = pool.advance(spec[t],arr(a))
        if t>=START:
            items = dict(out=y,du=arr(policy.delta))
            if save:
                items.update(base=arr(policy.base))
                for k in ('gain','reason','radius','best_gain','uncertainty','risk','gap'):
                    if k in stats:
                        items[k] = arr(stats[k])
                if name in ('full','fixed','prior','scratch','pace','r3_full','01','feedback'):
                    items.update(obs=obs)
                    for k in ('z','count','innovation','grad','pred1','pred6','best_action'):
                        if k in stats:
                            items[k] = arr(stats[k])
                if name=='full':
                    # 保存传感器重放所需的下一边界输入；不用于本拍选择。
                    items.update(after=pool.telemetry(b),fresh_after=pool.fresh(b))
            for k,v in items.items():
                log.setdefault(k,[]).append(v)
        obs = x
    pool.close()
    data = {k:np.stack(v) for k,v in log.items()}
    assert all(np.isfinite(v).all() for v in data.values())
    assert abs(data['du']).max()<=.08401
    stats = summaries(data['out'],cmd[START:],data['du'],n)
    stats.update(name=name,seed=seed,n=n,seconds=time.monotonic()-now)
    base = folder/f'{name}-{seed}'
    if save:
        np.savez(base.with_suffix('.npz'),**data,**boundary,initial=initial,mother=mother,ids=ids)
    with base.with_suffix('.json').open('x') as stream:
        json.dump(stats,stream)
    print(folder.name,name,seed,*(round(float(np.mean(stats[k])),6) for k in
          ('xy','yaw','torque','fall','release','magnitude','seconds')),flush=True)
    return stats
