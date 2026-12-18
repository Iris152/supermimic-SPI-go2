# Copyright (c) 2026-2027 zh
"""开发选择、预注册与独立重跑。用法：PYTHONPATH=. .venv/bin/python scripts/round4_run.py develop"""
import argparse
import json
from pathlib import Path
import time

import torch
import numpy as np

from src.round4.evaluation import evaluate, ROOT, BASELINES, ARMS, REPEAT_ONCE
from src.round4.protocol import (SEEDS, START, STEPS, CASES, DEVELOP, GROUPS, TRAIN, VAL, DEV, BLIND, LONG, schedule)
from src.round4.gradient import GRAD_LOCK
from src.round2.protocol import R1


def save(path,data):
    with path.open('x') as f:
        json.dump(data,f,indent=2)


def config(space='joint',risk=.25,alpha=1.,window=20):
    cfg = json.loads(Path('logs/round3/lock.json').read_text())['cfg']
    profile = json.loads((ROOT/'profile.json').read_text())['profile']
    return dict(**cfg,profile=profile,radius=.084,window=window,space=space,risk=risk,alpha=alpha)


def dev(folder,cfg,seed,n,stream,arms):
    folder.mkdir(parents=True)
    scenario = schedule(n,stream,cases=DEVELOP)
    return {name:evaluate(folder,name,seed,n,scenario,cfg,False) for name in arms}


def summary(stats):
    # 主要以非正常场景平移为准，偏航和跌倒同时进入开发决策记录。
    return [float(np.mean(stats['xy'][1:])),stats['xy'][0],float(np.mean(stats['yaw'])),
            float(np.mean(stats['release'])),float(np.mean(stats['fall']))]


def develop():
    root = ROOT/'development'
    arms = ('joint','tangent','hybrid','pi_bank','r3_full','pace','feedback','01','01_blind_d','scratch','frozen')
    result = dev(root/'space',config(),401,16,DEV,arms)
    space = min(arms[:4],key=lambda name:summary(result[name])[0])
    candidates = []
    for i,(r,alpha) in enumerate([(0.,1.),(.125,1.),(.25,1.),(.5,1.),(.75,1.),(1.,1.),(.25,.5),(.25,1.5)]):
        cfg = config(space,r,alpha)
        row = dev(root/str(i),cfg,401,16,DEV+1,['full'])['full']
        candidates.append(dict(cfg=cfg,metrics=summary(row)))
    # 从有新增筛选、放行至少一半、未跌倒的配置中择优。零惩罚作为独立对照。
    best = min((r for r in candidates if r['cfg']['risk']>0 and r['metrics'][3]>=.50 and r['metrics'][4]==0),
               key=lambda x:x['metrics'][0])
    cfg = best['cfg']
    confirmed = {}
    for seed in SEEDS:
        d = dev(root/f'check_{seed}',cfg,seed,12,DEV+2,
                ['full','fixed','prior','scratch','blind_d','no_gate','feedback','r3_full'])
        confirmed[seed] = {name:summary(x) for name,x in d.items()}
    save(root/'selection.json',dict(cfg=cfg,space={k:summary(x) for k,x in result.items()},
                                     sweep=candidates,confirmation=confirmed))


def weights():
    paths = [R1,ROOT/'profile.json',Path('logs/round3/lock.json'),Path('logs/round2/v1/actor.pt'), *Path('logs/round3/actors').glob('30?/*.pt'),
             *Path('logs/round3/world').glob('30?/*.pt'), *Path('model').glob('*/model_10000.pt'),
             *(ROOT/'world').glob('40?/*.pt')]
    return {str(p):[p.stat().st_size,p.stat().st_mtime_ns] for p in sorted(paths)}


def freeze():
    chosen = json.loads((ROOT/'selection/final.json').read_text())['cfg']
    methods = [*BASELINES,*(a for a in ARMS if a!=chosen['space'])]
    long_methods = ['pace','feedback','r3_full','fixed','full','scratch','prior','01_blind_d']
    # 长窗沿用同组干预，增加连续变化指令。
    spec = dict(cfg=chosen,seeds=SEEDS,cases=CASES,groups=GROUPS,train=TRAIN,validation=VAL,
                development=[DEV+i for i in range(6)],weights=weights(),gradient=GRAD_LOCK,
                closed=dict(seed=BLIND,n=48,steps=STEPS,methods=methods,varying=False),
                long=dict(seed=LONG,n=8,steps=START+1500,methods=long_methods,varying=True),
                recovery=dict(window=5,threshold=.04,seconds=2.,policy='first event composite, censor at end'),bootstrap=4000)
    save(ROOT/'lock.json',spec)


def evaluate_split(stage,part,total,threads):
    lock = json.loads((ROOT/'lock.json').read_text())
    assert lock['weights']==weights() and lock['cases']==CASES
    meta = lock[stage]
    folder = ROOT/stage
    folder.mkdir(exist_ok=True)
    n = meta['n']
    scene = schedule(n,meta['seed'],meta['steps'],meta['varying'])
    if part==0:
        np.savez(folder/'schedule.npz',cmd=scene[0],ids=scene[1],params=scene[2],event=scene[3])
    for name in meta['methods'][part::total]:
        for seed in SEEDS[:1] if name in REPEAT_ONCE else SEEDS:
            base = folder/f'{name}-{seed}.json'
            if not base.exists():
                evaluate(folder,name,seed,n,scene,lock['cfg'],threads=threads)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=('develop','freeze','closed','long'))
    parser.add_argument('--part',type=int,default=0)
    parser.add_argument('--total',type=int,default=1)
    parser.add_argument('--threads',type=int,default=12)
    args = parser.parse_args()
    torch.set_num_threads(1)
    start = time.monotonic()
    if args.stage=='develop':
        develop()
    elif args.stage=='freeze':
        freeze()
    else:
        evaluate_split(args.stage,args.part,args.total,args.threads)
    print('seconds',time.monotonic()-start)
