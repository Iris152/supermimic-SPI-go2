# Copyright (c) 2026-2027 zh
"""主盲测后的独立复核，只改变扰动信息送达路径，所有训练权重与优化参数保持不变。
用法：PYTHONPATH=. .venv/bin/python scripts/round3_routes.py
"""
import json
from pathlib import Path
import numpy as np
import torch

from src.round3.protocol import SEEDS, CASES, design, BLIND, LONG, GRAD
from src.round3.evaluation import evaluate, R3
from scripts.round3_stats import GROUP, bootstrap, csvout

OUT = R3/'routes'
N = 32
SEED = 3722063
SIMPLE = ['baseline','feedback']
ROUTES = SIMPLE+['r2_full','full','00_blind_d','11_full','11_blind_d','01','01_feedback',
                 '01_fixed','01_bias','01_blind_d','01_full']


def summarize():
    arrays = {}
    table = []
    with np.load(OUT/'baseline-301.npz') as ref:
        common = {k:ref[k] for k in ['initial','ids','cmd','params','event']}
    for arm in ROUTES:
        seeds = SEEDS[:1] if arm in SIMPLE else SEEDS
        metrics = []
        for seed in seeds:
            with np.load(OUT/f'{arm}-{seed}.npz') as f:
                for k,v in common.items():
                    np.testing.assert_array_equal(f[k],v)
                if arm.startswith('01_'):
                    with np.load(OUT/f'01-{seed}.npz') as base:
                        np.testing.assert_array_equal(f['mother'],base['mother'])
                y, du = f['out'].astype(float), f['du']
                error = (y[:, :, :3]-f['cmd'])**2
                vals = np.stack((error[:,:,:2].mean((0,2))**.5, error[:,:,2].mean(0)**.5,
                                 y[:,:,17].mean(0)**.5, y[:,:,20].max(0), abs(du).max(2).mean(0)),-1)
                metrics.append(vals.reshape(len(CASES),N,-1))
        arrays[arm] = np.stack(metrics)
        for group,ix in {**GROUP, **{k:[i] for i,k in enumerate(CASES)}}.items():
            xy,yaw,tau,fall,norm = arrays[arm][:,ix].mean((0,1,2))
            table.append(dict(method=arm,group=group,xy=xy,yaw=yaw,torque=tau,fall=fall,norm=norm))
    rng = np.random.default_rng(427251)
    weights = rng.multinomial(N,np.full(N,1/N),size=(4000,len(CASES)))
    pairs = []
    for b in ROUTES[:-1]:
        for group,ix in GROUP.items():
            x,y = [arrays[arm][...,0][:,ix] for arm in ('01_full',b)]
            pairs.append(dict(test='01_full',ref=b,group=group,**bootstrap(x,y,weights[:,ix])))
    csvout(OUT/'paired.csv',pairs)
    csvout(OUT/'summary.csv',table)


if __name__ == '__main__':
    torch.set_num_threads(1)
    lock = json.loads((R3/'lock.json').read_text())
    for f,stamp in lock['weights'].items():
        assert [Path(f).stat().st_size,Path(f).stat().st_mtime_ns]==stamp
    OUT.mkdir()
    (OUT/'design.json').write_text(json.dumps(dict(arms=ROUTES,n=N,seed=SEED,cfg=lock['cfg']),indent=2))
    plan = design(N,SEED,310)
    for n,s in [(64,BLIND),(8,LONG),(24,GRAD)]:
        assert not np.intersect1d(plan[1],design(n,s)[1]).size
    for arm in ROUTES:
        for s in (SEEDS[:1] if arm in SIMPLE else SEEDS):
            evaluate(OUT,arm,s,N,plan,lock['cfg'])
    summarize()
