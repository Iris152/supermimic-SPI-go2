# Copyright (c) 2026-2027 zh
"""离线重放不同新增数据预算与历史编码的世界模型。用法：.venv/bin/python scripts/round4_gradient_efficiency.py"""
import json
from pathlib import Path

import numpy as np
import torch

from scripts.round4_gradient_metrics import BOOT, assemble, fuse, masks, metrics, save
from src.round2.evaluation import arr
from src.round4.evaluation import setup
from src.round4.gradient import OUT, K, GRAD_LOCK, METHODS, OFFSETS, response
from src.round4.protocol import SEEDS

MODELS = ['full','scratch','fixed','prior','tune1','scratch1','tune4','scratch4','no_z','short','frame','static']
COMPARE = [('tune1','scratch1'),('tune4','scratch4'),('full','scratch'),('tune4','scratch'),('tune1','scratch4'),
           ('full','frame'),('fixed','static'),('full','short'),('full','no_z'),('no_z','fixed'),('prior','fixed')]
FIELDS = ['base_xy','base_yaw','response_xy','response_yaw','j3','jxy','grad','cosine','cos02','cos05',
          'sign','direction','pearson','spearman','wide_spearman','top_gain','wide_top_gain']


@torch.no_grad()
def forecast(selectors, history, vertical, ready, z, u):
    """仅接受当前及已完成的传感历史和预定试探轴，不接触物理标签和分叉结果。"""
    result = []
    for ctl in selectors:
        ctl.evidence.vertical = vertical
        ctl.fresh = ready
        ctl.identify(history,z)
        result.append(response(ctl,u,history[:,-1,62:65],history[:,-1,79:91]))
    return [arr(torch.stack(x,1)) for x in zip(*result, strict=True)]


def single(selectors, path, device):
    with np.load(path) as d:
        tensor = lambda x: torch.as_tensor(x,device=device)
        h = d['history']
        np.testing.assert_array_equal(h[:, -1, 62:65], d['command'])
        np.testing.assert_array_equal(h[:, -1, 79:91], d['last'])
        # 补足五列零输入以匹配标准重放的分批形状。只计两个零分支和 72 个正负坐标轴。
        u = d['u'][:, :K]
        inputs = np.concatenate((u,np.zeros_like(u[:,:5])), axis=1)
        pred, j, g = forecast(selectors,tensor(h),tensor(d['vertical']),tensor(d['ready']),tensor(d['z']),tensor(inputs))
        check = [METHODS.index(name) for name in MODELS[:4]]
        np.testing.assert_allclose(pred[:,:4,:K],d['pred'][:,check,:K],atol=1.e-6)
        np.testing.assert_allclose(j[:,:4],d['derivative'][:,check],atol=1.e-6)
        np.testing.assert_allclose(g[:,:4],d['grad'][:,check],atol=1.e-6)
        raw = {key:d[key] for key in ('command','last','motor','actor_jac')}
        raw.update(u=u,pred=pred[:,:,:K],derivative=j,grad=g,truth=d['truth'][:,:K])
    values, control, _ = metrics({k:x.astype(float) for k,x in raw.items()},axes_only=True)
    assert all(np.isfinite(x).all() for x in values.values())
    return values, control, {}


def extract(path, selectors, device):
    with np.load(path/'mother.npz') as f:
        meta = {k:f[k] for k in ('ticks','ids','events','steps','cases','cmd','params')}
    stats = fuse([single(selectors,path/f'step_{t}.npz',device) for t in meta['ticks']],np.stack)
    with np.load(path/'sample.npz') as f:
        stats[1]['pi_active'] = f['pi_active']
    meta.update(names=np.array(MODELS), ticks=np.broadcast_to(meta['ticks'][:,None],stats[1]['stable'].shape))
    np.savez(path/'efficiency.npz',names=meta['names'],**stats[0])
    return meta, stats


def aggregate(folder, runs):
    meta = runs[0][0]
    for other,_ in runs[1:]:
        for k in meta:
            np.testing.assert_array_equal(other[k],meta[k])
    values, flags, _ = fuse([stats for _,stats in runs],np.stack)
    groups = masks(meta, flags)
    c, b = len(meta['cases']), len(meta['ids'])
    n = b//c
    rng = np.random.default_rng(GRAD_LOCK['boot_seed'])
    w = rng.multinomial(n, np.full(n,1/n),size=(BOOT,c)).reshape(BOOT,b).astype(float)
    sections = [('pooled',slice(None))]+[(str(seed),slice(i,i+1)) for i,seed in enumerate(SEEDS)]
    rows, contrasts = [], []
    for key, mask in groups.items():
        for label, part in sections:
            keep = np.zeros_like(mask)
            keep[part] = mask[part]
            if keep.any():
                avg = {name:a[keep].mean(0) for name,a in values.items()}
                for i,model in enumerate(MODELS):
                    row = dict(group=key,seed=label,n=keep.sum(),mothers=keep.any((0,1)).sum(),model=model)
                    rows.append(dict(row,**{name:x[i] for name,x in avg.items()}))
        if key not in ('main','stable','ood_post','stress_post','early_feedback','late','force_active'):
            continue
        count = mask.sum((0,1))
        sampled = w@count
        assert (sampled>0).all()
        for name in FIELDS:
            total = (values[name]*mask[...,None]).sum((0,1))
            mean = total.sum(0)/count.sum()
            dist = (w@total)/sampled[:,None]
            for a,other in COMPARE:
                i,j = MODELS.index(a),MODELS.index(other)
                lo,hi = np.quantile(dist[:,i]-dist[:,j],[.025,.975])
                contrasts.append(dict(group=key,metric=name,a=a,b=other,diff=mean[i]-mean[j],low=lo,high=hi))
    save(folder/'efficiency.csv',rows)
    save(folder/'efficiency_paired.csv',contrasts)


def main():
    lock = json.loads(Path('logs/round4/lock.json').read_text())
    assert lock['gradient']==GRAD_LOCK
    folder = OUT/'formal'
    device = 'cuda'
    records = []
    b = GRAD_LOCK['n']*len(lock['cases'])//len(OFFSETS)
    for seed in SEEDS:
        selectors = [setup(name,seed,b,device,lock['cfg'])[1] for name in MODELS]
        groups = []
        for i in range(len(OFFSETS)):
            groups.append(extract(folder/str(seed)/str(i),selectors,device))
            print('replayed',seed,i,b,flush=True)
        records.append(assemble(groups))
    aggregate(folder,records)
    print('aggregated',SEEDS,MODELS,flush=True)


if __name__=='__main__':
    main()
