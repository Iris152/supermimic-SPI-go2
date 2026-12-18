# Copyright (c) 2026-2027 zh
"""只读核对锁定权重、互斥随机流、成对初态、已完成的传感证据和闭环评分。
用法：PYTHONPATH=. .venv/bin/python scripts/round4_verify.py
"""
import csv
import json

import numpy as np
import torch

from scripts.round4_run import weights
from src.round4.evaluation import ROOT, REPEAT_ONCE
from src.round4.evidence import Evidence
from src.round4.protocol import (CASES, DEVELOP, GRAD, START, TRAIN, VAL, SEEDS,
                                 schedule, train_schedule)


def evidence(d):
    stream = d['after']
    fresh = d['fresh_after']
    z = d['z']
    count = d['count']
    # 逐拍重建。禁止将本拍下发动作之后才能得到的 after[t] 用于同拍 z[t]。
    steps,b = stream.shape[:2]
    ev = Evidence(b,'cuda')
    packet, mask = d['initial_packet'], d['initial_fresh']
    results, times = [], []
    for t in range(steps):
        ev.observe(torch.as_tensor(packet,device='cuda'),torch.as_tensor(mask,device='cuda'))
        part,c = ev.estimate()
        results.append(part)
        times.append(c)
        packet,mask = stream[t],fresh[t]
    np.testing.assert_array_equal(torch.stack(times).cpu().numpy(),count)
    np.testing.assert_allclose(torch.stack(results).cpu().numpy(),z,atol=2.e-6)
    return steps*b


def verify(stage,spec):
    root = ROOT/stage
    n = spec['n']
    cmd,ids,params,events = schedule(n,spec['seed'],spec['steps'],spec['varying'])
    with np.load(root/'schedule.npz') as saved:
        for k,x in zip(('cmd','ids','params','event'),(cmd,ids,params,events)):
            np.testing.assert_array_equal(saved[k],x)
    with (root/'summary.csv').open() as stream:
        scores = {(r['method'],r['group']):r for r in csv.DictReader(stream)}
    with np.load(root/'pace-401.npz') as ref:
        initial = ref['initial']
        mother = ref['mother']
    decisions,runs = 0,0
    for method in spec['methods']:
        m = []
        for seed in SEEDS[:1] if method in REPEAT_ONCE else SEEDS:
            runs += 1
            with np.load(root/f'{method}-{seed}.npz') as d:
                np.testing.assert_array_equal(d['initial'],initial)
                np.testing.assert_array_equal(ids,d['ids'])
                if method not in ('original','00','01','10','11','01_feedback','01_blind_d'):
                    np.testing.assert_array_equal(mother,d['mother'])
                if method=='full':
                    decisions += evidence(d)
                    np.testing.assert_array_equal(d['reason']!=0,np.abs(d['du']).max(-1)==0.)
                    assert np.max(np.abs(d['du']))<=.08401
                    assert np.isfinite(d['grad']).all() and np.isfinite(d['innovation']).all()
                y = d['out']
                assert np.isfinite(y).all() and len(y)==len(cmd)-START
                v = y[...,:2].astype(float)-cmd[START:,:,:2]
                m.append(np.linalg.norm(v.transpose(1,0,2).reshape(len(ids),-1),axis=1)/np.sqrt(len(y)*2))
        actual = np.mean(m,0).reshape(len(CASES),n).mean(1)
        expected = np.array([float(scores[method,'case_'+key]['xy']) for key in CASES])
        np.testing.assert_allclose(expected,actual,atol=1.e-10)
    print(stage,'runs',runs,'trajectories',runs*len(ids),'causal sensor replays',decisions,flush=True)
    return ids


def main():
    lock = json.loads((ROOT/'lock.json').read_text())
    assert weights()==lock['weights'] and lock['cases']==CASES
    sources = []
    for block in TRAIN+VAL:
        rows = torch.load(ROOT/f'phases/{block}.pt',weights_only=True,map_location='cpu')['source'].numpy()
        ids,times = np.unique(rows[:,0],return_counts=True)
        np.testing.assert_array_equal(ids,np.sort(train_schedule(160,block,190)[1]))
        assert (times==32).all() and len(np.unique(rows[:,1]%30))==30
        sources.append(ids)
    for seed,n in zip(lock['development'],(16,16,12,24,20,24),strict=True):
        sources.append(schedule(n,seed,cases=DEVELOP)[1])
    sources.append(schedule(lock['gradient']['n'],GRAD)[1])
    for stage in ('closed','long'):
        sources.append(verify(stage,lock[stage]))
    v = np.concatenate(sources)
    assert len(np.unique(v))==len(v)
    print('Disjoint streams',len(v),'locked files',len(lock['weights']))


if __name__=='__main__':
    torch.set_num_threads(1)
    main()
