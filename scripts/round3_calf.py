# Copyright (c) 2026-2027 zh
"""冻结后的探索性单关节限力强度试验，不参与选模或正式盲测。
用法：PYTHONPATH=. .venv/bin/python scripts/round3_calf.py
"""
import json
import numpy as np
import torch
from src.round3.evaluation import evaluate, R3
from src.round3.protocol import START, SEEDS
from scripts.round3_stats import csvout, rms

FOLDER = R3/'calf'
LEGS = ('FL','FR','RL','RR')
RATES = [.22,.25,.32,.4,.55]
FACTORS = [(leg,rate) for leg in range(4) for rate in RATES]
N = 32
T = 310
STUDY = 5219672
SIMPLE = ['baseline','raw01','feedback']
MATCHED = ['full','fixed','r2_full','01','11','01_blind_d','11_blind_d','11_full']


def generate():
    rng = np.random.default_rng(STUDY)
    cmd = rng.uniform([.25,-.20,-.30],[.8,.20,.30],(N,3)).astype(np.float32)
    ids = rng.integers(0,2**31-1,N,dtype=np.int32)
    events = rng.integers(85,126,N)
    b = N*len(FACTORS)
    p = np.broadcast_to(np.array([0,0,0,1,1,0,-1],np.float32),(T,b,7)).copy()
    for i,(leg,rate) in enumerate(FACTORS):
        for j,t in enumerate(events):
            p[t:,N*i+j,[3,5,6]]=[rate,leg,2]
    return np.tile(cmd[None],(T,len(FACTORS),1)), np.tile(ids,len(FACTORS)), p, np.tile(events,(len(FACTORS),1)).reshape(-1,1)


def read(name,seed):
    with np.load(FOLDER/f'{name}-{seed}.npz') as data:
        post = data['event']-START+np.arange(150)
        rows = np.arange(len(post))[:,None]
        y = data['out'][post,rows]
        e = y[:,:,:3]-data['cmd'][post,rows]
        d = data['obs'][post,rows,30:42]
        du = data['du'][post,rows]
        # 统计各腿小腿对应通道，索引在评估侧根据本实验分组生成。
        channel = np.repeat([3*leg+2 for leg,rate in FACTORS], N)
        calf = d[rows,np.arange(150),channel[:,None]]
        torque = y[rows,np.arange(150),5+channel[:,None]]
        limits = np.repeat([45.43*rate for leg,rate in FACTORS],N)
        assert (np.abs(torque)<=limits[:,None]+1.e-4).all()
        val = dict(xy=rms(e[:,:,:2],(1,2)),early=rms(e[:,:20,:2],(1,2)),late=rms(e[:,-50:,:2],(1,2)),
                   yaw=rms(e[:,:,2],1), d=rms(calf,1), tilt=rms(y[:,:,3:5],(1,2)),
                   clip=(np.abs(torque)>=limits[:,None]-.001).mean(1), fall=y[:,:,20].max(1),
                   action=np.max(abs(du),2).mean(1))
        return {k:v.reshape(len(FACTORS),N) for k,v in val.items()}


def analyze():
    out = {}
    rows = []
    for name in SIMPLE+MATCHED:
        raw = [read(name,s) for s in (SEEDS[:1] if name in SIMPLE else SEEDS)]
        x = {k:np.mean([r[k] for r in raw],0) for k in raw[0]}
        out[name] = x['xy']
        for i,(leg,rate) in enumerate(FACTORS):
            rows.append(dict(method=name,leg=LEGS[leg],rate=rate,**{k:v[i].mean() for k,v in x.items()}))
    csvout(FOLDER/'summary.csv',rows)
    samples = np.random.default_rng(735903).integers(0,N,(4000,N))
    pairs = []
    for a,b in [('full','baseline'),('full','fixed'),('full','r2_full'),('baseline','raw01'),
                ('11','01'),('11_full','01_blind_d'),('11_full','11_blind_d')]:
        for i,(leg,rate) in enumerate(FACTORS):
            d = out[a][i]-out[b][i]
            lo,hi = np.percentile(d[samples].mean(-1),[2.5,97.5])
            pairs.append(dict(test=a,ref=b,leg=LEGS[leg],rate=rate,diff=d.mean(),lo=lo,hi=hi))
    csvout(FOLDER/'paired.csv',pairs)


if __name__ == '__main__':
    torch.set_num_threads(1)
    FOLDER.mkdir()
    lock = json.loads((R3/'lock.json').read_text())
    plan = generate()
    for name in SIMPLE+MATCHED:
        for s in (SEEDS[:1] if name in SIMPLE else SEEDS):
            evaluate(FOLDER,name,s,N,plan,lock['cfg'])
    analyze()
