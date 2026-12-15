# Copyright (c) 2026-2027 zh
"""冻结检查点与配对试验参数。"""
import torch
import numpy as np
from agents.supermimic.config import SuperMimicConfig
from agents.supermimic.interfaces import AlgorithmSpec
from agents.supermimic.policy import make_actor
from .physics import ROOT, LOG, F

CASES=['clean','center5','side5','weak','slip','load_weak','load_slip','add5','shift','cut','ice','double']
BASE=np.array([0,0,0,1,1],F)
R1=next(ROOT.glob('logs/pace_flat_round1_v2/pace_go2_flat/*/model_10000.pt'))
ORIG=next(ROOT.glob('model/*/model_10000.pt'))


def load_actor(device, path=R1):
    ck=torch.load(path,map_location='cpu',weights_only=False)
    actor=make_actor(AlgorithmSpec(**ck['spec']),SuperMimicConfig(**ck['config']))
    actor.load_state_dict(ck['actor'])
    return actor.to(device).eval().requires_grad_(False)


def design(n,seed,steps=270,train=False):
    rng=np.random.default_rng(seed)
    count=n if train else n*len(CASES)
    cmds=rng.uniform([.25,-.20,-.30],[.80,.20,.30],(count,3)).astype(F)
    seeds=rng.integers(0,2**31-1,count,dtype=np.int32)
    event=rng.integers(85,126,count) if not train else rng.integers(35,105,count)
    params=np.broadcast_to(BASE,(steps,count,5)).copy()
    for i in range(count):
        if train:
            values=rng.uniform([0,-.08,-.10,.25,.25],[10,.08,.10,1,1]).astype(F)
            if i%4==0: values[1:3]=0
            if i%3==0: values[3]=1
            if i%5<=1: values[4]=1
            if i%7<2: values[:3]=0
            if i%2==0: event[i]=0
            if i%6==1: params[:event[i],i,0]=values[0]
            params[event[i]:,i]=values
            continue
        k=i//n
        if k<7: event[i]=0
        if k==8: params[:,i,0]=5
        s=params[event[i]:,i]
        if k in (1,2,5,6,7,8,11): s[:,0]=5
        if k in (2,8): s[:,2]=.09
        if k in (3,5,9): s[:,3]=.25
        if k in (4,6,10): s[:,4]=.25
        if k==11: params[event[i]+50:,i,3]=.25
    return cmds,seeds,params,event
