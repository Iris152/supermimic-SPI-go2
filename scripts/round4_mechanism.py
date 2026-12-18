# Copyright (c) 2026-2027 zh
"""事后机制诊断。仅读取已锁定物理测点，切断特定预测路径或错配同期误差，不重选模型。
用法：PYTHONPATH=. .venv/bin/python scripts/round4_mechanism.py
"""
import csv
import numpy as np
import torch

from agents.supermimic.transfer4 import Transfer
from src.round4.evaluation import ROOT
from src.round4.protocol import CASES, GROUPS, SEEDS
from src.round4.port import SensorPort

ARMS = ['full','prior','permute','only_xy','only_motor','only_gyro_dq','no_box','no_trunk_response']


@torch.no_grad()
def predict(m,port,history,vertical,ready,z,u):
    enc = m.encode(history,port(history,vertical),ready)
    code = enc[2]
    one = torch.ones_like(code[:,:3,0])
    pieces = []
    for name in ARMS:
        e = code.clone()
        if name=='permute':
            # 同一时刻和同一相位，移至相隔 13 个工况的另一母轨迹。
            e = e.roll(13*4,0)
        if name=='only_xy':
            e[...,2:] = 0
        if name=='only_motor':
            e[...,:17] = 0
        if name=='only_gyro_dq':
            e[...,:2] = 0
            e[...,17:] = 0
        parts = m.parts((*enc[:2],e,*enc[3:]),z,one*float(name!='prior'),1.)
        if name=='no_box':
            parts = (*parts[:6],torch.zeros_like(parts[6]),parts[-1])
        inject = m.inject.clone()
        if name=='no_trunk_response':
            m.inject.zero_()
        pieces.append(torch.cat([m.predict(parts,q)[0] for q in u.split(16,dim=1)],dim=1))
        m.inject.copy_(inject)
    return torch.stack(pieces,1)


@torch.no_grad()
def sample(m,port,d):
    def gpu(key):
        return torch.as_tensor(d[key],device='cuda')
    h = gpu('history')
    z = gpu('z')
    cols = [0,*range(26,74)]
    # 与原分析一致地按 16 列复算，尾批补齐，避免不同矩阵分块的浮点顺序影响。
    a = gpu('u')[:,:74]
    packet = torch.cat((a,torch.zeros_like(a[:,:5])),1)
    y = predict(m,port,h,gpu('vertical'),gpu('ready'),z,packet)[:,:,cols]
    u = a[:,cols]
    # 先得到各反事实，再取全部物理标签。参考零扰动和 0.02、0.05 正负轴。
    actual = gpu('truth')[:,None,cols,:,:17]
    np.testing.assert_allclose(y[:,0].cpu().numpy(),d['pred'][:,0,cols],atol=1.e-6)
    def cost(a):
        return m.cost(a.flatten(0,1),h[:,-1,62:65].repeat_interleave(a.size(1),0),
                      u.repeat_interleave(a.size(1),0),h[:,-1,79:91].repeat_interleave(a.size(1),0)).view(*a.shape[:3])
    def secant(a):
        j = cost(a)
        return (j[:,:,1:13]-j[:,:,13:25])/.04
    error = y-actual
    base = error[:,:,0,:,:2].square().mean((2,3)).sqrt()
    response = (error[:,:,1:,:,:2]-error[:,:,:1,:,:2]).square().mean((2,3,4)).sqrt()
    cos = torch.nn.functional.cosine_similarity(secant(y),secant(actual),dim=-1)
    # 机器人实际采用的最近三拍修正。秩只反映局部修正方向的线性覆盖，不等于系统可观测秩。
    s = torch.linalg.svdvals(h[:,-3:,79:91])
    rank = (s>.01).sum(-1)
    return dict(base=base,response=response,cos=cos,rank=rank,smin=s[:,-1],max_loss=z[:,:12].amax(-1))


def run():
    port = SensorPort().cuda()
    m = Transfer().cuda().eval()
    chunks = []
    for seed in SEEDS:
        ck = torch.load(ROOT/f'world/{seed}/tune.pt',map_location='cpu',weights_only=True)
        m.load_state_dict(ck['weights'])
        for shard in range(6):
            directory = ROOT/f'gradient/formal/{seed}/{shard}'
            with np.load(directory/'mother.npz') as ref:
                for t in ref['ticks']:
                    with np.load(directory/f'step_{t}.npz') as d:
                        a = {k:v.cpu().numpy() for k,v in sample(m,port,d).items()}
                    chunks.append(dict(**a,ids=ref['ids'],case=np.repeat(CASES,4),time=t-ref['events'][:,0],
                                       seed=np.full(len(ref['ids']),seed)))
    x = {k:np.concatenate([r[k] for r in chunks]) for k in chunks[0]}
    assert len(x['ids'])==25200
    np.savez(ROOT/'mechanism.npz',**x,names=ARMS)
    cases = x['case']
    main = np.isin(cases,GROUPS['id']+GROUPS['combo']+GROUPS['ood'])
    masks = dict(main=main,ood=np.isin(cases,GROUPS['ood']),limited=main&(x['max_loss']>.05),
                 stress=np.isin(cases,GROUPS['stress']),low_rank=main&(x['rank']<3),
                 strong=main&(x['smin']>.06),early=main&(x['time']>=0)&(x['time']<=10)&(cases!='static'))
    out = []
    for key,mask in masks.items():
        assert mask.any()
        for i,name in enumerate(ARMS):
            row = dict(group=key,method=name,n=int(mask.sum()),low_rank=(x['rank'][mask]<3).mean(),
                       loss=(x['max_loss'][mask]>.05).mean())
            for field in ('base','response','cos'):
                row[field] = x[field][mask,i].mean()
            out.append(row)
    with (ROOT/'mechanism.csv').open('w') as f:
        w = csv.DictWriter(f,out[0])
        w.writeheader()
        w.writerows(out)
    print('Snapshots',len(x['ids']),'offline pathways',len(ARMS))


if __name__=='__main__':
    torch.set_num_threads(1)
    run()
