# Copyright (c) 2026-2027 zh
"""第四轮匹配初始化与数据量学习曲线。
用法：PYTHONPATH=. .venv/bin/python scripts/train_round4.py --seconds 665
"""
import argparse
import csv
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from agents.supermimic.transfer4 import Transfer
from src.round2.protocol import R1
from src.round4.port import SensorPort, observation
from src.round4.protocol import TRAIN, VAL, SEEDS

ROOT = Path('logs/round4')
ARMS = ('tune','scratch','frozen','blind_d','tune1','scratch1','tune4','scratch4')
BATCH = 128
FRACTIONS = [8,8,8,8,1,1,4,4]


def prepare(blocks):
    port = SensorPort().cuda()
    data, ids = [], []
    for b in blocks:
        m = torch.load(ROOT/f'phases/{b}.pt',map_location='cuda',weights_only=True)
        h = m['h']
        x = port(h,m['vertical'])
        ids.append(m['source'][:,0].unique())
        data.append((h,x,m['fresh'],m['z'],m['u'],m['y'],observation(m['obs'])))
    ids = torch.cat(ids)
    assert len(ids.unique()) == len(ids)
    return tuple(torch.cat(v) for v in zip(*data)), ids


def scaled(error):
    e = F.smooth_l1_loss(error,torch.zeros_like(error),reduction='none')
    return .46*e[...,:2].mean()+.23*e[...,2].mean()+.08*e[...,3:5].mean()+.23*e[...,5:].mean()


def evaluate(m,data,mask):
    h,x,fresh,z,u,y,observed = data
    enc = m.encode(h,x,fresh)
    parts = m.parts(enc,z*mask[:,:1],mask[:,1:4],mask[:,4:])
    pred,response = m.predict(parts,u)
    sensor = m.forecast(response,enc[-2][:,None].expand(-1,u.size(1),-1),enc[-1][:,None])
    sense = F.smooth_l1_loss((sensor-observed)/m.sigma,torch.zeros_like(observed))
    absolute = scaled((pred-y)/m.spread)
    diff = (pred[:,1:]-pred[:,:1])-(y[:,1:]-y[:,:1])
    paired = scaled(diff/m.delta)
    def improvement(value):
        cost = m.cost(value,h[:,-1,62:65],u,h[:,-1,79:91])
        return cost[:,:1]-cost[:,1:]
    p,true = improvement(pred),improvement(y)
    slope = (p[:,:3]-p[:,3:])-(true[:,:3]-true[:,3:])
    scale = .010+(true[:,:3]-true[:,3:]).abs()
    matching = F.smooth_l1_loss(slope/scale,torch.zeros_like(slope))
    rank = (F.softplus(-true.sign()*p/.006)*((true.abs()/.006).clamp(max=1.))).mean()
    loss = 2.*absolute+1.35*paired+.28*sense+.08*matching+.04*rank
    metrics = torch.stack((loss,absolute,paired,sense,matching,rank))
    return metrics, (pred-y,diff,p,true)


@torch.no_grad()
def score(m,data):
    rows = []
    for batch in zip(*(v.split(512) for v in data)):
        values, (err,diff,p,y) = evaluate(m,batch,torch.ones(len(batch[0]),5,device='cuda'))
        hit = ((p*y)>0).float().mean()
        totals = torch.stack((hit,err[...,:2].square().mean(),err[...,2].square().mean(),
                             diff[...,:2].square().mean(),diff[...,2].square().mean(),
                             p.mean(),y.mean(),p.square().mean(),y.square().mean(),(p*y).mean()))
        rows.append(torch.cat((values,totals)))
    v = torch.stack(rows).mean(0)
    metric = 2.*v[1]+1.35*v[2]+.15*(1.-v[6])+.08*v[4]
    corr = (v[15]-v[11]*v[12])/((v[13]-v[11]**2)*(v[14]-v[12]**2)).sqrt()
    return torch.cat((metric[None],v[1:7],v[7:11].sqrt(),corr[None]))


class Fit:
    def __init__(self,seed,arm,n,source,stats,root):
        self.seed,self.arm,self.n = seed,arm,n
        self.path = root/str(seed)/arm
        self.path.parent.mkdir(exist_ok=True,parents=True)
        torch.manual_seed(seed)
        self.m = m = Transfer(arm!='blind_d').cuda()
        # 随机对照继承相同的物理量纲与归一化，不继承动力学权重。
        m.xm.copy_(source['input_norm.mean'])
        m.xs.copy_(source['input_norm.var'].sqrt()+1.e-6)
        m.ym.copy_(source['output_norm.mean'])
        m.ys.copy_(source['output_norm.var'].sqrt()+1.e-6)
        m.hm.copy_(stats[0])
        m.hs.copy_(stats[1])
        if not arm.startswith('scratch'):
            m.net.load_state_dict({k[4:]:v for k,v in source.items() if k.startswith('net.')})
        m.net.requires_grad_(arm!='frozen')
        groups = [dict(params=[p for k,p in m.named_parameters() if not k.startswith('net.')],lr=.00065)]
        if arm!='frozen':
            groups.append(dict(params=list(m.net.parameters()),lr=.00018))
        self.optim = torch.optim.AdamW(groups,weight_decay=.001,fused=True,capturable=True)
        self.best = float('inf')

    def step(self,batch,mask):
        self.optim.zero_grad(set_to_none=True)
        metrics,_ = evaluate(self.m,batch,mask)
        metrics[0].backward()
        torch.nn.utils.clip_grad_norm_(self.m.parameters(),2.)
        self.optim.step()
        return metrics.detach()

    def record(self,step,seconds,train,valid):
        keys = ['loss','abs','pair','obs','slope','rank']
        cols = ['selection','abs','pair','obs','slope','rank','hit','xy','yaw','dxy','dyaw','pearson']
        info = dict(step=step, seconds=seconds, **{'train_'+k:v for k,v in zip(keys,train)}, **dict(zip(cols,valid)))
        if not torch.isfinite(torch.tensor(list(info.values()))).all():
            raise FloatingPointError(info)
        with self.path.with_suffix('.csv').open('a') as stream:
            out = csv.DictWriter(stream,info)
            if stream.tell()==0:
                out.writeheader()
            out.writerow(info)
        if info['selection']<self.best:
            self.best = info['selection']
            torch.save(dict(arm=self.arm,seed=self.seed,n=self.n,step=step,weights=self.m.state_dict()),
                       self.path.with_suffix('.pt'))
            self.path.with_suffix('.json').write_text(json.dumps(info,indent=2))
        print(self.seed,self.arm,step,round(seconds,3),*['%.7g'%v for v in valid],flush=True)


def train(args):
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.73)
    torch.set_float32_matmul_precision('highest')
    source = torch.load(R1,map_location='cpu',weights_only=False)['world_model']
    root = args.output
    root.mkdir(parents=True)
    data, ids = prepare(TRAIN)
    val, test = prepare(VAL[:1])
    assert not torch.isin(ids,test).any()
    seeds = SEEDS[:1] if args.smoke else SEEDS
    # 每个数据量使用该训练子集自己的统计，所有初始化的键和抽样次序相同。
    stats = {}
    sizes = sorted(set(FRACTIONS))
    for n in sizes:
        feats = Transfer.features(data[0][:len(data[0])*n//8,-1])
        stats[n] = feats.mean(0),feats.std(0).clamp_min(.005)
    runs = [[Fit(s,k,n,source,stats[n],root) for k,n in zip(ARMS,FRACTIONS)] for s in seeds]
    flat = [run for group in runs for run in group]
    meta = dict(args=vars(args),arms=ARMS,sizes=FRACTIONS,seeds=seeds,source=R1,train=TRAIN,val=VAL[0],
                train_size=len(data[0]),val_size=len(val[0]),batch=BATCH,interval=250,
                torch=str(torch.__version__),lr=[.00065,.00018],init_steps=4)
    (root/'config.json').write_text(json.dumps(meta,default=str,indent=2))
    print(meta,flush=True)
    random = torch.Generator(device='cuda').manual_seed(41411)
    idx = torch.empty(len(seeds),BATCH,dtype=torch.long,device='cuda')
    mask = torch.empty(len(seeds),BATCH,3,device='cuda')
    def draw():
        idx.random_(len(data[0]),generator=random)
        mask.uniform_(generator=random)
    def iteration():
        result = []
        for i,group in enumerate(runs):
            batch = {n:tuple(a.index_select(0,idx[i]%(len(a)*n//8)) for a in data) for n in sizes}
            # 零证据、短记忆、无创新或无额外历史均有训练支持。
            m = mask[i]
            aug = torch.stack((m[:,0]<.75,m[:,1]<.55,m[:,1]<.64,m[:,1]<.78,m[:,2]<.75),1).float()
            result.extend(run.step(batch[run.n],aug) for run in group)
        return torch.stack(result)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            draw()
            iteration()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        metrics = iteration()
    step,seconds = 4,0.
    while (step < args.steps if args.steps else seconds < args.seconds):
        reps = min(250,args.steps-step) if args.steps else 250
        acc = torch.zeros_like(metrics)
        torch.cuda.synchronize()
        start = time.monotonic()
        for _ in range(reps):
            draw()
            graph.replay()
            acc.add_(metrics)
        result = (acc/reps).cpu().tolist()
        seconds += time.monotonic()-start
        step += reps
        validation = torch.stack([score(run.m,val) for run in flat]).cpu().tolist()
        for run,train_log,valid in zip(flat,result,validation,strict=True):
            run.record(step,seconds,train_log,valid)
    summary = dict(steps=step,seconds=seconds,peak_bytes=torch.cuda.max_memory_reserved())
    (root/'summary.json').write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=ROOT/'world')
    p.add_argument('--seconds',type=float,default=665.)
    p.add_argument('--steps',type=int,default=0)
    p.add_argument('--smoke',action='store_true')
    train(p.parse_args())
