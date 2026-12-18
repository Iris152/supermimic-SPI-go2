# Copyright (c) 2026-2027 zh
"""独立开发阶段。校验门控边界、创新权重与冻结动力学条件修改。
用法：PYTHONPATH=. .venv/bin/python scripts/round4_extend.py
"""
import csv
import json
from pathlib import Path
import torch
import numpy as np
from agents.supermimic.transfer4 import Transfer
from scripts.train_round4 import prepare
from scripts.round4_run import ROOT,SEEDS,DEV,dev,config,summary,save


@torch.no_grad()
def probe():
    data,_ = prepare([48201])
    rows = []
    # 固定名义基座和几何。仅用已接收的法向载荷，测试是否可以将旧质量槽直接用作条件。
    for seed in SEEDS:
        ck = torch.load(ROOT/'world'/str(seed)/'tune.pt',weights_only=True,map_location='cpu')
        m = Transfer()
        m.load_state_dict(ck['weights'])
        m.cuda()
        for mass,alpha,slope in [(0,0,1),(0,.5,1),(0,1,1),(0,1.5,1),(0,2.,1),(.25,1,1),(.5,1,1),(1.,1,1),
                                 (0,1,.90),(0,1,1.10),(0,1,1.25)]:
            output = []
            for h,x,fresh,z,u,y,obs in zip(*(d.split(512) for d in data)):
                xi = x.clone()
                estimated = (z[:,12]*10.2).clamp(0.,7.)
                xi[:,-1,162] = mass*estimated/1.5
                xi[:,-1,149] = mass*estimated*.1/(7.+estimated)
                enc = m.encode(h,xi,fresh)
                part = m.parts(enc,z,torch.full_like(h[:,0,:3],alpha),1.)
                yhat = m.predict(part,u)[0]
                yhat = yhat[:,:1]+slope*(yhat-yhat[:,:1])
                def gains(v):
                    j = m.cost(v,h[:,-1,62:65],u,h[:,-1,79:91])
                    return j[:,:1]-j[:,1:]
                e = (yhat-y)[...,:3]
                output.append((e[:,0],e[:,1:]-e[:,:1],gains(yhat),gains(y)))
            e,d,p,q = [torch.cat(v) for v in zip(*output)]
            for key,sel in [('all',torch.ones_like(p[:,0],dtype=torch.bool)),('loaded',data[3][:,12]>.26)]:
                row = dict(seed=seed,group=key,mass=mass,alpha=alpha,slope=slope,
                           xy=float(e[sel,:,:2].square().mean().sqrt()),dxy=float(d[sel,...,:2].square().mean().sqrt()),
                           dyaw=float(d[sel,...,2].square().mean().sqrt()),hit=float((p[sel]*q[sel]>0).float().mean()),
                           corr=float(torch.corrcoef(torch.stack((p[sel].flatten(),q[sel].flatten())))[0,1]))
                rows.append(row)
    with (ROOT/'extension.csv').open('x') as f:
        writer=csv.DictWriter(f,rows[0])
        writer.writeheader()
        writer.writerows(rows)


def extend():
    probe()
    chosen = json.loads((ROOT/'development/selection.json').read_text())['cfg']
    plans = [(r,1.) for r in (1.,1.5,2.,2.5,3.,4.,6.,8.)]+[(2.,a) for a in (.5,1.5,2.)]
    results = []
    for i,(r,a) in enumerate(plans):
        cfg = dict(chosen,risk=r,alpha=a)
        d = dev(ROOT/f'extension/grid_{i}',cfg,401,24,DEV+3,['full'])
        results.append(dict(r=r,alpha=a,metrics=summary(d['full'])))
    # 强化门控时，若放行率不足 50%，或偏航、正常速度超出开发参考 5%，不作为候选。
    ref = results[0]['metrics']
    best = min((v for v in results if v['metrics'][3]>.50 and v['metrics'][4]==0.
                and v['metrics'][2]<1.05*ref[2] and v['metrics'][1]<1.05*ref[1]),key=lambda x:x['metrics'][0])
    finalists = [dict(chosen,risk=best['r'],alpha=best['alpha']),chosen]
    check = []
    for i,cfg in enumerate(finalists):
        table=[]
        for seed in SEEDS:
            d=dev(ROOT/f'extension/confirm_{i}_{seed}',cfg,seed,20,DEV+4,['full'])
            table.append(summary(d['full']))
        check.append(np.mean(table,0).tolist())
    use = int(check[0][0]>check[1][0] or check[0][1]>1.05*check[1][1] or check[0][2]>1.05*check[1][2])
    save(ROOT/'extension/decision.json',dict(sweep=results,comparison=check,cfg=finalists[use]))


if __name__=='__main__':
    torch.set_num_threads(1)
    extend()
