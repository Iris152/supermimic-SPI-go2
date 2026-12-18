# Copyright (c) 2026-2027 zh
"""闭环配对统计与事件窗口。用法：PYTHONPATH=. .venv/bin/python scripts/round4_stats.py closed"""
import csv
import json
from pathlib import Path
import sys

import numpy as np

from src.round4.evaluation import ROOT,REPEAT_ONCE
from src.round4.protocol import START,CASES,GROUPS,SEEDS

CATEGORIES = {'main':GROUPS['id']+GROUPS['combo']+GROUPS['ood'],**GROUPS,
              'external':['push_x','push_y','yaw','sustain','diagonal','pulse','roll','cargo_push','ice_push'],
              'payload':['static','mass','offset','forward','heavy','unload','ramp'],
              'friction':['grip','slick','high_mu','patch'],
              'motor':['leg_fl','leg_fr','leg_rl','leg_rr','one','multi','reverse']}
N_BOOT = 4000


def write(file,rows):
    with file.open('w') as stream:
        out = csv.DictWriter(stream,rows[0])
        out.writeheader()
        out.writerows(rows)


def recovery(dist):
    # 连续五拍均方根低于固定 0.04 m/s，记录检测窗末端。未恢复的受限均值取窗口末。
    rolling = np.lib.stride_tricks.sliding_window_view(dist,5,axis=1)
    hit = np.square(rolling).mean(-1)<=.04**2
    ok = hit.any(-1)
    return ok.astype(float),np.where(ok,hit.argmax(-1)+5,dist.shape[1])*.02


def metrics(raw,cmd,event,n):
    out = raw['out']
    delta = raw['du']
    err = out[...,:3].astype(np.float64)-cmd
    xy = np.sqrt(np.square(err[...,:2]).mean(-1))
    mag = np.abs(delta).max(-1)
    def rms(x):
        return np.sqrt(np.square(x,dtype=np.float64).mean(0))
    values = dict(xy=rms(xy),yaw=rms(err[...,2]),late=rms(xy[-100:]),peak_error=xy.max(0),
                  tilt=rms(np.linalg.norm(out[...,3:5],axis=2)),torque=np.sqrt(out[...,17].mean(0)),
                  peak_tau=out[...,18].max(0),duty=out[...,19].mean(0),fall=out[...,20].max(0),
                  release=(mag>1.e-7).mean(0),mag=mag.mean(0),max_du=mag.max(0),
                  rough=np.sqrt(np.square(np.diff(delta,axis=0)).mean((0,2))))
    if 'reason' in raw:
        reason = raw['reason']
        values.update(reject_risk=(reason==4).mean(0),reject_gain=(reason==1).mean(0))
    rows = np.arange(len(event))
    active = event[:,0]>=0
    times = np.where(active,event[:,0]-START,60)
    trace = xy[times[:,None]+np.arange(-30,100),rows[:,None]]
    pre,after = trace[:,:30],trace[:,30:]
    ok,latency = recovery(after)
    post = dict(pre=np.sqrt(np.mean(pre**2,1)),peak=after.max(1),integral=.02*after.sum(1),
                post=np.sqrt(np.mean(after**2,1)),early=np.sqrt(np.mean(after[:,:15]**2,1)),
                success=ok,recover=latency)
    values.update({k:np.where(active,v,np.nan) for k,v in post.items()})
    return {k:v.reshape(len(CASES),n) for k,v in values.items()},trace.reshape(len(CASES),n,-1)


def each_event(raw,cmd,event,n):
    xy = np.sqrt(np.mean(np.square(raw['out'][...,:2]-cmd[...,:2]),-1))
    rows = []
    for col in range(4):
        for i,c in enumerate(CASES):
            sl = slice(i*n,(i+1)*n)
            steps = event[sl,col]-START
            if steps.min()<0:
                continue
            data = []
            for j,t in enumerate(steps):
                # 完整轨迹从每次事件重新计时，记录窗长和删失；不人为截断实际后续事件。
                y = xy[t:t+100,i*n+j]
                ok,r = recovery(y[None])
                data.append([len(y),float(y.max()),.02*float(y.sum()),ok[0],r[0]])
            a = np.array(data)
            rows.append(dict(case=c,event=col+1,window=a[:,0].mean()*.02,censored=int((a[:,0]<100).sum()),
                             peak=a[:,1].mean(),integral=a[:,2].mean(),success=a[:,3].mean(),restricted=a[:,4].mean()))
    return rows


def bootstrap(x,draw):
    # 同一工况内按物理母场景整簇重采样，保留配对方法和全部三训练种子。
    indices = np.arange(x.shape[0])
    return x[indices[None,:,None],draw].mean((1,2))


def aggregate(stage):
    d = ROOT/stage
    spec = json.loads((ROOT/'lock.json').read_text())[stage]
    n = spec['n']
    with np.load(d/'schedule.npz') as reference:
        cmd,event,ids = reference['cmd'][START:],reference['event'],reference['ids']
    table,curves,report,details,seedtable,changes = {},{},[],[],[],[]
    # 无扰和静态不进入按事件统计，所有工况在自身组等权。
    mother = np.load(d/'pace-401.npz')['mother']
    for name in spec['methods']:
        data,trace = [],[]
        for seed in SEEDS[:1] if name in REPEAT_ONCE else SEEDS:
            base = d/f'{name}-{seed}'
            with np.load(base.with_suffix('.npz')) as q:
                assert np.array_equal(ids,q['ids'])
                if name!='original' and name[:2] not in ('00','01','10','11'):
                    np.testing.assert_array_equal(q['mother'],mother)
                values,t = metrics(q,cmd,event,n)
                if name in ('full','r3_full','pace','feedback','fixed','prior','scratch','01_blind_d'):
                    changes.extend([dict(method=name,seed=seed,**item) for item in each_event(q,cmd,event,n)])
            recorded = json.loads(base.with_suffix('.json').read_text())
            np.testing.assert_allclose(values['xy'].mean(1),recorded['xy'],atol=2.e-7)
            for key in ('reject_risk','reject_gain'):
                if key not in values:
                    values[key]=np.zeros((len(CASES),n))
            data.append(values)
            trace.append(t)
            for kind,cases in CATEGORIES.items():
                sel = [CASES.index(c) for c in cases]
                seedtable.append(dict(method=name,seed=seed,group=kind,xy=values['xy'][sel].mean(),yaw=values['yaw'][sel].mean()))
        arrays = {k:np.stack([v[k] for v in data]).astype(float) for k in values}
        np.savez(d/(name+'-metrics.npz'),**arrays)
        table[name] = {k:v.mean(0) for k,v in arrays.items()}
        curves[name] = np.stack(trace).mean(0)
        for kind,cases in {**CATEGORIES,**{'case_'+c:[c] for c in CASES}}.items():
            sel = [CASES.index(c) for c in cases]
            row = dict(method=name,group=kind)
            for key,v in table[name].items():
                part = v[sel]
                row[key] = np.nanmean(part) if np.isfinite(part).any() else ''
            row['worst_torque'] = arrays['peak_tau'][:,sel].max()
            row['largest_du'] = arrays['max_du'][:,sel].max()
            row['falls'] = int(arrays['fall'][:,sel].sum())
            report.append(row)
    np.savez(d/'aligned.npz',**curves)
    write(d/'summary.csv',report)
    write(d/'seeds.csv',seedtable)
    write(d/'events.csv',changes)
    rng = np.random.default_rng(403182)
    for group,cases in {**CATEGORIES,**{'case_'+c:[c] for c in CASES}}.items():
        sel = [CASES.index(c) for c in cases]
        draw = rng.integers(n,size=(N_BOOT,len(sel),n),dtype=np.int16)
        keys = ['xy','yaw','late','post','integral','peak','recover','success'] if group in CATEGORIES else ['xy']
        for metric in keys:
            valid = np.isfinite(table['full'][metric][sel,0])
            if not valid.any():
                continue
            row = np.asarray(sel)[valid]
            if metric=='xy':
                others = list(table)
            else:
                others = [v for v in ('full','fixed','prior','feedback','r3_full','scratch','pace','01_blind_d') if v in table]
            avg = {name:table[name][metric][row] for name in others}
            samples = {name:bootstrap(val,draw[:,valid]) for name,val in avg.items()}
            pairs = [('full',name) for name in others if name!='full']
            if metric=='xy':
                pairs.extend((a,b) for a,b in [('tune1','scratch1'),('tune4','scratch4'),('prior','fixed'),
                     ('response','prior'),('bias','prior'),('frozen','scratch'),('full','old_grad')] if a in avg and b in avg and (a,b) not in pairs)
            for a,b in pairs:
                x,y = samples[a],samples[b]
                av,bv = avg[a].mean(),avg[b].mean()
                low,high = np.percentile(x-y,[2.5,97.5])
                imp,lo,hi = '','',''
                if metric=='xy':
                    imp = (1.-av/bv)*100.
                    lo,hi = np.percentile((1.-x/y)*100,[2.5,97.5])
                details.append(dict(group=group,metric=metric,a=a,b=b,first=av,second=bv,
                                    diff=av-bv,low=low,high=high,improve=imp,lo=lo,hi=hi))
    write(d/'paired.csv',details)
    print(stage,'verified',len(report),'paired',len(details),'events',len(changes))


if __name__=='__main__':
    aggregate(sys.argv[1])
