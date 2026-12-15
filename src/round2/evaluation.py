# Copyright (c) 2026-2027 zh
"""平地开发与盲测。控制线程只得到传感包；日志、分叉和评分由评估器单向读取。"""
import json
import time
from pathlib import Path
import numpy as np
import torch
from agents.supermimic.response2 import Controller
from .control import Go2DeploymentObservation,Policy,executed,frame,push
from .protocol import load_actor,R1,ORIG,CASES,design
from .physics import Pool,F

DEVICE='cuda:0'
START=50
T=260
SEEDS=(31,41,51)
BLIND=912763


def instruments(x,cmd):
    return Go2DeploymentObservation(torch.as_tensor(x,device=DEVICE),cmd)


def arr(x):
    return x.detach().cpu().numpy()


@torch.no_grad()
def shadow(pool,policy,cmd,params,t,act,xnext,ynext,hor):
    """环境前 n 行为真实选择，后 n 行为同快照零修正。两臂未来五步维持原始反馈策略。"""
    n=len(cmd)
    actual=np.arange(n)
    backup=actual+2*n
    pool.fork(actual,backup)
    commands=cmd.repeat(2,1)
    hist=policy.history.repeat(2,1,1)
    last=executed(policy.current.repeat(2,1),act)
    x=xnext
    y=ynext
    steps=[]
    for j in range(hor):
        steps.append(y[:,:17])
        if j+1==hor:
            break
        f=torch.tensor(x,device=DEVICE)
        hist=push(hist,frame(f,commands,last,t+j+1),t+j+1,5)
        u=policy.actor(hist)
        last=executed(f,u)
        x,y,_=pool.advance(np.tile(params[t+j+1],(2,1)),arr(u))
    pool.fork(backup,actual)
    yy=np.stack(steps,1)
    return yy[:n],yy[n:]


def physical_cost(y,c,du,last):
    goal=np.pad(c,((0,0),(0,14)))
    w=np.array([12.5,12.5,1.5625,.625,.625]+[.05/(12*v*v) for v in [23.7,23.7,45.43]*4])
    return ((((y-goal[:,None])**2*w).sum(-1)*(.95**np.arange(y.shape[1]))).sum(1)+
            .32*(du**2).mean(-1)+.12*((du-last)**2).mean(-1))


def pack_summary(data, n):
    e=data['out'][:,:,:3]-data['cmd'][None]
    agg=lambda v:v.reshape(len(CASES),n).mean(-1)
    return dict(linear=agg(np.sqrt(np.mean(e[:,:,:2]**2,axis=(0,2)))).tolist(),
                yaw=agg(np.sqrt((e[:,:,2]**2).mean(0))).tolist(),
                torque=agg(np.sqrt(data['out'][:,:,17].mean(0))).tolist(),
                fall=agg(data['out'][:,:,20].max(0)).tolist(),
                gate=agg((np.abs(data['du']).max(-1)>0).mean(0)).tolist())


def evaluate(root, path, method, n, seed, *, checkpoint=None, noise=1., probe=0., shadow_h=0,
             kwargs=None, teacher=None):
    """前 1 s 使用相同传感 Actor 暖机，之后连续打分 5.20 s。变化时无重置。"""
    start=time.monotonic()
    cmd,ids,params,event=design(n,seed,START+T+6)
    b=len(ids)
    ctrl=load_actor(DEVICE,root/'actor.pt')
    policy=Policy(ctrl)
    selector=None
    if method in ('fixed','identify','full'):
        selector=Controller(str(checkpoint),b,DEVICE,method,probe,**(kwargs or {}))
    pool=Pool(b*(3 if shadow_h==6 else 2 if shadow_h else 1))
    c=torch.tensor(cmd,device=DEVICE)
    rows=np.arange(b)
    x,y,ph=pool.advance(params[0],seeds=ids,noise=noise,teacher=teacher is not None)
    stats={}
    for t in range(START+T):
        if t==START:
            mother=np.concatenate((x,y,arr(policy.history).reshape(b,-1),arr(policy.h).reshape(b,-1)),1)
            if method in ('round1','original'):
                policy.actor=load_actor(DEVICE,ORIG if method=='original' else R1)
                pool.mode=2 if method=='original' else 1
            policy.selector=selector
        packet=instruments(x,c)
        if teacher is not None and t>=START:
            policy.propose(packet)
            delta=teacher.select(ph,arr(policy.history),params[t],t)
            act=policy.commit(torch.tensor(delta,device=DEVICE))
            details={}
        else:
            act,details=policy.act(packet)
        if t<START:
            x,y,ph=pool.advance(params[t],arr(act),teacher=teacher is not None)
            continue
        du=arr(policy.delta)
        record={'du':du,'obs':x,'base':arr(policy.base)}
        for name,value in details.items():
            record[name]=arr(value)
        if shadow_h:
            pool.fork(rows,rows+b)
            aa=torch.cat((act,policy.base))
            xx,yy,_=pool.advance(np.tile(params[t],(2,1)),arr(aa))
            x,y=xx[:b],yy[:b]
            if shadow_h==6:
                ya,yb=shadow(pool,policy,c,params,t,aa,xx,yy,6)
            else:
                ya,yb=yy[:b,None,:17],yy[b:,None,:17]
            last=arr(policy.h[:,-1,79:91])
            record['actual_gain']=physical_cost(yb,cmd,np.zeros_like(du),last)-physical_cost(ya,cmd,du,last)
            ea=np.mean((ya[:,:,:2]-cmd[:,None,:2])**2,(1,2))
            eb=np.mean((yb[:,:,:2]-cmd[:,None,:2])**2,(1,2))
            record['actual_linear']=np.sqrt(eb)-np.sqrt(ea)
            record['shadow_y']=ya[:,-1,:3]
            record['zero_y']=yb[:,-1,:3]
        else:
            x,y,ph=pool.advance(params[t],arr(act),teacher=teacher is not None)
        record['out']=y
        record['sensed']=x[:,54:59]
        for k,v in record.items():
            stats.setdefault(k,[]).append(v)
    pool.close()
    data={k:np.stack(v) for k,v in stats.items()}
    data.update(cmd=cmd,ids=ids,event=event-START,params=params[START:START+T],mother=mother,shadow_h=shadow_h)
    assert all(np.isfinite(v).all() for v in data.values())
    assert np.abs(data['du']).max()<=.10001
    summary=pack_summary(data,n)
    summary.update(method=method,n=n,seed=seed,noise=noise,probe=probe,shadow=shadow_h,
                   checkpoint=str(checkpoint),kwargs=kwargs,seconds=time.monotonic()-start)
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez(path.with_suffix('.npz'),**data)
    path.with_suffix('.json').write_text(json.dumps(summary,indent=2))
    print(path.stem,*[round(float(np.mean(summary[k])),6) for k in ('linear','yaw','torque','fall','gate','seconds')],flush=True)
    return summary


def metric(s):
    return np.mean(s['linear'][1:])


def eligible(s,ref):
    return (s['linear'][0]<=ref['linear'][0]*1.05 and np.mean(s['yaw'])<=np.mean(ref['yaw'])*1.05
            and np.mean(s['torque'])<=np.mean(ref['torque'])*1.05 and sum(s['fall'])<=sum(ref['fall']))


def ck(root,seed,arm):
    return root/'models'/str(seed)/arm/'student.pt'


def develop(root,run):
    dst=root/run
    dst.mkdir()
    ref=evaluate(root,dst/'baseline','baseline',20,18293)
    configs=[
        dict(max_delta=.10,margin_scale=1.,bias_scale=1.),
        dict(max_delta=.08,margin_scale=.5,bias_scale=0.5),
        dict(max_delta=.06,margin_scale=1.,bias_scale=1.),
        dict(max_delta=.10,margin_scale=.3,bias_scale=1.5)]
    entries=[]
    for arm in ('distill','plain'):
        for j,kwargs in enumerate(configs):
            s=evaluate(root,dst/f'{arm}_{j}','full',20,18293,checkpoint=ck(root,31,arm),kwargs=kwargs)
            entries.append(dict(arm=arm,kwargs=kwargs,metric=metric(s),passes=bool(eligible(s,ref))))
    best=min(entries,key=lambda x:(not x['passes'],x['metric']))
    probes=[]
    for p in (.005,.01,.02):
        s=evaluate(root,dst/f'probe{int(p*1000)}','full',20,18293,checkpoint=ck(root,31,best['arm']),
                   kwargs=best['kwargs'],probe=p)
        probes.append(dict(probe=p,metric=metric(s),passes=bool(eligible(s,ref))))
    feasible=[p for p in probes if p['passes'] and p['metric']<best['metric']]
    best['probe']=min(feasible,key=lambda p:p['metric'])['probe'] if feasible else 0.
    (dst/'selection.json').write_text(json.dumps(dict(best=best,grid=entries,probes=probes),indent=2))
    print('selection',best,flush=True)


def blind(root,run,destination,n):
    locked=json.loads((root/run/'selection.json').read_text())['best']
    dst=root/destination
    dst.mkdir()
    (dst/'lock.json').write_text(json.dumps(dict(locked=locked,n=n,seed=BLIND,train_seeds=SEEDS,
        start=START,T=T,cases=CASES,method='ratio of macro means on 11 disturbances'),indent=2))
    for method in ('baseline','original','round1'):
        evaluate(root,dst/method,method,n,BLIND)
    from .teacher import Teacher
    evaluate(root,dst/'teacher','teacher',n,BLIND,teacher=Teacher(DEVICE))
    kwargs=locked['kwargs']
    for seed in SEEDS:
        path=ck(root,seed,locked['arm'])
        for method in ('full','fixed','identify','other'):
            other=ck(root,seed,'plain' if locked['arm']=='distill' else 'distill')
            chosen=other if method=='other' else path
            evaluate(root,dst/f'{method}_{seed}','full' if method=='other' else method,n,BLIND,
                     checkpoint=chosen,kwargs=kwargs,probe=locked['probe'],
                     shadow_h=6 if method=='full' else 1)
        # 无探测的直接对照，分离梯度优化、主动激励与辨识的作用。
        if locked['probe']:
            for stage in ('fixed','identify'):
                evaluate(root,dst/f'passive_{stage}_{seed}',stage,n,BLIND,
                         checkpoint=path,kwargs=kwargs,probe=0.,shadow_h=1)
        for label,override in [('bias',dict()),('gain',dict(bias_scale=0.,fast=0.))]:
            evaluate(root,dst/f'{label}_{seed}','full',n,BLIND,checkpoint=path,probe=locked['probe'],
                     kwargs=dict(kwargs,**override,gain_scale=float(label=='gain')),shadow_h=1)
    for p in (0.,.005,.01,.02):
        if p==locked['probe']:
            continue
        evaluate(root,dst/f'probe{int(p*1000)}','full',n,BLIND,checkpoint=ck(root,31,locked['arm']),
                 kwargs=kwargs,probe=p,shadow_h=1)
    for label,scale in [('half',.5),('twice',2.)]:
        evaluate(root,dst/f'{label}_base','baseline',n,BLIND,noise=scale)
        evaluate(root,dst/f'{label}_full','full',n,BLIND,noise=scale,checkpoint=ck(root,31,locked['arm']),
                 kwargs=kwargs,probe=locked['probe'],shadow_h=1)
