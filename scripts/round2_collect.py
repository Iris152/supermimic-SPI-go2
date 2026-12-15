# Copyright (c) 2026-2027 zh
"""配对物理监督采集。运行 python scripts/round2_collect.py logs/round2/v1。"""
import sys
import time
from pathlib import Path
import torch
import numpy as np
from src.round2.control import Policy, Go2DeploymentObservation, frame, push, executed
from src.round2.physics import Pool
from src.round2.protocol import load_actor,design
from src.round2.teacher import Teacher

DEVICE='cuda:0'


def directions(rng,n):
    raw=rng.normal(size=(n,2,12))
    raw/=np.max(abs(raw),axis=2,keepdims=True)
    return torch.tensor(raw*rng.uniform(.015,.10,(n,2,1)),device=DEVICE,dtype=torch.float32)


def branches(pool,policy,cmd,spec,t,teacher,rng):
    n=len(cmd)
    r=directions(rng,n)
    u=torch.stack((torch.zeros_like(teacher),teacher,-teacher,r[:,0],-r[:,0],r[:,1],-r[:,1]),1)
    k=u.shape[1]
    pool.fork(np.tile(np.arange(n),k-1),np.arange(n,n*k))
    hist=policy.history.repeat(k,1,1)
    c=cmd.repeat(k,1)
    x=policy.current.repeat(k,1)
    outputs=[]
    for j in range(6):
        a=policy.actor(hist)
        if j==0:
            a=a+u.transpose(0,1).reshape(-1,12)
        o,y,_=pool.advance(np.tile(spec[t+j],(k,1)),a.detach().cpu().numpy())
        outputs.append(y[:,:17].reshape(k,n,17).transpose(1,0,2))
        prev=executed(x,a)
        x=torch.tensor(o,device=DEVICE)
        if j==0:
            first=x.reshape(k,n,62).transpose(0,1).cpu()
        hist=push(hist,frame(x,c,prev,t+j+1),t+j+1,5)
    return (policy.h.cpu(),u.cpu(),torch.from_numpy(np.stack(outputs,2)),teacher.cpu(),first),hist[:n],o[:n]


@torch.no_grad()
def collect(pool,model,teacher,n,seed,noise):
    cmd,seeds,spec,events=design(n,seed,steps=180,train=True)
    rng=np.random.default_rng(seed+555)
    policy=Policy(model)
    cmd=torch.tensor(cmd,device=DEVICE)
    o,_,ph=pool.advance(spec[0],seeds=seeds,noise=noise,teacher=True)
    data=[]
    # 第 7 支以外的副本用于保存母轨迹，干预后母轨迹继续独立滚动。
    mother=np.arange(n); backup=mother+7*n
    for t in range(172):
        x=torch.tensor(o,device=DEVICE)
        base=policy.propose(Go2DeploymentObservation(x,cmd))
        if t>=12 and (t-12)%5==0:
            pool.fork(mother,backup)
            du=teacher.select(ph,policy.history.cpu().numpy(),spec[t],t)
            record,_,_=branches(pool,policy,cmd,spec,t,torch.tensor(du,device=DEVICE),rng)
            pool.fork(backup,mother)
            data.append((*record,torch.tensor(np.c_[seeds,np.full(n,t),events,spec[t]],dtype=torch.float64)))
        # 一部分母轨迹使用离线教师的建议形成有小修正历史的训练覆盖。
        perturb=directions(rng,n)[:,0]*torch.tensor(rng.choice([0.,0.,.1,.35],(n,1)),dtype=x.dtype,device=DEVICE)
        if t>=12 and (t-12)%5==0:
            use=torch.tensor(rng.random((n,1))<.45,device=DEVICE)
            perturb=torch.where(use,torch.tensor(du,device=DEVICE),perturb)
        action=policy.commit(perturb)
        o,_,ph=pool.advance(spec[t],action.cpu().numpy(),teacher=True)
    return [torch.cat(v) for v in zip(*data)]


def main(out):
    torch.set_num_threads(1)
    model=load_actor(DEVICE,out/'actor.pt')
    teacher=Teacher(DEVICE)
    n=320
    pool=Pool(n*8)
    for split,seed,levels in [('val',60131,[1.]),('train',40131,[1.,.65,1.35,1.,1.65,1.])]:
        runs=[]
        for i,s in enumerate(levels):
            start=time.monotonic()
            rows=collect(pool,model,teacher,n,seed+i,s)
            assert all(v.isfinite().all() for v in rows)
            print(split,seed+i,s,len(rows[0]),'elapsed',time.monotonic()-start,
                  'teacher abs mean',rows[3].abs().mean().item(),
                  'paired RMS',((rows[2][:,1,:,:3]-rows[2][:,0,:,:3])**2).mean().sqrt().item(),flush=True)
            runs.append(rows)
        pack={k:torch.cat(tensors) for k,tensors in zip(['h','u','y','teacher','obs','source'],zip(*runs))}
        torch.save(pack,out/(split+'.pt'))
    pool.close()


if __name__=='__main__':
    main(Path(sys.argv[1]))
