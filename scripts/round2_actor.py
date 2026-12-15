# Copyright (c) 2026-2027 zh
"""离线传感分布适配与开发集选择。运行 python scripts/round2_actor.py logs/round2/v1。"""
import json
import sys
from pathlib import Path
import torch
import numpy as np

from src.round2.control import Policy,Go2DeploymentObservation,frame,push
from src.round2.physics import Pool
from src.round2.protocol import design,R1,load_actor,CASES

DEVICE='cuda:0'


@torch.no_grad()
def samples(n,seed,actor,noise):
    cmd,seeds,spec,_=design(n,seed,steps=155,train=True)
    pool=Pool(n)
    obs,metrics,physical=pool.advance(spec[0],seeds=seeds,noise=noise,teacher=True)
    policy=Policy(actor)
    command=torch.tensor(cmd,device=DEVICE)
    xdata,labels=[],[]
    ideal=None
    for step in range(155):
        x=torch.tensor(obs,device=DEVICE)
        base=policy.propose(Go2DeploymentObservation(x,command))
        # 离线复原当前无延迟运动学，仅用于对齐前三十个观测通道，扰动保持传感版本。
        truth=x.clone()
        truth[:,:3]=torch.tensor(physical[:,22:25],device=DEVICE)
        truth[:,3:6]=torch.tensor(metrics[:,[3,4,22]],device=DEVICE)
        truth[:,6:18]=torch.tensor(physical[:,7:19],device=DEVICE)
        truth[:,18:30]=torch.tensor(physical[:,25:37],device=DEVICE)
        ideal=push(ideal,frame(truth,command,policy.previous,step),step,5)
        xdata.append(policy.history)
        labels.append(actor(ideal))
        action=policy.commit(torch.zeros_like(base))
        obs,metrics,physical=pool.advance(spec[step],action.cpu().numpy(),teacher=True)
    pool.close()
    return torch.cat(xdata),torch.cat(labels)


@torch.no_grad()
def score(actor):
    cmd,ids,spec,_=design(32,12044,310)
    pool=Pool(len(ids))
    x,_,_=pool.advance(spec[0],seeds=ids)
    policy=Policy(actor)
    c=torch.tensor(cmd,device=DEVICE)
    data=[]
    for t in range(310):
        a,_=policy.act(Go2DeploymentObservation(torch.tensor(x,device=DEVICE),c))
        x,y,_=pool.advance(spec[t],a.cpu().numpy())
        data.append(np.c_[y[:,:3]-cmd,y[:,17],y[:,20]])
    pool.close()
    d=np.stack(data)
    e=d[50:]
    rmse=np.sqrt((e[:,:,:2]**2).mean((0,2))).reshape(12,-1).mean(1)
    return dict(linear=float(rmse.mean()),cases=rmse.tolist(),yaw=float(np.sqrt((e[:,:,2]**2).mean(0)).mean()),
                torque=float(np.sqrt(e[:,:,3].mean(0)).mean()),fall=float(d[:,:,4].max(0).mean()))


def main(out):
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(906)
    expert=load_actor(DEVICE)
    ref=score(expert)
    print('actor reference',ref,flush=True)
    train=[samples(160,3110+i,expert,s) for i,s in enumerate((.65,1.,1.5))]
    x,y=(torch.cat(a) for a in zip(*train))
    xv,yv=samples(96,11812,expert,1.)
    actor=load_actor(DEVICE).requires_grad_(True)
    optimizer=torch.optim.AdamW(actor.parameters(),lr=2e-5)
    best=float('inf')
    logs=[]
    for it in range(1,1801):
        ix=torch.randint(len(x),(512,),device=DEVICE)
        loss=(actor(x[ix])-y[ix]).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        if it%100==0:
            with torch.no_grad():
                val=(actor(xv)-yv).square().mean().item()
            logs.append([it,loss.item(),val])
            print('adapt',logs[-1],flush=True)
            if val<best:
                best=val
                best_state={k:v.cpu().clone() for k,v in actor.state_dict().items()}
    actor.load_state_dict(best_state)
    test=score(actor)
    print('adapted',test,flush=True)
    use=(test['linear']<ref['linear'] and test['fall']<=ref['fall']
         and test['yaw']<=1.05*ref['yaw'] and test['torque']<=1.05*ref['torque'])
    raw=torch.load(R1,map_location='cpu',weights_only=False)
    meta={k:raw[k] for k in ['spec','config']}
    torch.save(dict(meta,actor=best_state),out/'adapted.pt')
    torch.save(dict(meta,actor=best_state if use else raw['actor']),out/'actor.pt')
    info=dict(seed=906,train=[3110,3111,3112],validation=11812,dev=12044,curves=logs,
              ref=ref,adapt=test,use_adapted=use,cases=CASES)
    (out/'actor.json').write_text(json.dumps(info,indent=2))
    print('adapted selected',use,flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))
