# Copyright (c) 2026-2027 zh
"""传感器移植检查。运行 python scripts/round2_pilot.py。"""
import time
import numpy as np
import torch
from src.round2.protocol import design,load_actor,CASES,R1,ORIG
from src.round2.physics import Pool
from src.round2.control import Policy, Go2DeploymentObservation


def pilot(n,mode,device,noise=1.,path=R1):
    cmd,ids,par,event=design(n,719)
    agent=Policy(load_actor(device,ORIG if mode==2 else path))
    commands=torch.tensor(cmd,device=device)
    pool=Pool(len(ids),mode)
    x,y,_=pool.advance(par[0],seeds=ids,noise=noise)
    data=[]
    start=time.monotonic()
    for t in range(260):
        a,_=agent.act(Go2DeploymentObservation(torch.tensor(x,device=device),commands))
        x,y,_=pool.advance(par[t],a.cpu().numpy())
        data.append(np.c_[y[:,:3]-cmd,y[:,20:22],x[:,54:56]-y[:,:2],x[:,56:59],x[:,30:42]])
    z=np.stack(data).reshape(260,12,n,-1)
    print(f'mode={mode} noise={noise} elapsed={time.monotonic()-start:.2f}s')
    print('case rmse(all) rmse(after50) yaw fall minheight v_est rel slip support d_std')
    for k,name in enumerate(CASES):
        s=z[50:,k]
        print(name,*np.round([np.mean(z[:,k,:,:2]**2)**.5,np.mean(s[:,:,:2]**2)**.5,np.mean(s[:,:,2]**2)**.5,
              z[:,k,:,3].max(0).mean(),s[:,:,4].min(),np.mean(s[:,:,5:7]**2)**.5,
              *s[:,:,7:10].mean((0,1)),s[:,:,10:].std()],4))
    pool.close()


if __name__=='__main__':
    torch.set_num_threads(1)
    for mode in [0,1,2]:
        pilot(8,mode,'cuda:0')
