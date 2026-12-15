# Copyright (c) 2026-2027 zh
"""单环境同步测时。运行 python scripts/time_round2.py logs/round2/v1。"""
import sys
import time
import ctypes as ct
from pathlib import Path
import json
import numpy as np
import torch
from agents.supermimic.response2 import Controller
from src.round2.protocol import load_actor,design
from src.round2.control import Policy,Go2DeploymentObservation
from src.round2.physics import Pool


def run(root,device,lock):
    n=1
    pool=Pool(n,threads=1)
    selector=Controller(str(root/'models'/'31'/lock['arm']/'student.pt'),n,device,'full',
                        lock['probe'],**lock['kwargs'])
    selector.timing=True
    actor=load_actor(device,root/'actor.pt')
    policy=Policy(actor,selector)
    cmd,ids,params,_=design(n,8432,625)
    cmd=torch.tensor(cmd[7:8],device=device)
    x,_,_=pool.advance(params[0,7:8],seeds=ids[7:8])
    clock=time.perf_counter_ns
    raw=[]
    for t in range(620):
        start=clock()
        packet=Go2DeploymentObservation(torch.as_tensor(x,device=device),cmd)
        action,_=policy.act(packet)
        a=action.cpu().numpy()
        end=clock()
        x,_,_=pool.advance(params[t,7:8],a)
        # 单线程四个传感子步的保守计时，包含完整 MuJoCo 物理仿真与接口开销。
        finish=clock()
        raw.append(dict(**selector.ms,decision=(end-start)/1e6,
                        physics_sensing=(finish-end)/1e6,end_to_end=(finish-start)/1e6))
    pool.close()
    summary={k:np.percentile([row[k] for row in raw[100:]],[50,95,99]).tolist() for k in raw[0]}
    print(device,summary,flush=True)
    return dict(summary=summary,measurements=raw)


if __name__=='__main__':
    torch.set_num_threads(1)
    root=Path(sys.argv[1])
    lock=json.loads((root/'blind/lock.json').read_text())['locked']
    result={d:run(root,d,lock) for d in ('cpu','cuda:0')}
    (root/'timing.json').write_text(json.dumps(result,indent=2))
