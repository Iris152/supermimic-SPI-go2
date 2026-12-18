# Copyright (c) 2026-2027 zh
"""一台仿真机器人上测整段决策以及分段同步开销。用法：PYTHONPATH=. .venv/bin/python scripts/round4_timing.py"""
import json
from time import perf_counter

import numpy as np
import torch

from src.round2.control import Go2DeploymentObservation
from src.round4.evaluation import ROOT,observe,setup,arr
from src.round4.physics import Pool
from src.round4.protocol import START,schedule


def measure(device,cfg):
    cmd,ids,p,_ = schedule(1,497830,1150,True,['series'])
    actor,ctrl,_ = setup('full',401,1,device,cfg)
    ctrl.timing = True
    pool = Pool(1,threads=1)
    obs,_,_ = pool.advance(p[0],seeds=ids)
    values = []
    for t in range(len(cmd)):
        s = perf_counter()
        if t==START:
            actor.selector = ctrl
        if t>=START:
            observe(ctrl,pool,1,device,True)
        action = actor.act(Go2DeploymentObservation(torch.as_tensor(obs,device=device),
                           torch.as_tensor(cmd[t],device=device)))[0]
        a = arr(action)
        decision = perf_counter()
        obs,_,_ = pool.advance(p[t],a)
        end = perf_counter()
        if t>=150:
            row = dict(**ctrl.ms,decision=(decision-s)*1000,physics=(end-decision)*1000,total=(end-s)*1000)
            values.append(list(row.values()))
    pool.close()
    raw = np.array(values)
    assert np.isfinite(raw).all()
    np.savez(ROOT/f'timing_{device}.npz',ms=raw,names=list(row))
    return {k:[*np.percentile(raw[:,j],[50,95,99,100]).tolist(),int((raw[:,j]>20).sum())] for j,k in enumerate(row)}


if __name__=='__main__':
    torch.set_num_threads(1)
    cfg = json.loads((ROOT/'lock.json').read_text())['cfg']
    table = {device:measure(device,cfg) for device in ['cpu','cuda']}
    (ROOT/'timing.json').write_text(json.dumps(table,indent=2))
    print(table)
