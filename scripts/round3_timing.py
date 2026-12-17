# Copyright (c) 2026-2027 zh
"""单环境实际传感闭环时延，每个设备含独立预热和四段模型同步计时。
用法：PYTHONPATH=. .venv/bin/python scripts/round3_timing.py
"""
import json
import time
import numpy as np
import torch

from src.round2.control import Go2DeploymentObservation
from src.round3.physics import Pool
from src.round3.evaluation import R3, setup, arr
from src.round3.protocol import design, CASES


def timing(device, cfg):
    commands, seeds, spec, _ = design(1, 726137, 1170, varying=True)
    i = CASES.index('mixed')
    policy, ctrl, _ = setup('full', 301, 1, device, cfg)
    ctrl.timing = True
    pool = Pool(1, threads=1)
    x, _, _ = pool.advance(spec[0, i:i+1], seeds=seeds[i:i+1])
    trace = []
    for t in range(1150):
        start = time.perf_counter()
        if t==50:
            policy.selector = ctrl
        if t>=50:
            ctrl.observe(torch.as_tensor(pool.telemetry(1), device=device))
        packet = Go2DeploymentObservation(torch.as_tensor(x, device=device),
                                          torch.as_tensor(commands[t, i:i+1], device=device))
        action = arr(policy.act(packet)[0])
        done = time.perf_counter()
        x, _, _ = pool.advance(spec[t, i:i+1], action)
        finish = time.perf_counter()
        if t>=150:
            row = dict(**ctrl.ms, decision=1000*(done-start), physics=1000*(finish-done),
                       end_to_end=1000*(finish-start))
            trace.append(list(row.values()))
    pool.close()
    raw = np.array(trace)
    assert np.isfinite(raw).all()
    np.savez(R3/f'timing_{device}.npz', time=raw, names=list(row))
    q = np.percentile(raw, [50, 95, 99, 100], axis=0)
    return dict(latency=dict(zip(row, q.T.tolist())), overruns=dict(zip(row, (raw>20).sum(0).tolist())))


if __name__=='__main__':
    torch.set_num_threads(1)
    cfg = json.loads((R3/'lock.json').read_text())['cfg']
    table = {k:timing(k, cfg) for k in ('cpu','cuda')}
    (R3/'timing.json').write_text(json.dumps(table, indent=2))
    print(table)
