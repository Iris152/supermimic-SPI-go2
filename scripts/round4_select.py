# Copyright (c) 2026-2027 zh
"""使用独立开发指令与留出预测约束选择增益，封闭正式测试。用法：PYTHONPATH=. .venv/bin/python scripts/round4_select.py"""
import csv
import json
import numpy as np
import torch
from scripts.round4_run import ROOT,DEV,SEEDS,dev,summary,save

if __name__=='__main__':
    torch.set_num_threads(1)
    cfg = json.loads((ROOT/'extension/decision.json').read_text())['cfg']
    with (ROOT/'extension.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['group']=='all' and float(r['mass'])==0. and float(r['slope'])==1.]
    def test(alpha):
        assert sum(float(r['alpha'])==alpha for r in rows)==len(SEEDS)
        return np.mean([[float(r[k]) for k in ('xy','dxy','dyaw')] for r in rows if float(r['alpha'])==alpha],0)
    # 世界模型修正应当保留可解释预测。若加强创新已使留出轨迹预测和响应都恶化，则回到训练倍率。
    if np.all(test(cfg['alpha'])>test(0.)):
        cfg['alpha'] = 1.
    checks = []
    for risk in (1.,1.5,2.):
        candidate = dict(cfg,risk=risk)
        group = []
        for seed in SEEDS:
            values = dev(ROOT/f'selection/{seed}_{risk}',candidate,seed,24,DEV+5,['full'])
            group.append(summary(values['full']))
        checks.append(dict(cfg=candidate,metrics=np.mean(group,axis=0).tolist()))
    ref = checks[0]['metrics']
    choice = min((r for r in checks if r['metrics'][4]==0 and r['metrics'][3]>=.5
                  and r['metrics'][2]<1.05*ref[2] and r['metrics'][1]<1.05*ref[1]),key=lambda r:r['metrics'][0])
    save(ROOT/'selection/final.json',dict(cfg=choice['cfg'],trials=checks))
    print(choice)
