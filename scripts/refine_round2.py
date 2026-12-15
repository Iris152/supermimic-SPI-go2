# Copyright (c) 2026-2027 zh
"""误差时域与鲁棒辨识的独立开发对照。用法 python scripts/refine_round2.py logs/round2/v1。"""
import json
import sys
from pathlib import Path
import torch
import numpy as np
from src.round2.evaluation import evaluate,ck,eligible,metric,SEEDS


def main(root):
    torch.set_num_threads(1)
    dst=root/'selection'
    dst.mkdir()
    baseline=evaluate(root,dst/'baseline','baseline',24,28976)
    grid=[]
    for arm in ('plain','distill'):
        for j,(fast,planar,robust) in enumerate([(0.,1.,False),(0.,1.,True),(.4,1.,True),(.4,5.,True),(.7,8.,True),(.3,12.,False)]):
            kw=dict(max_delta=.1,bias_scale=1.5,margin_scale=.3,fast=fast,planar=planar,robust=robust)
            s=evaluate(root,dst/f'{arm}_{j}','full',24,28976,checkpoint=ck(root,31,arm),kwargs=kw)
            grid.append(dict(arm=arm,kwargs=kw,probe=0.,metric=metric(s),passes=bool(eligible(s,baseline))))
    short=[]
    for arm in ('plain','distill'):
        top=sorted((z for z in grid if z['arm']==arm),key=lambda x:(not x['passes'],x['metric']))[:2]
        short.extend(top)
    ref=evaluate(root,dst/'confirm','baseline',24,39097)
    tested=[]
    for i,entry in enumerate(short):
        for p in (0.,.01):
            runs=[evaluate(root,dst/f'confirm_{i}_{int(1000*p)}_{s}','full',24,39097,checkpoint=ck(root,s,entry['arm']),
                           kwargs=entry['kwargs'],probe=p) for s in SEEDS]
            tested.append(dict(arm=entry['arm'],kwargs=entry['kwargs'],probe=p,
                               metric=float(np.mean([metric(v) for v in runs])),
                               passes=bool(all(eligible(v,ref) for v in runs))))
    best=min(tested,key=lambda x:(not x['passes'],x['metric']))
    (dst/'selection.json').write_text(json.dumps(dict(best=best,grid=grid,confirm=tested),indent=2))
    print('selection',best,'ref',metric(ref),flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))
