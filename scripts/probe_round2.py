# Copyright (c) 2026-2027 zh
"""附加探测门控验证。独立种子，运行 python scripts/probe_round2.py logs/round2/v1。"""
import json
import sys
from pathlib import Path
import torch
import numpy as np
from src.round2.evaluation import evaluate,ck,metric


def main(root):
    torch.set_num_threads(1)
    dst=root/'supplement'
    dst.mkdir()
    locked=json.loads((root/'blind/lock.json').read_text())['locked']
    path=ck(root,31,locked['arm'])
    cfg=locked['kwargs']
    result=[]
    for name,probe,guard in [('off',0.,False),('short',.01,False),('guarded',.01,True)]:
        s=evaluate(root,dst/name,'full',100,815632,checkpoint=path,probe=probe,
                   kwargs=dict(cfg,guarded=guard),shadow_h=1)
        with np.load(dst/(name+'.npz')) as a:
            flags=a['probe']
            low=a['params'][:,:,4]<.3
            t=np.arange(len(flags))[:,None]
            later=low & (t>=a['event'][None,:]+32)
            rates=[flags.mean(),flags[:,400:500].mean(),flags[:,600:700].mean(),
                   flags[low].mean(),flags[later].mean()]
            result.append([name,metric(s),*map(float,rates),max(s['fall'])])
    (dst/'comparison.json').write_text(json.dumps(result,indent=2))
    (dst/'settings.json').write_text(json.dumps(dict(best=dict(kwargs=dict(cfg,guarded=True),probe=.01))))
    print(result,flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))
