# Copyright (c) 2026-2027 zh
"""物理反事实不干扰实际闭环。用法 python scripts/verify_round2.py logs/round2/v1。"""
import sys
from pathlib import Path
import json
import torch
import numpy as np
from src.round2.evaluation import evaluate,ck,BLIND
from src.round2.protocol import design


def verify(root):
    torch.set_num_threads(1)
    group=[design(n,seed,steps=310,train=train)[1] for n,seed,train in
           ([(160,k,True) for k in range(3110,3113)]+[(96,11812,True),(32,12044,False)]+
            [(320,k,True) for k in range(40131,40137)]+[(320,60131,True),(20,18293,False),
            (24,28976,False),(24,39097,False),(2,50947,False),(100,BLIND,False)])]
    assert not np.intersect1d(group[-1],np.concatenate(group[:-1])).size
    assert np.unique(group[-1]).size==1200
    lock=json.loads((root/'selection/selection.json').read_text())['best']
    output=root/'check_shadow'
    for hor in (0,6):
        evaluate(root,output/f'check{hor}','full',2,50947,checkpoint=ck(root,31,lock['arm']),
                 kwargs=lock['kwargs'],probe=lock['probe'],shadow_h=hor)
    a,b=[np.load(output/f'check{h}.npz') for h in (0,6)]
    for k in ['mother','cmd','obs','out','base','du','z','reason']:
        print(k, np.abs(a[k]-b[k]).max())
        np.testing.assert_array_equal(a[k],b[k])
    silent=(np.abs(b['du']).max(-1)==0)
    assert silent.any() and (~silent).any()
    print('noise floor',abs(b['actual_gain'][silent]).max())
    np.testing.assert_allclose(b['actual_gain'][silent],0,atol=1e-6)


if __name__=='__main__':
    verify(Path(sys.argv[1]))
