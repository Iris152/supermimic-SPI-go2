# Copyright (c) 2026-2027 zh
"""从评分数组复核主要效果、样本与配对，运行 python scripts/validate_round2.py logs/round2/v1。"""
import json
import sys
from pathlib import Path
import numpy as np


def main(root):
    p=root/'blind'
    lock=json.loads((p/'lock.json').read_text())
    data={}
    for name in ('baseline','full_31','full_41','full_51','fixed_31','fixed_41','fixed_51'):
        with np.load(p/f'{name}.npz') as pack:
            n=lock['n']
            y=pack['out'].astype(float)
            assert y.shape==(260,12*n,24)
            cmd=pack['cmd'].astype(float)
            if name=='baseline':
                origin=pack['mother']
                seeds=pack['ids']
                target=cmd
            assert np.array_equal(origin,pack['mother'])
            assert np.array_equal(seeds,pack['ids'])
            assert np.array_equal(cmd,target)
            dx=y[:,:,0]-cmd[:,0]
            dy=y[:,:,1]-cmd[:,1]
            rms=np.sqrt(np.sum(dx*dx+dy*dy,axis=0)/520)
            data[name]=rms.reshape(12,n)
            if name!='baseline':
                assert np.isfinite(pack['grad_norm']).all()
                assert (np.abs(pack['du']).max(-1)<=pack['radius']+1e-6).all()
    baseline=data['baseline']
    full=np.mean([data[f'full_{s}'] for s in (31,41,51)],axis=0)
    fixed=np.mean([data[f'fixed_{s}'] for s in (31,41,51)],axis=0)
    # 独立按工况生成抽样索引，保留同一母轨迹的所有种子。
    gen=np.random.default_rng(791791)
    draws=np.zeros((3,10000))
    for k in range(1,12):
        index=gen.integers(n,size=(10000,n))
        for i,m in enumerate((baseline,full,fixed)):
            draws[i]+=m[k][index].mean(axis=1)/11
    means=np.array([v[1:].mean() for v in (baseline,full,fixed)])
    rel=100*(1-means[1]/means[[0,2]])
    ci=np.quantile(100*(1-draws[1]/draws[[0,2]]),[.025,.975],axis=-1)
    obj=dict(macro=means.tolist(),improvement=rel.tolist(),pair_ci=ci.T.tolist(),
             gain_by_case=(100*(1-full.mean(1)/baseline.mean(1))).tolist(),
             gain_over_fixed=(100*(1-full.mean(1)/fixed.mean(1))).tolist())
    print(json.dumps(obj,indent=2))
    (root/'independent.json').write_text(json.dumps(obj,indent=2))


if __name__=='__main__':
    main(Path(sys.argv[1]))
