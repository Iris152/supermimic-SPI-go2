# Copyright (c) 2026-2027 zh
"""冻结后误差诊断。以物理分叉逐项替换梯度计算中的名义轨迹与响应，绝不写回控制器。
用法：PYTHONPATH=. .venv/bin/python scripts/round3_decompose.py
"""
from pathlib import Path
import numpy as np

from scripts.round3_gradient_metrics import costs, finite, cosine, relative
from scripts.round3_stats import csvout
from src.round3.protocol import SEEDS, CASES, OOD

ROOT = Path('logs/round3/gradient')
PRICE = np.array([12.5, 12.5, 1.5625, .625, .625]+[.05/(12*v*v) for v in [23.7,23.7,45.43]*4])


def decomposition(file):
    with np.load(file) as d:
        names = d['names']
        h = float(d['steps'][0])
        command = d['cmd'][d['ticks']].reshape(-1,3)
        n = len(command)
        def load(k):
            v = d[k]
            return v.reshape(n,*v.shape[2:])
        x, last = load('u').astype(float), load('last').astype(float)
        y = load('true')[..., :17].astype(float)
        predicted = load('pred')[:, :, 0].astype(float)
        jac = load('derivative').astype(float)
        actual_g = load('grad')
        loss = load('z')[:, 0, :12].max(-1)
        group = np.tile(np.arange(len(d['ids']))//(len(d['ids'])//len(CASES)),len(d['ticks']))
        ticks = len(d['ticks'])
    def grad(y0, j):
        weighted = (y0-np.pad(command, ((0,0),(0,14)))[:, None, None])*PRICE
        weighted *= (.95**np.arange(6))[None,None,:,None]
        return 2*(weighted[...,None]*j).sum((2,3))-.02*last[:,None]
    j_true = finite(y,0,h)[:,None]
    true_loss, _ = costs(y[:,None],command,x,last)
    fd = finite(true_loss[:,0],0,h)[:,None]
    g = grad(predicted,jac)
    # 中心差分的联合代价梯度与物理响应矩阵的链式乘积在非光滑状态下不必一致。
    np.testing.assert_allclose(g,actual_g,atol=4.e-5,rtol=1.e-4)
    table = dict(raw=cosine(g,fd), exact_base=cosine(grad(y[:,None,0],jac),fd),
                 exact_j=cosine(grad(predicted,j_true),fd),
                 exact_both=np.broadcast_to(cosine(grad(y[:,None,0],j_true),fd),g.shape[:2]),
                 j3=relative(jac[..., :3, :],j_true[..., :3, :]))
    subsets = {'all':group>=0,'strong_evidence':loss>.3,'no_evidence':loss==0.,
               'ood':group>=len(CASES)-len(OOD)}
    return names, {k:v.reshape(ticks,-1,len(names)) for k,v in table.items()}, {
                   k:v.reshape(ticks,-1) for k,v in subsets.items()}


def main():
    values = [decomposition(ROOT/f'physical_{s}.npz') for s in SEEDS]
    names = values[0][0]
    rows, ci = [], []
    n = values[0][1]['raw'].shape[1]//len(CASES)
    rng = np.random.default_rng(337104)
    weights = rng.multinomial(n,np.full(n,1./n),size=(4000,len(CASES))).reshape(4000,-1).astype(float)
    for group in values[0][2]:
        mask = np.stack([v[2][group] for v in values])
        all_metrics = {k:np.stack([v[1][k] for v in values]) for k in values[0][1]}
        for i, name in enumerate(names):
            means = {k:float(v[...,i][mask].mean()) for k,v in all_metrics.items()}
            rows.append(dict(group=group,method=name,n=mask.sum(),**means))
        for k in ('j3','raw'):
            d = (all_metrics[k][...,0]-all_metrics[k][...,1])*mask
            boot = (weights@d.sum((0,1)))/(weights@mask.sum((0,1)))
            lo,hi = np.percentile(boot,[2.5,97.5])
            ci.append(dict(group=group,metric=k,full_minus_fixed=d.sum()/mask.sum(),lo=lo,hi=hi))
    csvout(ROOT/'chain.csv', rows)
    csvout(ROOT/'chain_paired.csv',ci)


if __name__ == '__main__':
    main()
