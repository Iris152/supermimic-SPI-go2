# Copyright (c) 2026-2027 zh
"""核验权重谱系与主干的当前动作路径。仅对已冻结模型的深拷贝做诊断。
用法：PYTHONPATH=. .venv/bin/python scripts/round4_lineage.py
"""
import csv

import torch

from agents.supermimic.transfer4 import Transfer
from scripts.train_round4 import ARMS, ROOT, R1, SEEDS, prepare


@torch.no_grad()
def diagnose():
    source = torch.load(R1,map_location='cpu',weights_only=False)['world_model']
    names = sorted(k for k in source if k.startswith('net.'))
    assert len(names)==8
    initial = torch.cat([source[k].flatten() for k in names]).double()
    data,_ = prepare([48201])
    rows = []
    for seed in SEEDS:
        for arm in ARMS:
            path = ROOT/f'world/{seed}/{arm}.pt'
            ck = torch.load(path,weights_only=True,map_location='cpu')
            m = Transfer(arm!='blind_d')
            w = ck['weights']
            m.load_state_dict(w,strict=True)
            assert ck['arm']==arm and ck['seed']==seed
            assert torch.equal(w['xm'],source['input_norm.mean'])
            assert torch.equal(w['ym'],source['output_norm.mean'])
            for key,norm in [('xs','input_norm'),('ys','output_norm')]:
                assert torch.equal(w[key],source[norm+'.var'].sqrt()+1.e-6)
            current = torch.cat([w[k].flatten() for k in names]).double()
            assert torch.equal(current,initial)==(arm=='frozen')
            row = dict(seed=seed,arm=arm,checkpoint=str(path),step=ck['step'],mothers=5120*ck['n'],
                       inherited_params=0 if arm.startswith('scratch') else initial.numel(),
                       backbone_params=initial.numel(),trajectories=ck['n']*160,total=sum(p.numel() for p in m.parameters()),
                       drift=float((current-initial).norm()/initial.norm()),
                       cosine=float(torch.nn.functional.cosine_similarity(initial,current,dim=0)))
            m.cuda().eval()
            inject = m.inject.clone()
            assert abs(row['cosine'])<=1.+1.e-10
            batches = []
            for h,x,fresh,z,u,y,_ in zip(*(v.split(512) for v in data)):
                # 预先算完历史、误差与无修正基线；只关掉候选动作通过原始四层网络的增量。
                enc = m.encode(h,x,fresh)
                parts = m.parts(enc,z,torch.ones_like(h[:,0,:3]),1.)
                intact = m.predict(parts,u)[0]
                m.inject.zero_()
                muted = m.predict(parts,u)[0]
                m.inject.copy_(inject)
                torch.testing.assert_close(intact[:,0],muted[:,0],rtol=1.e-5,atol=1.e-5)
                def difference(q):
                    return q[:,1:]-q[:,:1]
                def gain(q):
                    cost = m.cost(q,h[:,-1,62:65],u,h[:,-1,79:91])
                    return cost[:,:1]-cost[:,1:]
                errors = []
                for q in (intact,muted):
                    delta = difference(q-y)
                    errors.extend((delta[...,:2].square().mean(),delta[...,2].square().mean(),
                                  (gain(q)*gain(y)>0).float().mean()))
                batches.append(torch.stack(errors))
            values = torch.stack(batches).mean(0)
            for i,key in enumerate(('dxy','dyaw','sign','muted_dxy','muted_dyaw','muted_sign')):
                row[key] = float(values[i].sqrt() if i%3!=2 else values[i])
            rows.append(row)
    with (ROOT/'lineage.csv').open('w') as f:
        writer = csv.DictWriter(f,rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print('Verified backbone checkpoints',len(rows),'parameters',initial.numel(),row['total'])


if __name__=='__main__':
    torch.set_num_threads(1)
    diagnose()
