# Copyright (c) 2026-2027 zh
"""分离近期残差与相位先验对动作增益估计的价值。用法：PYTHONPATH=. .venv/bin/python scripts/round4_gain.py"""
import csv
import torch
from scripts.train_round4 import ROOT,SEEDS,TRAIN,VAL,prepare
from agents.supermimic.transfer4 import Transfer


def features(model,enc,z):
    # 不包含真实工况或动作分叉结果。三拍预测残差及其模长、支撑状态与已知相位。
    err = enc[2]
    f = enc[-1]
    phase = f[:,65:67]
    prior = torch.cat((phase,torch.ones_like(phase[:,:1]),z[:,12:],f[:,56:59],f[:,30:42]),1)
    group = torch.stack((err[:,:,:2].norm(dim=2),err[:,:,2:5].norm(dim=2),
                     err[:,:,5:17].norm(dim=2),err[:,:,17:].norm(dim=2)),2)
    return torch.cat((prior,group.flatten(1),err.flatten(1)),1)


@torch.no_grad()
def forward(model,data):
    batches = []
    for h,x,fresh,z,u,y,obs in zip(*(d.split(512) for d in data)):
        enc = model.encode(h,x,fresh)
        parts = model.parts(enc,z,torch.ones_like(h[:,0,:3]),1.)
        yhat = model.predict(parts,u)[0]
        slope = (yhat[:,1:]-yhat[:,:1])[...,:3]/model.delta[:3]
        truth = (y[:,1:]-y[:,:1])[...,:3]/model.delta[:3]
        batches.append((features(model,enc,z),slope,truth,yhat,y))
    return tuple(torch.cat(v) for v in zip(*batches))


def main():
    train,_ = prepare(TRAIN)
    val,_ = prepare(VAL[1:])
    rows = []
    for seed in SEEDS:
        model = Transfer()
        model.load_state_dict(torch.load(ROOT/'world'/str(seed)/'tune.pt',map_location='cpu',weights_only=True)['weights'])
        model.cuda()
        a,j,r,_,_ = forward(model,train)
        v,s,t,p,y = forward(model,val)
        for key,n in [('intercept',3),('evidence',23),('energy',35),('innovation',122)]:
            X = a[:,:n]
            for penalty in (.01,.1,1.):
                # 按时间和坐标建立十八个独立正规方程，对单位响应的偏离施加岭惩罚。
                power = j.square().mean(1).flatten(1)
                rhs = (j*(r-j)).mean(1).flatten(1)
                gram = torch.einsum('bd,bi,bj->dij',power,X,X)/len(X)
                right = rhs.T @ X / len(X)
                coeff = torch.linalg.solve(gram+penalty*torch.eye(n,device='cuda'),right[...,None]).squeeze(-1)
                factor = ((v[:,:n]@coeff.T).unflatten(1,(6,3))[:,None]).clamp(-.4,.4)
                for gain in (0.,1.):
                    corr = factor*gain
                    diff = s*(1+corr)-t
                    pred = p.clone()
                    pred[:,1:,:,:3] += corr*s*model.delta[:3]
                    def benefit(signal):
                        cost = model.cost(signal,val[0][:,-1,62:65],val[4],val[0][:,-1,79:91])
                        return (cost[:,:1]-cost[:,1:]).flatten()
                    a1,b1 = benefit(pred),benefit(y)
                    rows.append(dict(seed=seed,method=key,penalty=penalty,gain=gain,
                        dxy=float((diff[...,:2]*model.delta[:2]).square().mean().sqrt()),
                        dyaw=float((diff[...,2]*model.delta[2]).square().mean().sqrt()),
                        hit=float((a1*b1>0).float().mean()),corr=float(torch.corrcoef(torch.stack((a1,b1)))[0,1])))
    with (ROOT/'gain_diagnostic.csv').open('x') as f:
        writer=csv.DictWriter(f,rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print('Completed',len(rows))


if __name__=='__main__':
    main()
