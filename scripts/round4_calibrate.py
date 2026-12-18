# Copyright (c) 2026-2027 zh
"""新物理校准集上的配对误差、真实传感创新与相位风险。
用法：PYTHONPATH=. .venv/bin/python scripts/round4_calibrate.py
"""
import csv
import json
import torch

from scripts.train_round4 import ROOT, ARMS, SEEDS, VAL, prepare
from agents.supermimic.transfer4 import Transfer


@torch.no_grad()
def run():
    data, _ = prepare(VAL[1:])
    index = torch.load(ROOT/f'phases/{VAL[1]}.pt',weights_only=True,map_location='cuda')['source']
    phase = index[:,1]%30
    rows, errors = [], []
    for seed in SEEDS:
        for arm in ARMS:
            ck = torch.load(ROOT/'world'/str(seed)/(arm+'.pt'),map_location='cpu',weights_only=True)
            m = Transfer(arm!='blind_d')
            m.load_state_dict(ck['weights'])
            m.cuda().eval()
            for option in (['full','prior','fixed','short','frame','no_z','lag0','lag1'] if arm=='tune' else ['full']):
                m.inject[:,134:146] = (0. if option=='lag0' else 1. if option=='lag1' else .65)*torch.eye(12,device='cuda')
                blocks = []
                for h,x,f,z,u,y,obs in zip(*(v.split(512) for v in data)):
                    enc = m.encode(h,x,f)
                    use = torch.ones(len(h),3,device='cuda')
                    if option in ('prior','fixed'):
                        use.zero_()
                    if option == 'short':
                        use[:,:2] = 0.
                    parts = m.parts(enc,z*float(option not in ('fixed','no_z')),use,float(option!='frame'))
                    p,response = m.predict(parts,u)
                    sens = m.forecast(response,enc[-2][:,None].expand(-1,u.size(1),-1),enc[-1][:,None])
                    def gain(val):
                        cost = m.cost(val,h[:,-1,62:65],u,h[:,-1,79:91])
                        return cost[:,:1]-cost[:,1:]
                    blocks.append((p-y,(p[:,1:]-p[:,:1])-(y[:,1:]-y[:,:1]),gain(p),gain(y),sens-obs))
                e,diff,a,b,res = (torch.cat(v) for v in zip(*blocks))
                row = dict(seed=seed,arm=arm,mode=option,step=ck['step'],mothers=len(e),
                           pearson=float(torch.corrcoef(torch.stack((a.flatten(),b.flatten())))[0,1]),
                           sign=float((a*b>0.).float().mean()))
                for name,v in [('xy',e[...,:2]),('yaw',e[...,2]),('dxy',diff[...,:2]),('dyaw',diff[...,2]),
                               ('sensor_xy',res[...,:2]),('sensor_dq',res[...,5:17]),('sensor_motor',res[...,17:])]:
                    row[name] = float(v.square().mean().sqrt())
                rows.append(row)
                if arm=='tune' and option=='full':
                    rms = data[4][:,1:].square().mean(-1).sqrt()
                    errors.append((a-b)/rms.clamp_min(.005))
    err = torch.stack(errors)
    # 每相位留出母拍上的乐观误差上四分位，跨三种子合并，20% 收缩至总分位数。
    global_q = torch.quantile(err,.75)
    profile = [float(.8*torch.quantile(err[:,phase==k],.75)+.2*global_q) for k in range(30)]
    with (ROOT/'calibration.csv').open('x') as out:
        writer = csv.DictWriter(out,rows[0])
        writer.writeheader()
        writer.writerows(rows)
    cfg = dict(profile=profile,global_q=float(global_q),counts=torch.bincount(phase).tolist())
    (ROOT/'profile.json').write_text(json.dumps(cfg,indent=2))
    print(cfg)


if __name__=='__main__':
    run()
