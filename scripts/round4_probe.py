# Copyright (c) 2026-2027 zh
"""核验初始检查点的传感器一步动作差分。用法：PYTHONPATH=. .venv/bin/python scripts/round4_probe.py"""
import torch
from torch import nn
from src.round4.port import SensorPort
from src.round2.protocol import R1

@torch.no_grad()
def main():
    net = nn.Sequential(nn.Linear(312,1024),nn.SiLU(),nn.Linear(1024,1024),nn.SiLU(),
                        nn.Linear(1024,1024),nn.SiLU(),nn.Linear(1024,92)).cuda()
    state = torch.load(R1, map_location='cuda', weights_only=False)['world_model']
    net.load_state_dict({k[4:]:v for k,v in state.items() if k.startswith('net.')})
    sample = torch.load('logs/round4/phases/48200.pt', map_location='cuda', weights_only=True)
    h, u = sample['h'], sample['u']
    raw = SensorPort().cuda()(h,sample['vertical'])[:,-1]
    truth = sample['y'][:,:,0]
    for lag in (0., .25, .5, .65, 1.):
        x = raw[:,None].repeat(1,7,1)
        x[...,122:134] += u
        x[...,134:146] += lag*u
        v = net(((x-state['input_norm.mean'])/(state['input_norm.var'].sqrt()+1.e-6)).clamp(-10,10))
        delta = v*(state['output_norm.var'].sqrt()+1.e-6)+state['output_norm.mean']
        speed = h[:,-1:,54:56]+delta[...,6:8]
        yaw = -((h[:,-1:,:3]+delta[...,9:12])*h[:,-1:,3:6]).sum(-1,keepdim=True)
        output = torch.cat((speed,yaw,delta[...,64:76]),-1)
        y = torch.cat((truth[...,:3],truth[...,5:]),-1)
        for k,a,b in [('linear',0,2),('yaw',2,3),('torque',3,15)]:
            dp = (output[:,1:,a:b]-output[:,:1,a:b]).flatten()
            dy = (y[:,1:,a:b]-y[:,:1,a:b]).flatten()
            bias = (output[:,0,a:b]-y[:,0,a:b]).square().mean().sqrt()
            print(lag,k,'rmse',float(bias),'paired rel',float((dp-dy).norm()/dy.norm()),'cos',float(torch.cosine_similarity(dp,dy,0)),'ratio',float(dp.norm()/dy.norm()))
if __name__=='__main__':
    main()
