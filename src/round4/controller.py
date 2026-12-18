# Copyright (c) 2026-2027 zh
"""部署路径。只接收当前策略的已知记忆、过去的电机包和本体传感器。"""
import time

import torch
from torch.nn import functional as F

from agents.supermimic.transfer4 import Transfer
from src.round3.feedback import Feedback
from .evidence import Evidence
from .port import SensorPort


class Controller:
    def __init__(self,policy,checkpoint,batch,device,mode,cfg):
        self.device = torch.device(device)
        self.policy = policy
        self.mode = mode
        self.model = Transfer(checkpoint['arm']!='blind_d')
        self.model.load_state_dict(checkpoint['weights'],strict=True)
        self.model.to(device).eval().requires_grad_(False)
        self.port = SensorPort().to(device)
        self.evidence = Evidence(batch,device,window=cfg['window'])
        self.fresh = torch.zeros(batch,8,dtype=torch.bool,device=device)
        self.steps = 0
        self.space = mode if mode in ('joint','tangent','hybrid','pi_bank') else cfg['space']
        profile = torch.tensor(cfg['profile'],device=device)
        self.profile = profile.mean().expand_as(profile) if mode=='global_gate' else profile
        self.risk = 0. if mode=='no_gate' else 4. if mode=='strict' else cfg['risk']
        self.radius = cfg['radius']
        self.alpha = 2. if mode=='double' else cfg['alpha']
        self.scale = torch.tensor([1.,.50,.25],device=device)
        self.axis = torch.eye(3,device=device)
        self.lag = torch.tensor([0.,0.,1.] if mode=='short' else [1.,1.,1.],device=device)
        self.feedback = Feedback(policy,cfg['pi'])
        self.timing = False
        self.ms = {}

    def observe(self,packet,fresh):
        self.evidence.observe(packet,fresh)
        self.fresh = torch.cat((self.fresh[:,1:],self.evidence.clear[:,None]),1)

    def predict(self,u):
        return self.model.predict(self.parts,u)[0]

    def clock(self):
        if self.device.type=='cuda':
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    def identify(self,h,z):
        raw = self.port(h,self.evidence.vertical)
        enc = self.model.encode(h,raw,self.fresh)
        history = float(self.mode!='frame')
        weight = self.lag.expand(len(h),-1)*self.alpha
        if self.mode in ('fixed','prior','static'):
            weight = torch.zeros_like(weight)
        if self.mode in ('fixed','no_z','static'):
            z = torch.zeros_like(z)
        if self.mode=='static':
            history = 0.
        parts = self.model.parts(enc,z,weight,history)
        if self.mode in ('bias','response','old_grad'):
            previous = self.model.parts(enc,z,torch.zeros_like(weight),history)
            if self.mode=='bias':
                parts = (parts[0],*previous[1:])
            if self.mode=='response':
                parts = (previous[0],*parts[1:])
            if self.mode=='old_grad':
                self.propose_parts = (parts[0],*previous[1:])
        self.parts = parts
        return enc[2], z

    @torch.enable_grad()
    def gradient(self,parts,goal,last):
        u = torch.zeros_like(last,requires_grad=True)
        y = self.model.predict(parts,u[:,None])[0]
        cost = self.model.cost(y,goal,u[:,None],last)
        xy = ((y[...,:2]-goal[:,None,None,:2]).square().sum(-1)*self.model.discount).sum(-1)
        g, = torch.autograd.grad(cost.sum(),u,retain_graph=True)
        p, = torch.autograd.grad(xy.sum(),u)
        return torch.stack((g,g+50.*p),1)

    def tangent(self,g):
        # 仅在内部构造策略指令的中心差分，不写回原命令。正则化最小二乘投影至三维动作子空间。
        h = self.policy.history
        shift = F.pad(torch.cat((self.axis,-self.axis))*.01,(42,h.shape[-1]-45))
        a = self.policy.actor((h[:,None]+shift[None,:,None]).flatten(0,1)).view(len(h),6,12)
        jac = (a[:,:3]-a[:,3:])/.02
        gram = jac @ jac.transpose(1,2)+1.e-5*self.axis
        coeff = torch.linalg.solve_ex(gram,jac @ g.transpose(1,2)).result
        return coeff.transpose(1,2) @ jac

    def candidates(self,h,g,r):
        if self.space in ('tangent','hybrid'):
            proj = self.tangent(g)
            g = proj if self.space=='tangent' else torch.stack((g[:,0],proj[:,1]),1)
        norm = g.abs().amax(-1,keepdim=True).clamp_min(1.e-8)
        dirs = -g/norm*r[:,None,None]
        if self.space=='pi_bank':
            pi = self.feedback.step(h)[0]
            pi *= (r/pi.abs().amax(1).clamp_min(1.e-8)).clamp(max=1.)[:,None]
            dirs = torch.stack((dirs[:,0],pi),1)
        moves = (dirs[:,:,None]*self.scale[None,None,:,None]).flatten(1,2)
        return torch.cat((torch.zeros_like(moves[:,:1]),moves),1)

    @torch.no_grad()
    def step(self,history):
        if self.timing:
            start = self.clock()
        finite = history.isfinite().all((1,2))
        valid = finite & self.evidence.clear
        h = torch.where(finite[:,None,None],history,0.)
        z,count = self.evidence.estimate()
        if self.timing:
            evidence = self.clock()
        err,used = self.identify(h,z)
        f = h[:,-1]
        goal,last = f[:,62:65],f[:,79:91]
        if self.timing:
            forecast = self.clock()
        g = self.gradient(self.parts,goal,last)
        directions = self.gradient(self.propose_parts,goal,last) if self.mode=='old_grad' else g
        if self.timing:
            gradient = self.clock()
        rel,slip,support = f[:,56:59].unbind(-1)
        trust = (rel*(1.-.6*slip)).clamp(0.,1.)
        radius = self.radius*(.6+.4*trust)
        actions = self.candidates(h,directions,radius)
        y = self.predict(actions)
        cost = self.model.cost(y,goal,actions,last)
        gain = cost[:,:1]-cost
        # 门槛取自独立校准集。对照共享同一绝对尺度和传感边界。
        rms = actions.square().mean(-1).sqrt()
        uncertainty = err.square().mean((1,2)).sqrt().clamp(0.,2.)
        margin = (.004+.03*(1.-trust)+self.risk*self.profile[self.policy.t%30]*(.8+.4*uncertainty))[:,None]*rms
        value = gain-margin
        winner = value[:,1:].argmax(1)+1
        row = torch.arange(len(h),device=h.device)
        reason = torch.zeros_like(winner)
        reason[gain[:,1:].amax(1)<=1.e-6] = 1
        reason[(reason==0)&(value[row,winner]<=1.e-6)] = 4
        if self.steps<8:
            reason[:] = 2
        reason[(slip>=.65)|(support<=.1)|(rel<=.1)] = 5
        reason[(f[:,5]>=-.90)|(f[:,:3].norm(dim=-1)>=4.)] = 6
        reason[~valid|~g.isfinite().all((1,2))|~cost.isfinite().all(1)] = 3
        idx = torch.where(reason==0,winner,0)
        du = actions[row,idx]
        chosen = y[row,idx]
        stats = dict(reason=reason,z=used,count=count,radius=radius,grad=g[:,0],gain=gain[row,idx],
                     best_gain=gain[:,1:].amax(1),pred1=chosen[:,0],pred6=chosen[:,-1,:3],
                     innovation=err[:,-1],risk=margin[row,winner],uncertainty=uncertainty,
                     gap=value[row,winner],best_action=actions[row,winner])
        self.steps += 1
        if self.timing:
            end = self.clock()
            self.ms = {k:(b-a)*1000 for k,a,b in (
                ('evidence',start,evidence),('model_and_innovation',evidence,forecast),
                ('autograd',forecast,gradient),('candidates',gradient,end),('selector',start,end))}
        return du,stats
