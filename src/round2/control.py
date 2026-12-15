# Copyright (c) 2026-2027 zh
"""部署边界。构造时注入冻结策略和预测器，步进只允许传感数据及指令。"""
from dataclasses import dataclass
from math import sin,cos,pi
import torch


@dataclass(frozen=True, slots=True)
class Go2DeploymentObservation:
    instruments: torch.Tensor
    command: torch.Tensor


def frame(x, cmd, previous, t):
    phase=2*pi*(t%30)/30
    clock=x.new_tensor([sin(phase),cos(phase)]).expand(len(x),2)
    default=x.new_tensor([.1,.9,-1.8,-.1,.9,-1.8]*2)
    return torch.cat((x[:,:6],x[:,6:18]-default,x[:,18:30],previous,cmd,clock,x[:,30:42]*.1),1)


def executed(x, action):
    return action+(-x[:,30:42]/x.new_tensor([5.,10.,20.]*4)).clamp(-.1,.1)


def push(history, x, t, length):
    if t==0:
        return x[:,None].expand(-1,length,-1).contiguous()
    return torch.cat((history[:,1:],x[:,None]),dim=1)


class Policy:
    def __init__(self, actor, selector=None):
        self.actor=actor
        self.selector=selector
        self.t=0
        self.history=self.h=None

    @torch.no_grad()
    def propose(self, observation: Go2DeploymentObservation):
        x,cmd=observation.instruments,observation.command
        if self.t==0:
            self.previous=self.delta=x.new_zeros(len(x),12)
        f=frame(x,cmd,self.previous,self.t)
        self.history=push(self.history,f,self.t,5)
        self.base=self.actor(self.history[:,:,:self.actor.observation_dim])
        wf=torch.cat((x,cmd,f[:,45:47],self.previous,self.delta,self.base),1)
        self.h=push(self.h,wf,self.t,8)
        self.current=x
        return self.base

    def act(self, observation: Go2DeploymentObservation):
        base=self.propose(observation)
        if self.selector is None:
            delta,stats=torch.zeros_like(base),{}
        else:
            delta,stats=self.selector.step(self.h)
        return self.commit(delta),stats

    @torch.no_grad()
    def commit(self, delta):
        self.delta=delta.detach()
        action=self.base+self.delta
        self.previous=executed(self.current,action) if self.actor.observation_dim==59 else action
        self.t+=1
        return action
