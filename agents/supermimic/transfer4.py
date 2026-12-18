# Copyright (c) 2026-2027 zh
"""继承首轮动力学网络。可观测创新、名义轨迹和动作响应可分别消融。"""
import torch
from torch import nn
from torch.nn import functional as F

from src.round4.port import observation


class Transfer(nn.Module):
    """首拍动力学加六拍闭环读出，监督后续由各分支的冻结 Actor 接管。"""
    def __init__(self, direct=True):
        super().__init__()
        self.direct = direct
        self.net = nn.Sequential(nn.Linear(312,1024),nn.SiLU(),nn.Linear(1024,1024),nn.SiLU(),
                                 nn.Linear(1024,1024),nn.SiLU(),nn.Linear(1024,92))
        # 猜测已执行动作的下一次可观测量。与运动读出共享整套首拍动力学。
        self.sensor = nn.Sequential(nn.Linear(92+91,128),nn.SiLU(),nn.Linear(128,29))
        self.encoder = nn.Sequential(nn.Linear(91+92+122,256),nn.SiLU(),nn.Linear(256,192))
        self.recent = nn.Linear(91*3,192,bias=False)
        self.evidence = nn.Linear(17,192,bias=False)
        self.innovation = nn.Sequential(nn.Linear(3*29,96,bias=False), nn.SiLU(), nn.Linear(96,192,bias=False))
        self.head = nn.Sequential(nn.SiLU(), nn.Linear(192,192), nn.SiLU())
        self.nominal = nn.Linear(192,6*17)
        # 结构化一步差分与跨腿动作方向共同驱动后五拍预测。
        self.input = nn.Linear(92+12,128,bias=False)
        self.gate = nn.Linear(192,128)
        self.matrix = nn.Linear(192,12*48)
        self.read = nn.Linear(128+48,6*17,bias=False)
        for name,dim in [('x',312),('y',92),('h',91)]:
            self.register_buffer(name+'m',torch.zeros(dim))
            self.register_buffer(name+'s',torch.ones(dim))
        self.register_buffer('gain',torch.tensor([5.,10.,20.]*4))
        self.register_buffer('kp',torch.tensor([20.,20.,40.]*4))
        self.register_buffer('limit',torch.tensor([23.7,23.7,45.43]*4))
        self.register_buffer('q0',torch.tensor([.1,.9,-1.8,-.1,.9,-1.8]*2))
        self.register_buffer('spread',torch.tensor([.04,.03,.14,.04,.04]+[3.,5.,9.]*4))
        self.register_buffer('delta',torch.tensor([.004,.003,.022,.0016,.0016]+[.17,.32,.6]*4))
        self.register_buffer('sigma',torch.tensor([.012,.012,.18,.14,.065]+[.5,.7,.95]*4+[.6,.9,1.6]*4))
        self.register_buffer('discount',.95**torch.arange(6.))
        self.register_buffer('price',torch.cat((torch.tensor([12.5,12.5,1.5625,.625,.625]),.05/(12*self.limit.square()))))
        # 延迟仅用作网络输入的局部切向映射，实际已发目标和伺服历史保持不变。
        self.register_buffer('inject',F.pad(torch.cat((torch.eye(12),.65*torch.eye(12)),1),(122,166)))
        self.register_buffer('carry',torch.tensor([1.,.78,.56,.4,.28,.18])[:,None])

    @staticmethod
    def features(h):
        # 先前补偿目标只送物理端口，避免它与前一基础动作相减泄漏直接扰动。
        return torch.cat((h[..., :67],h[...,79:]),-1)

    def prepare(self,h,x):
        f = self.features(h[:,-4:])
        if not self.direct:
            f = torch.cat((f[...,:30],torch.zeros_like(f[...,30:42]),f[...,42:]),-1)
            prev = h[:,-5:-1,91:]+h[:,-4:,79:91]
            x = torch.cat((x[...,:122],f[...,79:],prev,x[...,146:300],torch.zeros_like(x[...,300:])), -1)
        hist = ((f-self.hm)/self.hs).clamp(-6.,6.)
        return ((x-self.xm)/self.xs).clamp(-10.,10.),hist

    def forecast(self, out, hist, f):
        # 传感目标使用下一包速度估计、角速度、关节速度和电机估计。相对量不读未来状态。
        d = out*self.ys+self.ym
        prior = torch.cat((f[...,54:56]+d[...,6:8], f[...,:3]+.72*d[...,9:12],
                           f[...,18:30]+.75*d[...,24:36],d[...,64:76]),-1)
        return prior+self.sensor(torch.cat((out,hist),-1))*self.sigma

    def encode(self,h,x,fresh):
        # 对已发生的三次转移，在上一拍输入上代入各自实际发出的修正，重算冻结先验。
        # 训练中创新停止梯度，避免预测器把误差伪装成任意隐变量。
        norm, hist = self.prepare(h,x)
        past = F.pad(h[:,-3:,79:91],(0,0,0,1))
        values = self.net(norm + (past @ self.inject)/self.xs)
        pred = self.forecast(values[:,:3],hist[:,:3],h[:,-4:-1])
        valid = fresh[:,-4:-1] & fresh[:,-3:]
        e = (observation(h[:,-3:])-pred.detach())/self.sigma
        e = torch.where(valid[...,None],e.clamp(-4,4),0.)
        state = self.encoder(torch.cat((hist[:,-1],values[:,-1],norm[:,-1,:122]),-1))
        recent = self.recent(hist[:,:-1].flatten(1))
        r = h[:,-1]
        offset = (-r[:,30:42]/self.gain).clamp(-.1,.1)*float(self.direct)
        req = self.kp*(self.q0-r[:,6:18]-.005*r[:,18:30])+self.gain*(r[:,91:]+offset)-.05*self.kp*r[:,18:30]
        return state,recent,e,norm[:,-1],values[:,-1],req,hist[:,-1],r

    def parts(self,encoded,z,use,history):
        state,recent,err,x,out,req,hist,f = encoded
        code = state + history*recent + self.evidence(z)
        innovation = self.innovation((err*use[...,None]).flatten(1))
        hidden = self.head(code + innovation)
        base = self.nominal(hidden).reshape(-1,6,17)*self.spread+F.pad(f[:,62:65],(0,14))[:,None]
        mat = self.matrix(hidden).reshape(-1,12,48)
        gain = 2.*self.gate(hidden).sigmoid()
        # 以当前请求和模型名义电机负荷估计短时工作点。显式上限只在有证据时参与。
        demand = .65*req+.35*(out[:,64:76]*self.ys[64:76]+self.ym[64:76])
        return base,mat,gain,x,out,demand,z[:,:12],f

    def transfer(self,u,demand,loss):
        # 正负有限扰动分别通过同一个平滑限幅器，饱和方向与解除饱和方向的有效差分可不同。
        cap = self.limit*(1.-loss[:,None])
        q = demand[:,None]
        def bound(v):
            return v-F.softplus(v-cap,beta=2.)+F.softplus(-v-cap,beta=2.)
        clipped = (bound(q+u*self.gain)-bound(q))/self.gain
        return u+(3.*loss[:,None]).clamp(max=1.)*(clipped-u)

    def predict(self,parts,u):
        base,mat,gain,x,out,demand,loss,f = parts
        du = self.transfer(u,demand,loss)
        response = self.net(x[:,None]+(du @ self.inject)/self.xs)
        dv = response-out[:,None]
        # 在旧机身系更新速度。转动漂移按原四子步权重 5/8 做一阶投影。
        d = dv*self.ys
        dr = d[...,3:6]+.0125*d[...,9:12]
        g = f[:,None,3:6]
        vel = F.pad(f[:,None,54:56],(0,1))
        xy = (d[...,6:9]+torch.linalg.cross(vel,dr))[...,:2]
        yaw = -(g*d[...,9:12]).sum(-1,keepdim=True)
        gravity = torch.linalg.cross(g,dr)[...,:2]
        slope = torch.cat((xy,yaw,gravity,d[...,64:76]),-1)
        injection = self.input(torch.cat((dv*8.,du*20.),-1))*gain[:,None]
        learned = self.read(torch.cat((injection,(du*20.) @ mat),-1)).unflatten(-1,(6,17))
        return base[:,None]+slope[:,:,None]*self.carry+learned*self.delta, response

    def cost(self, y, command, u, last):
        e = y-F.pad(command,(0,14))[:,None,None]
        return (((e.square()*self.price).sum(-1)*self.discount).sum(-1)+.32*u.square().mean(-1)
                +.12*(u-last[:,None]).square().mean(-1))
