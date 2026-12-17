# Copyright (c) 2026-2027 zh
"""第三轮纯传感器闭环权限、因果性与回退测试。
用法：PYTHONPATH=. .venv/bin/python -B scripts/audit_round3.py
      PYTHONPATH=. .venv/bin/python -B scripts/audit_round3.py --trained --lock logs/round3/lock.json
"""
import ctypes as ct
from dataclasses import fields
import inspect
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch, PropertyMock

import mujoco
import numpy as np
import torch

from agents.supermimic.interfaces import TaskState
from agents.supermimic.response3 import Controller, World
from src.round2.protocol import load_actor
from src.round3.actor import ActorPolicy, Go2DeploymentObservation
from src.round3.evidence import Evidence
from src.round3.feedback import Feedback
from src.round3.physics import LOG, ROOT, Pool, make_model
from src.round3.protocol import SEEDS
from src.tasks.locomotion.go2_supermimic.mdp.reference_task import Go2ReferenceTaskModel
from tests.round2.test_sensor import FIXTURE, static_packets

R2 = ROOT/'logs/round2/v1/actor.pt'
VARIANTS = ('pace','blind_d','frame')
CODES = ('00','01','10','11')


def pairings(trained):
    """每个正式模型配二轮 Actor，各匹配策略配同种子去扰动模型，11 和 01 组另配完整模型。"""
    if not trained:
        return [(0,v,'r2') for v in VARIANTS]
    return [(s,v,'r2') for s in SEEDS for v in VARIANTS]+[
        (s,'blind_d',code) for s in SEEDS for code in CODES]+[(s,'pace','11') for s in SEEDS]+[
        (s,'pace','01') for s in SEEDS]


def native_streams(directory):
    # 二轮反事实夹具只复用注入场景。编译目标始终为当前第三轮采样器及估计器。
    cpp = FIXTURE.split('extern "C" int switched_model')[0]
    cpp = cpp.replace('src/round2/','src/round3/').replace('pool(nominal,1,1)','pool(nominal,1,1,.1,1.)')
    cpp = cpp.replace('spec[5]', 'spec[7]').replace('.25f,.27f}', '.25f,.27f,0,-1}')
    cpp = cpp.replace('.35f,.33f}', '.35f,.33f,3,2}')
    cpp = cpp.replace('116*k','120*k').replace('54);\n    }', '''54);
        for(int leg=0; leg<4; ++leg) out[120*k+116+leg]=row.estimator.force[leg][2];
    }''')
    mj = Path(mujoco.__file__).parent
    suite = directory/'front.so'
    subprocess.run(['g++','-std=c++17','-O3','-fopenmp','-shared','-fPIC','-I'+str(ROOT),
                    '-I'+str(mj/'include'),'-x','c++','-','-x','none',str(next(mj.glob('libmujoco.so.*'))),
                    '-Wl,-rpath,'+str(mj),'-o',str(suite)],input=cpp,text=True,check=True,
                   env=dict(os.environ,TMPDIR=str(directory)))
    lib = ct.CDLL(str(suite))
    p,i = ct.c_void_p,ct.c_int
    lib.contaminate.argtypes = [p,i,i,p,p]
    lib.contaminate.restype = i
    model = make_model()
    raw = np.ascontiguousarray(static_packets(model,count=96)[:,:42])
    result = np.zeros((6,len(raw),120),np.float64)
    for inject,output in enumerate(result):
        changed = lib.contaminate(model._address,inject,len(raw),raw.ctypes.data,output.ctypes.data)
        assert changed == int(inject!=0)
    assert result[0,-1,-4:].min() > 5
    x = torch.tensor(result[:,3::4,54:116].transpose(1,0,2),dtype=torch.float32)
    pkt = np.concatenate((result[:,:,42:54],result[:,:,30:42],result[:,:,116:120]),axis=-1)
    return result,x,torch.tensor(pkt.reshape(6,24,4,28).transpose(1,0,2,3),dtype=torch.float32)


def motion(actor):
    p = np.array([[0,0,0,1.,1.,0,-1],[0,0,0,.27,1.,1,2],
                  [5,.04,.07,1.,.32,0,-1],[4.,0,0,.30,.9,2,-1]],np.float32)
    cmd = torch.tensor([[.52,.1,-.2],[.42,-.15,.17],[.66,0.,0.],[.45,.07,.23]])
    pool = Pool(4,threads=2)
    agent = ActorPolicy(actor)
    x,tel = [],[]
    try:
        obs,_,_ = pool.advance(p,seeds=np.arange(17310,17314))
        for k in range(76):
            if k>=50:
                x.append(obs)
                tel.append(pool.telemetry(4))
            a,_ = agent.act(Go2DeploymentObservation(torch.from_numpy(obs),cmd))
            obs,_,_ = pool.advance(p,a.numpy())
    finally:
        pool.close()
    return torch.from_numpy(np.stack(x)), torch.from_numpy(np.stack(tel)), cmd


class PrivilegeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        settings = json.loads(os.environ['R3_AUDIT_CONFIG']) if 'R3_AUDIT_CONFIG' in os.environ else dict(
            trained=False,wm=dict(radius=.084,weight=1.,window=20),pi=1.)
        cls.setting = settings
        (LOG/'audit').mkdir(parents=True,exist_ok=True)
        temp = tempfile.TemporaryDirectory(prefix='probe_',dir=LOG/'audit')
        cls.addClassCleanup(temp.cleanup)
        cls.local = Path(temp.name)
        cls.front,cls.fx,cls.ft = native_streams(cls.local)
        cls.x,cls.t,cls.cmd = motion(load_actor('cpu',R2))
        cls.pairs = pairings(settings['trained'])
        cls.primary = cls.pairs[0]
        if not settings['trained']:
            with torch.random.fork_rng():
                torch.manual_seed(20331)
                for arm in VARIANTS:
                    torch.save(dict(variant=arm,weights=World(arm).state_dict()),cls.local/(arm+'.pt'))

    def policy(self,pair,b):
        seed,variant,code = pair
        actor = load_actor('cpu',R2 if code=='r2' else LOG/'actors'/str(seed)/(code+'.pt'))
        path = (LOG/'world'/str(seed) if seed else self.local)/(variant+'.pt')
        ctrl = Controller(path,b,'cpu','full',**self.setting['wm'])
        if seed:
            meta = torch.load(path,map_location='cpu',weights_only=True)
            self.assertEqual((meta['seed'],meta['variant']),(seed,variant))
            if code!='r2':
                ck = torch.load(LOG/'actors'/str(seed)/(code+'.pt'),map_location='cpu',weights_only=True)
                self.assertEqual((ck['seed'],ck['factor']),(seed,code))
        return ActorPolicy(actor,code=='r2' or code[0]=='1',code=='r2' or code[1]=='1',ctrl)

    def trace(self,pair,x,tel,command):
        agent = self.policy(pair,len(command))
        trajectory = []
        for obs,packet in zip(x,tel,strict=True):
            agent.selector.observe(packet)
            action,info = agent.act(Go2DeploymentObservation(obs,command))
            self.assertTrue(torch.isfinite(action).all())
            self.assertTrue(all(value.isfinite().all() for value in info.values()))
            self.assertTrue((agent.delta.abs().amax(1)<=info['radius']+1e-7).all())
            self.assertLessEqual(float(agent.delta.abs().max()),.100001)
            trajectory.append(torch.cat([action,agent.delta,info['z'],info['grad'],info['gain'][:,None]],1))
        self.assertFalse(any(p.requires_grad for m in (agent.actor,agent.selector.model) for p in m.parameters()))
        return torch.stack(trajectory)

    def test_01_motion_pose_immutable(self):
        np.testing.assert_array_equal(self.front[1],self.front[0])

    def test_02_mass_center_effort_friction(self):
        np.testing.assert_array_equal(self.front[2],self.front[0])

    def test_03_constraint(self):
        np.testing.assert_array_equal(self.front[3],self.front[0])

    def test_04_contact_and_scratch(self):
        for i in (4,5):
            np.testing.assert_array_equal(self.front[i],self.front[0])

    def test_05_no_truth_query_and_all_model_pairs(self):
        cmd = self.cmd[0].expand(len(self.front),-1)
        with patch.object(Go2ReferenceTaskModel,'tracking_velocity',side_effect=AssertionError), \
                patch.object(Go2ReferenceTaskModel,'body_linear_velocity',side_effect=AssertionError), \
                patch.object(TaskState,'context',new_callable=PropertyMock,side_effect=AssertionError):
            for pair in self.pairs:
                with self.subTest(pair=pair):
                    # 对每个注入样本使用同批位置前向。全输入逐位相等，整条决策轨迹也须相等。
                    left = self.trace(pair,self.fx,self.ft,cmd)
                    right = self.trace(pair,self.fx[:,:1].expand_as(self.fx),self.ft[:,:1].expand_as(self.ft),cmd)
                    self.assertTrue(torch.equal(left,right))

    def test_06_interface(self):
        self.assertEqual([f.name for f in fields(Go2DeploymentObservation)],['instruments','command'])
        for method,name in ((Controller.observe,'packet'),(Evidence.observe,'sample'),
                            (ActorPolicy.act,'observation'),(Controller.step,'history')):
            self.assertEqual(list(inspect.signature(method).parameters),['self',name])

    def test_07_completed_only_and_recovery(self):
        fit = Evidence(1,'cpu',3)
        packet = torch.zeros(1,4,28)
        packet[:,:,24:] = 37.5
        packet[:,:,3] = 15.
        packet[:,:,15] = 6.
        self.assertEqual(int(fit.estimate()[0].count_nonzero()),0)
        fit.observe(packet)
        cached = fit.estimate()[0]
        self.assertGreater(float(cached[0,3]),.4)
        packet[:,:,15] = 15.
        self.assertTrue(torch.equal(fit.estimate()[0],cached))
        fit.observe(packet)
        self.assertEqual(float(fit.estimate()[0][0,3]),0.)
        bad = torch.full_like(packet,float('nan'))
        fit.observe(bad)
        self.assertFalse(fit.clear.any())
        fit.observe(packet)
        z,count,_ = fit.estimate()
        self.assertEqual(int(count.sum()),0)
        self.assertEqual(int(z.count_nonzero()),0)

    def test_08_no_future(self):
        x,t = self.x.clone(),self.t.clone()
        x[17:,:,54:56] += .12
        t[17:,:, :,24:] += 12.
        early = self.trace(self.primary,self.x,self.t,self.cmd)
        later = self.trace(self.primary,x,t,self.cmd)
        self.assertTrue(torch.equal(early[:17],later[:17]))
        self.assertFalse(torch.equal(early[17:],later[17:]))

    def test_09_finite_bounded_and_causal_all_models(self):
        for pair in self.pairs:
            with self.subTest(pair=pair):
                grads = []
                grad = torch.autograd.grad
                def capture(*a,**kw):
                    result = grad(*a,**kw)
                    grads.append(result[0].detach())
                    return result
                with patch.object(torch.autograd,'grad',capture):
                    self.trace(pair,self.x,self.t,self.cmd)
                self.assertEqual(len(grads),2*len(self.x))
                self.assertTrue(torch.isfinite(torch.stack(grads)).all())
                self.assertGreater(float(torch.stack(grads).abs().max()),0.)
                m = self.policy(pair,3).selector.model
                h = torch.zeros(3,8,103)
                h[:,:,:62] = self.x[:8,:3].transpose(0,1)
                enc = m.encode(h)
                parts = m.dynamics(enc,torch.zeros(3,17))
                seq = torch.zeros(3,2,6,12)
                seq[:,1,4:] = .04
                y = m.rollout(parts,seq)
                torch.testing.assert_close(y[:,0,:4],y[:,1,:4],atol=1e-7,rtol=0)
                if pair[1]=='blind_d':
                    h[:,:,30:42] = 20.
                    h[:,:,67:79] = -5.
                    for p,q in zip(enc,m.encode(h)):
                        self.assertTrue(torch.equal(p,q))

    def test_10_fallback_and_bad_channels(self):
        for pair in self.pairs:
            with self.subTest(pair=pair):
                policy = self.policy(pair,len(self.cmd))
                for t in range(13):
                    policy.selector.observe(self.t[t])
                    policy.act(Go2DeploymentObservation(self.x[t],self.cmd))
                for k,value in [(56,0.),(57,1.),(58,0.),(54,float('nan')),(0,float('nan'))]:
                    x = self.x[-1].clone()
                    x[:,k] = value
                    policy.selector.observe(self.t[-1])
                    a,info = policy.act(Go2DeploymentObservation(x,self.cmd))
                    self.assertTrue(a.isfinite().all())
                    self.assertTrue((info['reason']!=0).all())
                    self.assertTrue(torch.equal(a,policy.base))
                policy.selector.observe(torch.full_like(self.t[0],float('inf')))
                a,info = policy.act(Go2DeploymentObservation(self.x[-1],self.cmd))
                self.assertTrue(torch.equal(a,policy.base))
                self.assertTrue((info['reason']!=0).all())

    def test_11_first_packet_and_feedback(self):
        policy = self.policy(self.primary,len(self.cmd))
        policy.selector = Feedback(policy,self.setting['pi'])
        for k in range(14):
            x = self.x[k].clone()
            c = self.cmd.clone()
            if k in (0,10):
                x[:,2] = float('nan')
                c[:,0] = float('nan')
            a,_ = policy.act(Go2DeploymentObservation(x,c))
            self.assertTrue(torch.isfinite(a).all())
            if k in (0,10):
                self.assertTrue(torch.equal(a,policy.base))


if __name__ == '__main__':
    unittest.main()
