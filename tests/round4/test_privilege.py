# Copyright (c) 2026-2027 zh
"""实际部署权重的污染、时间因果和故障回退。用法：PYTHONPATH=. .venv/bin/python scripts/audit_round4.py"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from src.round2.control import Go2DeploymentObservation
from src.round4.evaluation import ROOT,setup
from src.round4.protocol import SEEDS
from src.round4.evidence import Evidence
from tests.round3 import test_privilege as old
from tests.round2.test_sensor import FIXTURE
from src.tasks.locomotion.go2_supermimic.mdp.reference_task import Go2ReferenceTaskModel


def streams():
    # 旧反事实夹具保留固定传感源。替换为第四轮物理内核，额外污染外力矩和模拟器内部缓存。
    cpp = FIXTURE.replace('src/round2/','src/round4/')
    for original,value in [('.07f,-.08f,.25f,.27f','.07f,-.08f,'+('.25f,'*12)+'.27f,.27f,.27f,.27f'),
                           ('-.02f,.07f,.35f,.33f','-.02f,.07f,'+('.35f,'*12)+'.33f,.33f,.33f,.33f')]:
        cpp = cpp.replace(original,value)
    cpp = cpp.replace('spec[5]', 'spec[19]').replace('state->qvel[0]=1e4-k;', '''
        std::fill_n(state->xfrc_applied,6*real->nbody,1e5-k);
        state->qvel[0]=1e4-k;''')
    with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as folder,patch.object(old,'FIXTURE',cpp):
        result,x,packet = old.native_streams(Path(folder))
    np.testing.assert_array_equal(result,np.broadcast_to(result[0],result.shape))
    return x,packet


class Boundary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cfg = json.loads((ROOT/'lock.json').read_text())['cfg']
        cls.x,cls.packet = streams()

    def test_deployed_arms(self):
        cmd = torch.tensor([[.65,-.07,.13]]).repeat(6,1)
        ident = torch.ones((6,4),dtype=torch.bool)
        calls = 0
        with patch.object(Go2ReferenceTaskModel,'tracking_velocity',side_effect=AssertionError):
            for seed in SEEDS:
                for name in ('full','scratch','frozen','blind_d','tune1','tune4','scratch1','scratch4'):
                    policy,sel,_ = setup(name,seed,6,'cpu',self.cfg)
                    policy.selector = sel
                    active = 0
                    for x,p in zip(self.x,self.packet):
                        sel.observe(p,ident)
                        a,items = policy.act(Go2DeploymentObservation(x,cmd))
                        for v in (a,items['grad'],items['innovation'],items['z'],items['gain'],items['pred1']):
                            self.assertTrue(v.isfinite().all())
                            torch.testing.assert_close(v,v[:1].expand_as(v),rtol=0.,atol=2.e-6)
                        self.assertLessEqual(policy.delta.abs().max(),.08401)
                        active += float(policy.delta.abs().max())
                    self.assertGreater(active,0.)
                    self.assertFalse(any(q.requires_grad for q in sel.model.parameters()))
                    calls += 1
        self.assertEqual(calls,24)

    def test_support_and_causality(self):
        d = torch.load(ROOT/'phases/48201.pt',weights_only=True,map_location='cpu')
        h = d['h'][:12]
        policy,sel,_ = setup('full',401,len(h),'cpu',self.cfg)
        x = sel.port(h,d['vertical'][:12])
        m = sel.model
        fresh = torch.ones(h.shape[:2],dtype=torch.bool)
        enc = m.encode(h,x,fresh)
        # 只改变最后一拍测量，不允许影响更早的两条创新。
        tail = h.clone()
        tail[:,-1,54] += .01
        enc2 = m.encode(tail,sel.port(tail,d['vertical'][:12]),fresh)
        torch.testing.assert_close(enc[2][:,:2],enc2[2][:,:2])
        self.assertGreater((enc[2][:,2]-enc2[2][:,2]).abs().sum(),.1)
        oldh = h.clone()
        oldh[:,-1,79:91] += .04
        enc3 = m.encode(oldh,x,fresh)
        self.assertGreater((enc3[2][:,-1]-enc[2][:,-1]).abs().sum(),.1)
        fresh[:,-1] = False
        self.assertEqual(m.encode(h,x,fresh)[2][:,-1].abs().max(),0.)
        # 不提供反馈便没有任何有效动作上限计数。
        ev = Evidence(1,'cpu')
        repeat = torch.tensor([12.]*12+[7.]*12+[38.]*4).expand(1,4,28)
        ev.observe(repeat,torch.tensor([[1,0,0,0]],dtype=torch.bool))
        self.assertEqual(ev.estimate()[1].max(),1)
        self.assertEqual(ev.estimate()[0][:,:12].max(),0.)

    def test_invalid_and_recovery(self):
        cmd = torch.tensor([[.65,0.,0.]]).repeat(6,1)
        policy,sel,_ = setup('full',401,6,'cpu',self.cfg)
        policy.selector = sel
        for i in range(20):
            x = self.x[i].clone()
            packet = self.packet[i].clone()
            if i==14:
                x[:,56] = 0.
            if i==15:
                x[:,57] = 1.
            if i==16:
                packet[:,3] = float('nan')
            if i==17:
                x[:,0] = float('nan')
            sel.observe(packet,torch.full((6,4),i!=13))
            a,stats = policy.act(Go2DeploymentObservation(x,cmd))
            self.assertTrue(a.isfinite().all() and stats['grad'].isfinite().all())
            if 13<=i<=17:
                torch.testing.assert_close(a,policy.base)

    def test_piecewise_response(self):
        _,sel,_ = setup('full',401,1,'cpu',self.cfg)
        m = sel.model
        loss = torch.full((1,12),.5)
        q = m.limit[None]*.5
        u = torch.tensor([.08,-.08])[None,:,None].expand(1,2,12)
        du = m.transfer(u,q,loss)
        self.assertTrue((du[:,0].abs()<du[:,1].abs()).all())
        torch.testing.assert_close(m.transfer(u,q,loss*0.),u)
