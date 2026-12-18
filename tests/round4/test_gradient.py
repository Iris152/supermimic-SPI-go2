# Copyright (c) 2026-2027 zh
"""开发源和合成夹具。用法：.venv/bin/python tests/round4/test_gradient.py
不打开第四轮模型或正式日程。先执行 bash scripts/build_round4.sh。
"""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch

from scripts.round4_gradient_metrics import saturation, masks, extract
from scripts.round4_gradient_verify import replay, audit_step
from src.round2.control import Go2DeploymentObservation
from src.round3.evaluation import setup
from src.round4.gradient import K, STEP, GRAD_LOCK, OUT, aligned, run
from src.round4.physics import Pool
from src.round4.protocol import schedule, BASE


class PhysicalGradient(unittest.TestCase):
    def test_interleaved(self):
        cases = ['normal', 'offset', 'yaw']
        design = schedule(24, 49017, cases=cases)
        phases, ids = [], []
        for i, spec, times in aligned(design, cases):
            phases.extend(np.array(times)%30)
            ids.append(spec[1])
            for actual, original in zip(spec, design, strict=True):
                np.testing.assert_array_equal(actual,original[:, i::6] if actual.ndim==3 else original[i::6])
        np.testing.assert_array_equal(np.bincount(phases), 2)
        np.testing.assert_array_equal(np.stack(ids,1).reshape(-1), design[1])
        self.assertEqual(GRAD_LOCK['branches'],109)

    def test_events(self):
        ticks = np.array([80,95,100,105,116,120,121,140])
        time = np.broadcast_to(ticks[:,None],(len(ticks),3))
        meta = dict(ticks=time, cases=np.array(['normal','leg_fl','sustain']), events=np.array([[-1,-1],[100,-1],[100,120]]),
                    ids=np.arange(3), params=np.zeros((150,3,25)))
        test = np.ones((2,len(ticks),3),bool)
        groups = masks(meta,dict(stable=test,crossed=test,pi_active=test))
        self.assertTrue(groups['crossing'][0,1,1] and not groups['pre'][0,1,1])
        self.assertTrue(groups['onset'][1,2,2] and not groups['early_feedback'][1,2,2])
        self.assertTrue(groups['late'][1,5,1] and groups['early_feedback'][1,6,2])
        self.assertTrue(groups['repeated'][0,5,2] and not groups['repeated'][0,4,2])
        self.assertTrue(not groups['main'][0,2,0])

    def test_asymmetric(self):
        # 半数关节正向、半数负向贴近上限。双侧增益为 0.25 和 1。
        step = np.tile([5.,10.,20.],4)*STEP[-1]
        sign = np.tile([-1,1],6)
        cap = np.tile([17.,17.,34.],4)
        zero = sign*(cap-.25*step)
        delta = np.r_[np.zeros((1,12)),np.diag(step),-np.diag(step)]
        demand = np.broadcast_to((zero+delta)[None,:,None,:], (3,25,4,12))
        motor = np.concatenate([demand,demand.clip(-cap,cap)],-1)
        pred = np.zeros((3,2,K,6,17))
        pred[:,:,[0,*range(K-24,K)],0,5:] = motor[:,None,:,-1,12:]
        data = saturation(motor,pred)
        self.assertTrue(data['edge'].all() and not data['clipped'].any())
        for key in ('first','end','forecast'):
            np.testing.assert_allclose(data[key+'_in'], 1.)
            np.testing.assert_allclose(data[key+'_out'], .25)

    def test_transfer_fixture(self):
        """同一未训练夹具的交叉交换、风险与保持包处理，独立检查真实任务指令。"""
        from agents.supermimic.transfer4 import Transfer
        from src.round4.controller import Controller
        from src.round4.gradient import METHODS
        torch.manual_seed(813)
        cfg = json.loads(Path('logs/round3/lock.json').read_text())['cfg']
        cfg.update(window=20, alpha=1., space='hybrid', radius=.084, profile=[.05]*30, risk=.3)
        weights = dict(arm='tune', weights=Transfer().state_dict())
        cases = ['mass', 'yaw', 'push_y']
        spec = schedule(1,49017,cases=cases)
        models = {}
        for key in METHODS:
            if key.startswith('r3_'):
                models[key] = setup(key[3:],301,3,'cpu',cfg)[:2]
            else:
                policy = setup('baseline',301,3,'cpu',cfg)[0]
                models[key] = policy, Controller(policy,weights,3,'cpu',key,cfg)
        reference = setup('feedback',301,3,'cpu',cfg)[:2]
        OUT.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            folder = Path(tmp)/'fixture'
            run(spec,cases,models,reference,[61],folder,'cpu',2)
            _, (values, flags, _) = extract(folder)
            self.assertEqual(flags['duplicate'].sum(),3)
            np.testing.assert_allclose(values['j3'][:,:,0], values['j3'][:,:,4], atol=1.e-6)
            controller = models['full'][1]
            controller.observe(torch.zeros(3,4,28), torch.zeros(3,4,dtype=torch.bool))
            history = models['full'][0].h
            du, stats = controller.step(history)
            torch.testing.assert_close(du,torch.zeros_like(du))
            torch.testing.assert_close(stats['reason'],torch.full_like(stats['reason'],3))
            checked = controller.gradient(controller.parts,history[:,-1,62:65],history[:,-1,79:91])
            torch.testing.assert_close(stats['grad'],checked[:,0])

    def test_replay(self):
        """独立从初态展开相同批形状，核对每一拍冻结策略和全部物理分支的结果。"""
        cfg = json.loads(Path('logs/round3/lock.json').read_text())['cfg']
        n, t = 2, 65
        command = np.full((72,n,3),[.43,-.03,.08], np.float32)
        params = np.broadcast_to(BASE, (72,n,25)).copy()
        params[t+1:,0,19:21] = [7.,-5.]
        params[t:,1,3:6] = .6
        params[t:,1,15:19] = [.5,1.2,.4,.9]
        ids = np.array([70134,70135],np.int32)
        events = np.array([[t+1,-1],[t,-1]])
        arms = {name: setup(name,301,n,'cpu',cfg)[:2] for name in ('full','fixed','feedback')}
        models = {'r3_full':arms['full'], 'r3_fixed':arms['fixed']}
        OUT.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            folder = Path(tmp)/'fixture'
            run((command,ids,params,events), ['mass','offset'], models, arms['feedback'], [t,t+1],folder,'cpu',2)
            meta, (values, flags, _) = extract(folder)
            with np.load(folder/'mother.npz') as f:
                tr = f['trajectory']
                replay(tr,ids,params,f['packets'],f['fresh'])
            for i, tick in enumerate(meta['ticks'][:, 0]):
                audit_step(folder,tick,i,tr,command[tick],{**values, **flags})
            with np.load(folder/f'step_{t}.npz') as f:
                d = dict(f)
        k = d['u'].shape[1]
        rows = np.arange(n).repeat(k)
        pool = Pool(n*k,threads=2)
        self.addCleanup(pool.close)
        obs, _, _ = pool.advance(params[0,rows],seeds=ids[rows])
        policy = setup('baseline',301,n*k,'cpu',cfg)[0]
        for tick in range(t+6):
            obs_t = Go2DeploymentObservation(torch.tensor(obs), torch.tensor(command[tick,rows]))
            policy.propose(obs_t)
            if tick<t:
                policy.base = torch.tensor(tr[tick,rows,62:74])
                delta = torch.tensor(tr[tick,rows,74:86])
            elif tick==t:
                policy.base = torch.tensor(tr[tick,rows,62:74])
                delta = torch.tensor(d['u'].reshape(-1,12))
            else:
                delta = torch.zeros_like(policy.base)
            a = policy.commit(delta)
            obs, y, _ = pool.advance(params[tick,rows],a.numpy())
            if tick>=t:
                true = d['truth'][:,:,tick-t,:17]
                np.testing.assert_array_equal(y[:,:17].reshape(n,k,17),true)


if __name__ == '__main__':
    unittest.main()
