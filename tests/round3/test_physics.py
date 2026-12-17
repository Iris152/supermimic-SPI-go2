# Copyright (c) 2026-2027 zh
"""原生环境分叉、参数切换、传感遥测及二轮等价测试。
运行 bash scripts/build_round3.sh
     PYTHONPATH=. .venv/bin/python -B -m unittest discover -s tests/round3 -p test_physics.py -v
"""
import unittest

import numpy as np

from src.round2.physics import Pool as OldPool
from src.round3.physics import Pool
from src.round3.protocol import expand

BASE = np.array([0., 0., 0., 1., 1., 0., -1.], np.float32)
RATED = np.tile([23.7, 23.7, 45.43], 4)


class PhysicsTest(unittest.TestCase):
    def pool(self, n, **kw):
        p = Pool(n, threads=2, **kw)
        self.addCleanup(p.close)
        return p

    def test_seed_and_default_match_round2(self):
        n = 8
        pool = self.pool(n)
        ref = OldPool(n, threads=2)
        self.addCleanup(ref.close)
        rng = np.random.default_rng(19197)
        params = np.tile(BASE[:5],(n, 1))
        for step in range(51):
            if step == 8:
                params[:] = [5., .02, .05, .25, .27]
            if step == 38:
                params[:] = BASE[:5]
            call = dict(seeds=np.arange(n)) if step == 0 else dict(action=rng.normal(size=(n,12)))
            new = pool.advance(expand(params), teacher=True, **call)
            old = ref.advance(params, teacher=True, **call)
            for a,b in zip(old,new):
                np.testing.assert_array_equal(a,b)

    def test_switch_effort_leg_and_joint_then_restore(self):
        pool = self.pool(4)
        p = np.tile(BASE, (4,1))
        p[:, 5] = np.arange(4)
        p[:, 3] = .21
        pool.advance(p, seeds=np.arange(4))
        # 正向饱和探测仅用于仿真器单元测试，不能用于闭环控制。
        for motor in (-1, 2, 1, 0, -1):
            p[:, 5] = (p[:, 5] + 1) % 4
            p[:, 6] = motor
            cap = np.tile(RATED,(4,1))
            for i,leg in enumerate(p[:,5].astype(int)):
                selected = np.arange(3) if motor < 0 else np.array([motor])
                cap[i, 3*leg + selected] *= p[i,3]
            _,score,_ = pool.advance(p, np.full((4,12), 60.))
            np.testing.assert_allclose(pool.diagnostics(4)[:,36:48],cap,rtol=1e-6)
            np.testing.assert_allclose(score[:,5:17],cap,rtol=1e-6)
        p[:,3] = 1.
        pool.advance(p,np.zeros((4,12)))
        np.testing.assert_allclose(pool.diagnostics(4)[:,36:48],np.tile(RATED,(4,1)))

    def test_contact_friction_active(self):
        pool = self.pool(1)
        p = BASE[None].copy()
        pool.advance(p, seeds=[77])
        for mu in (1.,.21,.45,1.):
            p[:,4] = mu
            for _ in range(14):
                pool.advance(p,np.zeros((1,12)))
            contact = pool.diagnostics(1)[0,48:]
            self.assertGreater(np.count_nonzero(contact),0)
            np.testing.assert_allclose(contact[contact>0],mu)

    def test_telemetry_is_noisy_causal_and_a_copy(self):
        pool = self.pool(2)
        p = np.tile(BASE,(2,1))
        pool.advance(p,seeds=[23,24])
        np.testing.assert_array_equal(pool.telemetry(2),0)
        x,score,_ = pool.advance(p,np.zeros((2,12)))
        tel = pool.telemetry(2)
        self.assertEqual(tel.shape,(2,4,28))
        self.assertEqual(tel.dtype,np.float32)
        self.assertGreater(np.abs(tel[0,:,:24]-tel[1,:,:24]).mean(),0.)
        self.assertGreater(np.abs(tel[:,-1,12:24]-score[:,5:17]).mean(),0.)
        # 独立按 α=0.45 重建电机低通末值，初始电机测值也使用加噪值。
        probe = self.pool(2)
        first,_,_ = probe.advance(p,seeds=[23,24])
        tau = first[:,42:54].astype(np.float64)
        for k in range(4):
            tau += .45*(tel[:,k,12:24]-tau)
        np.testing.assert_allclose(x[:,42:54],tau,atol=1e-6)
        np.testing.assert_array_equal(tel[:,-1,24:28],pool.diagnostics(2)[:,2:12:3])
        tel.fill(-1000)
        self.assertTrue((pool.telemetry(2)[:,:,24:]>=0).all())

    def test_fork_preserves_all_sensor_and_physics_buffers(self):
        pool = self.pool(2)
        p = np.array([BASE,[4.,.03,.08,.28,.28,3.,2.]],np.float32)
        pool.advance(p,seeds=[101,202])
        for _ in range(25):
            pool.advance(p,np.zeros((2,12)))
        pool.fork([1],[0])
        np.testing.assert_array_equal(*pool.telemetry(2))
        np.testing.assert_array_equal(*pool.diagnostics(2))
        p[0] = p[1]
        for k in range(36):
            if k == 10:
                p[:] = [6,-.02,.01,.3,.32,2,-1]
            if k == 21:
                p[:] = BASE
            for z in pool.advance(p,np.zeros((2,12)),teacher=True):
                np.testing.assert_array_equal(*z)
            np.testing.assert_array_equal(*pool.telemetry(2))

    def test_observer_bandwidth_and_compensation_are_separate(self):
        p = np.array([[0,0,0,.2,.4,2,2]],np.float32)
        pools = [self.pool(1,comp=cap,bandwidth=bw) for cap,bw in ((0.,1.),(0.,4.),(.1,1.))]
        for pool in pools:
            pool.advance(p,seeds=[3301])
        for _ in range(14):
            rows = [pool.advance(p,np.ones((1,12))*.4,teacher=True) for pool in pools]
            np.testing.assert_array_equal(rows[0][2],rows[1][2])
        self.assertGreater(np.abs(rows[0][0][:,30:42]).max(),.01)
        self.assertGreater(np.abs(rows[0][0][:,30:42]-rows[1][0][:,30:42]).max(),.01)
        self.assertGreater(np.abs(rows[0][2]-rows[2][2]).max(),.001)


if __name__ == '__main__':
    unittest.main()
