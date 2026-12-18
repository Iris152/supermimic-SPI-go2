# Copyright (c) 2026-2027 zh
"""第四轮物理干预、真实分叉、采样时序和离线力矩核对。
用法：
    bash scripts/build_round3.sh && bash scripts/build_round4.sh
    PYTHONPATH=. .venv/bin/python -B -m unittest discover -s tests/round4 -p test_physics.py -v
"""
import unittest

import mujoco as mj
import numpy as np

from src.round2.physics import make_model
from src.round3.physics import Pool as Prior
from src.round4.physics import Pool

Q = np.array([.1, .9, -1.8, -.1, .9, -1.8]*2)
SCALE = np.tile([.25, .5, .5], 4)
RATED = np.tile([23.7, 23.7, 45.43], 4)
NEUTRAL = np.r_[np.zeros(3), np.ones(16), np.zeros(6)].astype(np.float32)


class Physics(unittest.TestCase):
    def pool(self, n, **settings):
        p = Pool(n, threads=2, **settings)
        self.addCleanup(p.close)
        return p

    def test_old_dynamics_and_sampling(self):
        n = 9
        pool = self.pool(n)
        old = Prior(n, threads=2)
        self.addCleanup(old.close)
        rng = np.random.default_rng(41908)
        spec = np.tile(NEUTRAL, (n, 1))
        prev = np.tile([0., 0., 0., 1., 1., 0., -1.], (n, 1))
        for t in range(65):
            if t == 24:
                spec[:, :3] = prev[:, :3] = [5., .02, -.04]
                spec[:, 3+8] = prev[:, 3] = .43
                spec[:, 15:19] = prev[:, 4:5] = .51
                prev[:, 5:] = [2., 2.]
            if t == 41:
                spec[:] = NEUTRAL
                prev[:] = [0., 0., 0., 1., 1., 0., -1.]
            args = dict(seeds=np.arange(n)) if not t else dict(action=rng.normal(0., .2, (n, 12)))
            now = pool.advance(spec, teacher=True, **args)
            before = old.advance(prev, teacher=True, **args)
            for a, b in zip(now, before, strict=True):
                np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(pool.telemetry(n), old.telemetry(n))
            np.testing.assert_array_equal(pool.diagnostics(n), old.diagnostics(n))

    def test_angular_and_linear_impulse_then_release(self):
        # 独立用每子步的 mj_applyFT 累积广义力，检验质心、坐标顺序与脉冲持续时间。
        pool = self.pool(1, comp=0.)
        p = NEUTRAL[None].copy()
        pool.advance(p, seeds=[99])
        m = make_model()
        m.body('cargo').inertia[:] = 1.e-6*np.array([.0052, .0116, .0136])/3
        d = mj.MjData(m)
        mj.mj_setConst(m, d)
        mj.mj_resetData(m, d)
        d.qpos[2], d.qpos[7:], d.ctrl[:] = .29, Q, Q
        mj.mj_forward(m, d)
        k = m.body('base').id
        for t in range(19):
            p[:, 19:] = [11., -15., 6., 1.3, -.3, -.81] if t < 7 else 0.
            _, _, truth = pool.advance(p, np.zeros((1, 12)), teacher=True)
            for _ in range(4):
                mj.mj_kinematics(m, d)
                mj.mj_comPos(m, d)
                d.qfrc_applied[:] = 0.
                w = p[0, 19:].astype(float)
                mj.mj_applyFT(m, d, w[:3], w[3:], d.xipos[k], k, d.qfrc_applied)
                mj.mj_step(m, d)
            np.testing.assert_allclose(truth[0, :37], np.r_[d.qpos, d.qvel], atol=2e-6)
        self.assertAlmostEqual(d.time, .38)

    def test_fork_keeps_held_packets_history_and_physics(self):
        p = np.tile(NEUTRAL, (2, 1))
        pool = self.pool(2)
        pool.advance(p, seeds=[817, 904])
        p[1, :3] = [3., -.03, .04]
        p[1, [6, 14]] = [.76, .60]
        p[1, 15:19] = [.29, .73, 1.4, 1.]
        p[1, 19:] = [8., 2., 1., -2., 0., .2]
        for _ in range(23):
            pool.advance(p, np.zeros((2, 12)))
        pool.fork([1], [0])
        p[0] = p[1]
        for t in range(65):
            for read in (pool.actuation, pool.telemetry, pool.diagnostics, pool.fresh):
                np.testing.assert_array_equal(*read(2))
            if t == 17:
                p[:] = NEUTRAL
            for data in pool.advance(p, np.zeros((2, 12)), teacher=True):
                np.testing.assert_array_equal(*data)

    def test_measured_contact_mu_and_joint_caps(self):
        pool = self.pool(1)
        p = NEUTRAL[None].copy()
        pool.advance(p, seeds=[88])
        for mu in ([.22, .53, 1.42, 1.8], 1.):
            p[:, 15:19] = mu
            contacts = np.zeros(4, bool)
            for _ in range(18):
                pool.advance(p, np.zeros((1, 12)))
                measured = pool.diagnostics(1)[0, 48:]
                valid = measured > 0
                contacts |= valid
                np.testing.assert_array_equal(measured[valid], p[0, 15:19][valid])
            self.assertTrue(contacts.all())
        for cap in (np.linspace(.4, .9, 12), 1.):
            p[:, 3:15] = cap
            pool.advance(p, np.full((1, 12), 15.))
            np.testing.assert_allclose(pool.diagnostics(1)[0, 36:48], cap*RATED, rtol=1e-6)
            np.testing.assert_allclose(pool.actuation(1)[0, 0, 24:36], cap*RATED, rtol=1e-6)

    def test_readback_and_repeated_samples(self):
        rng = np.random.default_rng(490)
        n = 12
        p = np.tile(NEUTRAL, (n, 1))
        p[:, 3:15] = rng.uniform(.5, .9, (n, 12))
        for cap in (0., .1):
            pool = self.pool(n, comp=cap)
            x, _, _ = pool.advance(p, seeds=np.arange(n))
            self.assertFalse(pool.fresh(n).any())
            packets, flags = [], []
            for _ in range(90):
                a = rng.uniform(-.33, .33, (n, 12)).astype(np.float32)
                offset = np.clip(-x[:, 30:42]/np.tile([5., 10., 20.], 4), -cap, cap)
                x, y, _ = pool.advance(p, a)
                target, asked, actual, du = np.split(pool.actuation(n), 4, axis=2)
                np.testing.assert_allclose(du[:, 0], offset, atol=1e-7)
                np.testing.assert_allclose(target, Q+SCALE*(a[:, None]+du), atol=2e-7)
                clip = RATED*p[:, None, 3:15]
                np.testing.assert_allclose(actual, np.clip(asked, -clip, clip), atol=2e-6)
                np.testing.assert_array_equal(actual[:, -1], y[:, 5:17])
                packets.append(pool.telemetry(n)[:, :, :24])
                flags.append(pool.fresh(n))
            fresh = np.concatenate(flags, 1)
            repeated = (np.diff(np.concatenate(packets, 1), axis=1)==0).all(-1)
            self.assertGreater(repeated.sum(), 0)
            np.testing.assert_array_equal(repeated, ~fresh[:, 1:])


if __name__ == '__main__':
    unittest.main()
