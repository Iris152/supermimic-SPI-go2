# Copyright (c) 2026-2027 zh
"""
内容：
    首轮桥接、延迟探针及传感槽位的行为验证。无需训练，CPU 下数秒。
用法：
    PYTHONPATH=. .venv/bin/python -m unittest discover -s tests/round4 -p test_legacy.py -v
"""

import unittest

import numpy as np
import torch

from agents.supermimic.interfaces import append_history
from src.round2.control import Go2DeploymentObservation, executed
from src.round2.protocol import load_actor
from src.round2.teacher import Teacher
from src.round3.actor import ActorPolicy
from src.round3.physics import Pool
from src.round4.legacy import (ACTOR, CONTEXT, ConditionProbe, LegacyPool, compile_pool, design,
                               initial, level_rotation, mapped, rollout)


class LegacyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(481210)
        compile_pool()
        cls.teacher = Teacher('cpu')
        cls.policy = ActorPolicy(load_actor('cpu', ACTOR))
        cmd, ids, schedule = design(1, 481210, 100)
        b = len(ids)
        cls.pool = LegacyPool(b, 2)
        reference = Pool(b, threads=2)
        obs, _, raw = cls.pool.advance(schedule[0], seeds=ids, teacher=True)
        reference.advance(schedule[0], seeds=ids)
        cls.archive = []
        for t in range(91):
            base = cls.policy.propose(Go2DeploymentObservation(torch.from_numpy(obs), torch.from_numpy(cmd[t])))
            if t >= 89:
                cls.archive.append((cls.policy.h.clone(), torch.from_numpy(cls.pool.telemetry(b)).clone(), t))
            if t == 90:
                aligned = cls.pool.refreshed(b)
                cls.args = [torch.from_numpy(x) for x in (raw, aligned, schedule[t])]
                cls.vert = torch.from_numpy(cls.pool.telemetry(b))[:, -1, 24:28]
                cls.step = t
                axes = np.eye(12, dtype=np.float32)*.02
                cls.lag = cls.pool.lag_probe(base.numpy(), np.concatenate((axes, -axes)))
                cls.truth = reference.advance(schedule[t], base.numpy())
                repeat = cls.pool.advance(schedule[t], base.numpy())
                np.testing.assert_array_equal(cls.truth[0], repeat[0])
                np.testing.assert_array_equal(cls.truth[1], repeat[1])
                break
            a = cls.policy.commit(torch.zeros_like(base)).numpy()
            obs, _, raw = cls.pool.advance(schedule[t], a, teacher=True)
            reference.advance(schedule[t], a)
        reference.close()
        cls.pool.close()

    def bridge(self, args):
        return initial(self.teacher, *args, self.policy.history, self.policy.h, self.vert, self.step)

    def test_sensor_isolation(self):
        states = self.bridge(self.args)
        polluted = [x.clone() for x in self.args]
        for x in polluted[:2]:
            x[:, :3] += 10.
            x[:, 19:25] += 20.
            x[:, 61:73] += 100.
        polluted[2][:, 0] += 2.
        changed = self.bridge(polluted)
        for key in ('est', 'est_lag', 'est_now'):
            torch.testing.assert_close(changed[key].data, states[key].data, atol=0, rtol=0)
        self.assertFalse(torch.equal(changed['truth'].data, states['truth'].data))
        self.assertFalse(torch.equal(changed['est_known'].context, states['est_known'].context))
        x = self.policy.current
        torch.testing.assert_close(level_rotation(x[:, 3:6])[:, 2], -x[:, 3:6])
        self.assertTrue((states['est'].physical[:, 99:109:3] <= 0.).all())

    def test_causal_sensor_conditions(self):
        states = self.bridge(self.args)
        monitor = ConditionProbe(self.teacher, len(self.vert))
        monitor.observe(*self.archive[0])
        self.assertEqual(monitor.info.count_nonzero(), 0)
        self.assertEqual(monitor.rhs.count_nonzero(), 0)
        monitor.observe(*self.archive[1])
        self.assertGreater(monitor.info.count_nonzero(), 0)
        self.assertGreater(monitor.rhs.count_nonzero(), 0)
        variants, data = monitor.states(states, self.step)
        self.assertTrue(torch.isfinite(data['spectrum']).all())
        polluted = [x.clone() for x in self.args]
        polluted[0].zero_()
        polluted[1].zero_()
        polluted[2][:, :5] = 5.
        altered, _ = monitor.states(self.bridge(polluted), self.step)
        for key in CONTEXT[:-1]:
            torch.testing.assert_close(variants[key].data, altered[key].data, atol=0., rtol=0.)
        self.assertFalse(torch.equal(variants['known_now'].context, altered['known_now'].context))
        spec = self.args[2]
        z = torch.cat((spec[:, :1]/4., spec[:, :1]*spec[:, 1:3]/.3), 1)
        exact = mapped(self.teacher, states['est'], z)
        torch.testing.assert_close(exact.context[:, [13,14,15,26]], states['truth'].context[:, [13,14,15,26]])

    def test_targets_and_legacy_transition(self):
        wm = self.teacher.selector.world_model
        task = wm.task
        states = self.bridge(self.args)
        hist, base = self.policy.history, self.policy.base
        state = states['truth']
        torch.testing.assert_close(states['bridge'].physical[:, 97:109], -states['sign'].physical[:, 97:109])
        self.assertLess(state.physical[:, 99:109:3].mean(), 0.)
        self.assertEqual(sum(v.numel() for v in wm.parameters()), 2514012)
        self.assertTrue((wm.input_norm.mean[96:106:3] < -30.).all())
        inputs = task.model_input(state, base)
        torch.testing.assert_close(inputs[:, 122:134], executed(self.policy.current, base))
        torch.testing.assert_close(inputs[:, 134:146], hist[:, -1, 30:42])
        torch.testing.assert_close(inputs[:, 300:312], self.policy.current[:, 30:42])
        torch.testing.assert_close(inputs[:, 223:300], state.physical[:, :1].expand(-1, 77))
        perturb = torch.zeros_like(base, requires_grad=True)
        predicted = rollout(wm, self.policy.actor, state, hist, torch.zeros(len(base), dtype=torch.bool), perturb)
        derivative = torch.autograd.grad(predicted[..., :3].sum(), perturb)[0]
        self.assertTrue(derivative.isfinite().all() and derivative.abs().max() > 0.)
        for i in range(6):
            state = wm(state, self.policy.actor(hist))
            torch.testing.assert_close(predicted[:, i, :3], task.tracking_velocity(state))
            hist = append_history(hist, task.observe(state))

    def test_lag_probe(self):
        self.assertGreater(np.max(abs(self.lag[:, 0, :12]-self.lag[:, 0, 12:])), 0.)
        np.testing.assert_array_equal(self.lag[:, -1], np.broadcast_to(self.truth[1][:, None, :3], self.lag[:, -1].shape))


if __name__ == '__main__':
    unittest.main()
