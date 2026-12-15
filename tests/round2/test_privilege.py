# Copyright (c) 2026-2027 zh
"""
内容：
    第二轮权限、因果性及回退测试。回放固定的传感流，独立破坏物理和评分通道。
用法：
    PYTHONPATH=. .venv/bin/python -B scripts/audit_round2.py --checkpoint 模型.pt --actor 策略.pt
"""

from dataclasses import fields
import inspect
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, PropertyMock

import numpy as np
import torch

from agents.supermimic.interfaces import TaskState
from agents.supermimic.response2 import Adaptation, Controller, Response, feedback
from src.round2.control import Go2DeploymentObservation, Policy
from src.round2.physics import LOG, Pool
from src.round2.protocol import R1, load_actor
from src.tasks.locomotion.go2_supermimic.mdp.reference_task import Go2ReferenceTaskModel


class PrivilegeTest(unittest.TestCase):
    """CPU 确定性重放。物理前端另由原生隔离测试覆盖。"""

    @classmethod
    def setUpClass(cls):
        from test_sensor import TestSensorIsolation
        TestSensorIsolation.setUpClass()
        cls.addClassCleanup(TestSensorIsolation.doClassCleanups)
        cls.frontend = TestSensorIsolation
        torch.set_num_threads(1)
        cls.settings = json.loads(os.environ["R2_AUDIT_SETTINGS"]) if "R2_AUDIT_SETTINGS" in os.environ else dict(probe=.01)
        cls.actor = load_actor("cpu", Path(os.environ.get("R2_AUDIT_ACTOR", R1)))
        cls.tmp = tempfile.TemporaryDirectory(dir=LOG, prefix="teacher_dev_audit_")
        cls.addClassCleanup(cls.tmp.cleanup)
        if "R2_AUDIT_CHECKPOINT" in os.environ:
            cls.checkpoint = Path(os.environ["R2_AUDIT_CHECKPOINT"])
        else:
            with torch.random.fork_rng():
                torch.manual_seed(8207)
                cls.checkpoint = Path(cls.tmp.name) / "fixture.pt"
                torch.save(Response().state_dict(), cls.checkpoint)
        cls.spec = np.array([[0,0,0,1,1], [4,0,.07,1,1], [0,0,0,1,.3], [2,0,0,.4,1]], np.float32)
        cls.cmd = torch.tensor([[.5,0.,0.], [.6,-.1,.2], [.3,.15,.1], [.7,.1,-.2]])
        n = len(cls.cmd)
        pool = Pool(n, threads=2)
        try:
            obs, _, _ = pool.advance(cls.spec, seeds=np.arange(800, 800+n))
            agent = Policy(cls.actor)
            samples = []
            for _ in range(40):
                instruments = torch.from_numpy(obs)
                samples.append(instruments)
                a, _ = agent.act(Go2DeploymentObservation(instruments, cls.cmd))
                obs, _, _ = pool.advance(cls.spec, a.numpy())
            cls.stream = torch.stack(samples)
        finally:
            pool.close()

    def policy(self):
        return Policy(self.actor, Controller(self.checkpoint, len(self.cmd), "cpu", "full", **self.settings))

    def trace(self, stream):
        pi = self.policy()
        values = []
        for sample in stream:
            action, stats = pi.act(Go2DeploymentObservation(sample, self.cmd))
            values.append(torch.cat((action, pi.delta, stats["z"], stats["cov"], stats["gain"][:, None]), 1))
        return torch.stack(values)

    def invariant(self, injection):
        # 直接向生产 C++ 采样和估计入口注入异常物理状态。固定的是噪声前通道，不固定估计结果。
        measured = self.frontend.run_trial(injection)
        raw, alternative = self.frontend.nominal, measured
        np.testing.assert_array_equal(raw[:, :54], alternative[:, :54])

        def downstream(sample):
            x = torch.tensor(sample[3::4, 54:], dtype=torch.float32)
            return self.trace(x[:, None].expand(-1, len(self.cmd), -1))

        self.assertTrue(torch.equal(downstream(raw), downstream(alternative)))
        np.testing.assert_array_equal(raw[:, 54:], alternative[:, 54:])

    def test_01_velocity(self):
        self.invariant(1)

    def test_02_dynamics(self):
        self.invariant(2)

    def test_03_constraint(self):
        self.invariant(3)

    def test_04_contact(self):
        self.invariant(4)

    def test_05_support_target(self):
        frame = torch.zeros(4, 103)
        frame[:, :62] = self.stream[-1]
        actual = feedback(frame)
        expected = torch.cat((frame[:, 54:56], -(frame[:, :3] * frame[:, 3:6]).sum(-1, keepdim=True),
                              frame[:, 42:54]), -1)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        # 首次封存不含任何观测增量。已完成的零干预允许辨识偏差，不增加增益信息。
        fit = Adaptation(4, "cpu")
        accepted = torch.ones(4, dtype=torch.bool)
        weights = torch.ones(4)
        scales = torch.ones(15)
        parts = (torch.zeros(4,6,17), torch.ones(4,102,12), torch.zeros(4,102),
                 torch.zeros(4,15), torch.ones(4,15,12))
        fit.update(frame, weights, accepted, scales)
        self.assertEqual(int(fit.info.count_nonzero()), 0)
        fit.seal(parts, accepted)
        self.assertEqual(int(fit.info.count_nonzero()), 0)
        z, _, _, excited, _ = fit.update(frame, weights, accepted, scales)
        torch.testing.assert_close(fit.rhs[:, :3], expected[:, :3].clamp(-4,4))
        self.assertFalse(excited.any())
        self.assertEqual(int(z[:, 3:].count_nonzero() + fit.info[:, 3:].count_nonzero()), 0)
        frame[:, 79] = .02
        rhs = fit.rhs.clone()
        fit.update(frame, weights, accepted, scales)
        torch.testing.assert_close(fit.rhs[:, :3], .93 * rhs[:, :3] + (expected[:, :3] - .02).clamp(-4,4))
        self.assertGreater(float(fit.info[:, 3].min()), 0.)
        self.assertEqual(int(fit.info[:, 4:].count_nonzero()), 0)

    def test_06_no_tracking_oracle(self):
        with patch.object(Go2ReferenceTaskModel, "tracking_velocity", side_effect=AssertionError), \
                patch.object(Go2ReferenceTaskModel, "body_linear_velocity", side_effect=AssertionError):
            self.trace(self.stream[:12])

    def test_07_no_context(self):
        self.assertEqual([f.name for f in fields(Go2DeploymentObservation)], ["instruments", "command"])
        self.assertEqual(list(inspect.signature(Policy.act).parameters), ["self", "observation"])
        self.assertEqual(list(inspect.signature(Controller.step).parameters), ["self", "history"])
        with patch.object(TaskState, "context", new_callable=PropertyMock, side_effect=AssertionError):
            self.trace(self.stream[:12])

    def test_08_prefix(self):
        changed = self.stream.clone()
        changed[22:, :, :3] += .75
        changed[22:, :, 54:56] += .4
        left, right = self.trace(self.stream), self.trace(changed)
        self.assertTrue(torch.equal(left[:22], right[:22]))
        self.assertFalse(torch.equal(left[22:], right[22:]))

    def test_09_finite_gradients(self):
        agent = self.policy()
        actual_grad = torch.autograd.grad
        gradients = []

        def check(*args, **kwargs):
            results = actual_grad(*args, **kwargs)
            gradients.append(results[0].detach())
            return results

        with patch.object(torch.autograd, "grad", check):
            for x in self.stream:
                action, stats = agent.act(Go2DeploymentObservation(x, self.cmd))
                self.assertTrue(action.isfinite().all())
                self.assertTrue(all(value.isfinite().all() for value in stats.values()))
                self.assertTrue((agent.delta.abs().amax(1) <= stats["radius"] + 1e-6).all())
                self.assertLessEqual(float(agent.delta.abs().max()), .100001)
        self.assertEqual(len(gradients), len(self.stream))
        grads = torch.stack(gradients)
        self.assertTrue(grads.isfinite().all())
        self.assertGreater(float(grads.abs().max()), 0.)

    def test_10_fallback(self):
        agent = self.policy()
        for x in self.stream[:16]:
            agent.act(Go2DeploymentObservation(x, self.cmd))
        for mode in ("missing", "uncertain", "slip", "invalid"):
            sample = self.stream[-1].clone()
            sample[:, 3:6] = torch.tensor([0.,0.,-1.])
            sample[:, :3] = 0
            sample[:, 56:59] = torch.tensor([1.,0.,1.])
            if mode == "missing":
                sample[:, 56] = 0
            elif mode == "uncertain":
                agent.selector.state.error.fill_(100.)
            elif mode == "slip":
                sample[:, 57] = 1
            else:
                sample[:, 54] = float("nan")
            action, stats = agent.act(Go2DeploymentObservation(sample, self.cmd))
            self.assertTrue(torch.equal(action, agent.base))
            self.assertEqual(int(agent.delta.count_nonzero()), 0)
            self.assertEqual(int(stats["probe"].count_nonzero()), 0)
            self.assertTrue((stats["reason"] == {"missing":5,"uncertain":3,"slip":5,"invalid":6}[mode]).all())
            agent.selector.state.error.fill_(1.)


if __name__ == "__main__":
    unittest.main()
