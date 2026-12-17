# Copyright (c) 2026-2027 zh
"""验证递推因果性、零点、微分和传感辨识。运行 .venv/bin/python -m unittest discover -s tests/round3 -p test_world.py
正式训练用 PYTHONPATH=. .venv/bin/python scripts/train_response3.py --seconds 630，九模型等量并行，
要求梯度、预测、九个选模指标有限，优化时长至少 600 秒，训练与验证轨迹独立。
"""
import unittest
import torch
from agents.supermimic.response3 import World
from src.round3.evidence import Evidence
from scripts.train_response3 import objective, ARMS


class TestWorld(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(33)
        self.h = torch.randn(5, 8, 103)
        self.m = World('pace')
        self.z = torch.zeros(5, 17)

    def test_causal(self):
        m = self.m
        parts = m.dynamics(m.encode(self.h), self.z)
        u = torch.randn(5, 2, 6, 12)*.03
        u[:, :, :3] = 0
        v = m.rollout(parts, u)
        torch.testing.assert_close(v[:, 0, :3], parts[0][:, :3])
        self.assertGreater(float((v[:, 0, 3:]-v[:, 1, 3:]).abs().max().detach()), 1.e-5)

    def test_derivative(self):
        m = self.m.double()
        parts = m.dynamics(m.encode(self.h.double()), self.z.double())
        u = torch.zeros(5, 1, 12, dtype=torch.float64, requires_grad=True)
        directions = torch.randn_like(u)
        y = m.single(parts, u)
        g = torch.autograd.grad(y[:, :, 5, :3].sum(), u)[0]
        eps = 1e-6
        diff = (m.single(parts, eps*directions)-m.single(parts, -eps*directions))/(2*eps)
        torch.testing.assert_close((g*directions).sum(), diff[:, :, 5, :3].sum(), rtol=1.e-5, atol=1.e-7)

    def test_hidden_d(self):
        m = World('blind_d')
        h = self.h.clone()
        h[:, :, 30:42] = 100.
        for x, y in zip(m.encode(h), m.encode(self.h)):
            self.assertTrue(torch.equal(x, y))

    def test_support(self):
        fit = Evidence(5, 'cpu', 3)
        self.assertEqual(fit.estimate()[0].abs().max(), 0)
        x = torch.zeros(5, 4, 28)
        x[:, :, 0], x[:, :, 12] = 14., 6.
        for _ in range(2):
            fit.observe(x)
        z = fit.estimate()[0]
        self.assertTrue((z[:, 0]>.7).all())
        self.assertTrue((z[:, 1:12]==0).all())
        x[:, :, 12] = 14.
        fit.observe(x)
        self.assertTrue((fit.estimate()[0][:, 0]==0).all())

    def test_train(self):
        for arm in ARMS:
            m = World(arm)
            u = .02*torch.randn(5, 9, 6, 12)
            y = torch.randn(5, 9, 6, 17)
            loss, scores = objective(m, (self.h, self.z, u, y), torch.ones(5, 1))
            self.assertTrue(scores.isfinite().all())
            loss.backward()
            self.assertTrue(all(p.grad.isfinite().all() for p in m.parameters()))
