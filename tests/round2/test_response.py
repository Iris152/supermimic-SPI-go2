# Copyright (c) 2026-2027 zh
"""第二轮合成干预训练与估计自检。运行 python -m unittest discover -s tests/round2 -p test_response.py。"""

import unittest
from pathlib import Path
import tempfile

import torch

from agents.supermimic.response2 import Controller, Response, Adaptation
from scripts.train_response2 import normalize, rows, objective, calibrate, validate


def synthetic(n=64):
    torch.manual_seed(1812)
    h = torch.randn(n, 8, 103) * .01
    h[:, :, 5] = -1
    h[:, :, 56:59] = torch.tensor([1., 0., 1.])
    h[:, :, 79:91] = 0
    u = torch.rand(n, 6, 12) * .1 - .05
    u[:, 0] = 0
    y = torch.randn(n, 6, 6, 17) * .01
    y[..., 0] += .1 * u[:, :, 2:3]
    obs = torch.randn(n, 6, 62) * .01
    obs[..., 42:54] += 5 * u
    return dict(h=h, u=u, y=y, obs=obs, teacher=u[:, 1].clone())


class TestResponse(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.data = synthetic()
        self.model = Response()

    def test_objective(self):
        for teach in (True, False):
            data = rows(self.data, teach)
            normalize(self.model, data)
            self.model.zero_grad(set_to_none=True)
            loss, terms = objective(self.model, data, teach)
            loss.backward()
            self.assertTrue(terms.isfinite().all())
            if not teach:
                self.assertEqual(terms[-1].item(), 0)
                self.assertEqual(data[1].shape[1], 4)
            for p in self.model.parameters():
                self.assertTrue(p.grad.isfinite().all())
            calibrate(self.model, data)
            self.assertGreater(self.model.margin, 0.)
            self.assertGreaterEqual(validate(self.model, data)["world_score"], 0.)

    def test_forward_difference(self):
        model = self.model.double()
        h = self.data["h"].double()
        parts = model(h)
        u = torch.zeros(64, 1, 12, dtype=h.dtype, requires_grad=True)
        d = torch.randn_like(u)
        loss = model.predict(parts, u).square().sum()
        gradient = torch.autograd.grad(loss, u)[0]
        eps = 1.e-5
        finite = (model.predict(parts, eps * d).square().sum() - model.predict(parts, -eps * d).square().sum()) / (2 * eps)
        torch.testing.assert_close(finite, (gradient * d).sum(), atol=1e-7, rtol=1e-6)

    def test_identification(self):
        h = self.data["h"][:, -1].clone()
        adap = Adaptation(64, "cpu")
        trust = torch.ones(64)
        valid = trust.bool()
        adap.seal(self.model(self.data["h"]), valid)
        _, _, _, excited, _ = adap.update(h, trust, valid, torch.ones(15))
        self.assertFalse(excited.any())
        adap.nominal.zero_()
        adap.slope[:] = torch.eye(12) * 12
        h[:, 79:91] = .02
        h[:, 42:54] = .31
        for _ in range(20):
            z, cov, _, excited, _ = adap.update(h, trust, valid, torch.ones(15))
        self.assertTrue(excited.all())
        self.assertTrue((z[:, 3:] > .05).all())
        self.assertTrue((cov[:, 3:] < .5).all())

    def test_closed(self):
        with tempfile.TemporaryDirectory(dir="logs/round2", prefix="model_dev") as tmp:
            self.model.calibration.fill_(1.)
            path = Path(tmp) / "student.pt"
            torch.save(self.model.state_dict(), path)
            for mode in ("full", "identify", "fixed"):
                c = Controller(path, 64, "cpu", mode, 0.)
                c.timing = True
                h = self.data["h"].clone()
                for i in range(30):
                    du, stats = c.step(h)
                    h = h.roll(-1, 1)
                    h[:, -1, 79:91] = du
                    self.assertTrue((du.abs().amax(-1) <= stats["radius"] + 1e-6).all())
                    self.assertTrue(stats["grad_norm"].isfinite().all())
                self.assertGreater(c.ms["total"], 0)
                if mode == "identify":
                    self.assertFalse(du.any())
                    self.assertFalse(stats["grad_norm"].any())
                else:
                    self.assertTrue(du.any())
                h[:, -1, 56] = 0
                self.assertFalse(c.step(h)[0].any())
                h[:, -1, 56] = 1
                c.state.error.fill_(100)
                self.assertFalse(c.step(h)[0].any())
