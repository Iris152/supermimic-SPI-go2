# Copyright (c) 2026-2027 zh
"""四象限开关、标签与训练接口的轻量验证。
运行 PYTHONPATH=. .venv/bin/python -B -m unittest discover -s tests/round3 -p 'test_actor*.py' -v
训练 PYTHONPATH=. .venv/bin/python -B scripts/round3_actor_train.py --seconds 620
正式预算为 3 个种子 × 4 个开关组合联合优化 620 秒，每组步数相同。
验收要求为各组可独立读取、梯度有限、物理标签对齐、无训练验证轨迹交叉。
"""
import unittest

import numpy as np
import torch

from src.round2.control import Policy, executed
from src.round2.protocol import load_actor, design
from src.round3.actor import ActorPolicy, Go2DeploymentObservation
from scripts.round3_actor_train import CONFIG, FACTORS, SEEDS, samples, split, target, update


class ActorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.actor = load_actor("cpu")

    def setUp(self):
        torch.manual_seed(4785)
        self.x = torch.randn(5, 62)
        self.cmd = torch.randn(5, 3)

    def test_default_parity(self):
        base, full = Policy(self.actor), ActorPolicy(self.actor)
        for _ in range(12):
            obs = Go2DeploymentObservation(torch.randn_like(self.x), self.cmd)
            self.assertTrue(torch.equal(base.act(obs)[0], full.act(obs)[0]))
            for values in ((base.history, full.history), (base.h, full.h), (base.previous, full.previous)):
                self.assertTrue(torch.equal(*values))

    def test_causal_memory_and_mask(self):
        for code in FACTORS:
            augment, compensate = (b == "1" for b in code)
            policy = ActorPolicy(self.actor, augment, compensate)
            obs = Go2DeploymentObservation(self.x, self.cmd)
            action = policy.propose(obs)
            delta = torch.randn_like(action) * .01
            sent = policy.commit(delta)
            torch.testing.assert_close(sent, action + delta)
            expected = executed(self.x, sent) if compensate else sent
            torch.testing.assert_close(policy.previous, expected)
            changed = self.x.clone()
            changed[:, 30:42] += 5.
            policy.propose(Go2DeploymentObservation(changed, self.cmd))
            torch.testing.assert_close(policy.h[:, -1, :62], changed)
            torch.testing.assert_close(policy.h[:, -1, 67:79], expected)
            torch.testing.assert_close(policy.h[:, -1, 79:91], delta)
            if not augment:
                self.assertFalse(policy.history[:, :, 47:].any())
                if not compensate:
                    other = ActorPolicy(self.actor, False, False)
                    first = other.propose(Go2DeploymentObservation(changed, self.cmd))
                    self.assertTrue(torch.equal(first, action))

    def test_teacher_alignment(self):
        teacher = torch.randn(5, 12)
        actual_on = executed(self.x, target(teacher, self.x, True))
        actual_off = target(teacher, self.x, False)
        self.assertTrue(torch.equal(actual_on, actual_off))

    def test_source_split(self):
        ids = []
        for seed in SEEDS:
            for idx, s in enumerate(split(seed)):
                n = CONFIG["val_n"] if idx == 3 else CONFIG["train_n"]
                ids.extend(design(n, s, CONFIG["horizon"], train=True)[1])
        self.assertEqual(len(np.unique(ids)), len(ids))

    def test_small_physics_batch(self):
        teacher = self.actor
        student = load_actor("cpu").requires_grad_(True)
        opt = torch.optim.AdamW(student.parameters(), lr=CONFIG["lr"])
        sources = []
        for code in FACTORS:
            x, y, spec = samples(teacher, code, 4, 876541, 1., 18)
            self.assertEqual(x.shape, (72, 5, 59))
            self.assertEqual(y.shape, (72, 12))
            self.assertTrue(update(student, opt, x, y).isfinite().all())
            sources.append(spec)
        for other in sources[1:]:
            np.testing.assert_array_equal(sources[0], other)


if __name__ == "__main__":
    unittest.main()
