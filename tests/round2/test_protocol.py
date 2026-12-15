# Copyright (c) 2026-2027 zh
"""显式训练预算和开发前置测试。运行 python -m unittest discover -s tests/round2。"""
import unittest
from src.round2.protocol import design,CASES
import numpy as np


class ProtocolTest(unittest.TestCase):
    def test_splits_and_events(self):
        """训练采样、校准、开发与盲测不同种。完整运行命令见 docs/pace_supermimic_round2_report.md。"""
        x=design(100,912763,310)
        self.assertEqual(len(x[0]),1200)
        self.assertEqual(len(CASES),12)
        self.assertTrue(np.all(x[3][700:]>=85))
        self.assertTrue(np.all(x[3][700:]<=125))
        self.assertFalse(np.intersect1d(x[1],design(32,12044,310)[1]).size)

    def test_transfer(self):
        from src.round2.protocol import load_actor
        self.assertEqual(load_actor('cpu').observation_dim,59)

# 训练：先运行 scripts/round2_actor.py 进行基础适配，再采集，随后 scripts/train_response2.py
# 整体显式训练不少于 620 s 的预测模型优化，三种子；检查收敛与配对盲测，目标宏改善 15%。
