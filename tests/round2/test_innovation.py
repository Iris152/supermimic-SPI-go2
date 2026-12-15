# Copyright (c) 2026-2027 zh
"""额外复核鲁棒回归、告警和固定模型的控制语义。运行 python -m unittest discover -s tests/round2。"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from agents.supermimic.response2 import Adaptation,Controller,Response
from src.round2.physics import LOG


class InnovationTest(unittest.TestCase):
    def test_robust_alarm(self):
        state=Adaptation(8,"cpu")
        state.robust=True
        state.ready.fill_(True)
        state.slope[:]=torch.eye(12)*10
        packet=torch.zeros(8,103)
        packet[:,42:56]=20.
        packet[:,2]=5.
        packet[:,5]=-1.
        packet[:,79:91]=.02
        for _ in range(25):
            state.update(packet,torch.ones(8),torch.ones(8,dtype=torch.bool),torch.ones(15))
        self.assertTrue((state.alarm>3.1).all())
        self.assertTrue((state.error<3.1).all())
        self.assertTrue((state.info[:,3:]>0).all())

    def test_identify_avoids_gradient(self):
        h=torch.zeros(4,8,103)
        h[:,:,5]=-1.
        h[:,:,56]=h[:,:,58]=1.
        with tempfile.TemporaryDirectory(dir=LOG) as tmp:
            path=Path(tmp)/'model.pt'
            m=Response()
            torch.save(m.state_dict(),path)
            ctrl=Controller(path,4,'cpu','identify',0.,planar=5.,robust=True,fast=.4)
            with patch.object(torch.autograd,'grad',side_effect=AssertionError):
                for _ in range(12):
                    u,stats=ctrl.step(h)
                    self.assertFalse(u.any())
                    self.assertFalse(stats['best_gain'].any())
                    self.assertFalse(stats['excited'].any())
                    self.assertFalse(stats['z'][:,3:].any())
