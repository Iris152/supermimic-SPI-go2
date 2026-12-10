# Copyright (c) 2026-2027 zh
"""
内容：
    验证Go2 PACE观测接口、旧Actor热启动和显式平地训练预算。

用法：
    uv run --no-sync python -m unittest tests.training.test_go2_pace_round1 -v

完整训练预算：
    Unitree-Go2-SuperMimic-Flat；CUDA；2048环境；目标10000轮；新世界模型重预热1500轮。
    完整训练单独由scripts/train.py显式启动，至少运行10分钟，保存检查点、params、事件文件和timing_summary。
"""

import unittest
from pathlib import Path

import torch

from agents.supermimic.config import SuperMimicConfig
from agents.supermimic.interfaces import AlgorithmSpec
from agents.supermimic.policy import make_actor
from agents.supermimic.runner import _expand_pace_actor_state
from src.config.go2.go2_reference_supermimic_config import Go2ReferenceCfg
from src.tasks.locomotion.go2_supermimic.mdp.reference_task import Go2ReferenceTaskModel
from src.tasks.locomotion.go2_supermimic.mdp.terrains import PlaneSurface


CHECKPOINT = Path("model/2026-12-09_00-28-07_149407/model_10000.pt")


class Go2PaceRound1Test(unittest.TestCase):
    def test_pace_observation_preserves_actor_prefix_and_adds_disturbance(self):
        cfg = Go2ReferenceCfg()
        cfg.experiment.pace_enabled = True
        cfg.env.num_envs = 1
        task = Go2ReferenceTaskModel(
            cfg, torch.zeros(12), torch.ones(12), PlaneSurface(device="cpu"), device="cpu")
        physical = torch.zeros(1, task.physical_dim)
        context = torch.zeros(1, 87)
        state = task.initialize_state(physical, context)
        observation = task.observe(state)
        self.assertEqual(task.spec.observation_dim, 59)
        self.assertEqual(task.spec.memory_dim, 54)
        self.assertEqual(observation.shape, (1, 59))
        self.assertTrue(torch.equal(observation[:, 47:], torch.zeros(1, 12)))

    def test_rough_checkpoint_actor_expands_with_zero_effect(self):
        checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
        cfg = Go2ReferenceCfg()
        cfg.experiment.pace_enabled = True
        cfg.env.num_envs = 1
        task = Go2ReferenceTaskModel(
            cfg, torch.zeros(12), torch.ones(12), PlaneSurface(device="cpu"), device="cpu")
        actor = make_actor(task.spec, SuperMimicConfig(**checkpoint["config"]))
        mapped = _expand_pace_actor_state(
            actor.state_dict(), checkpoint["actor"], old_width=47, new_width=59, history_length=5)
        actor.load_state_dict(mapped, strict=True)
        history = torch.randn(2, 5, 47)
        expanded = torch.cat((history, torch.zeros(2, 5, 12)), -1)
        expected = make_actor(AlgorithmSpec(**checkpoint["spec"]), SuperMimicConfig(**checkpoint["config"]))
        expected.load_state_dict(checkpoint["actor"], strict=True)
        torch.testing.assert_close(actor(expanded), expected(history), atol=1e-6, rtol=1e-6)
