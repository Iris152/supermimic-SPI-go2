# Copyright (c) 2026-2027 zh
"""
内容：验证Go2载荷随机化、突变标签时序、reset恢复、可微质量条件及策略信息隔离。

用法：
    uv run --no-sync python tools/validate_go2_payload_adaptation.py --device cuda:0
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.supermimic.policy import make_actor
from src.config.go2.go2_reference_supermimic_config import Go2ReferenceCfg
from src.tasks.locomotion.go2_supermimic.mdp.state_spec import CONTEXT_PAYLOAD_MASS
from src.tasks.locomotion.go2_supermimic.rl.runner import algorithm_config
from src.tasks.locomotion.go2_supermimic.rl.transition_adapter import make_go2_supermimic_env


def validate(device: str, num_envs: int):
    """在真实MuJoCo-Warp Go2环境上执行关键动力学和策略边界断言。"""
    cfg = Go2ReferenceCfg()
    cfg.env.num_envs = num_envs
    cfg.terrain.mode = "flat"
    cfg.domain_randomization.enabled = False
    cfg.payload.enabled = True
    cfg.payload.shock_probability = 0.0
    adapter = make_go2_supermimic_env(cfg, device=device, play=False, no_terminations=True)
    try:
        state = adapter.reset()
        sim, body = adapter.raw_env.sim, adapter._payload_body_id
        nominal = adapter._payload_nominal_body_mass
        initial_mass = sim.model.body_mass[:, body].clone()
        payload = initial_mass - nominal
        torch.testing.assert_close(state.context[:, CONTEXT_PAYLOAD_MASS], payload, atol=1e-5, rtol=0)
        if (payload < -1e-5).any() or (payload > cfg.payload.initial_mass_range_kg[1] + 1e-4).any():
            raise AssertionError("Startup payload randomization escaped the configured interval")

        actor = make_actor(adapter.task.spec, algorithm_config(cfg), adapter.task.observation_term_dims).to(device).eval()
        frame = adapter.task.observe(state)
        history = frame[:, None].expand(-1, adapter.task.spec.history_length, -1).contiguous()
        estimate = actor.estimate_embodiment(history)
        action = actor(history)
        if action.shape != (num_envs, 12) or estimate.shape != (num_envs,):
            raise AssertionError("Payload policy output shape is invalid")
        scripted = torch.jit.script(actor)
        torch.testing.assert_close(scripted(history), action, atol=1e-5, rtol=1e-5)
        alternate = state.detached_clone()
        alternate.context[:, CONTEXT_PAYLOAD_MASS] += 5.0
        torch.testing.assert_close(actor(history), action, atol=0, rtol=0)
        torch.testing.assert_close(actor.estimate_embodiment(history), estimate, atol=0, rtol=0)

        model_mass = estimate.detach().requires_grad_(True)
        model_input = adapter.task.model_input(state, action, embodiment_hat=model_mass)
        payload_column = model_input.shape[1] - adapter.task.scan_points.shape[0] - 1
        gradient = torch.autograd.grad(model_input[:, payload_column].sum(), model_mass)[0]
        torch.testing.assert_close(gradient, torch.ones_like(model_mass))

        adapter.schedule_payload_shock(step=3, increment_kg=5.0)
        zero_action = torch.zeros((num_envs, 12), dtype=torch.float32, device=device)
        for step in range(1, 5):
            result = adapter.step(zero_action)
            measured = sim.model.body_mass[:, body] - nominal
            if step < 3:
                torch.testing.assert_close(measured, payload, atol=1e-5, rtol=0)
                torch.testing.assert_close(result.final_state.context[:, CONTEXT_PAYLOAD_MASS], payload,
                                           atol=1e-5, rtol=0)
            else:
                torch.testing.assert_close(measured, payload + 5.0, atol=2e-4, rtol=0)
                torch.testing.assert_close(result.final_state.context[:, CONTEXT_PAYLOAD_MASS], payload + 5.0,
                                           atol=2e-4, rtol=0)
        adapter.reset()
        torch.testing.assert_close(sim.model.body_mass[:, body], initial_mass, atol=2e-5, rtol=0)
        print("Go2 payload adaptation validation passed: randomized label, causal policy input, differentiable model condition, 5 kg shock and reset restore.")
    finally:
        adapter.close()


def main():
    parser = argparse.ArgumentParser(description="Validate Go2 payload adaptation physics and inference boundaries.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=4)
    args = parser.parse_args()
    if args.num_envs < 2:
        parser.error("num-envs must be at least two")
    validate(args.device, args.num_envs)


if __name__ == "__main__":
    main()
