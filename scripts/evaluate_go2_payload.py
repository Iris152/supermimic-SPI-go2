# Copyright (c) 2026-2027 zh
"""
内容：在固定前进速度命令下比较Go2载荷突变前后无适应、历史估计及oracle上界。

用法：
    uv run --no-sync python scripts/evaluate_go2_payload.py --checkpoint-file logs/supermimic/go2_supermimic/运行/model_1000.pt
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tasks.locomotion.go2_supermimic.rl.checkpoints import load_playback_source
from src.tasks.locomotion.go2_supermimic.rl.deployment import checkpoint_actor
from src.tasks.locomotion.go2_supermimic.rl.playback import make_playback


@torch.no_grad()
def evaluate(checkpoint: Path, *, num_envs=8, seconds=8.0, shock_step=150, device="cuda:0"):
    """固定速度及仿真种子，重复同一突变事件以形成paired分支。"""
    results = {}
    for branch in ("no_adaptation", "estimated", "oracle"):
        env, _policy = make_playback(
            "Unitree-Go2-SuperMimic-Flat", checkpoint_file=checkpoint,
            num_envs=num_envs, device=device, no_terminations=True,
        )
        try:
            adapter = env.adapter
            source = load_playback_source("Unitree-Go2-SuperMimic-Flat", checkpoint)
            actor, _ = checkpoint_actor(source.checkpoint)
            actor = actor.to(adapter.device)
            command = torch.tensor((0.5, 0.0, 0.0), device=adapter.device).expand(num_envs, -1).clone()
            adapter.set_play_commands(command)
            torch.manual_seed(adapter.cfg.env.seed)
            observations = env.reset()
            adapter.schedule_payload_shock(step=shock_step, increment_kg=5.0)
            count = math.ceil(seconds / adapter.step_dt)
            squared_error = torch.zeros(count, num_envs, device=adapter.device, dtype=torch.float64)
            mass_error = torch.zeros(count, num_envs, device=adapter.device, dtype=torch.float64)
            mass_estimates = torch.zeros(count, num_envs, device=adapter.device, dtype=torch.float64)
            true_mass = torch.zeros(count, num_envs, device=adapter.device, dtype=torch.float64)
            fallen_after_event = torch.zeros(num_envs, device=adapter.device, dtype=torch.bool)
            mass_id = adapter._payload_body_id
            nominal = adapter._payload_nominal_body_mass
            action_abs_max = 0.0
            for step in range(count):
                history = observations["history"]
                estimated_mass = actor.estimate_embodiment(history) if hasattr(actor, "estimate_embodiment") else torch.zeros(num_envs, device=adapter.device)
                actual_mass = adapter.raw_env.sim.model.body_mass[:, mass_id] - nominal
                if branch == "no_adaptation":
                    actions = actor.forward_with_embodiment(history, torch.zeros_like(estimated_mass))
                elif branch == "oracle":
                    actions = actor.forward_with_embodiment(history, actual_mass)
                else:
                    actions = actor(history)
                action_abs_max = max(action_abs_max, float(actions.abs().max()))
                observations, _, _, _, info = env.step(actions)
                final = info["final_state"]
                velocity = adapter.task.tracking_velocity(final)
                squared_error[step] = (velocity[:, :2] - command[:, :2]).square().sum(-1).double()
                true_after = adapter.raw_env.sim.model.body_mass[:, mass_id] - nominal
                true_mass[step] = true_after.double()
                mass_estimates[step] = estimated_mass.double()
                mass_error[step] = (estimated_mass - true_after).square().double()
                fallen_after_event |= adapter.task.hard_termination(final)
            event_index = min(shock_step, count - 1)
            eligible = torch.arange(count, device=adapter.device)[:, None] >= event_index
            within = (mass_estimates - 5.0).abs() <= 0.5
            stable_window = torch.ones_like(within, dtype=torch.bool)
            for offset in range(5):
                shifted = torch.zeros_like(within)
                if offset:
                    shifted[offset:] = within[:count - offset]
                else:
                    shifted.copy_(within)
                stable_window &= shifted
            settled = stable_window & eligible
            settled_any = settled.any(dim=0)
            first_settled = torch.where(
                settled_any,
                settled.float().argmax(dim=0),
                torch.full((num_envs,), count, device=adapter.device, dtype=torch.long),
            )
            converged_delays = (first_settled - event_index).clamp_min(0).float() * adapter.step_dt
            converged_delays = converged_delays[settled_any]
            post_mass_estimates = mass_estimates[event_index:]
            post_squared_error = squared_error[event_index:]
            post_mass_error = mass_error[event_index:]
            results[branch] = {
                "command_vx_mps": 0.5, "shock_step": shock_step, "shock_time_s": shock_step * adapter.step_dt,
                "duration_s": count * adapter.step_dt,
                "pre_shock_vx_rmse_mps": float(squared_error[:event_index].mean().sqrt()),
                "post_shock_vx_rmse_mps": float(post_squared_error.mean().sqrt()),
                "post_shock_peak_vx_error_mps": float(post_squared_error.sqrt().max()),
                "post_shock_fall_fraction": float(fallen_after_event.double().mean()),
                "post_shock_fall_event_count": int(fallen_after_event.sum()),
                "mass_estimate_rmse_kg": float(post_mass_error.mean().sqrt()),
                "mass_estimate_at_0p4s_kg": float(mass_estimates[min(count - 1, event_index + round(0.4 / adapter.step_dt))].mean()),
                "mass_convergence_fraction_within_0p5kg_for_0p1s": float(settled_any.double().mean()),
                "mass_convergence_delay_s_mean": float(converged_delays.mean()) if settled_any.any() else None,
                "mass_convergence_delay_s_max": float(converged_delays.max()) if settled_any.any() else None,
                "mean_estimated_mass_kg": float(post_mass_estimates.mean()),
                "mean_true_mass_kg": float(true_mass[event_index:].mean()),
                "max_action_abs": action_abs_max,
            }
        finally:
            env.close()
    return {"checkpoint": str(checkpoint.resolve()), "device": device, "num_envs": num_envs,
            "control_dt_s": 0.02, "branches": results}


def main():
    parser = argparse.ArgumentParser(description="Evaluate Go2 payload adaptation under a 5 kg step load.")
    parser.add_argument("--checkpoint-file", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--shock-step", type=int, default=150)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()
    if args.num_envs < 1 or args.seconds <= 0 or args.shock_step < 1:
        parser.error("num-envs, seconds and shock-step must be positive")
    result = evaluate(args.checkpoint_file, num_envs=args.num_envs, seconds=args.seconds,
                      shock_step=args.shock_step, device=args.device)
    rendered = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered + "\n", encoding="utf-8")
    print(rendered, flush=True)


if __name__ == "__main__":
    main()
