# Copyright (c) 2026-2027 zh
"""内容：实现 Go2 载荷策略的配对仿真评测与姿态、速度和质量估计统计。"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from ..mdp.reference_state import normalized_gravity
from .checkpoints import build_playback_policy, load_playback_source
from .playback import make_playback


def _seed(seed: int) -> None:
    """配对环境重置前复位CPU与CUDA随机序列。"""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _roll_pitch_degrees(physical: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    gravity = normalized_gravity(physical)
    gx, gy, gz = gravity.unbind(-1)
    roll = torch.atan2(-gy, -gz)
    pitch = torch.atan2(gx, torch.sqrt(gy.square() + gz.square()).clamp_min(1e-6))
    scale = 180.0 / math.pi
    return roll * scale, pitch * scale


@torch.no_grad()
def _evaluate_mode(env, actor, *, mode: str, seed: int, seconds: float, shock_step: int,
                   increment_kg: float, command_vx: float) -> dict:
    adapter = env.adapter
    command = torch.tensor((command_vx, 0.0, 0.0), device=adapter.device).expand(adapter.num_envs, -1).clone()
    adapter.set_play_commands(command)
    _seed(seed)
    observations = env.reset()
    adapter.schedule_payload_shock(step=shock_step, increment_kg=increment_kg)
    count = math.ceil(seconds / adapter.step_dt)
    shock_index = min(shock_step, count)
    dt = float(adapter.step_dt)
    mass_id = adapter._payload_body_id
    nominal_mass = adapter._payload_nominal_body_mass
    estimated_mass = torch.full((count, adapter.num_envs), torch.nan, device=adapter.device)
    true_mass = torch.zeros((count, adapter.num_envs), device=adapter.device)
    velocity_error = torch.zeros((count, adapter.num_envs), device=adapter.device)
    roll = torch.zeros_like(velocity_error)
    pitch = torch.zeros_like(velocity_error)
    fallen = torch.zeros((count, adapter.num_envs), dtype=torch.bool, device=adapter.device)
    action_abs_max = 0.0

    for step in range(count):
        history = observations["history"]
        if history.shape[1] != actor.history_length:
            history = history[:, -actor.history_length:]
        current_estimate = None
        actual_before = None
        if mode == "estimated":
            current_estimate = actor.estimate_embodiment(history)
            actions = actor.forward_with_embodiment(history, current_estimate)
        elif mode == "no_adaptation":
            actions = actor.forward_with_embodiment(history, torch.zeros(adapter.num_envs, device=adapter.device))
        elif mode == "oracle":
            actual_before = adapter.raw_env.sim.model.body_mass[:, mass_id] - nominal_mass
            actions = actor.forward_with_embodiment(history, actual_before)
        elif mode == "baseline":
            actions = actor(history)
        else:
            raise ValueError(f"Unsupported evaluation mode: {mode}")

        if current_estimate is not None:
            estimated_mass[step] = current_estimate
        action_abs_max = max(action_abs_max, float(actions.abs().max()))
        state = adapter.get_state()
        velocity = adapter.task.tracking_velocity(state)
        velocity_error[step] = (velocity[:, :2] - command[:, :2]).norm(dim=-1)
        roll[step], pitch[step] = _roll_pitch_degrees(state.physical)
        fallen[step] = adapter.task.hard_termination(state)
        true_mass[step] = (actual_before if actual_before is not None else
                           adapter.raw_env.sim.model.body_mass[:, mass_id] - nominal_mass)
        observations, _, _, _, _ = env.step(actions)

    time_s = torch.arange(count, device=adapter.device, dtype=torch.float32) * dt
    post_start = min(shock_index, count - 1)
    pre_slice = slice(0, shock_index)
    post_slice = slice(post_start, count)
    # 逐时刻倾角使用记录下来的投影重力；姿态和速度曲线均先对并行环境求统计量。
    roll_rad, pitch_rad = roll / (180.0 / math.pi), pitch / (180.0 / math.pi)
    gx, gy, gz = pitch_rad.sin(), -roll_rad.sin() * pitch_rad.cos(), -roll_rad.cos() * pitch_rad.cos()
    tilt_series = torch.atan2(
        torch.sqrt(gx.square() + gy.square()), -gz,
    ) * (180.0 / math.pi)

    def _rmse(values: torch.Tensor) -> float:
        return float(values.square().mean().sqrt()) if values.numel() else float("nan")

    post_roll = roll[post_slice]
    post_pitch = pitch[post_slice]
    post_tilt = tilt_series[post_slice]
    post_error = velocity_error[post_slice]
    pre_roll = roll[pre_slice]
    pre_pitch = pitch[pre_slice]
    pre_tilt = tilt_series[pre_slice]
    metrics = {
        "seed": seed,
        "mode": mode,
        "command_vx_mps": float(command_vx),
        "shock_step": shock_step,
        "shock_time_s": shock_step * dt,
        "increment_kg": float(increment_kg),
        "duration_s": count * dt,
        "pre_shock_xy_velocity_rmse_mps": _rmse(velocity_error[pre_slice]),
        "post_shock_xy_velocity_rmse_mps": _rmse(post_error),
        "pre_shock_mean_abs_roll_deg": float(pre_roll.abs().mean()),
        "pre_shock_mean_abs_pitch_deg": float(pre_pitch.abs().mean()),
        "pre_shock_tilt_mean_deg": float(pre_tilt.mean()),
        "post_shock_mean_abs_roll_deg": float(post_roll.abs().mean()),
        "post_shock_mean_abs_pitch_deg": float(post_pitch.abs().mean()),
        "post_shock_roll_rmse_deg": _rmse(post_roll),
        "post_shock_pitch_rmse_deg": _rmse(post_pitch),
        "post_shock_tilt_mean_deg": float(post_tilt.mean()),
        "post_shock_tilt_p95_deg": float(torch.quantile(post_tilt.flatten(), 0.95)),
        "post_shock_tilt_max_deg": float(post_tilt.max()),
        "post_shock_fall_fraction": float(fallen[post_slice].any(dim=0).float().mean()),
        "post_shock_fallen_env_count": int(fallen[post_slice].any(dim=0).sum()),
        "max_action_abs": action_abs_max,
        "mean_true_mass_kg": float(true_mass[post_slice].mean()),
    }
    if mode == "estimated":
        post_mass_error = estimated_mass[post_slice] - true_mass[post_slice]
        metrics.update({
            "mass_estimate_rmse_kg": _rmse(post_mass_error),
            "mass_estimate_at_0p4s_kg": float(estimated_mass[min(count - 1, shock_index + round(0.4 / dt))].mean()),
        })

    series = {
        "time_s": time_s.cpu().tolist(),
        "true_mass_mean_kg": true_mass.mean(dim=1).cpu().tolist(),
        "estimated_mass_mean_kg": estimated_mass.nanmean(dim=1).cpu().tolist()
        if mode == "estimated" else [None] * count,
        "xy_velocity_error_rmse_mps": velocity_error.square().mean(dim=1).sqrt().cpu().tolist(),
        "roll_abs_mean_deg": roll.abs().mean(dim=1).cpu().tolist(),
        "pitch_abs_mean_deg": pitch.abs().mean(dim=1).cpu().tolist(),
        "tilt_mean_deg": tilt_series.mean(dim=1).cpu().tolist(),
    }
    return {"metrics": metrics, "series": series}


def evaluate(payload_checkpoint: Path, baseline_checkpoint: Path | None, *, num_envs: int, seconds: float,
             shock_step: int, increment_kg: float, command_vx: float, seeds: list[int], device: str,
             include_oracle: bool = True) -> dict:
    """以同一组随机种子和环境协议分别评测两个检查点及辨识消融。"""
    checkpoint_modes = {}
    source = load_playback_source("Unitree-Go2-SuperMimic-Flat", payload_checkpoint)
    env, _ = make_playback("Unitree-Go2-SuperMimic-Flat", checkpoint_file=payload_checkpoint,
                           num_envs=num_envs, device=device, no_terminations=True)
    control_dt_s = float(env.adapter.step_dt)
    try:
        actor = build_playback_policy(source, env.adapter).to(env.adapter.device).eval()
        modes = ["estimated", "no_adaptation"] + (["oracle"] if include_oracle else [])
        for mode in modes:
            checkpoint_modes[f"payload_{mode}"] = []
            for seed in seeds:
                run = _evaluate_mode(env, actor, mode=mode, seed=seed, seconds=seconds, shock_step=shock_step,
                                     increment_kg=increment_kg, command_vx=command_vx)
                checkpoint_modes[f"payload_{mode}"].append(run)
    finally:
        env.close()

    if baseline_checkpoint is not None:
        source = load_playback_source("Unitree-Go2-SuperMimic-Flat", baseline_checkpoint)
        env, _ = make_playback("Unitree-Go2-SuperMimic-Flat", checkpoint_file=baseline_checkpoint,
                               num_envs=num_envs, device=device, no_terminations=True)
        try:
            if not math.isclose(float(env.adapter.step_dt), control_dt_s, rel_tol=0.0, abs_tol=1e-9):
                raise ValueError("Baseline and payload checkpoints use different control time steps")
            actor = build_playback_policy(source, env.adapter).to(env.adapter.device).eval()
            checkpoint_modes["quadruped_lab_baseline"] = []
            for seed in seeds:
                checkpoint_modes["quadruped_lab_baseline"].append(
                    _evaluate_mode(env, actor, mode="baseline", seed=seed, seconds=seconds, shock_step=shock_step,
                                   increment_kg=increment_kg, command_vx=command_vx)
                )
        finally:
            env.close()

    aggregate = {}
    for name, runs in checkpoint_modes.items():
        metric_names = runs[0]["metrics"].keys()
        aggregate[name] = {
            metric: {
                "mean": float(np.nanmean([run["metrics"][metric] for run in runs]))
                if all(isinstance(run["metrics"].get(metric), (float, int)) for run in runs) else None,
                "std": float(np.nanstd([run["metrics"][metric] for run in runs]))
                if all(isinstance(run["metrics"].get(metric), (float, int)) for run in runs) else None,
            }
            for metric in metric_names if metric not in {"seed", "mode"}
        }

    return {
        "protocol": {
            "task_id": "Unitree-Go2-SuperMimic-Flat",
            "num_envs": num_envs,
            "seconds": seconds,
            "command_body_xy_yaw": [command_vx, 0.0, 0.0],
            "shock_step": shock_step,
            "shock_time_s": shock_step * control_dt_s,
            "increment_kg": increment_kg,
            "base_body": "robot/base",
            "mass_label_is_evaluation_only_for_deployed_branches": True,
            "oracle_branch_uses_ground_truth": include_oracle,
            "seeds": seeds,
            "device": device,
            "control_dt_s": control_dt_s,
            "note": "Payload is added after the shock_step-th control transition; policy actions only use proprioceptive history except the explicit oracle upper-bound branch.",
        },
        "checkpoints": {
            "payload": str(payload_checkpoint.resolve()),
            "baseline": str(baseline_checkpoint.resolve()) if baseline_checkpoint else None,
        },
        "aggregate": aggregate,
        "runs": checkpoint_modes,
    }
