# Copyright (c) 2026-2027 zh
"""
内容：配对评测在线可微世界模型辨识、载荷策略消融及原始策略基线。

用法：
    uv run --no-sync python scripts/evaluate_go2_online_payload.py --world-model logs/.../world_model.pt
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tasks.locomotion.go2_supermimic.rl.online_payload import (
    ObservationWorldModel,
    BeliefActorAdapter,
    OnlineMassEstimator,
    OnlinePayloadWindow,
    belief_conditioned_actions,
    low_level_joint_targets,
    nominal_joint_targets,
    sensor_observation,
)
from src.tasks.locomotion.go2_supermimic.rl.checkpoints import build_playback_policy, load_playback_source
from src.tasks.locomotion.go2_supermimic.rl.playback import make_playback
from src.tasks.locomotion.go2_supermimic.mdp.state_spec import CONTEXT_PAYLOAD_MASS


PAYLOAD_POLICY = Path(
    "logs/supermimic/go2_supermimic/2026-11-20_00-44-13_501786_payload-posture-v2-s0-20k/model_20000.pt"
)
ORIGINAL_POLICY = Path(
    "logs/supermimic/go2_supermimic/2026-11-16_18-36-23_440223_local-4080-flat-20000/model_20000.pt"
)


def _load_belief_actor(checkpoint: Path, source_actor) -> BeliefActorAdapter:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("format") != "go2_belief_actor_adapter_v1":
        raise ValueError("Unsupported belief-conditioned actor checkpoint")
    actor = BeliefActorAdapter(source_actor)
    actor.source_actor.load_state_dict(payload["source_actor"], strict=True)
    actor.actor.load_state_dict(payload["actor"], strict=True)
    actor.eval().requires_grad_(False)
    return actor


def _seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _angles(state) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gravity = state.physical[:, 1:4]
    gx, gy, gz = gravity.unbind(-1)
    roll = torch.atan2(-gy, -gz) * (180.0 / math.pi)
    pitch = torch.atan2(gx, torch.sqrt(gy.square() + gz.square()).clamp_min(1e-6)) * (180.0 / math.pi)
    tilt = torch.atan2(torch.sqrt(gx.square() + gy.square()), -gz) * (180.0 / math.pi)
    return roll, pitch, tilt


def _nullable_mean(values: Tensor) -> list[float | None]:
    """把尚未产生窗口统计的控制步编码为空值以保持严格JSON。"""
    result = []
    for value in torch.nanmean(values, dim=1).cpu():
        result.append(float(value) if torch.isfinite(value) else None)
    return result


def _load_world_model(path: Path, device: torch.device) -> ObservationWorldModel:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("format") not in ("go2_online_payload_world_model_v1", "go2_online_payload_world_model_v2"):
        raise ValueError("Unsupported online payload world-model checkpoint")
    model = ObservationWorldModel(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval().requires_grad_(False)
    return model


@torch.no_grad()
def _run_episode(env, actor, *, mode: str, seed: int, seconds: float, shock_step: int,
                 increment_kg: float, initial_mass_kg: float, initial_belief_kg: float, command_vx: float,
                 model: ObservationWorldModel | None) -> dict:
    _seed(seed)
    adapter = env.adapter
    command = torch.tensor((command_vx, 0.0, 0.0), device=adapter.device)
    adapter.set_play_commands(command)
    observations = env.reset()
    if initial_mass_kg:
        adapter.raw_env.sim.model.body_mass[:, adapter._payload_body_id] += initial_mass_kg
        from mjlab.managers.event_manager import RecomputeLevel
        adapter.raw_env.sim.recompute_constants(RecomputeLevel.set_const)
        if adapter.cfg.payload.enabled:
            adapter._state.context[:, CONTEXT_PAYLOAD_MASS] = initial_mass_kg
    adapter.schedule_base_mass_change(step=shock_step, delta_kg=increment_kg)
    count = math.ceil(seconds / adapter.step_dt)
    mass_id = adapter._payload_body_id
    nominal_mass = adapter._payload_nominal_body_mass
    online_modes = ("world_model_belief", "belief_actor_online")
    estimator = (OnlineMassEstimator(model, adapter.num_envs, adapter.device)
                 if mode in online_modes and model is not None else None)
    if estimator is not None:
        estimator.mean.fill_(initial_belief_kg)
    state = adapter.get_state()
    current_sensor = sensor_observation(adapter.task, state)
    previous_target = nominal_joint_targets(adapter.task, state, adapter.cfg)
    world_window = (OnlinePayloadWindow(estimator, current_sensor, previous_target)
                    if estimator is not None else None)
    true_mass = torch.zeros((count, adapter.num_envs), device=adapter.device)
    estimated_mass = torch.full_like(true_mass, torch.nan)
    posterior_std = torch.full_like(true_mass, torch.nan)
    update_information = torch.full_like(true_mass, torch.nan)
    update_explained_fraction = torch.full_like(true_mass, torch.nan)
    update_residual_rmse = torch.full_like(true_mass, torch.nan)
    update_accepted = torch.full_like(true_mass, torch.nan)
    velocity_error = torch.zeros_like(true_mass)
    roll, pitch, tilt = torch.zeros_like(true_mass), torch.zeros_like(true_mass), torch.zeros_like(true_mass)
    fallen = torch.zeros((count, adapter.num_envs), dtype=torch.bool, device=adapter.device)

    for step in range(count):
        state = adapter.get_state()
        history = observations["history"]
        if history.shape[1] != actor.history_length:
            history = history[:, -actor.history_length:]
        if mode in online_modes:
            estimated_mass[step] = estimator.mean
            posterior_std[step] = estimator.variance.sqrt()
            if hasattr(actor, "forward_belief"):
                actions = actor.forward_belief(history, estimator.mean, estimator.variance)
            else:
                actions = belief_conditioned_actions(actor, history, estimator.mean, estimator.variance)
        elif mode == "payload_gru":
            estimate = actor.estimate_embodiment(history)
            estimated_mass[step] = estimate
            actions = actor.forward_with_embodiment(history, estimate)
        elif mode == "belief_actor_gru":
            estimate = actor.source_actor.estimate_embodiment(history)
            estimated_mass[step] = estimate
            actions = actor.forward_belief(history, estimate, torch.ones_like(estimate))
        elif mode == "payload_fixed_zero":
            fixed_mass = torch.zeros(adapter.num_envs, device=adapter.device)
            estimated_mass[step] = fixed_mass
            actions = (actor.forward_belief(history, fixed_mass, torch.ones_like(fixed_mass))
                       if hasattr(actor, "forward_belief") else actor.forward_with_embodiment(history, fixed_mass))
        elif mode == "payload_oracle":
            oracle_mass = adapter.raw_env.sim.model.body_mass[:, mass_id] - nominal_mass
            estimated_mass[step] = oracle_mass
            actions = (actor.forward_belief(history, oracle_mass, torch.full_like(oracle_mass, 0.02))
                       if hasattr(actor, "forward_belief") else actor.forward_with_embodiment(history, oracle_mass))
        elif mode == "belief_actor_oracle":
            oracle_mass = adapter.raw_env.sim.model.body_mass[:, mass_id] - nominal_mass
            estimated_mass[step] = oracle_mass
            actions = actor.forward_belief(history, oracle_mass, torch.full_like(oracle_mass, 0.02))
        elif mode == "belief_actor_fixed_zero":
            fixed_mass = torch.zeros(adapter.num_envs, device=adapter.device)
            estimated_mass[step] = fixed_mass
            actions = actor.forward_belief(history, fixed_mass, torch.ones_like(fixed_mass))
        elif mode == "original_baseline":
            actions = actor(history)
        else:
            raise ValueError(f"Unsupported evaluation mode: {mode}")

        # 真实质量只进入评测记录。世界模型估计器及 belief-conditioned Actor 不接收该张量。
        true_mass[step] = adapter.raw_env.sim.model.body_mass[:, mass_id] - nominal_mass
        velocity = adapter.task.tracking_velocity(state)
        velocity_error[step] = (velocity[:, :2] - command[:2]).norm(dim=-1)
        roll[step], pitch[step], tilt[step] = _angles(state)
        fallen[step] = adapter.task.hard_termination(state)
        target = low_level_joint_targets(adapter.task, state, actions, adapter.cfg)
        observations, _, terminated, truncated, _ = env.step(actions)
        done = terminated | truncated
        next_state = adapter.get_state()
        next_sensor = sensor_observation(adapter.task, next_state)
        if world_window is not None:
            update = world_window.advance(target, next_sensor, done)
            if update is not None:
                diagnostic_step = min(step + 1, count - 1)
                update_information[diagnostic_step] = update["information"]
                update_explained_fraction[diagnostic_step] = update["explained_fraction"]
                update_residual_rmse[diagnostic_step] = update["residual_mse"].sqrt()
                update_accepted[diagnostic_step] = update["accepted"].float()

    dt = float(adapter.step_dt)
    time_s = torch.arange(count, device=adapter.device, dtype=torch.float32) * dt
    shock_index = min(shock_step, count - 1)
    post = slice(shock_index, count)
    pre = slice(0, shock_index)

    def rmse(values: torch.Tensor) -> float:
        return float(values.square().mean().sqrt())

    post_mass_error = estimated_mass[post] - true_mass[post]
    pre_mass_error = estimated_mass[pre] - true_mass[pre]
    first_hit = []
    if mode in online_modes:
        target_mass = initial_mass_kg + increment_kg
        for env_index in range(adapter.num_envs):
            within = (estimated_mass[shock_index:, env_index] - target_mass).abs() <= 0.5
            for index in range(max(0, within.numel() - 19)):
                if within[index:index + 20].all():
                    first_hit.append(index * dt)
                    break
            else:
                first_hit.append(float("nan"))
    finite_hits = np.asarray(first_hit, dtype=np.float64)
    update_mask = torch.isfinite(update_accepted)
    return {
        "metrics": {
            "seed": seed,
            "mode": mode,
            "post_shock_xy_velocity_rmse_mps": rmse(velocity_error[post]),
            "post_shock_mean_abs_roll_deg": float(roll[post].abs().mean()),
            "post_shock_mean_abs_pitch_deg": float(pitch[post].abs().mean()),
            "post_shock_tilt_mean_deg": float(tilt[post].mean()),
            "post_shock_tilt_p95_deg": float(torch.quantile(tilt[post].flatten(), 0.95)),
            "post_shock_fall_fraction": float(fallen[post].any(0).float().mean()),
            "post_shock_mass_mae_kg": float(post_mass_error.abs().mean()) if mode in (
                "world_model_belief", "belief_actor_online", "payload_gru", "payload_fixed_zero",
                "payload_oracle", "belief_actor_gru", "belief_actor_fixed_zero", "belief_actor_oracle") else None,
            "pre_shock_mass_mae_kg": float(pre_mass_error.abs().mean()) if torch.isfinite(pre_mass_error).any()
            else None,
            "mass_identification_delay_s_mean": float(np.nanmean(finite_hits)) if np.isfinite(finite_hits).any() else None,
            "mass_identification_delay_s_p95": float(np.nanpercentile(finite_hits, 95)) if np.isfinite(finite_hits).any() else None,
            "mass_identification_success_fraction": float(np.isfinite(finite_hits).mean()) if first_hit else None,
            "window_acceptance_fraction": float(update_accepted[update_mask].mean())
            if update_mask.any() else None,
            "window_explained_fraction_mean": float(update_explained_fraction[update_mask].mean())
            if update_mask.any() else None,
        },
        "series": {
            "time_s": time_s.cpu().tolist(),
            "true_mass_mean_kg": true_mass.mean(1).cpu().tolist(),
            "estimated_mass_mean_kg": (
                [None] * count if not torch.isfinite(estimated_mass).any()
                else [None if not torch.isfinite(value) else float(value)
                      for value in torch.nanmean(estimated_mass, dim=1).cpu()]
            ),
            "posterior_std_mean_kg": (
                [None] * count if not torch.isfinite(posterior_std).any()
                else [None if not torch.isfinite(value) else float(value)
                      for value in torch.nanmean(posterior_std, dim=1).cpu()]
            ),
            "update_information_mean": _nullable_mean(update_information),
            "update_explained_fraction_mean": _nullable_mean(update_explained_fraction),
            "update_residual_rmse_mean": _nullable_mean(update_residual_rmse),
            "update_accepted_fraction": _nullable_mean(update_accepted),
            "xy_velocity_error_rmse_mps": velocity_error.square().mean(1).sqrt().cpu().tolist(),
            "roll_abs_mean_deg": roll.abs().mean(1).cpu().tolist(),
            "pitch_abs_mean_deg": pitch.abs().mean(1).cpu().tolist(),
            "tilt_mean_deg": tilt.mean(1).cpu().tolist(),
        },
    }


def evaluate(world_model_path: Path, payload_checkpoint: Path, baseline_checkpoint: Path, *, num_envs: int,
             seconds: float, shock_step: int, increment_kg: float, initial_mass_kg: float,
             initial_belief_kg: float, command_vx: float, belief_actor_checkpoint: Path | None,
             seeds: list[int], device: str) -> dict:
    target_device = torch.device(device)
    world_model = _load_world_model(world_model_path, target_device)
    payload_source = load_playback_source("Unitree-Go2-SuperMimic-Flat", payload_checkpoint)
    runs = {}
    payload_modes = ["world_model_belief", "payload_gru", "payload_fixed_zero", "payload_oracle"]
    if belief_actor_checkpoint is not None:
        payload_modes.extend(("belief_actor_online", "belief_actor_gru", "belief_actor_fixed_zero",
                              "belief_actor_oracle"))
    for mode in payload_modes:
        env, _ = make_playback("Unitree-Go2-SuperMimic-Flat", checkpoint_file=payload_checkpoint,
                               num_envs=num_envs, device=device, no_terminations=True, payload_context=True)
        try:
            actor = build_playback_policy(payload_source, env.adapter).eval()
            if belief_actor_checkpoint is not None and mode.startswith("belief_actor_"):
                actor = _load_belief_actor(belief_actor_checkpoint, actor)
            if mode in ("world_model_belief", "belief_actor_online"):
                for parameter in actor.parameters():
                    parameter.requires_grad_(False)
            runs[mode] = [_run_episode(env, actor, mode=mode, seed=seed, seconds=seconds,
                                       shock_step=shock_step, increment_kg=increment_kg,
                                       initial_mass_kg=initial_mass_kg,
                                       initial_belief_kg=initial_belief_kg,
                                       command_vx=command_vx,
                                       model=world_model if mode in ("world_model_belief", "belief_actor_online") else None)
                          for seed in seeds]
        finally:
            env.close()

    baseline_source = load_playback_source("Unitree-Go2-SuperMimic-Flat", baseline_checkpoint)
    env, _ = make_playback("Unitree-Go2-SuperMimic-Flat", checkpoint_file=baseline_checkpoint,
                           num_envs=num_envs, device=device, no_terminations=True)
    try:
        baseline_actor = build_playback_policy(baseline_source, env.adapter).eval()
        runs["original_baseline"] = [
            _run_episode(env, baseline_actor, mode="original_baseline", seed=seed, seconds=seconds,
                         shock_step=shock_step, increment_kg=increment_kg, initial_mass_kg=initial_mass_kg,
                         initial_belief_kg=initial_belief_kg,
                         command_vx=command_vx, model=None)
            for seed in seeds
        ]
    finally:
        env.close()

    aggregate = {}
    for mode, mode_runs in runs.items():
        metric_names = mode_runs[0]["metrics"].keys()
        aggregate[mode] = {}
        for metric in metric_names:
            values = [run["metrics"][metric] for run in mode_runs]
            if all(isinstance(value, (int, float)) and value is not None for value in values):
                aggregate[mode][metric] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
    return {
        "protocol": {"payload_checkpoint": str(payload_checkpoint.resolve()),
                     "baseline_checkpoint": str(baseline_checkpoint.resolve()),
                     "world_model_checkpoint": str(world_model_path.resolve()),
                     "belief_actor_checkpoint": (str(belief_actor_checkpoint.resolve())
                                                  if belief_actor_checkpoint is not None else None),
                     "num_envs": num_envs, "seconds": seconds, "shock_step": shock_step,
                     "shock_time_s": shock_step * 0.02, "initial_mass_kg": initial_mass_kg,
                     "initial_belief_kg": initial_belief_kg,
                     "increment_kg": increment_kg,
                     "command_vx_mps": command_vx, "seeds": seeds,
                     "identification_window_steps": 4, "control_dt_s": 0.02},
        "aggregate": aggregate,
        "runs": runs,
    }


def save_artifacts(result: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "evaluation.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                                                encoding="utf-8")
    modes = list(result["runs"])
    time_s = result["runs"][modes[0]][0]["series"]["time_s"]
    metrics = ("true_mass_mean_kg", "estimated_mass_mean_kg", "posterior_std_mean_kg",
               "xy_velocity_error_rmse_mps",
               "roll_abs_mean_deg", "pitch_abs_mean_deg", "tilt_mean_deg")
    series_by_mode = {}
    for mode in modes:
        series_by_mode[mode] = {}
        for metric in (*metrics, "update_information_mean", "update_explained_fraction_mean",
                       "update_residual_rmse_mean", "update_accepted_fraction"):
            values = [run["series"][metric] for run in result["runs"][mode]]
            if all(all(value is None for value in row) for row in values):
                series_by_mode[mode][metric] = np.full(len(time_s), np.nan)
                series_by_mode[mode][metric + "_std"] = np.full(len(time_s), np.nan)
            else:
                matrix = np.asarray([[np.nan if value is None else value for value in row]
                                     for row in values], dtype=np.float64)
                count = np.isfinite(matrix).sum(axis=0)
                total = np.nansum(matrix, axis=0)
                mean = np.divide(total, count, out=np.full(len(time_s), np.nan), where=count > 0)
                squared = np.nansum((matrix - mean[None, :]) ** 2, axis=0)
                std = np.sqrt(np.divide(squared, count, out=np.full(len(time_s), np.nan), where=count > 0))
                series_by_mode[mode][metric] = mean
                series_by_mode[mode][metric + "_std"] = std
    fields = ["time_s"] + [f"{mode}_{metric}" for mode in modes
                            for metric in (*metrics, "update_information_mean", "update_explained_fraction_mean",
                                           "update_residual_rmse_mean", "update_accepted_fraction")]
    with (output_dir / "timeseries.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for index, time_value in enumerate(time_s):
            row = {"time_s": time_value}
            for mode in modes:
                for metric in (*metrics, "update_information_mean", "update_explained_fraction_mean",
                               "update_residual_rmse_mean", "update_accepted_fraction"):
                    value = series_by_mode[mode][metric][index]
                    row[f"{mode}_{metric}"] = float(value) if np.isfinite(value) else ""
            writer.writerow(row)

    labels = {"world_model_belief": "Original actor + online world-model belief",
              "payload_gru": "Original actor + supervised GRU estimator",
              "payload_fixed_zero": "Fixed 0 kg input", "payload_oracle": "Oracle mass input",
              "original_baseline": "Original quadruped_lab policy",
              "belief_actor_online": "Belief actor + online world model",
              "belief_actor_gru": "Belief actor + supervised GRU",
              "belief_actor_fixed_zero": "Belief actor + fixed 0 kg",
              "belief_actor_oracle": "Belief actor + oracle mass"}
    colors = {"world_model_belief": "#167c69", "payload_gru": "#b97822", "payload_fixed_zero": "#bc5a4a",
              "payload_oracle": "#3478b8", "original_baseline": "#64707c",
              "belief_actor_online": "#7a5195", "belief_actor_gru": "#ef5675",
              "belief_actor_fixed_zero": "#ffa600", "belief_actor_oracle": "#003f5c"}
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for axis, metric, title in zip(
        axes.flat,
        ("xy_velocity_error_rmse_mps", "roll_abs_mean_deg", "pitch_abs_mean_deg", "tilt_mean_deg"),
        ("Planar velocity error (m/s)", "Mean |roll| (deg)", "Mean |pitch| (deg)", "Mean body tilt (deg)"),
        strict=True,
    ):
        for mode in modes:
            values = series_by_mode[mode][metric]
            axis.plot(time_s, values, label=labels[mode], color=colors[mode], linewidth=1.7)
            axis.fill_between(time_s, values - series_by_mode[mode][metric + "_std"],
                              values + series_by_mode[mode][metric + "_std"], color=colors[mode], alpha=0.12)
        axis.axvline(result["protocol"]["shock_time_s"], color="#aa3939", linestyle="--", linewidth=1.2)
        axis.set(title=title, xlabel="Time (s)", ylabel=title.split(" (")[0])
        axis.grid(alpha=0.25)
    handles, legend_labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, legend_labels, loc="outside lower center", ncol=3, frameon=False)
    figure.savefig(output_dir / "online_payload_comparison.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(10, 5), constrained_layout=True)
    estimate_modes = ["world_model_belief"]
    if "belief_actor_online" in series_by_mode:
        estimate_modes.append("belief_actor_online")
    for mode in estimate_modes:
        estimate = series_by_mode[mode]
        actor_label = "belief actor" if mode == "belief_actor_online" else "original actor"
        axis.plot(time_s, estimate["estimated_mass_mean_kg"], color=colors[mode], linewidth=1.8,
                  label=f"{actor_label} posterior mean")
        axis.fill_between(time_s, estimate["estimated_mass_mean_kg"] - estimate["posterior_std_mean_kg"],
                          estimate["estimated_mass_mean_kg"] + estimate["posterior_std_mean_kg"],
                          color=colors[mode], alpha=0.12)
    axis.plot(time_s, series_by_mode["world_model_belief"]["true_mass_mean_kg"], color="#222222", linewidth=2.0,
              label="True added mass (evaluation record)")
    axis.axvline(result["protocol"]["shock_time_s"], color="#aa3939", linestyle="--", linewidth=1.2,
                 label=f"{result['protocol']['increment_kg']:+g} kg base-mass step")
    axis.set(title="Online base-mass identification", xlabel="Time (s)", ylabel="Added base mass (kg)",
             ylim=(-0.25, 6.25))
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    figure.savefig(output_dir / "world_model_mass_estimate.png", dpi=180)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate online world-model payload adaptation on Go2.")
    parser.add_argument("--world-model", type=Path, required=True)
    parser.add_argument("--payload-checkpoint", type=Path, default=PAYLOAD_POLICY)
    parser.add_argument("--baseline-checkpoint", type=Path, default=ORIGINAL_POLICY)
    parser.add_argument("--belief-actor-checkpoint", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--shock-step", type=int, default=150)
    parser.add_argument("--increment-kg", type=float, default=5.0)
    parser.add_argument("--initial-mass-kg", type=float, default=0.0)
    parser.add_argument("--initial-belief-kg", type=float, default=0.0)
    parser.add_argument("--command-vx", type=float, default=0.5)
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    seeds = [int(item.strip()) for item in args.seeds.split(",") if item.strip()]
    if (not args.world_model.is_file() or not args.payload_checkpoint.is_file() or not args.baseline_checkpoint.is_file()
            or args.belief_actor_checkpoint is not None and not args.belief_actor_checkpoint.is_file()):
        parser.error("World-model, payload-policy, and baseline checkpoints must all exist")
    if (args.num_envs < 1 or args.seconds <= 0 or args.shock_step < 1 or args.increment_kg == 0
            or args.initial_mass_kg < 0 or args.initial_mass_kg + args.increment_kg < 0
            or not 0 <= args.initial_belief_kg <= 6 or not seeds):
        parser.error("num-envs, seconds, shock-step, increment-kg and seeds must be positive")
    if args.shock_step >= math.ceil(args.seconds / 0.02):
        parser.error("shock-step must occur before the end of the evaluation")
    output_dir = args.output_dir or Path("logs/supermimic/evaluations") / (
        "online_payload_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    result = evaluate(args.world_model, args.payload_checkpoint, args.baseline_checkpoint,
                      num_envs=args.num_envs, seconds=args.seconds, shock_step=args.shock_step,
                      increment_kg=args.increment_kg, command_vx=args.command_vx,
                      initial_mass_kg=args.initial_mass_kg,
                      initial_belief_kg=args.initial_belief_kg,
                      seeds=seeds, device=args.device,
                      belief_actor_checkpoint=args.belief_actor_checkpoint)
    save_artifacts(result, output_dir)
    print(json.dumps({"output_dir": str(output_dir.resolve()), "aggregate": result["aggregate"]},
                     indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
