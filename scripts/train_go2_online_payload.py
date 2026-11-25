# Copyright (c) 2026-2027 zh
"""
内容：采集 Go2 机身质量变化轨迹并训练部署期可微观测世界模型。

用法：
    uv run --no-sync python scripts/train_go2_online_payload.py --device cuda:0
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F
from torch import Tensor
from mjlab.managers.event_manager import RecomputeLevel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tasks.locomotion.go2_supermimic.rl.online_payload import (
    ObservationWorldModel,
    low_level_joint_targets,
    nominal_joint_targets,
    sensor_observation,
)
from src.tasks.locomotion.go2_supermimic.rl.playback import make_playback


def _seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _finish_windows(episodes: list[list[dict[str, torch.Tensor]]], *, horizon: int,
                    group_offset: int = 0) -> dict[str, torch.Tensor]:
    windows = {"history": [], "actions": [], "targets": [], "physical_targets": [], "mass": [], "group": []}
    for episode_index, records in enumerate(episodes):
        for start in range(max(0, len(records) - horizon + 1)):
            segment = records[start:start + horizon]
            masses = torch.stack([record["mass"] for record in segment])
            if float(masses.max() - masses.min()) > 0.05:
                continue
            windows["history"].append(segment[0]["history"])
            windows["actions"].append(torch.stack([record["action"] for record in segment]))
            windows["targets"].append(torch.stack([record["target"] for record in segment]))
            windows["physical_targets"].append(torch.stack([record["physical_target"] for record in segment]))
            windows["mass"].append(masses.mean())
            windows["group"].append(group_offset + episode_index)
    if not windows["history"]:
        raise RuntimeError("Simulation collection produced no constant-mass prediction windows")
    return {
        "history": torch.stack(windows["history"]).float(),
        "actions": torch.stack(windows["actions"]).float(),
        "targets": torch.stack(windows["targets"]).float(),
        "physical_targets": torch.stack(windows["physical_targets"]).float(),
        "mass": torch.stack(windows["mass"]).float(),
        "group": torch.tensor(windows["group"], dtype=torch.long),
    }


@torch.no_grad()
def collect_rollout_data(checkpoint: Path, *, device: str, num_envs: int, steps: int, shock_step: int,
                         seed: int) -> dict[str, torch.Tensor]:
    """以现有质量条件策略收集基准和 5 kg 突变后的真实仿真窗口。"""
    _seed(seed)
    env, policy = make_playback(
        "Unitree-Go2-SuperMimic-Flat", checkpoint_file=checkpoint, num_envs=num_envs,
        device=device, no_terminations=True, payload_context=True,
    )
    adapter = env.adapter
    episodes = [[] for _ in range(num_envs)]
    try:
        command = torch.tensor((0.6, 0.0, 0.0), device=adapter.device)
        adapter.set_play_commands(command)
        observations = env.reset()
        adapter.schedule_payload_shock(step=shock_step, increment_kg=5.0)
        state = adapter.get_state()
        current_sensor = sensor_observation(adapter.task, state)
        previous_target = nominal_joint_targets(adapter.task, state, adapter.cfg)
        token = torch.cat((current_sensor, previous_target), dim=-1)
        world_history = token[:, None].expand(-1, 20, -1).clone()
        mass_id = adapter._payload_body_id
        nominal_mass = adapter._payload_nominal_body_mass

        for _ in range(steps):
            state = adapter.get_state()
            action = policy(observations)
            target = low_level_joint_targets(adapter.task, state, action, adapter.cfg)
            true_mass = (adapter.raw_env.sim.model.body_mass[:, mass_id] - nominal_mass).clone()
            previous_history = world_history
            observations, _, terminated, truncated, _ = env.step(action)
            done = terminated | truncated
            next_state = adapter.get_state()
            next_sensor = sensor_observation(adapter.task, next_state)
            physical_target = adapter.task.model_target(state, next_state)
            for env_index in range(num_envs):
                if not done[env_index]:
                    episodes[env_index].append({
                        "history": previous_history[env_index].cpu().clone(),
                        "action": target[env_index].cpu().clone(),
                        "target": next_sensor[env_index].cpu().clone(),
                        "physical_target": physical_target[env_index].cpu().clone(),
                        "mass": true_mass[env_index].cpu().clone(),
                    })
            next_token = torch.cat((next_sensor, target), dim=-1)
            world_history = torch.cat((world_history[:, 1:], next_token[:, None]), dim=1)
            if done.any():
                initial_target = nominal_joint_targets(adapter.task, next_state, adapter.cfg)
                reset_token = torch.cat((next_sensor, initial_target), dim=-1)
                world_history[done] = reset_token[done, None].expand(-1, world_history.shape[1], -1)
                for env_index in done.nonzero(as_tuple=False).flatten().tolist():
                    episodes[env_index] = []
    finally:
        env.close()
    return _finish_windows(episodes, horizon=4)


@torch.no_grad()
def collect_paired_response_data(checkpoint: Path, *, device: str, pairs: int, steps: int,
                                 seed: int) -> dict[str, torch.Tensor]:
    """用相同 H 和四步已发动作目标评估两个质量下的转移响应。"""
    _seed(seed)
    env, policy = make_playback(
        "Unitree-Go2-SuperMimic-Flat", checkpoint_file=checkpoint, num_envs=1,
        device=device, no_terminations=True, payload_context=True,
    )
    adapter = env.adapter
    paired = {"history_low": [], "history_high": [], "actions": [],
              "targets_low": [], "targets_high": [], "group": []}
    try:
        adapter.set_play_commands(torch.tensor((0.6, 0.0, 0.0), device=adapter.device))
        mass_id = adapter._payload_body_id
        nominal_mass = adapter._payload_nominal_body_mass
        for pair_index in range(pairs):
            pair_seed = seed + pair_index + 1
            _seed(pair_seed)
            adapter.raw_env.sim.model.body_mass[:, mass_id] = nominal_mass
            adapter.raw_env.sim.recompute_constants(RecomputeLevel.set_const)
            observations = env.reset()
            low_records = []
            actions = []
            state = adapter.get_state()
            sensor = sensor_observation(adapter.task, state)
            previous_target = nominal_joint_targets(adapter.task, state, adapter.cfg)
            token = torch.cat((sensor, previous_target), dim=-1)
            history = token[:, None].expand(-1, 20, -1).clone()
            for _ in range(steps):
                state = adapter.get_state()
                action = policy(observations)
                target = low_level_joint_targets(adapter.task, state, action, adapter.cfg)
                actions.append(action.cpu().clone())
                old_history = history
                observations, _, _, _, _ = env.step(action)
                next_state = adapter.get_state()
                next_sensor = sensor_observation(adapter.task, next_state)
                low_records.append((old_history.cpu().clone(), target.cpu().clone(), next_sensor.cpu().clone()))
                next_token = torch.cat((next_sensor, target), dim=-1)
                history = torch.cat((history[:, 1:], next_token[:, None]), dim=1)

            low_initial = low_records[0][0][0, -1, :30].clone()
            adapter.raw_env.sim.model.body_mass[:, mass_id] = nominal_mass
            adapter.raw_env.sim.recompute_constants(RecomputeLevel.set_const)
            _seed(pair_seed)
            observations = env.reset()
            state = adapter.get_state()
            sensor = sensor_observation(adapter.task, state)
            if not torch.allclose(sensor[0].cpu(), low_initial, atol=1e-4, rtol=0.0):
                continue
            adapter.raw_env.sim.model.body_mass[:, mass_id] = nominal_mass + 5.0
            adapter.raw_env.sim.recompute_constants(RecomputeLevel.set_const)
            previous_target = nominal_joint_targets(adapter.task, state, adapter.cfg)
            token = torch.cat((sensor, previous_target), dim=-1)
            history = token[:, None].expand(-1, 20, -1).clone()
            high_records = []
            for action in actions:
                action = action.to(adapter.device)
                state = adapter.get_state()
                target = low_level_joint_targets(adapter.task, state, action, adapter.cfg)
                old_history = history
                observations, _, _, _, _ = env.step(action)
                next_state = adapter.get_state()
                next_sensor = sensor_observation(adapter.task, next_state)
                high_records.append((old_history.cpu().clone(), target.cpu().clone(), next_sensor.cpu().clone()))
                next_token = torch.cat((next_sensor, target), dim=-1)
                history = torch.cat((history[:, 1:], next_token[:, None]), dim=1)

            # Only the reset boundary is paired here. Later open-loop states
            # have diverged with mass and cannot supply a shared H for Lpair.
            for start in (0,):
                shared_history = low_records[start][0][0]
                shared_actions = torch.stack([low_records[index][1][0] for index in range(start, start + 4)])
                paired["history_low"].append(shared_history)
                paired["history_high"].append(shared_history.clone())
                paired["actions"].append(shared_actions)
                paired["targets_low"].append(torch.stack([low_records[index][2][0] for index in range(start, start + 4)]))
                paired["targets_high"].append(torch.stack([high_records[index][2][0] for index in range(start, start + 4)]))
                paired["group"].append(pair_index)
            adapter.raw_env.sim.model.body_mass[:, mass_id] = nominal_mass
            adapter.raw_env.sim.recompute_constants(RecomputeLevel.set_const)
    finally:
        env.close()
    if not paired["history_low"]:
        raise RuntimeError("Paired rollout reset did not reproduce a matching initial observation")
    return {name: (torch.stack(values).float() if name != "group" else torch.tensor(values, dtype=torch.long))
            for name, values in paired.items()}


def _split_groups(groups: torch.Tensor, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    unique = groups.unique(sorted=True)
    if unique.numel() < 4:
        raise ValueError("Training data must contain at least four independent collection groups")
    generator = torch.Generator().manual_seed(seed)
    order = unique[torch.randperm(unique.numel(), generator=generator)]
    validation_count = max(1, round(unique.numel() * 0.2))
    validation_groups = order[:validation_count]
    training_groups = order[validation_count:]
    return groups.unsqueeze(1).eq(training_groups).any(1), groups.unsqueeze(1).eq(validation_groups).any(1)


@torch.no_grad()
def _validation_loss(model: ObservationWorldModel, data: dict[str, torch.Tensor], indices: Tensor,
                     device: torch.device, batch_size: int = 512) -> tuple[float, float]:
    model.eval()
    observation_losses, structure_losses = [], []
    for selection in indices.split(batch_size):
        history = data["history"][selection].to(device)
        actions = data["actions"][selection].to(device)
        targets = data["targets"][selection].to(device)
        structure_targets = data["physical_targets"][selection].to(device)
        mass = data["mass"][selection].to(device)
        prediction, structure, _ = model(history, actions, mass)
        observation_losses.append(((prediction - targets) / model.sensor_scale).square().mean().sqrt().item())
        structure_losses.append(((structure - structure_targets) / model.physical_scale).square().mean().sqrt().item())
    return (sum(observation_losses) / max(1, len(observation_losses)),
            sum(structure_losses) / max(1, len(structure_losses)))


@torch.no_grad()
def _pair_validation_rmse(model: ObservationWorldModel, pairs: dict[str, torch.Tensor],
                          indices: Tensor, device: torch.device, batch_size: int = 512) -> float:
    model.eval()
    errors = []
    for selection in indices.split(batch_size):
        low = model.predict_window(pairs["history_low"][selection].to(device),
                                   pairs["actions"][selection].to(device),
                                   torch.zeros(len(selection), device=device))
        high = model.predict_window(pairs["history_high"][selection].to(device),
                                    pairs["actions"][selection].to(device),
                                    torch.full((len(selection),), 5.0, device=device))
        target = pairs["targets_high"][selection].to(device) - pairs["targets_low"][selection].to(device)
        errors.append((((high - low - target) / model.sensor_scale).square().mean().sqrt()).item())
    return sum(errors) / max(1, len(errors))


def train_model(data: dict[str, torch.Tensor], pairs: dict[str, torch.Tensor], *, device: str,
                updates: int, batch_size: int, seed: int, output_dir: Path, hidden_dim: int,
                policy_checkpoint: Path, minimum_training_seconds: float) -> dict:
    torch.manual_seed(seed + 17)
    target_device = torch.device(device)
    general_train, general_validation = _split_groups(data["group"], seed)
    pair_train, pair_validation = _split_groups(pairs["group"], seed + 1)
    model = ObservationWorldModel(hidden_dim=hidden_dim,
                                  physical_delta_dim=data["physical_targets"].shape[-1]).to(target_device)
    model.set_statistics(data["history"][general_train], data["actions"][general_train],
                         data["targets"][general_train], data["physical_targets"][general_train])
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)
    train_indices = general_train.nonzero(as_tuple=False).flatten()
    pair_indices = pair_train.nonzero(as_tuple=False).flatten()
    validation_indices = general_validation.nonzero(as_tuple=False).flatten()
    pair_validation_indices = pair_validation.nonzero(as_tuple=False).flatten()
    generator = torch.Generator(device="cpu").manual_seed(seed + 23)
    metrics_path = output_dir / "training_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as metrics_file:
        writer = csv.DictWriter(metrics_file, fieldnames=("update", "loss", "observation_loss", "structure_loss",
                                                          "pair_loss", "validation_rmse",
                                                          "validation_structure_rmse", "pair_validation_rmse"))
        writer.writeheader()
        best_validation = float("inf")
        started = time.monotonic()
        update = 0
        while update < updates or time.monotonic() - started < minimum_training_seconds:
            update += 1
            model.train()
            selected = train_indices[torch.randint(train_indices.numel(), (batch_size,), generator=generator)]
            history = data["history"][selected].to(target_device)
            actions = data["actions"][selected].to(target_device)
            targets = data["targets"][selected].to(target_device)
            mass = data["mass"][selected].to(target_device)
            prediction, structure, _ = model(history, actions, mass)
            sensor_scale = model.sensor_scale.view(1, 1, 30)
            target_normalized = (targets - model.sensor_mean) / sensor_scale
            observation_loss = F.smooth_l1_loss((prediction - model.sensor_mean) / sensor_scale,
                                                target_normalized)
            physical_scale = model.physical_scale.view(1, 1, -1)
            structure_targets = data["physical_targets"][selected].to(target_device)
            structure_loss = F.smooth_l1_loss((structure - model.physical_mean) / physical_scale,
                                              (structure_targets - model.physical_mean) / physical_scale)

            selected_pairs = pair_indices[torch.randint(pair_indices.numel(), (batch_size,), generator=generator)]
            shared_history = pairs["history_low"][selected_pairs].to(target_device)
            pair_low = model.predict_window(shared_history,
                                            pairs["actions"][selected_pairs].to(target_device),
                                            torch.zeros(batch_size, device=target_device))
            pair_high = model.predict_window(shared_history,
                                             pairs["actions"][selected_pairs].to(target_device),
                                             torch.full((batch_size,), 5.0, device=target_device))
            true_difference = (pairs["targets_high"][selected_pairs].to(target_device)
                               - pairs["targets_low"][selected_pairs].to(target_device)) / sensor_scale
            pair_loss = F.smooth_l1_loss((pair_high - pair_low) / sensor_scale, true_difference)
            loss = observation_loss + 0.5 * structure_loss + 0.5 * pair_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            elapsed = time.monotonic() - started
            if update % 100 == 0 or (update >= updates and elapsed >= minimum_training_seconds):
                validation_rmse, structure_rmse = _validation_loss(model, data, validation_indices, target_device)
                pair_error = _pair_validation_rmse(model, pairs, pair_validation_indices, target_device)
                row = {"update": update, "loss": loss.item(), "observation_loss": observation_loss.item(),
                       "structure_loss": structure_loss.item(), "pair_loss": pair_loss.item(),
                       "validation_rmse": validation_rmse, "validation_structure_rmse": structure_rmse,
                       "pair_validation_rmse": pair_error}
                writer.writerow(row)
                metrics_file.flush()
                if validation_rmse < best_validation:
                    best_validation = validation_rmse
                    _save_checkpoint(model, output_dir / "world_model_best.pt", update, row, policy_checkpoint)
                if update % 1000 == 0 or (update >= updates and elapsed >= minimum_training_seconds):
                    _save_checkpoint(model, output_dir / f"world_model_update_{update}.pt", update, row,
                                     policy_checkpoint)
                    print(json.dumps({**row, "elapsed_s": round(time.monotonic() - started, 1)},
                                     allow_nan=False), flush=True)
    final_row = row
    final_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    best_checkpoint = torch.load(output_dir / "world_model_best.pt", map_location=target_device, weights_only=False)
    model.load_state_dict(best_checkpoint["model"], strict=True)
    model.eval()
    residuals = []
    for selected in validation_indices.split(512):
        prediction = model.predict_window(data["history"][selected].to(target_device),
                                          data["actions"][selected].to(target_device),
                                          data["mass"][selected].to(target_device))
        residuals.append(data["targets"][selected].to(target_device) - prediction)
    model.residual_scale.copy_(torch.cat(residuals).std(dim=0, unbiased=False).clamp_min(0.03))
    best_checkpoint["model"] = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    best_checkpoint["residual_scale_calibrated"] = True
    torch.save(best_checkpoint, output_dir / "world_model_best.pt")
    model.load_state_dict(final_state, strict=True)
    model.eval()
    residuals = []
    for selected in validation_indices.split(512):
        prediction = model.predict_window(data["history"][selected].to(target_device),
                                          data["actions"][selected].to(target_device),
                                          data["mass"][selected].to(target_device))
        residuals.append(data["targets"][selected].to(target_device) - prediction)
    model.residual_scale.copy_(torch.cat(residuals).std(dim=0, unbiased=False).clamp_min(0.03))
    _save_checkpoint(model, output_dir / "world_model.pt", update, final_row, policy_checkpoint)
    return {"updates": update, "requested_updates": updates,
            "minimum_training_seconds": minimum_training_seconds,
            "best_validation_rmse": best_validation,
            "residual_scale_calibrated": True,
            "last_metrics": final_row, "duration_s": time.monotonic() - started}


def _save_checkpoint(model: ObservationWorldModel, path: Path, update: int, metrics: dict,
                     policy_checkpoint: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    torch.save({"format": "go2_online_payload_world_model_v2", "model": state,
                "model_config": {"history_length": model.history_length, "hidden_dim": model.hidden_dim,
                                 "max_mass_kg": model.max_mass_kg,
                                 "physical_delta_dim": model.physical_delta_dim},
                "update": update, "metrics": metrics, "policy_checkpoint": str(policy_checkpoint.resolve())}, temporary)
    temporary.replace(path)


def main() -> None:
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", type=Path, default=Path("configs/go2_online_payload_world_model.json"))
    config_args, _ = config_parser.parse_known_args()
    config_path = config_args.config
    defaults = json.loads(config_path.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description="Train the Go2 differentiable online payload world model.")
    parser.add_argument("--config", type=Path, default=config_path)
    parser.add_argument("--policy-checkpoint", type=Path, default=Path(defaults["policy_checkpoint"]))
    parser.add_argument("--device", default=defaults["device"])
    parser.add_argument("--num-envs", type=int, default=defaults["num_envs"])
    parser.add_argument("--collection-steps", type=int, default=defaults["collection_steps"])
    parser.add_argument("--shock-step", type=int, default=defaults["shock_step"])
    parser.add_argument("--paired-rollouts", type=int, default=defaults["paired_rollouts"])
    parser.add_argument("--paired-steps", type=int, default=defaults["paired_steps"])
    parser.add_argument("--updates", type=int, default=defaults["updates"])
    parser.add_argument("--minimum-training-seconds", type=float, default=defaults["minimum_training_seconds"])
    parser.add_argument("--batch-size", type=int, default=defaults["batch_size"])
    parser.add_argument("--hidden-dim", type=int, default=defaults["hidden_dim"])
    parser.add_argument("--seed", type=int, default=defaults["seed"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if not args.policy_checkpoint.is_file():
        parser.error(f"Policy checkpoint does not exist: {args.policy_checkpoint}")
    if min(args.num_envs, args.collection_steps, args.shock_step, args.paired_rollouts,
           args.paired_steps, args.updates, args.batch_size, args.hidden_dim) < 1:
        parser.error("All collection and training sizes must be positive")
    if args.minimum_training_seconds < 0:
        parser.error("minimum-training-seconds cannot be negative")
    output_dir = args.output_dir or Path("logs/supermimic/go2_supermimic") / (
        "online_payload_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config["config"] = str(args.config.resolve())
    config["policy_checkpoint"] = str(args.policy_checkpoint.resolve())
    config["output_dir"] = str(output_dir.resolve())
    (output_dir / "training_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print("Collecting regular rollout data", flush=True)
    data = collect_rollout_data(args.policy_checkpoint, device=args.device, num_envs=args.num_envs,
                                steps=args.collection_steps, shock_step=args.shock_step, seed=args.seed)
    print("Collecting paired mass-response data", flush=True)
    pairs = collect_paired_response_data(args.policy_checkpoint, device=args.device,
                                         pairs=args.paired_rollouts, steps=args.paired_steps, seed=args.seed + 1000)
    dataset_path = output_dir / "training_data.pt"
    torch.save({"rollouts": data, "paired": pairs}, dataset_path)
    print(json.dumps({"rollout_windows": len(data["mass"]), "paired_windows": len(pairs["group"]),
                      "output_dir": str(output_dir.resolve())}, ensure_ascii=False), flush=True)
    result = train_model(data, pairs, device=args.device, updates=args.updates, batch_size=args.batch_size,
                         seed=args.seed, output_dir=output_dir, hidden_dim=args.hidden_dim,
                         policy_checkpoint=args.policy_checkpoint,
                         minimum_training_seconds=args.minimum_training_seconds)
    (output_dir / "training_summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output_dir": str(output_dir.resolve()), **result}, ensure_ascii=False,
                     allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
