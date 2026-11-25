# Copyright (c) 2026-2027 zh
"""
内容：训练部署期质量 belief 条件的 Go2 Actor 适配头。

用法：
    uv run --no-sync python scripts/train_go2_belief_actor.py --device cuda:0
"""

from __future__ import annotations

import argparse
import csv
from copy import deepcopy
import json
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tasks.locomotion.go2_supermimic.rl.checkpoints import build_playback_policy, load_playback_source
from agents.supermimic.interfaces import TaskState
from agents.supermimic.policy import Critic
from agents.supermimic.learner import frozen
from agents.supermimic.imagine import Imagination
from src.tasks.locomotion.go2_supermimic.rl.online_payload import (
    BeliefActorAdapter,
    ObservationWorldModel,
    OnlineMassEstimator,
    OnlinePayloadWindow,
    low_level_joint_targets,
    nominal_joint_targets,
    sensor_observation,
    constant_mass_seed_mask,
)
from src.tasks.locomotion.go2_supermimic.rl.playback import make_playback
from src.tasks.locomotion.go2_supermimic.rl.runner import algorithm_config


def _seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def collect_histories(checkpoint: Path, *, device: str, num_envs: int, steps: int,
                      shock_step: int, seed: int, world_model_path: Path,
                      initial_actor_checkpoint: Path | None = None) -> dict[str, torch.Tensor]:
    """用已有质量条件 Actor 采集因果历史和仿真质量标签。"""
    _seed(seed)
    source = load_playback_source("Unitree-Go2-SuperMimic-Flat", checkpoint)
    env, _ = make_playback("Unitree-Go2-SuperMimic-Flat", checkpoint_file=checkpoint,
                           num_envs=num_envs, device=device, no_terminations=True, payload_context=True)
    try:
        actor = build_playback_policy(source, env.adapter).eval()
        if initial_actor_checkpoint is not None:
            payload = torch.load(initial_actor_checkpoint, map_location="cpu", weights_only=False)
            if payload.get("format") != "go2_belief_actor_adapter_v1":
                raise ValueError("Unsupported initial belief actor checkpoint")
            actor = BeliefActorAdapter(actor).to(env.adapter.device).eval()
            actor.source_actor.load_state_dict(payload["source_actor"], strict=True)
            actor.actor.load_state_dict(payload["actor"], strict=True)
        online_checkpoint = torch.load(world_model_path, map_location="cpu", weights_only=False)
        model = ObservationWorldModel(**online_checkpoint["model_config"]).to(env.adapter.device)
        model.load_state_dict(online_checkpoint["model"], strict=True)
        model.eval().requires_grad_(False)
        env.adapter.set_play_commands(torch.tensor((0.5, 0.0, 0.0), device=env.adapter.device))
        observations = env.reset()
        env.adapter.schedule_payload_shock(step=shock_step, increment_kg=5.0)
        state = env.adapter.get_state()
        sensor = sensor_observation(env.adapter.task, state)
        target = nominal_joint_targets(env.adapter.task, state, env.adapter.cfg)
        estimator = OnlineMassEstimator(model, env.adapter.num_envs, env.adapter.device)
        window = OnlinePayloadWindow(estimator, sensor, target)
        body_id = env.adapter._payload_body_id
        nominal_mass = env.adapter._payload_nominal_body_mass
        histories, masses, beliefs = [], [], []
        states = {name: [] for name in ("physical", "memory", "command", "context")}
        for _ in range(steps):
            histories.append(observations["history"].detach().cpu())
            current_mass = (env.adapter.raw_env.sim.model.body_mass[:, body_id] - nominal_mass).detach().cpu()
            masses.append(current_mass)
            beliefs.append(torch.stack((estimator.mean, estimator.variance), dim=-1).detach().cpu())
            state = env.adapter.get_state()
            for name in states:
                states[name].append(getattr(state, name).detach().cpu())
            if hasattr(actor, "forward_belief"):
                action = actor.forward_belief(observations["history"], estimator.mean, estimator.variance)
            else:
                action = actor(observations["history"])
            target = low_level_joint_targets(env.adapter.task, state, action, env.adapter.cfg)
            observations, _, terminated, truncated, _ = env.step(action)
            next_state = env.adapter.get_state()
            update = window.advance(target, sensor_observation(env.adapter.task, next_state), terminated | truncated)
            del update
        mass_history = torch.stack(masses)
        return {"history": torch.cat(histories), "mass": torch.cat(masses), "belief": torch.cat(beliefs),
                "state": {name: torch.cat(values) for name, values in states.items()},
                "valid_seed": constant_mass_seed_mask(mass_history).flatten()}
    finally:
        env.close()


def train(data: dict[str, torch.Tensor], source_actor, task, spec, algorithm, checkpoint_payload: dict, *,
          stage: str, device: str, updates: int, batch_size: int, learning_rate: float,
          minimum_training_seconds: float, seed: int, output_dir: Path, source_checkpoint: Path,
          world_model_checkpoint: Path, initial_actor_checkpoint: Path | None,
          save_updates: tuple[int, ...] = ()) -> dict:
    _seed(seed + 17)
    target_device = torch.device(device)
    adapter = BeliefActorAdapter(source_actor).to(target_device)
    if initial_actor_checkpoint is not None:
        initial_payload = torch.load(initial_actor_checkpoint, map_location="cpu", weights_only=False)
        if initial_payload.get("format") != "go2_belief_actor_adapter_v1":
            raise ValueError("Unsupported initial belief actor checkpoint")
        adapter.source_actor.load_state_dict(initial_payload["source_actor"], strict=True)
        adapter.actor.load_state_dict(initial_payload["actor"], strict=True)
    optimizer = torch.optim.Adam(adapter.policy_parameters(), lr=learning_rate)
    behavior_teacher = deepcopy(adapter).eval().requires_grad_(False)
    model_payload = torch.load(world_model_checkpoint, map_location="cpu", weights_only=False)
    if (model_payload.get("format") != "go2_online_payload_world_model_v2"
            or not model_payload["model_config"].get("physical_delta_dim")):
        raise ValueError("Training requires a structured v2 online world model")
    model = ObservationWorldModel(**model_payload["model_config"]).to(target_device)
    model.load_state_dict(model_payload["model"], strict=True)
    critic = Critic(spec.privileged_dim, algorithm.critic_hidden).to(target_device)
    critic.load_state_dict(checkpoint_payload["critic"], strict=True)
    if initial_actor_checkpoint is not None and "critic" in initial_payload:
        critic.load_state_dict(initial_payload["critic"], strict=True)
    model.eval().requires_grad_(False)
    config = algorithm
    config.horizon = 4 if stage == "C" else 32
    config.compile_imagination = False
    imagination = Imagination(task, adapter, model, critic, config)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=learning_rate)
    history = data["history"]
    masses = data["mass"]
    valid_seed_indices = data["valid_seed"].nonzero(as_tuple=False).flatten()
    if stage == "C" and not valid_seed_indices.numel():
        raise RuntimeError("Stage C collection produced no constant-mass imagination seeds")
    generator = torch.Generator(device="cpu").manual_seed(seed + 31)
    metrics_path = output_dir / "belief_actor_metrics.csv"
    best_loss = float("inf")

    def save_checkpoint(path: Path, update: int, duration_s: float) -> None:
        payload = {"format": "go2_belief_actor_adapter_v1", "actor": adapter.actor.state_dict(),
                   "source_actor": adapter.source_actor.state_dict(), "critic": critic.state_dict(),
                   "source_checkpoint": str(source_checkpoint.resolve()), "updates": update,
                   "duration_s": duration_s, "best_loss": best_loss,
                   "world_model_checkpoint": str(world_model_checkpoint.resolve()), "stage": stage,
                   "input": "history_47x20 + belief_mean_kg + log_belief_variance_kg2"}
        temporary = path.with_suffix(".pt.tmp")
        torch.save(payload, temporary)
        temporary.replace(path)

    if 0 in save_updates:
        save_checkpoint(output_dir / "belief_actor_update_00000.pt", 0, 0.0)
    started = time.monotonic()
    update = 0
    with metrics_path.open("w", newline="", encoding="utf-8") as metrics_file:
        writer = csv.DictWriter(metrics_file, fieldnames=("update", "actor_loss", "velocity_loss",
                                                          "behavior_loss", "critic_loss", "elapsed_s"))
        writer.writeheader()
        while update < updates or time.monotonic() - started < minimum_training_seconds:
            update += 1
            if stage == "C":
                indices = valid_seed_indices[torch.randint(valid_seed_indices.numel(), (batch_size,), generator=generator)]
            else:
                indices = torch.randint(history.shape[0], (batch_size,), generator=generator)
            batch_history = history[indices].to(target_device)
            batch_mass = masses[indices].to(target_device)
            belief = (torch.stack((batch_mass, torch.full_like(batch_mass, 0.02)), dim=-1)
                      if stage == "B" else data["belief"][indices].to(target_device))
            state = TaskState(**{name: value[indices].to(target_device)
                                 for name, value in data["state"].items()})
            from agents.supermimic.buffer import Seed
            imagined_seed = Seed(state, batch_history)
            with frozen(model, critic):
                imagined = imagination.rollout(imagined_seed, belief=belief)
                returns = imagination.lambda_returns(imagined)
                _, velocity = adapter.encode(batch_history)
                target_velocity = task.body_linear_velocity(state).detach()
                velocity_loss = (velocity - target_velocity).square().mean()
                behavior_target = behavior_teacher.forward_belief(batch_history, belief[:, 0], belief[:, 1])
                behavior_loss = (adapter.forward_belief(batch_history, belief[:, 0], belief[:, 1])
                                 - behavior_target).square().mean()
                actor_loss = (-imagined.objective.mean() + algorithm.velocity_loss_coef * velocity_loss
                              + 10.0 * behavior_loss)
                optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(adapter.policy_parameters(), 1.0)
                optimizer.step()
            features = imagined.features[:, :-1].flatten(0, 1).detach()
            critic_targets = returns.flatten().detach()
            critic_optimizer.zero_grad(set_to_none=True)
            critic_loss = F.mse_loss(critic(features), critic_targets)
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            critic_optimizer.step()
            del imagined
            elapsed = time.monotonic() - started
            if update % 100 == 0 or (update >= updates and elapsed >= minimum_training_seconds):
                actor_value = float(actor_loss.detach())
                velocity_value = float(velocity_loss.detach())
                behavior_value = float(behavior_loss.detach())
                critic_value = float(critic_loss.detach())
                writer.writerow({"update": update, "actor_loss": actor_value,
                                 "velocity_loss": velocity_value, "behavior_loss": behavior_value,
                                 "critic_loss": critic_value,
                                 "elapsed_s": elapsed})
                metrics_file.flush()
                best_loss = min(best_loss, actor_value)
                if update % 1000 == 0 or elapsed >= minimum_training_seconds:
                    print(json.dumps({"update": update, "actor_loss": actor_value,
                                      "behavior_loss": behavior_value, "critic_loss": critic_value,
                                      "elapsed_s": round(elapsed, 1)}), flush=True)
            if update in save_updates:
                save_checkpoint(output_dir / f"belief_actor_update_{update:05d}.pt", update, elapsed)
    duration_s = time.monotonic() - started
    save_checkpoint(output_dir / "belief_actor.pt", update, duration_s)
    return {"updates": update, "duration_s": duration_s, "best_loss": best_loss}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Go2 belief-conditioned actor adapter.")
    parser.add_argument("--policy-checkpoint", type=Path, default=Path(
        "logs/supermimic/go2_supermimic/2026-11-20_00-44-13_501786_payload-posture-v2-s0-20k/model_20000.pt"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--collection-steps", type=int, default=800)
    parser.add_argument("--shock-step", type=int, default=120)
    parser.add_argument("--stage", choices=("B", "C"), required=True)
    parser.add_argument("--world-model-checkpoint", type=Path, required=True)
    parser.add_argument("--initial-actor-checkpoint", type=Path)
    parser.add_argument("--collection-data", type=Path, help="Reuse a saved belief_actor_data.pt.")
    parser.add_argument("--save-updates", type=int, nargs="+", default=(),
                        help="Save diagnostics at these exact optimizer steps, including zero.")
    parser.add_argument("--updates", type=int, default=1000)
    parser.add_argument("--minimum-training-seconds", type=float, default=600.0)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--output-dir", type=Path, default=Path(
        "logs/supermimic/go2_supermimic/belief_actor_20261125_s0_1k"))
    args = parser.parse_args()
    if not args.policy_checkpoint.is_file() or not args.world_model_checkpoint.is_file():
        parser.error("Policy and world-model checkpoints must exist")
    if args.stage == "C" and args.initial_actor_checkpoint is None:
        parser.error("Stage C requires --initial-actor-checkpoint from Stage B")
    if args.initial_actor_checkpoint is not None and not args.initial_actor_checkpoint.is_file():
        parser.error(f"Initial actor checkpoint does not exist: {args.initial_actor_checkpoint}")
    if args.collection_data is not None and not args.collection_data.is_file():
        parser.error(f"Collection data does not exist: {args.collection_data}")
    if any(update < 0 for update in args.save_updates):
        parser.error("Checkpoint updates must be non-negative")
    if args.output_dir.name == "belief_actor_20261125_s0_1k":
        args.output_dir = args.output_dir.with_name(f"belief_actor_{args.stage}_20261125_s0_1k")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source = load_playback_source("Unitree-Go2-SuperMimic-Flat", args.policy_checkpoint)
    env, _ = make_playback("Unitree-Go2-SuperMimic-Flat", checkpoint_file=args.policy_checkpoint,
                           num_envs=1, device=args.device, no_terminations=True, payload_context=True)
    try:
        source_actor = build_playback_policy(source, env.adapter).eval()
        task, spec = env.adapter.task, env.adapter.task.spec
    finally:
        env.close()
    if args.collection_data is None:
        print("Collecting causal actor histories", flush=True)
        data = collect_histories(args.policy_checkpoint, device=args.device, num_envs=args.num_envs,
                                 steps=args.collection_steps, shock_step=args.shock_step, seed=args.seed,
                                 world_model_path=args.world_model_checkpoint,
                                 initial_actor_checkpoint=args.initial_actor_checkpoint)
        torch.save(data, args.output_dir / "belief_actor_data.pt")
    else:
        print(f"Loading causal actor histories from {args.collection_data}", flush=True)
        data = torch.load(args.collection_data, map_location="cpu", weights_only=True)
    (args.output_dir / "belief_actor_config.json").write_text(
        json.dumps(vars(args), default=str, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"history_shape": list(data["history"].shape),
                      "mass_values": sorted(set(float(value) for value in data["mass"].unique()))}), flush=True)
    training_payload = torch.load(args.policy_checkpoint, map_location="cpu", weights_only=False)
    algorithm = algorithm_config(source.cfg)
    result = train(data, source_actor, task, spec, algorithm, training_payload, stage=args.stage,
                   device=args.device, updates=args.updates, batch_size=args.batch_size,
                   learning_rate=args.learning_rate, minimum_training_seconds=args.minimum_training_seconds,
                   seed=args.seed, output_dir=args.output_dir, source_checkpoint=args.policy_checkpoint,
                   world_model_checkpoint=args.world_model_checkpoint,
                   initial_actor_checkpoint=args.initial_actor_checkpoint, save_updates=args.save_updates)
    (args.output_dir / "belief_actor_summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir.resolve()), **result}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
