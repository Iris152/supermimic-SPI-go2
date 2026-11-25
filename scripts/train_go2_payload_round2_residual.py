# Copyright (c) 2026-2027 zh
"""内容：用短视界可微世界模型训练冻结原策略上的有界 Go2 动作残差。

用法：
    uv run --no-sync python scripts/train_go2_payload_round2_residual.py --device cuda:0
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.tasks.locomotion.go2_supermimic.rl.checkpoints import build_playback_policy
from src.tasks.locomotion.go2_supermimic.rl.payload_round2_control import (
    BoundedResidualActor, residual_imagination_loss,
)
from src.tasks.locomotion.go2_supermimic.rl.payload_round2_experiment import _policy_bundle
from src.tasks.locomotion.go2_supermimic.rl.payload_round2_model import load_world


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a 4-step true-mass bounded residual Go2 actor.")
    parser.add_argument("--data", type=Path, default=Path(
        "logs/round2/go2_payload_20261125/walking_data/walking_seed310_1024.pt"))
    parser.add_argument("--model", type=Path, default=Path(
        "logs/round2/go2_payload_20261125/world_model/s31/world_model_selected.pt"))
    parser.add_argument("--policy-checkpoint", type=Path, default=Path(
        "logs/supermimic/go2_supermimic/2026-11-16_18-36-23_440223_local-4080-flat-20000/model_20000.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("logs/round2/go2_payload_20261125/residual_B"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--updates", type=int, default=1500)
    parser.add_argument("--minimum-training-seconds", type=float, default=600.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--residual-scale", type=float, default=0.10)
    parser.add_argument("--horizon", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    for path in (args.data, args.model, args.policy_checkpoint):
        if not path.is_file():
            parser.error(f"Required experiment input does not exist: {path}")
    if args.updates < 1 or args.batch_size < 1 or args.minimum_training_seconds < 0 or args.save_every < 1:
        parser.error("Invalid update, batch, timing or checkpoint interval")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error(f"Output directory must be empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    data = torch.load(args.data, map_location="cpu", weights_only=True)["probes"]
    groups = data["group"]
    partition = json.loads(Path("logs/round2/go2_payload_20261125/partition.json").read_text())["groups"]
    train_groups = torch.tensor(partition["train"])
    validation_groups = torch.tensor(partition["development"])
    train_indices = torch.isin(groups, train_groups).nonzero().flatten()
    validation = torch.isin(groups, validation_groups).nonzero().flatten()
    if not train_indices.numel() or not validation.numel():
        raise RuntimeError("Residual training requires independent train and development probe groups")
    source, task, _, _ = _policy_bundle(args.policy_checkpoint, args.device)
    teacher = source.eval().requires_grad_(False)
    model = load_world(args.model, device).eval().requires_grad_(False)
    actor = BoundedResidualActor(teacher, residual_scale=args.residual_scale).to(device)
    optimizer = torch.optim.Adam(actor.residual.parameters(), lr=args.learning_rate)
    generator = torch.Generator(device="cpu").manual_seed(args.seed + 19)
    checkpoints = sorted({0, 10, 100, args.save_every, args.updates})
    metrics_path = args.output_dir / "training_metrics.csv"
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update({"data": str(args.data.resolve()), "model": str(args.model.resolve()),
                   "policy_checkpoint": str(args.policy_checkpoint.resolve()),
                   "train_probe_indices": train_indices.tolist(), "development_probe_indices": validation.tolist(),
                   "train_groups": partition["train"], "development_groups": partition["development"],
                   "mass_input": "measured simulation mass for Stage B only",
                   "world_model_action_coordinates": model.action_coordinates,
                   "critic_bootstrap": False, "teacher_frozen": True})
    (args.output_dir / "training_config.json").write_text(json.dumps(config, indent=2, default=str) + "\n")
    best_loss, step = float("inf"), 0
    started = time.monotonic()

    def save_checkpoint(update: int, duration_s: float, metrics: dict) -> None:
        torch.save({"format": "go2_payload_round2_residual_v1", "actor": actor.state_dict(),
                    "updates": update, "duration_s": duration_s, "config": config,
                    "best_dev_loss": best_loss, "metrics": metrics},
                   args.output_dir / f"actor_update_{update:05d}.pt")

    save_checkpoint(0, 0.0, {"train_loss": None, "dev_loss": None})
    with metrics_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("update", "train_loss", "train_reward", "train_residual_rms",
                                                    "dev_loss", "dev_reward", "elapsed_s"))
        writer.writeheader()
        while step < args.updates or time.monotonic() - started < args.minimum_training_seconds:
            step += 1
            selected = train_indices[torch.randint(len(train_indices), (args.batch_size,), generator=generator)]
            batch = {key: value[selected].to(device) for key, value in data.items()
                     if isinstance(value, torch.Tensor) and value.ndim and len(value) == len(groups)}
            optimizer.zero_grad(set_to_none=True)
            loss, train_metrics = residual_imagination_loss(
                actor, model, task, batch, stage="B", horizon=args.horizon, gamma=0.99,
                action_coordinates=model.action_coordinates, residual_penalty=0.0, critic=None)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.residual.parameters(), 1.0)
            optimizer.step()
            if step % 25 and step != args.updates and time.monotonic() - started < args.minimum_training_seconds:
                continue
            with torch.no_grad():
                index = validation[step % len(validation)]
                dev_batch = {key: value[index:index + 1].to(device) for key, value in data.items()
                             if isinstance(value, torch.Tensor) and value.ndim and len(value) == len(groups)}
                dev_loss, dev_metrics = residual_imagination_loss(
                    actor, model, task, dev_batch, stage="B", horizon=args.horizon, gamma=0.99,
                    action_coordinates=model.action_coordinates, residual_penalty=0.0, critic=None)
            elapsed = time.monotonic() - started
            writer.writerow({"update": step, "train_loss": float(loss.detach()),
                             "train_reward": float(train_metrics["imagined_reward"]),
                             "train_residual_rms": float(train_metrics["residual_action_rms"]),
                             "dev_loss": float(dev_loss), "dev_reward": float(dev_metrics["imagined_reward"]),
                             "elapsed_s": elapsed})
            stream.flush()
            best_loss = min(best_loss, float(dev_loss))
            if step in checkpoints or elapsed >= args.minimum_training_seconds:
                save_checkpoint(step, elapsed, {
                    "train_loss": float(loss.detach()), "dev_loss": float(dev_loss),
                    "train_reward": float(train_metrics["imagined_reward"]),
                    "dev_reward": float(dev_metrics["imagined_reward"]),
                })
            if step % 100 == 0:
                print(json.dumps({"update": step, "train_reward": float(train_metrics["imagined_reward"]),
                                  "dev_reward": float(dev_metrics["imagined_reward"]), "elapsed_s": elapsed}),
                      flush=True)
        duration = time.monotonic() - started
    summary = {"updates": step, "requested_updates": args.updates,
               "minimum_training_seconds": args.minimum_training_seconds, "duration_s": duration,
               "best_dev_loss": best_loss, "train_probes": len(train_indices), "development_probes": len(validation),
               "gate": "B only, measured mass, 4-step dynamics, no critic bootstrap"}
    (args.output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
