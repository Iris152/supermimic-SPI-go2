# Copyright (c) 2026-2027 zh
"""Evaluate one Go2 rough-terrain policy on each fixed terrain family."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tasks.locomotion.go2_supermimic.rl.playback import make_playback


@torch.no_grad()
def evaluate(checkpoint: Path, *, num_envs: int, seconds: float, terrain_level: int, device: str) -> dict:
    env, actor = make_playback(
        "Unitree-Go2-SuperMimic-Rough", checkpoint_file=checkpoint,
        num_envs=num_envs, device=device,
    )
    try:
        adapter = env.adapter
        if not 0 <= terrain_level < adapter.map.rows:
            raise ValueError(f"Terrain level must be within [0, {adapter.map.rows - 1}]")
        terrain_names = adapter.map.family_names
        steps = math.ceil(seconds / adapter.step_dt)
        results = []
        command = torch.tensor((0.5, 0.0, 0.0), device=adapter.device).expand(num_envs, -1).clone()

        for terrain_id, terrain_name in enumerate(terrain_names):
            if terrain_name == "flat":
                continue
            adapter.play_terrain_family = terrain_id
            adapter.play_terrain_level = terrain_level
            adapter.set_play_commands(command)
            observations = env.reset()
            velocity_error_sum = torch.zeros(num_envs, device=adapter.device, dtype=torch.float64)
            failure_count = torch.zeros(num_envs, device=adapter.device, dtype=torch.long)
            action_square_sum = torch.zeros(num_envs, device=adapter.device, dtype=torch.float64)

            for _ in range(steps):
                actions = actor(observations)
                observations, _, terminated, _, info = env.step(actions)
                measured = adapter.task.tracking_velocity(info["final_state"])
                velocity_error_sum += (measured[:, :2] - command[:, :2]).double().square().sum(-1)
                failure_count += terminated.long()
                action_square_sum += actions.double().square().mean(-1)

            results.append({
                "terrain_family": terrain_name,
                "terrain_level": terrain_level,
                "num_envs": num_envs,
                "seconds": steps * adapter.step_dt,
                "command_vx_mps": 0.5,
                "linear_velocity_rmse_mps": float((velocity_error_sum.mean() / steps).sqrt()),
                "environments_with_failure_fraction": float((failure_count > 0).double().mean()),
                "failure_events": int(failure_count.sum()),
                "action_rms": float((action_square_sum.mean() / steps).sqrt()),
            })
            print(json.dumps(results[-1], ensure_ascii=False), flush=True)

        return {
            "checkpoint": str(checkpoint.resolve()),
            "task_id": "Unitree-Go2-SuperMimic-Rough",
            "protocol": {"num_envs_per_family": num_envs, "seconds": steps * adapter.step_dt,
                         "command_body_xy_yaw": [0.5, 0.0, 0.0], "terrain_level": terrain_level},
            "results": results,
        }
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-file", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--terrain-level", type=int, default=5)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()
    if args.num_envs < 1 or args.seconds <= 0 or args.terrain_level < 0:
        parser.error("num-envs and terrain-level must be nonnegative and seconds must be positive")
    checkpoint = args.checkpoint_file.expanduser().resolve()
    result = evaluate(checkpoint, num_envs=args.num_envs, seconds=args.seconds,
                      terrain_level=args.terrain_level, device=args.device)
    output = args.output_json or checkpoint.parent / "evaluation_rough_families.json"
    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved terrain-family evaluation: {output}")


if __name__ == "__main__":
    main()
