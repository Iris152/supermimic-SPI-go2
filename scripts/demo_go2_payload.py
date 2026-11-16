# Copyright (c) 2026-2027 zh
"""Record an adaptive Go2 walk with a scheduled 5 kg payload step.

Example:
    uv run --no-sync python scripts/demo_go2_payload.py \
      --checkpoint-file logs/supermimic/go2_supermimic/RUN/model_3000.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tasks.locomotion.go2_supermimic.rl.playback import make_playback_env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-file", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--shock-step", type=int, default=150)
    parser.add_argument("--video-height", type=int, default=720)
    parser.add_argument("--video-width", type=int, default=1280)
    args = parser.parse_args()
    if args.num_envs < 1 or args.seconds <= 0 or args.shock_step < 1:
        parser.error("num-envs, seconds and shock-step must be positive")

    env, policy = make_playback_env(
        "Unitree-Go2-SuperMimic-Flat", checkpoint_file=args.checkpoint_file,
        num_envs=args.num_envs, device=args.device, video=True,
        video_length=round(args.seconds / 0.02), video_height=args.video_height,
        video_width=args.video_width, no_terminations=True,
    )
    try:
        play_env = env.unwrapped
        adapter = play_env.adapter
        commands = torch.tensor((0.5, 0.0, 0.0), device=adapter.device).expand(args.num_envs, -1).clone()
        adapter.set_play_commands(commands)
        observations = env.reset()
        adapter.schedule_payload_shock(step=args.shock_step, increment_kg=5.0)
        steps = round(args.seconds / adapter.step_dt)
        for _ in range(steps):
            observations, _, _, _, _ = env.step(policy(observations))
        print(f"Recorded {steps} control steps; +5 kg at {args.shock_step * adapter.step_dt:.2f}s.")
        print(f"Video directory: {args.checkpoint_file.resolve().parent / 'videos' / 'play'}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
