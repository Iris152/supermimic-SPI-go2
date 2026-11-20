# Copyright (c) 2026-2027 zh
"""Record a Go2 policy with a scheduled 5 kg base-mass step.

Example:
    uv run --no-sync python scripts/demo_go2_payload.py \
      --checkpoint-file logs/supermimic/go2_supermimic/RUN/model_3000.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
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
    parser.add_argument("--increment-kg", type=float, default=5.0)
    parser.add_argument("--policy-label", default="ADAPTIVE SUPERMIMIC")
    parser.add_argument("--camera-azimuth", type=float, default=35.0)
    parser.add_argument("--camera-elevation", type=float, default=-18.0)
    parser.add_argument("--camera-distance", type=float, default=2.2)
    parser.add_argument("--initial-yaw", type=float, default=0.0)
    parser.add_argument("--output-video", type=Path)
    args = parser.parse_args()
    if args.num_envs < 1 or args.seconds <= 0 or args.shock_step < 1 or args.increment_kg <= 0:
        parser.error("num-envs, seconds, shock-step and increment-kg must be positive")
    video_dir = args.checkpoint_file.resolve().parent / "videos" / "play"
    output_video = args.output_video or video_dir / "go2_payload_step_visible.mp4"
    env, policy = make_playback_env(
        "Unitree-Go2-SuperMimic-Flat", checkpoint_file=args.checkpoint_file,
        num_envs=args.num_envs, device=args.device, video=True,
        video_length=round(args.seconds / 0.02), video_height=args.video_height,
        video_width=args.video_width, no_terminations=True, camera_azimuth=args.camera_azimuth,
        camera_elevation=args.camera_elevation, camera_distance=args.camera_distance,
        initial_yaw=args.initial_yaw,
    )
    try:
        play_env = env.unwrapped
        adapter = play_env.adapter
        control_dt = float(adapter.step_dt)
        if args.shock_step >= round(args.seconds / control_dt):
            raise ValueError("shock-step must occur before the end of the video")
        commands = torch.tensor((0.5, 0.0, 0.0), device=adapter.device).expand(args.num_envs, -1).clone()
        adapter.set_play_commands(commands)
        observations = env.reset()
        adapter.schedule_payload_shock(step=args.shock_step, increment_kg=args.increment_kg)
        steps = round(args.seconds / adapter.step_dt)
        for _ in range(steps):
            observations, _, _, _, _ = env.step(policy(observations))
    finally:
        env.close()

    raw_videos = sorted(video_dir.glob("rl-video-step-*.mp4"), key=lambda path: path.stat().st_mtime)
    if not raw_videos:
        raise FileNotFoundError(f"No source video found in {video_dir}")
    source_video = raw_videos[-1]
    output_video = output_video.expanduser().resolve()
    output_video.parent.mkdir(parents=True, exist_ok=True)
    event_time = args.shock_step * control_dt
    event_frame_time = max(0.0, (args.shock_step - 1) * control_dt)
    event_time_text = f"{event_time:.2f} s"
    increment_text = f"+{args.increment_kg:.1f} kg ADDED"
    drawtext = "font='DejaVu Sans'"
    label = args.policy_label.replace("'", "")
    overlay = ",".join((
        "drawbox=x=28:y=24:w=760:h=166:color=black@0.72:t=fill",
        f"drawtext={drawtext}:text='{label}':x=52:y=40:fontsize=24:fontcolor=white:borderw=1:bordercolor=black",
        f"drawtext={drawtext}:text='GO2 BASE BODY MASS':x=52:y=74:fontsize=23:fontcolor=white:borderw=1:bordercolor=black",
        f"drawtext={drawtext}:text='No added mass':x=52:y=108:fontsize=30:fontcolor=0x55e39b:borderw=1:bordercolor=black:enable='lt(t,{event_frame_time:.3f})'",
        f"drawtext={drawtext}:text='{increment_text}':x=52:y=108:fontsize=30:fontcolor=0xffb347:borderw=1:bordercolor=black:enable='gte(t,{event_frame_time:.3f})'",
        f"drawtext={drawtext}:text='Scheduled change at {event_time_text}':x=52:y=150:fontsize=20:fontcolor=white:borderw=1:bordercolor=black",
    ))
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source_video),
         "-vf", overlay, "-c:v", "libx264", "-preset", "medium", "-crf", "18",
         "-pix_fmt", "yuv420p", "-an", str(output_video)],
        check=True,
    )
    print(f"Recorded {steps} control steps; +{args.increment_kg:g} kg at {event_time:.2f}s.")
    print("The overlay uses the scheduled event; the policy receives only proprioceptive history.")
    print(f"Source video: {source_video}")
    print(f"Annotated video: {output_video}")


if __name__ == "__main__":
    main()
