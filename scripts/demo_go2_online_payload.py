# Copyright (c) 2026-2027 zh
"""内容：按第二轮锁定配置录制 Go2 在线质量辨识的加载与卸载。

用法：
    MUJOCO_GL=egl uv run --no-sync python scripts/demo_go2_online_payload.py
"""

from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path
import subprocess
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.tasks.locomotion.go2_supermimic.rl.payload_round2_eval import run_closed_loop
from src.tasks.locomotion.go2_supermimic.rl.payload_round2_experiment import _blind_scenarios
from src.tasks.locomotion.go2_supermimic.rl.payload_round2_filter import FILTER_OPTIONS, Round2MassEstimator
from src.tasks.locomotion.go2_supermimic.rl.payload_round2_model import load_world
from src.tasks.locomotion.go2_supermimic.rl.playback import make_playback


SIM_WIDTH, HEIGHT, WIDTH, FPS = 888, 720, 1280, 25
AMBER, TEAL, INK, MUTED = "#FFBD73", "#7BE4CF", "#F0F4F8", "#AABCCB"
FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def draw_overlay(render, record, trace, step, row, loading, filter_name, model_seed, fonts):
    time = trace["time_s"]
    truth, estimate = trace["true_mass_kg"][:, row], trace["mean_kg"][:, row]
    velocity = trace["tracking_velocity"][step, row, 0]
    event = int(record["first_mass_event_steps"][row])
    viewport = Image.new("RGB", (WIDTH, HEIGHT), "#13232F")
    viewport.paste(Image.fromarray(render), (0, 0))
    draw = ImageDraw.Draw(viewport, "RGBA")
    historical, title, stat = fonts
    draw.rounded_rectangle((24, 24, 391, 97), 14, fill=(14, 30, 42, 230))
    draw.text((45, 42), "0 → 5 kg  突然加载" if loading else "5 → 0 kg  突然卸载", fill=INK, font=title)
    if event <= step < event + 40:
        draw.rounded_rectangle((24, 110, 304, 151), 9, fill=(87, 50, 23, 235))
        draw.text((40, 117), "质量已增加 5 kg" if loading else "质量已移除 5 kg", font=historical, fill=AMBER)

    side = SIM_WIDTH + 26
    draw.text((side, 34), "Go2 在线载荷辨识", fill=INK, font=title)
    draw.text((side, 83), f"质量条件世界模型 · s{model_seed}", fill=MUTED, font=historical)
    draw.text((side, 111), f"{filter_name} · 阶跃 {time[event]:.2f} s", fill=MUTED, font=historical)
    for x, label, value, color in (
        (side, "真实附加质量", truth[step], AMBER), (side + 180, "在线估计", estimate[step], TEAL),
    ):
        draw.text((x, 166), label, fill=MUTED, font=historical)
        draw.text((x, 196), f"{max(0., value):.2f}", fill=color, font=stat)
        draw.text((x + 108, 224), "kg", fill=color, font=historical)

    left, top, right, bottom = side + 31, 300, WIDTH - 31, 533
    for mass in (0, 2, 4, 6):
        y = bottom - (bottom - top) * mass / 6
        draw.line((left, y, right, y), fill="#384B5C")
        draw.text((left - 9, y), str(mass), font=historical, fill=MUTED, anchor="rm")
    for sec in (0, 2, 4, 6, 8):
        x = left + (right - left) * sec / time[-1]
        draw.text((x, bottom + 9), str(sec), font=historical, fill=MUTED, anchor="mt")
    event_x = left + (right - left) * time[event] / time[-1]
    for y in range(top, bottom, 11):
        draw.line((event_x, y, event_x, y + 5), fill="#728493")
    for values, color, width in ((truth, AMBER, 3), (estimate, TEAL, 4)):
        points = [(left, bottom - (bottom - top) * values[0] / 6)]
        for i in range(1, step + 1):
            x = left + (right - left) * time[i] / time[-1]
            points.extend(((x, points[-1][1]), (x, bottom - (bottom - top) * values[i] / 6)))
        draw.line(points, fill=color, width=width)
        x, y = points[-1]
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color)
    draw.text((right, bottom + 39), "时间 (s)", font=historical, fill=MUTED, anchor="rt")
    draw.line((side, 600, WIDTH - 28, 600), fill="#384B5C")
    draw.text((side, 624), f"前进指令 {trace['command'][step, row, 0]:.2f} m/s", fill=MUTED, font=historical)
    draw.text((side, 654), f"仿真实测 {velocity:+.2f} m/s", fill=INK, font=historical)
    draw.text((WIDTH - 28, 655), f"{time[step]:.2f} s", fill=INK, font=historical, anchor="rt")
    return viewport


def render_demo(policy_path, device, runs, output, model_seed, filter_name):
    env, _ = make_playback("Unitree-Go2-SuperMimic-Flat", checkpoint_file=policy_path, num_envs=1, device=device)
    try:
        model = env.sim.mj_model
        model.vis.global_.offwidth = SIM_WIDTH
        model.vis.global_.offheight = HEIGHT
        model.vis.global_.fovy = 39.0
        model.vis.headlight.ambient[:] = (0.45, 0.45, 0.45)
        model.stat.extent = 7.0
        data = mujoco.MjData(model)
        body = model.body("robot/base").id
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.distance, camera.elevation = 1.87, -21
        fonts = tuple(ImageFont.truetype(FONT_PATH, size, index=2) for size in (18, 27, 44))
        temporary = output / "go2_payload_step_demo.partial.mp4"
        args = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS), "-i", "pipe:0", "-an", "-c:v", "libx264",
                "-threads", "4", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(temporary)]
        with mujoco.Renderer(model, height=HEIGHT, width=SIM_WIDTH) as renderer, subprocess.Popen(
            args, stdin=subprocess.PIPE,
        ) as writer:
            for record, row, loading in runs:
                trace = {name: value.numpy() for name, value in record["steps"].items()}
                meta = record["metadata"]
                qpos = trace["qpos"][:, row]
                dt = meta["control_dt_s"]
                data.qpos[:] = qpos[0]
                mujoco.mj_kinematics(model, data)
                initial_yaw = np.degrees(np.arctan2(data.xmat[body, 3], data.xmat[body, 0]))
                camera.azimuth = initial_yaw + 133.0
                seen = trace["time_s"][-1]
                frames = round(seen * FPS)
                event = int(meta["first_mass_event_steps"][row])
                for iframe in range(frames):
                    step = min(len(qpos) - 1, round(iframe / (FPS * dt)))
                    data.qpos[:] = qpos[step]
                    mujoco.mj_kinematics(model, data)
                    rotation = data.xmat[body].reshape(3, 3)
                    camera.lookat[:] = data.xpos[body] + rotation @ np.array((0.10, 0.0, -0.06))
                    renderer.update_scene(data, camera)
                    if trace["true_mass_kg"][step, row] > 1.0:
                        scene = renderer.scene
                        marker = scene.geoms[scene.ngeom]
                        position = data.xpos[body] + rotation @ np.array((-0.03, 0.0, 0.13))
                        mujoco.mjv_initGeom(marker, mujoco.mjtGeom.mjGEOM_BOX, np.array((0.09, 0.07, 0.036)),
                                            position, data.xmat[body], np.array((0.9, 0.45, 0.13, 1), np.float32))
                        marker.category = mujoco.mjtCatBit.mjCAT_DECOR
                        scene.ngeom += 1
                    render = renderer.render()
                    before = 2 * round((event - 10) / 2)
                    after = 2 * round((event + 30) / 2)
                    if loading and step in (before, after):
                        name = "go2_before_step.png" if step < event else "go2_after_step.png"
                        Image.fromarray(render[:, 52:-52]).save(output / name)
                    frame = draw_overlay(render, meta, trace, step, row, loading, filter_name, model_seed, fonts)
                    writer.stdin.write(frame.tobytes())
            writer.stdin.close()
            if writer.wait():
                raise RuntimeError("Video encoding failed")
        temporary.replace(output / "go2_payload_step_demo.mp4")
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description="Render the locked Round 2 online payload identification.")
    parser.add_argument("--experiment-dir", type=Path, default=ROOT / "logs/round2/go2_payload_20261125")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--model-seed", type=int, default=31)
    parser.add_argument("--seed", type=int, default=70)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(2)
    output = args.output_dir or args.experiment_dir / "demo"
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads((ROOT / "configs/go2_supermimic_payload_round2.json").read_text())
    policy = ROOT / config["checkpoint_root"] / config["payload_policy"]
    selection = json.loads((args.experiment_dir / "calibration/filter_selection.json").read_text())
    filter_name = selection["models"][str(args.model_seed)]["filter"]
    model_path = args.experiment_dir / f"world_model/s{args.model_seed}/world_model_selected.pt"
    model = load_world(model_path, args.device)
    estimator = partial(Round2MassEstimator, config=FILTER_OPTIONS[filter_name])
    scenarios = {scenario.name: scenario for scenario in _blind_scenarios()}
    runs = []
    summaries = []
    for name, loading in (("blind_step_0_to_5kg", True), ("blind_step_5_to_0kg", False)):
        scenario = scenarios[name]
        record = run_closed_loop(
            policy, scenario, method="world_model", seed=args.seed, num_envs=config["evaluation"]["num_envs"],
            device=args.device, world_model=model, estimator_factory=estimator, variance_override=1.0,
            world_target_coordinate="encoder", record_histories=False, measure_timing=False, record_qpos=True,
        )
        torch.save(record, output / f"{name}.pt")
        # 预先固定展示环境编号，保留该条轨迹的时变估计与误差。
        row = 0
        steps = record["steps"]
        truth = steps["true_mass_kg"][:, row]
        mean = steps["mean_kg"][:, row]
        event = int(record["metadata"]["first_mass_event_steps"][row])
        tail = event + round(1 / record["metadata"]["control_dt_s"])
        expected = torch.arange(len(truth)) >= event
        assert truth[:event].allclose(truth[:1].expand(event))
        assert truth[event:].allclose(truth[event:event + 1].expand(len(truth) - event))
        assert not steps["update_accepted"][event, row]
        result = {
            "scenario": name, "seed": args.seed, "env_index": row, "event_s": float(steps["time_s"][event]),
            "mass_before_kg": round(float(truth[event - 1]), 6), "mass_after_kg": round(float(truth[event]), 6),
            "estimate_before_kg": float(mean[event - 1]), "estimate_end_kg": float(mean[-1]),
            "stable_mae_kg": float((truth[tail:] - mean[tail:]).abs().mean()),
            "first_accept_after_event_s": None, "failed": bool(steps["failure"][:, row].any()),
        }
        accepted = (steps["update_accepted"][:, row] & expected).nonzero().flatten()
        if len(accepted):
            result["first_accept_after_event_s"] = float(steps["time_s"][accepted[0]])
        print(json.dumps(result), flush=True)
        summaries.append(result)
        runs.append((record, row, loading))
    render_demo(policy, "cpu", runs, output, args.model_seed, filter_name)
    (output / "demo_summary.json").write_text(json.dumps(
        {"world_model": str(model_path), "actor": str(policy), "filter": filter_name,
         "model_seed": args.model_seed, "clips": summaries}, indent=2) + "\n")


if __name__ == "__main__":
    main()
