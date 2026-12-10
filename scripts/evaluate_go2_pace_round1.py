# Copyright (c) 2026-2027 zh
"""
内容：
    运行平地PACE × SuperMimic同母状态配对分叉及可微外环闭环评测。

用法：
    uv run --no-sync python scripts/evaluate_go2_pace_round1.py --mode collect --checkpoint <平地检查点>
    uv run --no-sync python scripts/evaluate_go2_pace_round1.py --mode evaluate --checkpoint <平地检查点> --student <学生检查点>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tasks.locomotion.go2_supermimic.mdp.state_spec import JOINT_NAMES
from src.tasks.locomotion.go2_supermimic.rl.pace_round1 import collect_all


def run(mode: str, checkpoint: Path, output_directory: Path, *, device: str,
        groups: int, seed: int, student: Path | None) -> list[Path]:
    if mode == "collect" and student is not None:
        raise ValueError("The collect phase trains no student controller")
    if mode == "evaluate" and student is None:
        raise ValueError("The evaluate phase requires a trained intervention student")
    paths = collect_all(checkpoint, device=device, groups=groups, seed=seed,
                        output_directory=output_directory, student_file=student)
    summaries = []
    for path in paths:
        result = torch.load(path, map_location="cpu", weights_only=False)
        predicted_gain = (result["teacher_predicted_linear_rmse_mps"][:, :1]
                          - result["teacher_predicted_linear_rmse_mps"][:, 1:])
        physical_gain = result["linear_rmse_gain_mps"]
        stacked_gain = torch.stack((predicted_gain.flatten(), physical_gain.flatten()))
        gain_correlation = float(torch.corrcoef(stacked_gain)[0, 1])
        noise_p95 = float(result["duplicate_baseline_linear_noise_mps"].quantile(0.95))
        feedback_error = result["feedback_velocity_error_mps"].norm(dim=-1)
        metrics = {}
        for arm, values in result["closed_loop"].items():
            common = values["common_survivor_linear_rmse_mps"]
            metrics[arm] = {
                "linear_rmse_fixed_window_mean_mps": float(values["linear_rmse_mps"].mean()),
                "yaw_rmse_mean_radps": float(values["yaw_rmse_radps"].mean()),
                "joint_torque_rms_mean_nm": float(values["joint_torque_rms_nm"].mean()),
                "fall_fraction": float(values["fall"].float().mean()),
                "valid_steps_mean": float(values["valid_steps"].float().mean()),
                "gate_fraction_mean": float(values["gate_fraction"].mean()),
                "mean_gain_score": float(values["mean_gain_score"].mean()),
                "common_survivor_fraction": float(values["common_survivor_fraction"]),
                "common_survivor_linear_rmse_mean_mps": (float(common.mean()) if common.numel() else None),
            }
        summaries.append({
            "case": result["case"]["name"],
            "groups": result["groups"],
            "snapshot_integration_error_max": float(result["snapshot_integration_error"].max()),
            "snapshot_physical_error_max": float(result["snapshot_physical_error"].max()),
            "state_pair_max_abs": float(result["state_pair_max_abs"].max()),
            "history_pair_max_abs": float(result["history_pair_max_abs"].max()),
            "duplicate_baseline_linear_noise_p95_mps": noise_p95,
            "feedback_velocity_rmse_mps": float(feedback_error.square().mean().sqrt()),
            "feedback_velocity_error_p95_mps": float(feedback_error.flatten().quantile(0.95)),
            "feedback_reliability_mean": float(result["feedback_reliability"].mean()),
            "teacher_linear_gain_mean_mps": predicted_gain.mean(0).tolist(),
            "physical_linear_gain_mean_mps": physical_gain.mean(0).tolist(),
            "world_model_linear_gain_sign_match": float(((predicted_gain > 0) == (physical_gain > 0)).float().mean()),
            "world_model_linear_gain_correlation": gain_correlation,
            "fraction_of_action_gains_above_duplicate_noise_p95": float(
                (physical_gain.abs() > noise_p95).float().mean()),
            "one_shot_linear_rmse_by_arm_mps": result["linear_rmse_by_arm_mps"].mean(0).tolist(),
            "closed_loop": metrics,
            "one_shot_fall_fraction": result["one_shot_fall"].float().mean(0).tolist(),
            "support_fall_fraction": float(result["support_fall"].float().mean()),
            "torque_saturation_duty_by_joint": {
                name: float(result["torque_saturation_duty"].mean(0)[index])
                for index, name in enumerate(JOINT_NAMES)
            },
            "torque_peak_max_by_joint_nm": {
                name: float(result["torque_peak_max_nm"][:, index].max())
                for index, name in enumerate(JOINT_NAMES)
            },
            "data_file": path.name,
        })
    report = {
        "phase": mode,
        "checkpoint": str(checkpoint.resolve()),
        "student": str(student.resolve()) if student is not None else None,
        "device": device,
        "seed": seed,
        "groups_per_case": groups,
        "flat_terrain_only": True,
        "cases": summaries,
    }
    (output_directory / "summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), flush=True)
    return paths


def main():
    parser = argparse.ArgumentParser(description="Paired PACE-SuperMimic flat-ground evaluation")
    parser.add_argument("--mode", choices=("collect", "evaluate"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--student", type=Path)
    parser.add_argument("--output-directory", type=Path, default=Path("logs/pace_flat_round1_v2/paired_train"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--groups", type=int, default=20)
    parser.add_argument("--seed", type=int, default=100)
    args = parser.parse_args()
    args.output_directory.mkdir(parents=True, exist_ok=True)
    run(args.mode, args.checkpoint, args.output_directory, device=args.device, groups=args.groups,
        seed=args.seed, student=args.student)


if __name__ == "__main__":
    main()
