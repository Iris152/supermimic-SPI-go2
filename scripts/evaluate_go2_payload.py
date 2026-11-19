# Copyright (c) 2026-2027 zh
"""
内容：运行原始策略与在线质量辨识策略的配对评测，并保存曲线和机器可读结果。

用法：
    uv run --no-sync python scripts/evaluate_go2_payload.py \
      --payload-checkpoint logs/supermimic/go2_supermimic/RUN/model_20000.pt \
      --baseline-checkpoint logs/supermimic/go2_supermimic/BASELINE/model_20000.pt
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tasks.locomotion.go2_supermimic.rl.payload_evaluation import evaluate


def save_artifacts(result: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "evaluation.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    methods = list(result["runs"])
    series_by_method = {}
    for method in methods:
        runs = [run["series"] for run in result["runs"][method]]
        aggregated = {"time_s": runs[0]["time_s"]}
        for metric in ("true_mass_mean_kg", "estimated_mass_mean_kg", "xy_velocity_error_rmse_mps",
                       "roll_abs_mean_deg", "pitch_abs_mean_deg", "tilt_mean_deg"):
            values = [run[metric] for run in runs]
            if all(all(value is None for value in values_for_run) for values_for_run in values):
                aggregated[metric] = [None] * len(runs[0]["time_s"])
                continue
            matrix = np.asarray([[np.nan if value is None else value for value in values_for_run]
                                 for values_for_run in values], dtype=np.float64)
            aggregated[metric] = np.nanmean(matrix, axis=0).tolist()
            aggregated[f"{metric}_std"] = np.nanstd(matrix, axis=0).tolist()
        series_by_method[method] = aggregated
    row_count = len(next(iter(series_by_method.values()))["time_s"])
    columns = ["time_s"]
    for method in methods:
        for metric in ("true_mass_mean_kg", "estimated_mass_mean_kg", "xy_velocity_error_rmse_mps",
                       "roll_abs_mean_deg", "pitch_abs_mean_deg", "tilt_mean_deg"):
            columns.append(f"{method}_{metric}")
            columns.append(f"{method}_{metric}_std")
    with (output_dir / "timeseries.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for index in range(row_count):
            row = {"time_s": next(iter(series_by_method.values()))["time_s"][index]}
            for method in methods:
                values = series_by_method[method]
                for metric in ("true_mass_mean_kg", "estimated_mass_mean_kg", "xy_velocity_error_rmse_mps",
                               "roll_abs_mean_deg", "pitch_abs_mean_deg", "tilt_mean_deg"):
                    value = values[metric][index]
                    row[f"{method}_{metric}"] = "" if value is None else value
                    std = values.get(f"{metric}_std", [None] * row_count)[index]
                    row[f"{method}_{metric}_std"] = "" if std is None else std
            writer.writerow(row)

    time_s = next(iter(series_by_method.values()))["time_s"]
    shock_time = result["protocol"]["shock_time_s"]
    shock_label = f"+{result['protocol']['increment_kg']:g} kg event"
    colors = {"quadruped_lab_baseline": "#606c78", "payload_no_adaptation": "#e28e2c",
              "payload_estimated": "#1b8f6a", "payload_oracle": "#2878b5"}
    labels = {"quadruped_lab_baseline": "Original policy", "payload_no_adaptation": "Payload policy: mass input 0",
              "payload_estimated": "Payload policy: estimated mass", "payload_oracle": "Payload policy: oracle upper bound"}
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    plots = [
        ("xy_velocity_error_rmse_mps", "Planar velocity error (m/s)"),
        ("roll_abs_mean_deg", "Mean |roll| (deg)"),
        ("pitch_abs_mean_deg", "Mean |pitch| (deg)"),
        ("tilt_mean_deg", "Resultant body tilt (deg)"),
    ]
    for axis, (metric, title) in zip(axes.flat, plots, strict=True):
        for method, series in series_by_method.items():
            values = np.asarray([np.nan if value is None else value for value in series[metric]])
            axis.plot(time_s, values, label=labels.get(method, method),
                      color=colors.get(method), linewidth=1.8)
            spread = series.get(f"{metric}_std")
            if spread is not None:
                spread = np.asarray(spread)
                axis.fill_between(time_s, values - spread, values + spread, color=colors.get(method), alpha=0.12)
        axis.axvline(shock_time, color="#b33b3b", linestyle="--", linewidth=1.2, label=shock_label)
        axis.set(title=title, xlabel="Time (s)", ylabel=title.split(" (")[0])
        axis.grid(alpha=0.25)
    handles, legend_labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, legend_labels, loc="outside lower center", ncol=2, frameon=False)
    figure.savefig(output_dir / "posture_velocity_comparison.png", dpi=180)
    plt.close(figure)

    estimate = series_by_method.get("payload_estimated")
    if estimate is not None:
        figure, axis = plt.subplots(figsize=(10, 5), constrained_layout=True)
        axis.plot(time_s, estimate["true_mass_mean_kg"], label="True added mass (evaluation label)",
                  color="#222222", linewidth=2)
        axis.plot(time_s, estimate["estimated_mass_mean_kg"], label="GRU mass estimate",
                  color="#1b8f6a", linewidth=1.8)
        axis.fill_between(time_s,
                          np.asarray(estimate["estimated_mass_mean_kg"])
                          - np.asarray(estimate.get("estimated_mass_mean_kg_std", np.zeros(row_count))),
                          np.asarray(estimate["estimated_mass_mean_kg"])
                          + np.asarray(estimate.get("estimated_mass_mean_kg_std", np.zeros(row_count))),
                          color="#1b8f6a", alpha=0.15)
        axis.fill_between(time_s, 0.0, estimate["true_mass_mean_kg"], color="#222222", alpha=0.08)
        axis.axvline(shock_time, color="#b33b3b", linestyle="--", linewidth=1.2, label=shock_label)
        axis.set(title="Online base-mass identification", xlabel="Time (s)", ylabel="Added mass (kg)",
                 ylim=(-0.25, max(6.0, result["protocol"]["increment_kg"] + 1.0)))
        axis.grid(alpha=0.25)
        axis.legend(frameon=False)
        figure.savefig(output_dir / "mass_estimate_vs_true.png", dpi=180)
        plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired Go2 posture and speed evaluation under a 5 kg base-mass step.")
    parser.add_argument("--payload-checkpoint", "--checkpoint-file", dest="payload_checkpoint", type=Path, required=True)
    parser.add_argument("--baseline-checkpoint", type=Path)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--shock-step", type=int, default=150)
    parser.add_argument("--increment-kg", type=float, default=5.0)
    parser.add_argument("--command-vx", type=float, default=0.5)
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--skip-oracle", action="store_true")
    args = parser.parse_args()
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    if args.num_envs < 1 or args.seconds <= 0 or args.shock_step < 1 or args.increment_kg <= 0 or not seeds:
        parser.error("num-envs, seconds, shock-step, increment-kg and seeds must be positive")
    if args.shock_step >= math.ceil(args.seconds / 0.02):
        parser.error("shock-step must occur before the end of the evaluation")
    output_dir = args.output_dir or Path("logs/supermimic/evaluations") / (
        "payload_posture_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    result = evaluate(args.payload_checkpoint, args.baseline_checkpoint, num_envs=args.num_envs,
                      seconds=args.seconds, shock_step=args.shock_step, increment_kg=args.increment_kg,
                      command_vx=args.command_vx, seeds=seeds, device=args.device,
                      include_oracle=not args.skip_oracle)
    save_artifacts(result, output_dir)
    print(json.dumps({"output_dir": str(output_dir.resolve()), "aggregate": result["aggregate"]},
                     indent=2, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
