"""Plot TensorBoard learning curves for the original and payload-adaptive Go2 runs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


BASELINE_RUNS = (
    "2026-11-16_18-09-30_826975_local-4080-flat-1000",
    "2026-11-16_18-17-41_399379_local-4080-flat-5000",
    "2026-11-16_18-36-23_440223_local-4080-flat-20000",
)
PAYLOAD_RUN = "2026-11-17_00-54-51_769213_payload-s1-1024"
METRICS = {
    "Train/mean_reward": ("Episode reward", "Reward"),
    "Metrics/tracking/linear_velocity_rmse": ("Linear velocity tracking RMSE", "RMSE (m/s)"),
    "Loss/world_model": ("World model loss", "Loss"),
    "Loss/control": ("Actor control objective", "Objective"),
    "Metrics/velocity_estimation/rmse": ("Velocity estimator RMSE", "RMSE (m/s)"),
    "embodiment/mass_rmse_kg": ("Payload estimator RMSE", "RMSE (kg)"),
}


def read_run(run_path: Path, tags: tuple[str, ...]) -> dict[str, list[tuple[int, float]]]:
    event_files = sorted(run_path.glob("events.out.tfevents.*"))
    if not event_files:
        raise FileNotFoundError(f"No TensorBoard event file in {run_path}")
    result = {tag: {} for tag in tags}
    for event_file in event_files:
        accumulator = EventAccumulator(str(event_file), size_guidance={"scalars": 0})
        accumulator.Reload()
        available = set(accumulator.Tags().get("scalars", ()))
        for tag in tags:
            if tag in available:
                for event in accumulator.Scalars(tag):
                    result[tag][int(event.step)] = float(event.value)
    return {tag: sorted(points.items()) for tag, points in result.items()}


def collect(root: Path):
    tags = tuple(METRICS)
    baseline = {tag: {} for tag in tags}
    for run_name in BASELINE_RUNS:
        values = read_run(root / run_name, tags)
        for tag in tags:
            baseline[tag].update(values[tag])
    adaptive = read_run(root / PAYLOAD_RUN, tags)
    # The old run is a true warm-start chain: 1,000 -> 5,000 -> 20,000.
    return {
        "Original baseline (64 env; continued to 20k)": {
            tag: sorted(values.items()) for tag, values in baseline.items()
        },
        "Payload adaptation (3k)": adaptive,
    }


def smooth(points, width=21):
    if len(points) < 3:
        return points
    x = np.asarray([point[0] for point in points], dtype=float)
    y = np.asarray([point[1] for point in points], dtype=float)
    width = min(width, len(y) if len(y) % 2 else len(y) - 1)
    if width < 3:
        return points
    kernel = np.ones(width, dtype=float) / width
    smoothed = np.convolve(np.pad(y, (width // 2, width // 2), mode="edge"), kernel, mode="valid")
    return list(zip(x, smoothed, strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-root", type=Path, default=Path("logs/supermimic/go2_supermimic"))
    parser.add_argument("--output-dir", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    series = collect(args.log_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(3, 2, figsize=(15, 13), constrained_layout=True)
    colors = {"Original baseline (64 env; continued to 20k)": "#2563eb",
              "Payload adaptation (3k)": "#ea580c"}
    for axis, (tag, (title, ylabel)) in zip(axes.flat, METRICS.items(), strict=True):
        plotted = 0
        for run_name, run_data in series.items():
            points = run_data[tag]
            if not points:
                continue
            x, y = np.asarray(points, dtype=float).T
            color = colors[run_name]
            axis.plot(x, y, color=color, alpha=0.14, linewidth=0.7)
            smooth_points = smooth(points)
            sx, sy = np.asarray(smooth_points, dtype=float).T
            axis.plot(sx, sy, color=color, linewidth=2.0, label=run_name)
            plotted += 1
        axis.set_title(title)
        axis.set_xlabel("Training iteration")
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.25)
        if plotted:
            axis.legend(fontsize=8, loc="best")
        if tag == "embodiment/mass_rmse_kg":
            axis.text(0.02, 0.96, "Only the payload-adaptive run has a mass estimator.",
                      transform=axis.transAxes, va="top", fontsize=9, color="#555555")

    fig.suptitle("Go2 SuperMimic training curves", fontsize=17)
    fig.text(0.5, -0.008,
             "Baseline is a 64-env 1k → 5k → 20k warm-start chain; adaptive run uses 1024 envs for 3k iterations. "
             "Budgets and env counts differ, so compare trends qualitatively. "
             "Faint lines show logged values; solid lines use a 21-point moving average.",
             ha="center", fontsize=9)
    png = args.output_dir / "go2_supermimic_training_curves.png"
    pdf = args.output_dir / "go2_supermimic_training_curves.pdf"
    fig.savefig(png, dpi=180, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)

    csv_path = args.output_dir / "go2_supermimic_training_curves.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("run", "metric", "iteration", "value"))
        for run_name, run_data in series.items():
            for tag, points in run_data.items():
                writer.writerows((run_name, tag, step, value) for step, value in points)
    print(f"Saved {png}")
    print(f"Saved {pdf}")
    print(f"Saved {csv_path}")
    for run_name, run_data in series.items():
        print(f"{run_name}: " + ", ".join(
            f"{tag}={len(run_data[tag])} points" for tag in METRICS
        ))


if __name__ == "__main__":
    main()
