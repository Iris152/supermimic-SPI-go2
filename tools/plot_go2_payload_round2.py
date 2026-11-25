# Copyright (c) 2026-2027 zh
"""
内容：
    读取第二轮锁定结果，生成质量估计、速度对照和想象梯度验证图。

用法：
    uv run --no-sync python tools/plot_go2_payload_round2.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "logs/round2/go2_payload_20261125"
FIGURES = RESULTS / "figures"
SEEDS = (70, 71, 72, 73)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _mean_and_spread(series: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    stacked = np.concatenate([item.reshape(-1, item.shape[-1]) for item in series], axis=0)
    return np.nanmean(stacked, axis=0), np.nanstd(stacked, axis=0)


def plot_mass_replay() -> None:
    """同一盲测载体闭环中的四步发布质量估计。"""
    methods = (("gru", "GRU", "#344c5a"), ("old", "Round 1 WM", "#c27435"),
               ("new", "Round 2 WM", "#337b78"))
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True, layout="constrained")
    for ax, scenario, title, shock_mass in (
        (axes[0], "blind_step_0_to_5kg", "Blind load 0 → 5 kg", 0.0),
        (axes[1], "blind_step_5_to_0kg", "Blind unload 5 → 0 kg", 5.0),
    ):
        event_step = 163
        ax.axvline(event_step * 0.02, color="#777777", linewidth=1.0, linestyle="--")
        ax.axhline(shock_mass, color="#777777", linewidth=0.8, linestyle=":")
        for label, display, color in methods:
            windows = []
            for seed in SEEDS:
                if label == "new":
                    path = RESULTS / "blind/closed" / scenario / "new" / f"model_31_seed_{seed}.pt"
                else:
                    path = RESULTS / "blind/closed" / scenario / label / f"seed_{seed}.pt"
                run = torch.load(path, map_location="cpu", weights_only=True)
                windows.append(run["steps"]["mean_kg"].T.numpy())
            stacked = np.concatenate(windows, axis=0)
            estimate = np.nanmean(stacked, axis=0)
            spread = np.nanstd(stacked, axis=0)
            time_s = np.arange(len(estimate)) * 0.02
            ax.plot(time_s, estimate, label=display, color=color, linewidth=1.6)
            ax.fill_between(time_s, estimate - spread, estimate + spread, color=color, alpha=0.10, linewidth=0)
        ax.set_title(title)
        ax.set_xlabel("Time (s)")
        ax.set_xlim(0, 8)
        ax.set_ylim(-0.2, 6.2)
        ax.set_xticks(np.arange(0, 8.1, 1))
        ax.grid(axis="both", color="#e5e8eb", linewidth=0.7)
    axes[0].set_ylabel("Estimated added base mass (kg)")
    axes[1].legend(loc="center right", frameon=False, fontsize=8)
    figure.suptitle("Causal estimator in held-out closed-loop episodes")
    figure.savefig(FIGURES / "mass_estimate_blind_replay.png", dpi=220)
    figure.savefig(FIGURES / "mass_estimate_blind_replay.pdf")
    plt.close(figure)


def _hierarchical_ci(rows: list[dict], seed: int = 20261126, draws: int = 5000) -> tuple[float, float, float]:
    groups: dict[object, list[float]] = {}
    for row in rows:
        cluster = row.get("model_seed")
        if not cluster:
            cluster = row.get("seed")
        groups.setdefault(cluster, []).append(float(row["speed_rmse_xy_all"]))
    blocks = list(groups.values())
    width, count = max(map(len, blocks)), len(blocks)
    matrix = np.full((count, width), np.nan)
    lengths = np.asarray([len(block) for block in blocks])
    for index, block in enumerate(blocks):
        matrix[index, :len(block)] = block
    generator = np.random.default_rng(seed)
    chosen = generator.integers(0, count, size=(draws, count))
    take = (generator.random((draws, count, width)) * lengths[chosen][:, :, None]).astype(int)
    sampled = np.nanmean(matrix[chosen[:, :, None], take], axis=(1, 2))
    values = np.asarray([value for block in blocks for value in block])
    return float(values.mean()), float(np.quantile(sampled, .025)), float(np.quantile(sampled, .975))


def plot_speed_comparison() -> None:
    """逐环境保留的盲测平面速度误差与分层不确定区间。"""
    with (RESULTS / "episode_metrics.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    scenarios = ("blind_step_0_to_5kg", "blind_step_5_to_0kg",
                 "blind_mid_load_turn", "blind_mid_unload_turn")
    choices = (
        ("original", "Native teacher", "#253c4e"),
        ("fixed", "Payload fixed 0", "#748894"),
        ("gru", "Payload GRU", "#bf8a4d"),
        ("old", "Round 1 WM", "#bd594c"),
        ("new", "Round 2 WM", "#337b78"),
        ("residual_B_fixed", "Residual B, fixed", "#97aaad"),
        ("residual_B_online", "Residual B, online", "#9378a7"),
        ("residual_B_oracle", "Residual B, oracle", "#4d709f"),
    )
    figure, axes = plt.subplots(2, 2, figsize=(12, 7.4), sharex=True, layout="constrained")
    for ax, scenario in zip(axes.flat, scenarios, strict=True):
        subset = [row for row in rows if row["experiment"] == "locked_blind_closed_loop"
                  and row["scenario"] == scenario]
        locations, values, labels, errors, colors = [], [], [], [], []
        for label, display, color in choices:
            match = [row for row in subset if row["label"] == label]
            if not match:
                continue
            mean, low, high = _hierarchical_ci(match, seed=20261126 + len(values))
            locations.append(len(values))
            values.append(mean)
            labels.append(display)
            errors.append((mean - low, high - mean))
            colors.append(color)
        ax.barh(locations, values, color=colors, height=.66, alpha=.92)
        for y, value, (left, right) in zip(locations, values, errors, strict=True):
            ax.errorbar(value, y, xerr=[[left], [right]], color="#182b33", linewidth=1.0, capsize=2)
        ax.set_yticks(locations, labels)
        ax.invert_yaxis()
        ax.set_title(scenario.replace("blind_", "").replace("_", " "))
        ax.grid(axis="x", color="#e5e8eb", linewidth=.7)
    for ax in axes[-1]:
        ax.set_xlabel("Planar velocity RMSE (m/s)")
    axes[0, 0].set_ylabel("Controller / mass input")
    axes[1, 0].set_ylabel("Controller / mass input")
    figure.suptitle("Held-out closed-loop speed tracking (95% hierarchical intervals)")
    figure.savefig(FIGURES / "blind_closed_loop_speed.png", dpi=220)
    figure.savefig(FIGURES / "blind_closed_loop_speed.pdf")
    plt.close(figure)


def plot_model_quality() -> None:
    """锁定盲测的质量网格、聚合与方向泛化检查。"""
    results = load_json(RESULTS / "world_model/world_model_blind.json")
    names = ("legacy", "s31", "s43", "s59")
    labels = ("Round 1 WM", "Round 2 s31", "Round 2 s43", "Round 2 s59")
    colors = ("#bd594c", "#337b78", "#548a6d", "#9774a3")
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.9), layout="constrained")
    metrics = (("grid_mae_kg", "Per-window mass-grid MAE (kg)"),
               ("aggregate_mae_kg", "Six-window mass-grid MAE (kg)"),
               ("direction_cosine", "JVP vs. simulation difference cosine"))
    for ax, (metric, title) in zip(axes, metrics, strict=True):
        values = [results[name][metric] for name in names]
        ax.bar(labels, values, color=colors, width=.68)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=25, labelsize=8)
        ax.grid(axis="y", color="#e5e8eb", linewidth=.7)
    axes[2].axhline(results["s31"]["shuffled_cosine"], color="#303a40", linestyle="--",
                    label="s31 shuffled null")
    axes[2].legend(frameon=False, fontsize=8)
    figure.suptitle("Locked walk-state mass-response test")
    figure.savefig(FIGURES / "blind_world_model_quality.png", dpi=220)
    figure.savefig(FIGURES / "blind_world_model_quality.pdf")
    plt.close(figure)


def plot_gradient_gate() -> None:
    """真实扰动下短时控制梯度方向一致性。"""
    results = load_json(RESULTS / "control_model/control_gradient_summary.json")
    names = ("legacy", "s31", "s43", "s59")
    labels = ("Round 1 WM", "Round 2 s31", "Round 2 s43", "Round 2 s59")
    colors = ("#bd594c", "#337b78", "#548a6d", "#9774a3")
    horizons = (1, 2, 4, 8, 32)
    figure, axes = plt.subplots(1, 2, figsize=(9.4, 3.9), sharey=True, layout="constrained")
    for ax, horizon, title in zip(axes, (4, 32), ("Four-step imagination", "Thirty-two-step imagination"),
                                 strict=True):
        x = np.arange(len(names))
        for index, (name, label, color) in enumerate(zip(names, labels, colors, strict=True)):
            row = results[name][str(horizon)]
            low, high = row["reward_direction_ci95"]
            value = row["reward_direction_agreement"]
            ax.errorbar(index, value, yerr=[[value-low], [high-value]], color=color,
                        marker="o", capsize=3, linewidth=1.5, label=label)
        ax.axhline(.5, color="#40494e", linestyle="--", linewidth=1.0)
        ax.set_xticks(x, labels, rotation=25, ha="right", fontsize=8)
        ax.set_title(title)
        ax.set_ylim(.25, .82)
        ax.grid(axis="y", color="#e5e8eb", linewidth=.7)
    axes[0].set_ylabel("Reward direction agreement with MuJoCo")
    figure.suptitle("Action-gradient reliability on 96 matched perturbation probes")
    figure.savefig(FIGURES / "control_gradient_gate.png", dpi=220)
    figure.savefig(FIGURES / "control_gradient_gate.pdf")
    plt.close(figure)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    plot_mass_replay()
    plot_speed_comparison()
    plot_model_quality()
    plot_gradient_gate()


if __name__ == "__main__":
    main()
