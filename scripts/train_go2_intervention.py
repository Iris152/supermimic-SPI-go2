# Copyright (c) 2026-2027 zh
"""
内容：
    从已配对的平地仿真分叉训练只读本体历史的干预预测学生。

用法：
    uv run --no-sync python scripts/train_go2_intervention.py --data-directory logs/pace_round1/data
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from agents.supermimic.intervention import InterventionModel, train_intervention_step
from src.tasks.locomotion.go2_supermimic.rl.pace_round1 import _task_cost


def _read_datasets(directory: Path, device):
    training, validation = [], []
    generator = torch.Generator().manual_seed(31)
    for path in sorted(directory.glob("*.pt")):
        dataset = torch.load(path, map_location="cpu", weights_only=False)
        groups = dataset["groups"]
        if not torch.count_nonzero(dataset["support_corrections"]):
            raise ValueError(f"Dataset {path} has no nonzero excitation in its support windows")
        order = torch.randperm(groups, generator=generator)
        split = max(1, int(0.8 * groups))
        for indices, destination in ((order[:split], training), (order[split:], validation)):
            if indices.numel() == 0:
                continue
            history = dataset["histories"][indices]
            commands = dataset["commands"][indices, None].expand(-1, dataset["horizon_steps"], -1).contiguous()
            corrections = dataset["corrections"][indices]
            targets = dataset["targets"][indices]
            support = tuple(dataset[name][indices] for name in (
                "support_history", "support_commands", "support_corrections", "support_targets"))
            effort_limits = dataset["effort_limit_nm"][None].expand(indices.numel(), -1)
            destination.append((history, commands, corrections, targets, *support, effort_limits))
    joined = tuple(torch.cat([rows[column] for rows in training]).to(device)
                   for column in range(9))
    held_out = tuple(torch.cat([rows[column] for rows in validation]).to(device)
                     for column in range(9))
    return joined, held_out


def _support(rows):
    return rows[4:8], rows[:4]


@torch.no_grad()
def _calibrate_pair_error(model, rows):
    """用独立母状态的物理分叉标定选择后配对收益误差余量。"""
    support, query = _support(rows)
    parameters, _ = model.fit_local(*support, prior_precision=1.0)
    history, commands, corrections, targets = query
    batch, branches, horizon = corrections.shape[:3]
    expanded_history = history[:, None].expand(-1, branches, -1, -1).flatten(0, 1)
    expanded_commands = commands[:, None].expand(-1, branches, -1, -1).flatten(0, 1)
    branch_parameters = parameters[:, None].expand(-1, branches, -1).flatten(0, 1)
    model_outputs = model.predict(
        expanded_history, expanded_commands, corrections.flatten(0, 1), branch_parameters,
    ).reshape(batch, branches, horizon, 17)
    command_targets = commands[:, None, :, :].expand(-1, branches, -1, -1)
    effort_limits = rows[8][:, None, None, :]
    predicted_cost = _task_cost(model_outputs, command_targets, corrections, effort_limits)
    target_cost = _task_cost(targets, command_targets, corrections, effort_limits)
    predicted_gain = predicted_cost[:, :1] - predicted_cost[:, 1:]
    target_gain = target_cost[:, :1] - target_cost[:, 1:]
    # 先在每个独立母状态内取候选最大过度乐观量，再跨母状态取分位数。
    optimistic_error = (predicted_gain - target_gain).clamp_min(0).amax(dim=-1)
    return float(optimistic_error.quantile(0.95))


def _validation_loss(model, rows):
    support, query = _support(rows)
    parameters, _ = model.fit_local(*support, prior_precision=1.0)
    return model.paired_loss(*query, parameters).total


def train_student(data_directory: str | Path, output: str | Path, *, device="cuda:0", steps=2000,
                  batch_size=16, seed=31) -> dict:
    """训练局部支持集可微拟合的8维偏差/动作响应基。"""
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    training_rows, validation_rows = _read_datasets(Path(data_directory), device)
    model = InterventionModel(hidden_dim=128).to(device)
    model.update_statistics(training_rows[0], training_rows[1], training_rows[3])
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-5)
    support_rows = _support(training_rows)[0]
    metrics = []
    sample_count = training_rows[0].shape[0]
    for step in range(steps):
        indices = torch.randint(sample_count, (batch_size,), device=device)
        support = tuple(value[indices] for value in support_rows)
        query = tuple(value[indices] for value in training_rows[:4])
        values = train_intervention_step(model, optimizer, support, query, prior_precision=1.0, beta=1.0)
        if step % 100 == 0 or step + 1 == steps:
            model.eval()
            with torch.no_grad():
                validation_loss = _validation_loss(model, validation_rows)
            metrics.append({
                "step": step + 1,
                "train_loss": float(values["loss"]),
                "train_absolute_loss": float(values["absolute_loss"]),
                "train_paired_loss": float(values["paired_loss"]),
                "validation_loss": float(validation_loss),
                "gain_variance": float(values["gain_variance"]),
            })
            model.train()
    model.eval()
    pair_error = _calibrate_pair_error(model, validation_rows)
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model": {name: value.detach().cpu() for name, value in model.state_dict().items()},
        "history_length": model.history_length,
        "history_frame_dim": model.observation_dim,
        "horizon_steps": training_rows[1].shape[1],
        "rank": model.rank,
        "training_groups": sample_count,
        "validation_groups": validation_rows[0].shape[0],
        "steps": steps,
        "seed": seed,
        "pair_error_groupmax_95": pair_error,
        "uncertainty_radius": 1.96,
        "uncertainty_score_is_heuristic": True,
        "metrics": metrics,
    }
    torch.save(checkpoint, destination)
    summary = {key: value for key, value in checkpoint.items() if key != "model"}
    destination.with_suffix(".json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Train the Go2 paired-intervention model")
    parser.add_argument("--data-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("logs/pace_round1/intervention_student.pt"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=31)
    args = parser.parse_args()
    summary = train_student(args.data_directory, args.output, device=args.device, steps=args.steps,
                            batch_size=args.batch_size, seed=args.seed)
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
