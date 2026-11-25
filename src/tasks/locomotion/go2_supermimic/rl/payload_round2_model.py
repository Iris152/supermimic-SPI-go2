# Copyright (c) 2026-2027 zh
"""内容：训练配对质量响应世界模型，校验质量导数并标定观测误差。"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import time

import torch
from torch import Tensor
import torch.nn.functional as F

from .online_payload import ObservationWorldModel


MODEL_CONFIG = {"history_length": 20, "hidden_dim": 128, "max_mass_kg": 6.0, "physical_delta_dim": 80}
VARIANTS = ("reset32", "walking256", "walking1024", "without_pair")
PARTS = ("train", "development", "calibration", "blind")
PAIR_WEIGHT = 0.1
RESPONSE_SCALE_PER_KG = 0.03


def group_partition(groups: Tensor, seed: int) -> dict[str, list[int]]:
    """按母回合划分，保证每段至少有一组且不会跨区。"""
    ids = groups.unique(sorted=True).cpu()
    if len(ids) < 8:
        raise ValueError("At least eight independent rollout groups are required")
    order = ids[torch.randperm(len(ids), generator=torch.Generator().manual_seed(seed))]
    n_train, n_dev, n_calib = int(len(ids) * 0.6), max(1, int(len(ids) * 0.15)), max(1, int(len(ids) * 0.15))
    chunks = order.split((n_train, n_dev, n_calib, len(ids) - n_train - n_dev - n_calib))
    return dict(zip(PARTS, [chunk.tolist() for chunk in chunks], strict=True))


def group_indices(data: dict[str, Tensor], groups: list[int]) -> Tensor:
    return torch.isin(data["group"], data["group"].new_tensor(groups)).nonzero().flatten()


def load_world(path: Path, device: str | torch.device) -> ObservationWorldModel:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = ObservationWorldModel(**payload["model_config"]).to(device)
    model.load_state_dict(payload["model"], strict=True)
    model.action_coordinates = payload.get("action_coordinates", "physical")
    return model.eval().requires_grad_(False)


def _model_inputs(data: dict[str, Tensor], model: ObservationWorldModel) -> tuple[Tensor, Tensor]:
    history, actions = data["history"], data["actions"]
    if getattr(model, "action_coordinates", "encoder") == "physical":
        bias = data["encoder_bias"][:, None, :]
        history = torch.cat((history[..., :30], history[..., 30:] - bias), dim=-1)
        actions = actions - bias
    return history, actions


def convert_reset_pairs(data: dict[str, Tensor], nominal_target: Tensor) -> dict[str, Tensor]:
    """首轮配对从零动作开始，可从首帧目标还原固定 encoder bias。"""
    history = data["history_low"]
    bias = nominal_target - history[:, -1, 30:]
    return {
        "history": torch.cat((history[..., :30], history[..., 30:] + bias[:, None]), dim=-1),
        "actions": data["actions"] + bias[:, None],
        "mass_low": torch.zeros_like(bias[:, 0]), "mass_high": torch.full_like(bias[:, 0], 5.0),
        "targets_low": data["targets_low"], "targets_high": data["targets_high"],
    }


def _take(data: dict[str, Tensor], indices: Tensor, device: torch.device) -> dict[str, Tensor]:
    return {key: value[indices].to(device) for key, value in data.items() if value.ndim and len(value) == len(data["group"])}


def _pair_predict(model: ObservationWorldModel, pairs: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
    history, actions = _model_inputs(pairs, model)
    low, high = model.predict_window(
        torch.cat((history, history)), torch.cat((actions, actions)),
        torch.cat((pairs["mass_low"], pairs["mass_high"])),
    ).chunk(2)
    return low, high


@torch.no_grad()
def quality(model: ObservationWorldModel, regular: dict[str, Tensor], pairs: dict[str, Tensor],
            sensor_scale: Tensor, physical_scale: Tensor) -> dict[str, float]:
    obs, struct, _ = model(*_model_inputs(regular, model), regular["mass"])
    low, high = _pair_predict(model, pairs)
    measured = (pairs["targets_high"] - pairs["targets_low"]) / sensor_scale
    predicted = (high - low) / sensor_scale
    return {
        "observation_rmse": ((obs - regular["targets"]) / sensor_scale).square().mean().sqrt().item(),
        "structure_rmse": ((struct - regular["physical_targets"]) / physical_scale).square().mean().sqrt().item(),
        "pair_rmse": (predicted - measured).square().mean().sqrt().item(),
        "zero_response_rmse": measured.square().mean().sqrt().item(),
    }


@torch.no_grad()
def mass_grid_cost(model: ObservationWorldModel, data: dict[str, Tensor], scale: Tensor) -> tuple[Tensor, Tensor]:
    """固定历史和动作，用等间隔质量候选计算白化残差均方。"""
    grid = torch.arange(25, dtype=data["history"].dtype, device=data["history"].device) * 0.25
    history, actions = _model_inputs(data, model)
    costs = []
    for h, u, y in zip(history.split(128), actions.split(128), data["targets"].split(128), strict=True):
        predicted = model.predict_window(
            h.repeat_interleave(len(grid), 0), u.repeat_interleave(len(grid), 0), grid.repeat(len(h)),
        ).reshape(len(h), len(grid), *y.shape[1:])
        costs.append(((y[:, None] - predicted) / scale).square().mean(dim=(2, 3)))
    return grid, torch.cat(costs)


@torch.no_grad()
def grid_metrics(model: ObservationWorldModel, data: dict[str, Tensor], scale: Tensor,
                 *, flat_threshold: float = 0.01) -> tuple[dict[str, float], dict[str, Tensor]]:
    grid, cost = mass_grid_cost(model, data, scale)
    minima = grid[cost.argmin(dim=1)]
    relative_range = (cost.max(dim=1).values - cost.min(dim=1).values) / cost.min(dim=1).values.clamp_min(1e-8)
    groups = torch.stack((data["group"], (data["mass"] * 1000).round().long()), dim=1)
    _, inverse, counts = groups.unique(dim=0, return_inverse=True, return_counts=True)
    cost_mean = torch.zeros((len(counts), len(grid)), device=cost.device).index_add_(0, inverse, cost)
    truths = torch.zeros(len(counts), device=cost.device).index_add_(0, inverse, data["mass"]) / counts
    matched = counts >= 2
    means = grid[cost_mean.argmin(dim=1)]
    return {
        "grid_mae_kg": (minima - data["mass"]).abs().mean().item(),
        "flat_fraction": (relative_range < flat_threshold).float().mean().item(),
        "boundary_fraction": ((minima == 0) | (minima == 6)).float().mean().item(),
        "aggregate_mae_kg": (means[matched] - truths[matched]).abs().mean().item(),
        "aggregate_count": int(matched.sum()),
    }, {"grid_kg": grid, "cost": cost, "minima_kg": minima, "flatness": relative_range,
        "truth_kg": data["mass"], "aggregate_mass_kg": means, "aggregate_truth_kg": truths,
        "aggregate_count": counts}


@torch.no_grad()
def response_metrics(model: ObservationWorldModel, pairs: dict[str, Tensor], scale: Tensor,
                     *, finite_steps: tuple[float, ...] = (0.001, 0.01, 0.05, 0.25, 0.5)
                     ) -> tuple[dict[str, float], dict[str, Tensor]]:
    history, actions = _model_inputs(pairs, model)
    midpoint = 0.5 * (pairs["mass_low"] + pairs["mass_high"])
    span = pairs["mass_high"] - pairs["mass_low"]

    def predict(mass: Tensor) -> Tensor:
        return model.predict_window(history, actions, mass)

    _, grad = torch.func.jvp(predict, (midpoint,), (torch.ones_like(midpoint),))
    true_dy = (pairs["targets_high"] - pairs["targets_low"]) / scale
    noise = ((pairs["targets_repeat"] - pairs["targets_low"]) / scale).flatten(1).square().mean(1).sqrt()
    measured = (true_dy / span[:, None, None]).flatten(1)
    grad = (grad / scale).flatten(1)
    local = span <= 1.01
    informative = true_dy.flatten(1).square().mean(1).sqrt() > torch.maximum(noise * 3, noise.new_tensor(1e-3))
    test = local & informative
    direction = F.cosine_similarity(grad, measured)
    shuffled = torch.randperm(len(grad), generator=torch.Generator().manual_seed(7251)).to(grad.device)
    null = F.cosine_similarity(grad, measured[shuffled])
    amplitude = grad.norm(dim=1) / measured.norm(dim=1).clamp_min(1e-8)
    metrics = {
        "direction_cosine": direction[test].mean().item(),
        "shuffled_cosine": null[test].mean().item(),
        "amplitude_median": amplitude[test].median().item(),
        "informative_local_count": int(test.sum()),
        "local_count": int(local.sum()),
        "weak_fraction": (~informative).float().mean().item(),
        "repeat_noise_rmse": noise.square().mean().sqrt().item(),
    }
    for step in finite_steps:
        delta = ((predict(midpoint + step) - predict(midpoint - step)) / (2 * step) / scale).flatten(1)
        metrics[f"fd_{step:g}_relative_rms"] = ((delta - grad).norm() / grad.norm().clamp_min(1e-8)).item()
    return metrics, {"direction_cosine": direction, "shuffled_cosine": null,
                     "amplitude_ratio": amplitude, "informative": informative, "local": local,
                     "measured_norm": measured.norm(dim=1), "jvp_norm": grad.norm(dim=1), "repeat_noise": noise,
                     "mass_span": span}


def _save_model(model, path, *, update, seed, variant, metrics):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pt.tmp")
    torch.save({"format": "go2_online_payload_world_model_v2", "model_config": MODEL_CONFIG,
                "action_coordinates": "encoder", "model": model.state_dict(),
                "seed": seed, "variant": variant, "update": update, "metrics": metrics}, temporary)
    temporary.replace(path)


def _cohort(data, pairs1024, pairs256, old_pairs, partition, settings, output, device):
    """每个模型使用相同普通窗口和更新数，按种子共享初始化及采样索引。"""
    train = _take(data, group_indices(data, partition["train"]), device)
    dev = _take(data, group_indices(data, partition["development"])[::4], device)
    dev_pairs = _take(pairs1024, group_indices(pairs1024, partition["development"]), device)
    sources = {
        "reset32": {key: value.to(device) for key, value in old_pairs.items()},
        "walking256": _take(pairs256, group_indices(pairs256, partition["train"]), device),
        "walking1024": _take(pairs1024, group_indices(pairs1024, partition["train"]), device),
    }
    archive = {}
    for seed in settings["training_seeds"]:
        torch.manual_seed(seed)
        reference = ObservationWorldModel(**MODEL_CONFIG).to(device)
        reference.set_statistics(train["history"], train["actions"], train["targets"], train["physical_targets"])
        for name in VARIANTS:
            model = ObservationWorldModel(**MODEL_CONFIG).to(device)
            model.load_state_dict(reference.state_dict(), strict=True)
            optim = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
            archive[seed, name] = (model, optim)

    scale = reference.sensor_scale
    physical_scale = reference.physical_scale
    generators = {seed: torch.Generator(device="cpu").manual_seed(seed + 23) for seed in settings["training_seeds"]}
    pair_generators = {seed: torch.Generator(device="cpu").manual_seed(seed + 41) for seed in settings["training_seeds"]}
    best_paths = {}
    best_scores = {}
    size = settings["batch_size"]
    update = 0
    started = time.monotonic()
    validation_s = 0.0
    metric_files = ("update", "seed", "variant", "observation_rmse", "structure_rmse", "pair_rmse",
                    "zero_response_rmse", "grid_mae_kg", "aggregate_mae_kg", "direction_cosine",
                    "shuffled_cosine", "informative_local_count", "training_s")
    with (output / "world_model_metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=metric_files, extrasaction="ignore")
        writer.writeheader()
        while update < settings["updates"] or time.monotonic() - started - validation_s < settings["minimum_training_seconds"]:
            update += 1
            for seed, generator in generators.items():
                indices = torch.randint(len(train["mass"]), (size,), generator=generator).to(device)
                h, u, y, z, m = (train[k][indices] for k in ("history", "actions", "targets", "physical_targets", "mass"))
                uniform = torch.rand(size, generator=pair_generators[seed]).to(device)
                for name in VARIANTS:
                    model, optim = archive[seed, name]
                    pred, structure, _ = model(h, u, m)
                    loss = F.smooth_l1_loss((pred - y) / scale, torch.zeros_like(y))
                    loss = loss + 0.5 * F.smooth_l1_loss((structure - z) / physical_scale, torch.zeros_like(z))
                    if name != "without_pair":
                        source = sources[name]
                        selection = (uniform * len(source["mass_low"])).long()
                        selected = {key: value[selection] for key, value in source.items()}
                        low, high = _pair_predict(model, selected)
                        span = (selected["mass_high"] - selected["mass_low"])[:, None, None]
                        residual = high - low - (selected["targets_high"] - selected["targets_low"])
                        residual = residual / (scale * span * RESPONSE_SCALE_PER_KG)
                        loss = loss + PAIR_WEIGHT * F.smooth_l1_loss(residual, torch.zeros_like(residual))
                    optim.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optim.step()
            elapsed = time.monotonic() - started - validation_s
            final = update >= settings["updates"] and elapsed >= settings["minimum_training_seconds"]
            if update % settings["validate_every"] and not final:
                continue

            validation_started = time.monotonic()
            for (seed, name), (model, _) in archive.items():
                row = quality(model, dev, dev_pairs, scale, physical_scale)
                sweep, _ = grid_metrics(model, dev, scale)
                response, _ = response_metrics(model, dev_pairs, scale, finite_steps=())
                row.update(sweep, **response, update=update, seed=seed, variant=name, training_s=elapsed)
                writer.writerow(row)
                direction_gain = row["direction_cosine"] - row["shuffled_cosine"]
                # 先满足观测预测和可测方向，再按网格误差比较。
                key = (row["observation_rmse"] > 1.05 * settings["legacy_observation_rmse"],
                       not direction_gain > 0.0, row["grid_mae_kg"], row["observation_rmse"])
                target = output / f"s{seed}" / name
                _save_model(model, target / f"update_{update:06d}.pt", update=update, seed=seed,
                            variant=name, metrics=row)
                if (seed, name) not in best_scores or key < best_scores[seed, name]:
                    best_scores[seed, name] = key
                    path = target / "world_model_best.pt"
                    _save_model(model, path, update=update, seed=seed, variant=name, metrics=row)
                    best_paths[seed, name] = path
            file.flush()
            validation_s += time.monotonic() - validation_started
    return best_paths, update, elapsed, validation_s


def fit_world_cohort(data, pairs1024, pairs256, old_pairs, legacy_path, partition, settings, output, device):
    """训练队列公用普通数据和时长预算，开发选模后再使用标定分区。"""
    device = torch.device(device)
    output.mkdir(parents=True, exist_ok=False)
    settings = settings.copy()
    dev = _take(data, group_indices(data, partition["development"])[::4], device)
    dev_pairs = _take(pairs1024, group_indices(pairs1024, partition["development"]), device)
    train = group_indices(data, partition["train"])
    normalization = ObservationWorldModel(**MODEL_CONFIG).to(device)
    normalization.set_statistics(data["history"][train], data["actions"][train], data["targets"][train],
                                 data["physical_targets"][train])
    scale, physical_scale = normalization.sensor_scale, normalization.physical_scale
    legacy = load_world(legacy_path, device)
    baseline = quality(legacy, dev, dev_pairs, scale, physical_scale)
    baseline.update(grid_metrics(legacy, dev, scale)[0], **response_metrics(legacy, dev_pairs, scale)[0])
    settings["legacy_observation_rmse"] = baseline["observation_rmse"]
    (output / "training_config.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(f"Training {len(settings['training_seeds']) * len(VARIANTS)} world models", flush=True)
    paths, update, elapsed, validation_s = _cohort(data, pairs1024, pairs256, old_pairs, partition, settings, output, device)
    calibration = _take(data, group_indices(data, partition["calibration"]), device)
    ranked = {}
    for (seed, variant), path in paths.items():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        row = saved["metrics"]
        passed = (row["observation_rmse"] <= 1.05 * baseline["observation_rmse"]
                  and row["structure_rmse"] <= 1.05 * baseline["structure_rmse"]
                  and row["direction_cosine"] > row["shuffled_cosine"]
                  and row["grid_mae_kg"] < baseline["grid_mae_kg"])
        ranked.setdefault(seed, []).append({"path": str(path.resolve()), "passed_development": passed, **row})
    selected = {}
    for seed, models in ranked.items():
        winner = min(models, key=lambda row: (not row["passed_development"], row["grid_mae_kg"], row["observation_rmse"]))
        source = Path(winner["path"])
        model = load_world(source, device)
        with torch.no_grad():
            residual = calibration["targets"] - model.predict_window(*_model_inputs(calibration, model), calibration["mass"])
            model.residual_scale.copy_(residual.square().mean(dim=0).sqrt().clamp_min(0.03))
        calibrated_path = output / f"s{seed}" / "world_model_selected.pt"
        _save_model(model, calibrated_path, update=winner["update"], seed=seed, variant=winner["variant"], metrics=winner)
        selected[seed] = {**winner, "path": str(calibrated_path.resolve())}
    summary = {"updates_per_model": update, "training_s": elapsed, "validation_s": validation_s,
               "normalization": {"sensor_scale": scale.tolist(), "physical_scale": physical_scale.tolist()},
               "supervision": {name: {part: int(group_indices(dataset, partition[part]).numel()) for part in PARTS}
                               for name, dataset in (("ordinary", data), ("walking256", pairs256), ("walking1024", pairs1024))},
               "reset_pairs": len(old_pairs["mass_low"]), "legacy_development": baseline,
               "candidates": ranked, "selected": selected}
    (output / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Completed {update} updates per world model in {elapsed:.1f} training seconds", flush=True)
    return summary


def check_locked_models(data, pairs, legacy_path, output, partition, device):
    """只在锁定模型后访问盲测快照。"""
    summary = json.loads((output / "training_summary.json").read_text())
    regular = _take(data, group_indices(data, partition["blind"]), torch.device(device))
    paired = _take(pairs, group_indices(pairs, partition["blind"]), torch.device(device))
    scale = torch.tensor(summary["normalization"]["sensor_scale"], device=device)
    physical_scale = torch.tensor(summary["normalization"]["physical_scale"], device=device)
    paths = {"legacy": legacy_path, **{f"s{seed}": Path(row["path"]) for seed, row in summary["selected"].items()}}
    results = {}
    for name, path in paths.items():
        model = load_world(path, device)
        metrics = quality(model, regular, paired, scale, physical_scale)
        grid, grid_data = grid_metrics(model, regular, scale)
        direction, direction_data = response_metrics(model, paired, scale)
        results[name] = {**metrics, **grid, **direction}
        torch.save({"grid": {k: v.cpu() for k, v in grid_data.items()},
                    "direction": {k: v.cpu() for k, v in direction_data.items()},
                    "pair_metadata": {k: paired[k].cpu() for k in ("group", "phase", "contact", "mode", "event_age")
                                      if k in paired}},
                   output / f"blind_{name}.pt")
    (output / "world_model_blind.json").write_text(json.dumps(results, indent=2) + "\n")
    return results
