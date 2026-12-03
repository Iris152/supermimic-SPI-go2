# Copyright (c) 2026-2027 zh
"""使用真值质量条件 Actor 的行走数据训练并锁定四步观测世界模型。"""

from __future__ import annotations

from copy import deepcopy
import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import subprocess
import time

import torch
from torch import Tensor
import torch.nn.functional as F

from .online_payload import ObservationWorldModel
from .payload_round2_model import (
    MODEL_CONFIG,
    PAIR_WEIGHT,
    RESPONSE_SCALE_PER_KG,
    _model_inputs,
    _pair_predict,
    _save_model,
    group_indices,
    group_partition,
    grid_metrics,
    load_world,
    quality,
    response_metrics,
)


VARIANTS = ("paired_response", "paired_absolute_rank")
REGULAR_KEYS = ("history", "actions", "targets", "physical_targets", "mass", "group", "encoder_bias")
PAIRED_KEYS = ("history", "actions", "targets_low", "targets_high", "targets_repeat",
               "mass_low", "mass_high", "group", "encoder_bias")
METADATA_KEYS = ("scenario", "event_age", "mode", "step")
STEP_FIELDS = ("loss", "observation_loss", "structure_loss", "pair_loss", "fork_absolute_loss", "rank_loss")
ABSOLUTE_WEIGHT = 0.5
RANK_WEIGHT = 0.05
RANK_MARGIN_FRACTION = 0.3
RANK_SIGNAL_FLOOR = 1e-4
MASS_LABEL_TOLERANCE_KG = 1e-5


@dataclass(frozen=True)
class MatchedWorldConfig:
    seed: int = 31
    partition_seed: int = 4131
    batch_size: int = 256
    learning_rate: float = 3e-4
    minimum_updates: int = 2500
    minimum_training_seconds: float = 600.0
    validation_interval: int = 1000
    development_limit: int = 4096

    def __post_init__(self) -> None:
        counts = (self.batch_size, self.minimum_updates, self.validation_interval, self.development_limit)
        if min(counts) < 1 or self.minimum_training_seconds < 0 or self.learning_rate <= 0:
            raise ValueError("Training counts and learning rate must be positive, and duration must be nonnegative")


def _training_fields(data: dict, required: tuple[str, ...]) -> dict[str, Tensor]:
    count = len(data["group"])
    selected = {key: data[key] for key in required}
    selected.update({key: data[key] for key in METADATA_KEYS if key in data})
    if any(len(value) != count for value in selected.values()):
        raise ValueError("Every selected field must have one value per window")
    for key in required:
        if not torch.isfinite(selected[key]).all():
            raise ValueError(f"Nonfinite value in {key}")
    return selected


def _subsets(data: dict[str, Tensor], partition: dict[str, list[int]], device: torch.device,
             *, limit_development: int, seed: int) -> dict[str, dict[str, Tensor]]:
    subsets = {}
    for part, groups in partition.items():
        indices = group_indices(data, groups)
        if len(indices) == 0:
            raise ValueError(f"No windows in {part} split")
        if part == "development" and len(indices) > limit_development:
            order = torch.randperm(len(indices), generator=torch.Generator().manual_seed(seed))
            indices = indices[order[:limit_development]]
        # 标定和盲测只保留 CPU 索引与数据，锁定模型以后再移到训练设备。
        destination = device if part in ("train", "development") else "cpu"
        subsets[part] = {key: values[indices].to(destination) for key, values in data.items()}
    return subsets


def _balanced_indices(masses: Tensor, *, wide_pair: Tensor | None = None) -> tuple[Tensor, ...]:
    """将精确 0 / 5 kg、其他质量区间和大跨度分叉分开采样。"""
    labels = torch.bucketize(masses, masses.new_tensor((1.0, 2.0, 3.0, 4.0, 5.0, 5.5)))
    labels[masses.abs() <= MASS_LABEL_TOLERANCE_KG] = 7
    labels[(masses - 5.0).abs() <= MASS_LABEL_TOLERANCE_KG] = 8
    if wide_pair is not None:
        labels[wide_pair] = 9
    labels = labels.cpu()
    return tuple((labels == value).nonzero().flatten() for value in labels.unique())


def _sample_indices(buckets: tuple[Tensor, ...], size: int, generator: torch.Generator,
                    device: torch.device) -> Tensor:
    counts = torch.bincount(torch.randint(len(buckets), (size,), generator=generator), minlength=len(buckets))
    return torch.cat([
        bucket[torch.randint(len(bucket), (count,), generator=generator)]
        for bucket, count in zip(buckets, counts.tolist(), strict=True)
    ]).to(device)


def _fork_rank_loss(low: Tensor, high: Tensor, measured_low: Tensor, measured_high: Tensor) -> Tensor:
    """对同一实测分叉比较真值质量和另一个已模拟质量的预测残差。"""
    signal = (measured_high - measured_low).square().mean(dim=(1, 2))
    right_low = (low - measured_low).square().mean(dim=(1, 2))
    right_high = (high - measured_high).square().mean(dim=(1, 2))
    wrong_low = (high - measured_low).square().mean(dim=(1, 2))
    wrong_high = (low - measured_high).square().mean(dim=(1, 2))
    margin = RANK_MARGIN_FRACTION * signal
    violations = (margin + right_low - wrong_low).relu() + (margin + right_high - wrong_high).relu()
    return (0.5 * violations / signal.clamp_min(RANK_SIGNAL_FLOOR)).mean()


def _loss_terms(model: ObservationWorldModel, regular: dict[str, Tensor], pairs: dict[str, Tensor],
                *, absolute_rank: bool) -> tuple[Tensor, ...]:
    prediction, physical, _ = model(regular["history"], regular["actions"], regular["mass"])
    sensor_scale = model.sensor_scale
    obs_error = (prediction - regular["targets"]) / sensor_scale
    physical_error = (physical - regular["physical_targets"]) / model.physical_scale
    observation = F.smooth_l1_loss(obs_error, torch.zeros_like(obs_error))
    structure = F.smooth_l1_loss(physical_error, torch.zeros_like(physical_error))
    low, high = _pair_predict(model, pairs)
    low, high = low / sensor_scale, high / sensor_scale
    measured_low, measured_high = pairs["targets_low"] / sensor_scale, pairs["targets_high"] / sensor_scale
    span = (pairs["mass_high"] - pairs["mass_low"])[:, None, None]
    pair_error = ((high - low) - (measured_high - measured_low)) / (span * RESPONSE_SCALE_PER_KG)
    pair = F.smooth_l1_loss(pair_error, torch.zeros_like(pair_error))
    total = observation + 0.5 * structure + PAIR_WEIGHT * pair
    absolute = rank = total.new_zeros(())
    if absolute_rank:
        absolute = 0.5 * (F.smooth_l1_loss(low, measured_low) + F.smooth_l1_loss(high, measured_high))
        rank = _fork_rank_loss(low, high, measured_low, measured_high)
        total = total + ABSOLUTE_WEIGHT * absolute + RANK_WEIGHT * rank
    return total, observation, structure, pair, absolute, rank


@torch.no_grad()
def _score_world(model: ObservationWorldModel, regular: dict[str, Tensor], paired: dict[str, Tensor],
                 sensor_scale: Tensor, physical_scale: Tensor, *, full: bool = False) -> tuple[dict, dict]:
    metrics = quality(model, regular, paired, sensor_scale, physical_scale)
    grid_summary, grid = grid_metrics(model, regular, sensor_scale)
    metrics.update(grid_summary)
    error = (grid["minima_kg"] - regular["mass"]).abs()
    metrics["grid_within_half_kg_fraction"] = (error <= 0.5).float().mean().item()
    if not full:
        return metrics, {}

    direction_summary, direction = response_metrics(model, paired, sensor_scale)
    metrics.update(direction_summary)
    prediction = model.predict_window(*_model_inputs(regular, model), regular["mass"])
    window_mse = ((prediction - regular["targets"]) / sensor_scale).square().mean(dim=(1, 2))
    _, deployment_grid = grid_metrics(model, regular, model.residual_scale)
    deployed_error = (deployment_grid["minima_kg"] - regular["mass"]).abs()
    mass = regular["mass"]
    cohorts = {"all": torch.ones_like(error, dtype=torch.bool), "0kg": mass.abs() <= MASS_LABEL_TOLERANCE_KG,
               "5kg": (mass - 5).abs() <= MASS_LABEL_TOLERANCE_KG}
    if "scenario" in regular and "event_age" in regular:
        for name, scenario in (("post_load", 2), ("post_unload", 3)):
            cohorts[name] = (regular["scenario"] == scenario) & regular["event_age"].ge(0)
            cohorts[f"{name}_first_0p5s"] = cohorts[name] & regular["event_age"].le(25)
    metrics["cohorts"] = {
        name: {
            "count": int(mask.sum()),
            "observation_rmse": window_mse[mask].mean().sqrt().item(),
            "grid_mae_kg": error[mask].mean().item(),
            "grid_within_half_kg_fraction": (error[mask] <= 0.5).float().mean().item(),
            "deployment_grid_mae_kg": deployed_error[mask].mean().item(),
            "deployment_grid_within_half_kg_fraction": (deployed_error[mask] <= 0.5).float().mean().item(),
        }
        for name, mask in cohorts.items() if mask.any()
    }
    tensors = {"grid": grid, "deployment_grid": deployment_grid, "direction": direction,
               "regular_metadata": {key: regular[key] for key in (*METADATA_KEYS, "group") if key in regular},
               "pair_metadata": {key: paired[key] for key in (*METADATA_KEYS, "group") if key in paired}}
    return metrics, {name: {key: value.cpu() for key, value in fields.items()} for name, fields in tensors.items()}


def _write_json(path: Path, data: dict) -> None:
    def finite(value):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, dict):
            return {key: finite(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [finite(item) for item in value]
        return value

    path.write_text(json.dumps(finite(data), indent=2, allow_nan=False) + "\n")


def _selection_key(row: dict) -> tuple[float, ...]:
    return row["grid_mae_kg"], -row["grid_within_half_kg_fraction"], row["observation_rmse"]


def fit_matched_world(dataset_path: Path, legacy_path: Path, output: Path, *, device: str,
                      config: MatchedWorldConfig) -> dict:
    """开发集冻结权重后才单独计算标定尺度和盲测指标。"""
    device = torch.device(device)
    data = torch.load(dataset_path, map_location="cpu", weights_only=True)
    regular = _training_fields(data["regular"], REGULAR_KEYS)
    pairs = _training_fields(data["pairs"], PAIRED_KEYS)
    probe_count = len(data["probes"].get("group", ()))
    del data
    if not (pairs["mass_high"] > pairs["mass_low"]).all():
        raise ValueError("Paired mass branches must be ordered and distinct")
    if any(value.min() < 0 or value.max() > MODEL_CONFIG["max_mass_kg"]
           for value in (regular["mass"], pairs["mass_low"], pairs["mass_high"])):
        raise ValueError("World-model masses must be inside [0, 6] kg")
    if not torch.isin(pairs["group"], regular["group"].unique()).all():
        raise ValueError("Pair groups must refer to known ordinary rollout groups")
    partition = group_partition(regular["group"], config.partition_seed)
    regular_splits = _subsets(regular, partition, device, limit_development=config.development_limit, seed=config.seed)
    pair_splits = _subsets(pairs, partition, device, limit_development=config.development_limit, seed=config.seed + 1)
    del regular, pairs
    train, dev = regular_splits["train"], regular_splits["development"]
    train_pairs, dev_pairs = pair_splits["train"], pair_splits["development"]
    torch.manual_seed(config.seed)
    initial = ObservationWorldModel(**MODEL_CONFIG).to(device)
    initial.action_coordinates = "encoder"
    initial.set_statistics(train["history"], train["actions"], train["targets"], train["physical_targets"])
    scale, physical_scale = initial.sensor_scale, initial.physical_scale
    models = {variant: deepcopy(initial) for variant in VARIANTS}
    optimizers = {name: torch.optim.Adam(model.parameters(), lr=config.learning_rate) for name, model in models.items()}
    ordinary_buckets = _balanced_indices(train["mass"])
    pair_span = train_pairs["mass_high"] - train_pairs["mass_low"]
    pair_buckets = _balanced_indices(0.5 * (train_pairs["mass_low"] + train_pairs["mass_high"]),
                                     wide_pair=pair_span > 1.01)
    generator = torch.Generator().manual_seed(config.seed + 23)

    output.mkdir(parents=True, exist_ok=False)
    _write_json(output / "training_config.json", {
        **asdict(config), "model_config": MODEL_CONFIG, "dataset": str(dataset_path.resolve()),
        "legacy": str(legacy_path.resolve()), "device": str(device), "variants": list(VARIANTS),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "loss_weights": {"observation": 1.0, "structure": 0.5, "pair": PAIR_WEIGHT,
                         "fork_absolute": ABSOLUTE_WEIGHT, "rank": RANK_WEIGHT},
        "rank_margin_fraction": RANK_MARGIN_FRACTION, "rank_signal_floor": RANK_SIGNAL_FLOOR,
        "mass_label_tolerance_kg": MASS_LABEL_TOLERANCE_KG,
        "response_scale_per_kg": RESPONSE_SCALE_PER_KG, "action_coordinates": "encoder",
        "selection_key": ["grid_mae_kg", "negative_grid_within_half_kg_fraction", "observation_rmse"],
    })
    _write_json(output / "group_partition.json", partition)
    legacy = load_world(legacy_path, device)
    legacy_dev, _ = _score_world(legacy, dev, dev_pairs, scale, physical_scale, full=True)
    print(f"Training {len(models)} matched models on {len(train['mass'])} ordinary and "
          f"{len(train_pairs['mass_low'])} paired windows", flush=True)

    best = {}
    updates = 0
    training_seconds = 0.0
    train_columns = ("update", "variant", "training_s", *STEP_FIELDS)
    dev_columns = ("update", "variant", "training_s", "observation_rmse", "structure_rmse",
                   "pair_rmse", "zero_response_rmse", "grid_mae_kg", "grid_within_half_kg_fraction",
                   "flat_fraction", "boundary_fraction", "aggregate_mae_kg", "aggregate_count")
    with ((output / "training_losses.csv").open("w", newline="") as loss_file,
          (output / "world_model_metrics.csv").open("w", newline="") as metric_file):
        loss_writer = csv.DictWriter(loss_file, fieldnames=train_columns)
        metric_writer = csv.DictWriter(metric_file, fieldnames=dev_columns)
        loss_writer.writeheader()
        metric_writer.writeheader()
        for name, model in models.items():
            _save_model(model, output / name / "update_000000.pt", update=0,
                        seed=config.seed, variant=name, metrics={})

        while updates < config.minimum_updates or training_seconds < config.minimum_training_seconds:
            count = config.validation_interval
            averages = {name: torch.zeros(len(STEP_FIELDS), device=device) for name in VARIANTS}
            started = time.monotonic()
            for _ in range(count):
                ordinary_rows = _sample_indices(ordinary_buckets, config.batch_size, generator, device)
                fork_rows = _sample_indices(pair_buckets, config.batch_size, generator, device)
                batch = {key: train[key][ordinary_rows] for key in ("history", "actions", "targets", "physical_targets", "mass")}
                pair_batch = {key: train_pairs[key][fork_rows] for key in
                              ("history", "actions", "targets_low", "targets_high", "mass_low", "mass_high")}
                for name, model in models.items():
                    optimizer = optimizers[name]
                    losses = _loss_terms(model, batch, pair_batch, absolute_rank=name == "paired_absolute_rank")
                    optimizer.zero_grad(set_to_none=True)
                    losses[0].backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    averages[name] += torch.stack([loss.detach() for loss in losses])
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            training_seconds += time.monotonic() - started
            updates += count
            for name, model in models.items():
                mean_loss = (averages[name] / count).tolist()
                if not all(math.isfinite(value) for value in mean_loss):
                    raise RuntimeError(f"Nonfinite training loss in {name} at update {updates}")
                row = {"update": updates, "variant": name, "training_s": training_seconds}
                loss_writer.writerow({**row, **dict(zip(STEP_FIELDS, mean_loss, strict=True))})
                metrics, _ = _score_world(model, dev, dev_pairs, scale, physical_scale)
                row.update(metrics)
                metric_writer.writerow(row)
                path = output / name / f"update_{updates:06d}.pt"
                _save_model(model, path, update=updates, seed=config.seed, variant=name, metrics=row)
                if name not in best or _selection_key(row) < _selection_key(best[name]):
                    best[name] = {**row, "path": str(path.resolve())}
            loss_file.flush()
            metric_file.flush()
            print(f"Matched worlds updated {updates} times in {training_seconds:.1f} training seconds", flush=True)

    winner = min(best.values(), key=_selection_key)
    _write_json(output / "selection_locked.json", {"selected": winner, "candidates": best})
    calibration = {key: value.to(device) for key, value in regular_splits["calibration"].items()}
    selected_path = output / "world_model_selected.pt"
    calibration_metadata = {}
    calibrated_models = {}
    with torch.no_grad():
        for name, candidate in best.items():
            model = load_world(Path(candidate["path"]), device)
            residual = calibration["targets"] - model.predict_window(*_model_inputs(calibration, model),
                                                                       calibration["mass"])
            model.residual_scale.copy_(residual.square().mean(dim=0).sqrt().clamp_min(0.03))
            path = output / name / "world_model_best.pt"
            _save_model(model, path, update=candidate["update"], seed=config.seed, variant=name, metrics=candidate)
            calibration_metadata[name] = {"path": str(path.resolve()), "residual_scale": model.residual_scale.tolist()}
            calibrated_models[name] = model
            if name == winner["variant"]:
                _save_model(model, selected_path, update=winner["update"], seed=config.seed, variant=name, metrics=winner)

    blind_regular = {key: value.to(device) for key, value in regular_splits["blind"].items()}
    blind_paired = {key: value.to(device) for key, value in pair_splits["blind"].items()}
    blind = {}
    for name, model in {"legacy_s31": legacy, **calibrated_models}.items():
        blind[name], details = _score_world(model, blind_regular, blind_paired, scale, physical_scale, full=True)
        torch.save(details, output / f"blind_{name}.pt")
    _write_json(output / "world_model_blind.json", blind)

    summary = {
        "seed": config.seed, "partition_seed": config.partition_seed, "training_s": training_seconds,
        "updates_per_model": updates, "legacy_development": legacy_dev, "candidates": best,
        "selected": {**winner, "training_path": winner["path"], "path": str(selected_path.resolve())},
        "calibration": calibration_metadata, "normalization": {"sensor_scale": scale.tolist(),
                                                               "physical_scale": physical_scale.tolist()},
        "windows": {"regular": {part: len(rows["mass"]) for part, rows in regular_splits.items()},
                    "paired": {part: len(rows["mass_low"]) for part, rows in pair_splits.items()},
                    "probes_archived": probe_count},
    }
    _write_json(output / "training_summary.json", summary)
    print(f"Completed {updates} updates per model in {training_seconds:.1f} training seconds", flush=True)
    return summary
