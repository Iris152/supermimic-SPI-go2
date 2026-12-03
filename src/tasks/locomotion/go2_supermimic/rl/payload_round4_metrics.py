# Copyright (c) 2026-2027 zh
"""内容：按统一的控制边界统计 Go2 载荷变化、恒载误报和配对控制指标。"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
import math
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from torch import Tensor


ENTRY_DEADLINE_S = 0.50
RECOGNITION_HOLD_S = 0.20
MASS_BAND_KG = 0.50
FALSE_ALARM_THRESHOLD_KG = 1.0
FALSE_ALARM_DURATION_S = 0.16
STEADY_DELAY_S = 1.0
PRE_EVENT_S = 1.0
MASS_GRID_KG = np.arange(25) * 0.25


def _numpy(value: Tensor | np.ndarray, dtype=None) -> np.ndarray:
    array = value.detach().cpu().numpy() if isinstance(value, Tensor) else np.asarray(value)
    return array if dtype is None else array.astype(dtype, copy=False)


def _control_steps(seconds: float, dt: float) -> int:
    return math.ceil(round(seconds / dt, 9))


def _series(run: dict, estimate: dict | None) -> tuple[dict, dict, dict, np.ndarray, float]:
    metadata, steps = run["metadata"], run["steps"]
    posterior = steps if estimate is None else estimate
    time = _numpy(steps["time_s"], float)
    dt = float(metadata["control_dt_s"])
    if (time.ndim != 1 or len(time) < 2 or not math.isfinite(dt) or dt <= 0.0
            or not np.allclose(time, np.arange(len(time)) * dt)):
        raise ValueError("Round 4 metrics require a uniform T+1 control boundary grid starting at zero")
    if "time_s" in posterior:
        replay_time = _numpy(posterior["time_s"], float)
        if replay_time.shape != time.shape or not np.allclose(replay_time, time):
            raise ValueError("Fixed-log replay and rollout times must match")
    return metadata, steps, posterior, time, dt


def _mean_mass(posterior: dict) -> np.ndarray:
    key = "mean_kg" if "mean_kg" in posterior else "est_mass_kg"
    return _numpy(posterior[key], float)


def _event_starts(metadata: dict, envs: int, count: int) -> np.ndarray:
    events = metadata["scenario"].get("events", ())
    starts = _numpy(metadata["event_start_steps"])
    if starts.shape != (len(events), envs) or np.any((starts < -1) | (starts >= count)):
        raise ValueError("Expected event steps [event, env] on the recorded control boundary grid")
    return starts


def _first_streak(mask: np.ndarray, samples: int) -> int | None:
    if len(mask) < samples:
        return None
    starts = np.flatnonzero(sliding_window_view(mask, samples).all(-1))
    return int(starts[0]) if len(starts) else None


def _mean(values: np.ndarray) -> float | None:
    return float(values.mean()) if len(values) else None


def _event_confirmation(mean: np.ndarray, truth: np.ndarray, valid: np.ndarray, start: int, stop: int,
                        dt: float) -> dict:
    duration_steps = _control_steps(RECOGNITION_HOLD_S, dt)
    hold_samples = duration_steps + 1
    within = valid & (np.abs(mean - truth) <= MASS_BAND_KG)
    hit = np.flatnonzero(within[start:stop])
    first = int(hit[0]) if len(hit) else None
    held = _first_streak(within[start:stop], hold_samples)
    confirmed = None if held is None else held + duration_steps
    deadline = math.floor(round(ENTRY_DEADLINE_S / dt, 9))
    return {
        "first_entry_delay_s": None if first is None else first * dt,
        "sustained_entry_delay_s": None if held is None else held * dt,
        "confirmed_delay_s": None if confirmed is None else confirmed * dt,
        "entry_by_deadline": first is not None and first <= deadline,
        "entry_and_hold": held is not None and held <= deadline,
        "confirmed_by_deadline": confirmed is not None and confirmed <= deadline,
    }


def _false_alarm(mean: np.ndarray, valid_intervals: np.ndarray, reference: float, start: int,
                 stop: int, dt: float) -> bool | None:
    intervals = valid_intervals[start:stop]
    sustained = _control_steps(FALSE_ALARM_DURATION_S, dt)
    if _first_streak(intervals, sustained) is None:
        return None
    bad = intervals & (np.abs(mean[start:stop] - reference) > FALSE_ALARM_THRESHOLD_KG)
    return _first_streak(bad, sustained) is not None


def _grid_evidence(posterior: dict, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    keys = ("update_valid", "update_candidate_grid_kg", "update_candidate_grid_mse")
    if not all(name in posterior for name in keys):
        return None
    valid = _numpy(posterior[keys[0]], bool)
    masses, cost = (_numpy(posterior[name], float)[..., :len(MASS_GRID_KG)] for name in keys[1:])
    if valid.shape != shape or masses.shape != (*shape, len(MASS_GRID_KG)) or cost.shape != masses.shape:
        raise ValueError("Round 4 candidate grid must have [T+1, env, >=25] axes and an aligned update mask")
    usable = valid & np.isfinite(masses).all(-1) & np.isfinite(cost).all(-1)
    if not np.allclose(masses[usable], MASS_GRID_KG, atol=1e-5, rtol=0):
        raise ValueError("The first 25 candidate grid values must span [0, 6] kg at 0.25 kg intervals")
    full_best = np.where(usable, MASS_GRID_KG[np.argmin(np.where(np.isfinite(cost), cost, np.inf), axis=-1)], np.nan)
    return usable, full_best, cost


def _local_candidate(posterior: dict) -> np.ndarray | None:
    for key in ("update_local_candidate_mass_kg", "update_candidate_mass_kg"):
        if key in posterior:
            return _numpy(posterior[key], float)
    return None


# ---------- 逐回合统计 ----------


def episode_rows(run: dict, experiment: str, label: str, estimate: dict | None = None, *,
                 model_seed: int | None = None) -> list[dict]:
    """载荷场景保留每回合、每方向分母，固定日志只覆盖后验及辨识诊断。

    0.5 秒内开始持续命中，0.2 秒闭区间应含 11 个控制边界。恒载误报使用估计
    持有的 8 个 20 ms 区间，与旧滤波器两段 80 ms 持有时间对应。
    """
    metadata, steps, posterior, time, dt = _series(run, estimate)
    truth = _numpy(steps["true_mass_kg"], float)
    mean = _mean_mass(posterior)
    if truth.shape != mean.shape or truth.ndim != 2 or truth.shape[0] != len(time):
        raise ValueError("Measured mass and published belief must share [T+1, env] axes")
    total, envs = truth.shape
    events = metadata["scenario"].get("events", ())
    starts = _event_starts(metadata, envs, total)
    episode = run["episode"]
    index = np.arange(total)
    finite = _numpy(steps["finite"], bool)
    alive = _numpy(steps["alive"], bool)
    has_action = _numpy(steps["has_action"], bool)
    no_reset = ~_numpy(steps["reset"], bool) if "reset" in steps else np.ones_like(finite)
    estimate_frames = np.isfinite(truth) & np.isfinite(mean) & finite & no_reset
    recognition_frames = estimate_frames & alive
    observed_interval = estimate_frames & has_action & (index[:, None] < total - 1)
    planar_error = _numpy(steps["velocity_error"], float)
    linear_error_sq = np.square(planar_error[..., :2]).sum(-1)
    energy = _numpy(steps["applied_action"], float)
    roll, pitch = (_numpy(steps[name], float) for name in ("roll_deg", "pitch_deg"))
    error = np.abs(mean - truth)
    steady_steps = _control_steps(STEADY_DELAY_S, dt)
    pre_steps = _control_steps(PRE_EVENT_S, dt)
    entry_steps = math.floor(round(ENTRY_DEADLINE_S / dt, 9))
    grid = _grid_evidence(posterior, truth.shape)
    local_candidate = _local_candidate(posterior)
    accepted = _numpy(posterior["update_accepted"], bool) if "update_accepted" in posterior else None
    fast_proposed = _numpy(posterior["update_fast_proposed"], bool) if "update_fast_proposed" in posterior else None
    fast_accepted = _numpy(posterior["update_fast_accepted"], bool) if "update_fast_accepted" in posterior else None
    update_valid = _numpy(posterior["update_valid"], bool) if "update_valid" in posterior else None
    window_start = (
        _numpy(posterior["update_window_start_step"])
        if "update_window_start_step" in posterior else np.broadcast_to(index[:, None] - 4, truth.shape)
    )
    information = _numpy(posterior["update_information"], float) if "update_information" in posterior else None
    compute = (
        _numpy(posterior["update_estimator_batch_seconds"], float)
        if "update_estimator_batch_seconds" in posterior else None
    )

    records = []
    for env in range(envs):
        scheduled = sorted((int(step), i) for i, step in enumerate(starts[:, env]) if step >= 0)
        mass_events = []
        for step, event_id in scheduled:
            if events[event_id]["kind"] != "mass_delta":
                continue
            before = truth[step - 1, env] if step else float(metadata["scenario"]["initial_mass_kg"])
            after = truth[step, env]
            if not np.isfinite(before) or not np.isfinite(after):
                raise ValueError("A recorded mass event requires finite measured mass before and after")
            if abs(after - before) > 1e-5:
                mass_events.append((step, before, after))
        first = scheduled[0][0] if scheduled else 0
        post = index >= first
        steady = index >= first + steady_steps
        for step, _ in scheduled:
            steady &= (index < step) | (index >= step + steady_steps)
        record: dict[str, Any] = {
            "experiment": experiment, "scenario": metadata["scenario"]["name"], "label": label,
            "seed": int(metadata["seed"]), "model_seed": model_seed, "episode_id": env, "dt_s": dt,
            "mode": "replay" if estimate is not None else "closed_loop",
            "failed": bool(episode["failed"][env]), "episode_denominator": 1,
            "legacy_tilt_failed": bool(episode["legacy_tilt_failed"][env]),
            "base_contact_failed": bool(episode["base_contact_failed"][env]),
            "low_height_failed": bool(episode["low_height_failed"][env]),
            "first_failure_step": int(episode["first_failure_step"][env]),
            "event_step": first if scheduled else None,
            "initial_true_mass_kg": float(truth[0, env]),
            "final_true_mass_kg": float(truth[-1, env]),
        }
        for phase, region in (("all", index >= 0), ("post", post), ("steady", steady)):
            frame = region & estimate_frames[:, env]
            measurement = region & finite[:, env]
            linear_sq = linear_error_sq[:, env]
            stable_error = error[:, env][frame]
            record[f"mass_frames_{phase}"] = int(frame.sum())
            record[f"mass_mae_{phase}_kg"] = _mean(stable_error)
            record[f"mass_in_band_{phase}_fraction"] = _mean(stable_error <= MASS_BAND_KG)
            record[f"mass_mae_{phase}_alive_kg"] = _mean(error[:, env][frame & alive[:, env]])
            valid_speed = measurement & np.isfinite(linear_sq)
            record[f"speed_frames_{phase}"] = int(valid_speed.sum())
            record[f"speed_mse_xy_{phase}"] = _mean(linear_sq[valid_speed])
            record[f"speed_mse_xy_{phase}_alive"] = _mean(linear_sq[valid_speed & alive[:, env]])
            record[f"speed_mse_vx_{phase}"] = _mean(np.square(planar_error[valid_speed, env, 0]))
            for name, angles in (("roll", roll), ("pitch", pitch)):
                valid_angles = measurement & np.isfinite(angles[:, env])
                record[f"{name}_abs_mean_{phase}_deg"] = _mean(np.abs(angles[:, env][valid_angles]))
        valid_action = finite[:, env] & has_action[:, env] & np.isfinite(energy[:, env]).all(-1)
        record["action_rms"] = (
            float(np.sqrt(np.square(energy[:, env][valid_action]).mean())) if valid_action.any() else None
        )
        yaw_error = planar_error[:, env, 2]
        record["yaw_rate_rmse_rad_s"] = (
            float(np.sqrt(np.square(yaw_error[np.isfinite(yaw_error) & finite[:, env]]).mean()))
            if (np.isfinite(yaw_error) & finite[:, env]).any() else None
        )

        by_direction = {"load": [], "unload": []}
        for i, (step, before, after) in enumerate(mass_events):
            stop = mass_events[i + 1][0] if i + 1 < len(mass_events) else total
            direction = "load" if after > before else "unload"
            evidence = _event_confirmation(mean[:, env], truth[:, env], recognition_frames[:, env], step, stop, dt)
            prior_start = max(0, step - pre_steps, mass_events[i - 1][0] if i else 0)
            prior_frames = recognition_frames[prior_start:step, env]
            prior_error = np.abs(mean[prior_start:step, env] - before)
            preidentified = _first_streak(prior_frames & (prior_error <= MASS_BAND_KG),
                                          _control_steps(RECOGNITION_HOLD_S, dt) + 1) is not None
            evidence.update({"step": step, "before_kg": float(before), "after_kg": float(after),
                             "preidentified": preidentified, "pre_mae_kg": _mean(prior_error[prior_frames])})
            # 网格和局部候选都要求四帧观测对应的第一条实际动作发生于质量变化后。
            if update_valid is not None:
                eligible = (
                    update_valid[:, env] & recognition_frames[:, env] & (window_start[:, env] >= step)
                    & (index <= step + entry_steps) & (index < stop)
                )
                for name, values in (("raw_grid", grid[1] if grid is not None else None),
                                     ("local_candidate", local_candidate)):
                    if values is None:
                        continue
                    valid = eligible & np.isfinite(values[:, env])
                    hits = np.flatnonzero(valid & (np.abs(values[:, env] - after) <= MASS_BAND_KG))
                    evidence[f"{name}_qualified_updates"] = int(valid.sum())
                    evidence[f"{name}_entry_by_0p5"] = bool(len(hits))
                    evidence[f"{name}_entry_delay_s"] = (int(hits[0]) - step) * dt if len(hits) else None
            by_direction[direction].append(evidence)
        for direction, block in by_direction.items():
            record[f"{direction}_event_count"] = len(block)
            record[f"{direction}_entry_by_0p5_count"] = sum(item["entry_by_deadline"] for item in block)
            record[f"{direction}_success_count"] = sum(item["entry_and_hold"] for item in block)
            record[f"{direction}_confirmed_by_0p5_count"] = sum(item["confirmed_by_deadline"] for item in block)
            record[f"{direction}_preidentified_count"] = sum(item["preidentified"] for item in block)
            record[f"{direction}_verified_success_count"] = sum(item["preidentified"] and item["entry_and_hold"]
                                                                for item in block)
            for name in ("raw_grid", "local_candidate"):
                prefix = f"{direction}_{name}"
                record[f"{prefix}_entry_by_0p5_count"] = sum(item.get(f"{name}_entry_by_0p5", False)
                                                             for item in block)
                record[f"{prefix}_entry_by_0p5_denominator"] = sum(f"{name}_entry_by_0p5" in item
                                                                   for item in block)
                record[f"{prefix}_qualified_updates"] = sum(item.get(f"{name}_qualified_updates", 0)
                                                               for item in block)
                record[f"{prefix}_entry_delay_s"] = block[0].get(f"{name}_entry_delay_s") if block else None
            for name in ("first_entry_delay_s", "sustained_entry_delay_s", "confirmed_delay_s", "pre_mae_kg"):
                record[f"{direction}_{name}"] = block[0][name] if block else None

        constant: list[tuple[bool | None, bool | None]] = []
        if not mass_events:
            if not scheduled:
                alarm = _false_alarm(mean[:, env], observed_interval[:, env], truth[0, env],
                                     steady_steps, total - 1, dt)
                constant.append((alarm, alarm))
            else:
                for i, (step, event_id) in enumerate(scheduled):
                    event = events[event_id]
                    if event["kind"] == "mass_delta":
                        continue
                    # 推力期间的错误发布也影响控制。从物理扰动开始的控制区间起评分。
                    begin = step
                    stop = scheduled[i + 1][0] if i + 1 < len(scheduled) else total - 1
                    pre = slice(max(steady_steps, step - pre_steps), step)
                    reference = _mean(mean[pre, env][estimate_frames[pre, env]])
                    absolute = _false_alarm(mean[:, env], observed_interval[:, env], truth[step, env],
                                            begin, stop, dt)
                    relative = None if reference is None else _false_alarm(
                        mean[:, env], observed_interval[:, env], reference, begin, stop, dt,
                    )
                    constant.append((relative, absolute))
        record["false_alarm_event_count"] = len(constant)
        for axis, name in enumerate(("false_alarm", "absolute_false_alarm")):
            record[f"{name}_denominator"] = sum(pair[axis] is not None for pair in constant)
            record[f"{name}_count"] = sum(pair[axis] is True for pair in constant)

        if grid is not None:
            grid_valid, grid_mass, grid_cost = grid
            # 起止决策覆盖的是上四条动作，用它们的质量排除跨事件窗。
            boundaries = np.flatnonzero(grid_valid[:, env] & steady & (index >= 4))
            constant_window = [step for step in boundaries
                               if np.ptp(truth[step - 4:step, env]) <= 1e-5]
            ends = np.asarray(constant_window, dtype=int)
            scores = grid_cost[ends, env]
            actual = truth[ends - 1, env]
            best = grid_mass[ends, env]
            nearest = (np.abs(MASS_GRID_KG[None] - actual[:, None])).argmin(-1)
            wrong = np.where(actual > 2.5, 0, 20)
            rows = np.arange(len(ends))
            record.update({
                "grid_windows_steady": len(ends),
                "grid_mae_steady_kg": _mean(np.abs(best - actual)),
                "grid_truth_beats_opposite_steady": _mean(scores[rows, nearest] < scores[rows, wrong]),
                "grid_true_cost_steady": _mean(scores[rows, nearest]),
            })
        if update_valid is not None:
            valid_updates = update_valid[:, env]
            record["update_count"] = int(valid_updates.sum())
            for name, value in (("update_accepted_count", accepted), ("fast_proposed_count", fast_proposed),
                                ("fast_accepted_count", fast_accepted)):
                record[name] = int((valid_updates & value[:, env]).sum()) if value is not None else None
            record["fast_proposed_update_count"] = int(valid_updates.sum()) if fast_proposed is not None else 0
            record["fast_accepted_update_count"] = int(valid_updates.sum()) if fast_accepted is not None else 0
            if information is not None:
                selection = valid_updates & steady & np.isfinite(information[:, env])
                record["mean_information_steady"] = _mean(information[:, env][selection])
            if compute is not None:
                read = compute[:, env][valid_updates & np.isfinite(compute[:, env])]
                record["estimator_batch_p99_ms"] = float(np.quantile(read, 0.99) * 1000) if len(read) else None
        records.append(record)
    return records


# ---------- 跨种子汇总与配对区间 ----------


def _counts(rows, prefix, count_field, denominator_field):
    count = sum(row.get(count_field) or 0 for row in rows)
    denominator = sum(row.get(denominator_field) or 0 for row in rows)
    return {f"{prefix}_count": count, f"{prefix}_denominator": denominator,
            f"{prefix}_rate": count / denominator if denominator else None}


def _aggregate(rows: Sequence[dict]) -> dict:
    result = {"episodes": len(rows), "failed": sum(row["failed"] for row in rows),
              "failure_rate": sum(row["failed"] for row in rows) / len(rows)}
    for phase in ("all", "post", "steady"):
        for key in (f"mass_mae_{phase}_kg", f"mass_in_band_{phase}_fraction",
                    f"mass_mae_{phase}_alive_kg", f"roll_abs_mean_{phase}_deg", f"pitch_abs_mean_{phase}_deg"):
            result[key] = _mean(np.asarray([row[key] for row in rows if row.get(key) is not None], dtype=float))
        for axis in ("xy", "vx"):
            key = f"speed_mse_{axis}_{phase}"
            observations = [row for row in rows if row.get(key) is not None]
            frames = sum(row[f"speed_frames_{phase}"] for row in observations)
            result[f"speed_rmse_{axis}_{phase}_mps"] = None if not frames else math.sqrt(
                sum(row[key] * row[f"speed_frames_{phase}"] for row in observations) / frames,
            )
    for direction in ("load", "unload"):
        for name, count in (("entry_by_0p5", f"{direction}_entry_by_0p5_count"),
                            ("success", f"{direction}_success_count"),
                            ("confirmed_by_0p5", f"{direction}_confirmed_by_0p5_count"),
                            ("preidentified", f"{direction}_preidentified_count"),
                            ("verified_success", f"{direction}_verified_success_count")):
            result.update(_counts(rows, f"{direction}_{name}", count, f"{direction}_event_count"))
        result.update(_counts(rows, f"{direction}_conditional_success", f"{direction}_verified_success_count",
                              f"{direction}_preidentified_count"))
        for name in ("raw_grid", "local_candidate"):
            prefix = f"{direction}_{name}_entry_by_0p5"
            result.update(_counts(rows, prefix, f"{prefix}_count", f"{prefix}_denominator"))
        for name in ("first_entry_delay_s", "sustained_entry_delay_s", "confirmed_delay_s", "pre_mae_kg"):
            key = f"{direction}_{name}"
            values = [row[key] for row in rows if row.get(key) is not None]
            result[f"{direction}_median_{name}"] = float(np.median(values)) if values else None
            result[f"{direction}_{name}_observed_count"] = len(values)
    for prefix, count, denominator in (
        ("false_alarm", "false_alarm_count", "false_alarm_denominator"),
        ("absolute_false_alarm", "absolute_false_alarm_count", "absolute_false_alarm_denominator"),
        ("fast_proposed", "fast_proposed_count", "fast_proposed_update_count"),
        ("fast_accepted", "fast_accepted_count", "fast_accepted_update_count"),
    ):
        result.update(_counts(rows, prefix, count, denominator))
    for key in ("grid_mae_steady_kg", "grid_truth_beats_opposite_steady", "grid_true_cost_steady",
                "mean_information_steady", "estimator_batch_p99_ms", "action_rms", "yaw_rate_rmse_rad_s"):
        result[key] = _mean(np.asarray([row[key] for row in rows if row.get(key) is not None], dtype=float))
    return result


def _paired_interval(groups: list[np.ndarray], resamples: int, seed: int, *, root_scale: bool) -> dict:
    generator = np.random.default_rng(seed)
    sampled_group = generator.integers(len(groups), size=(resamples, len(groups)))
    sums = np.zeros((resamples, 2))
    counts = np.zeros(resamples)
    for i, group in enumerate(groups):
        used, _ = np.nonzero(sampled_group == i)
        selected = group[generator.integers(len(group), size=(len(used), len(group)))]
        np.add.at(sums, used, selected.sum(axis=1))
        np.add.at(counts, used, len(group))
    point = np.concatenate(groups, axis=0).mean(axis=0)
    draws = sums / counts[:, None]
    if root_scale:
        point = np.sqrt(point)
        draws = np.sqrt(draws)
    return {
        "candidate": float(point[0]), "reference": float(point[1]),
        "difference": float(point[0] - point[1]),
        "ci95": np.quantile(draws[:, 0] - draws[:, 1], [0.025, 0.975]).tolist(),
        "paired_episodes": sum(map(len, groups)), "paired_seed_clusters": len(groups),
    }


def summarize_rows(rows: Sequence[dict], *, baseline_label: str | None = None,
                   bootstrap_seed: int = 2214, bootstrap_draws: int = 5000) -> dict:
    """按实验、场景、算法汇总，配对采样使用共同模型、评测种子和环境行。"""
    if bootstrap_draws < 1:
        raise ValueError("Bootstrap draw count must be positive")
    groups, seed_groups = defaultdict(list), defaultdict(list)
    for row in rows:
        key = (row["experiment"], row["scenario"], row["label"])
        groups[key].append(row)
        seed_groups[(*key, row["seed"])].append(row)
    completed = [{"experiment": key[0], "scenario": key[1], "label": key[2], **_aggregate(block)}
                 for key, block in sorted(groups.items())]
    by_seed = [{"experiment": key[0], "scenario": key[1], "label": key[2], "seed": key[3], **_aggregate(block)}
               for key, block in sorted(seed_groups.items())]
    pairs = []
    if baseline_label is not None:
        metrics = {
            "mass_mae_steady_kg": ("mass_mae_steady_kg", None),
            "speed_rmse_xy_steady_mps": ("speed_mse_xy_steady", None),
            "failure_rate": ("failed", None),
            "load_success_rate": ("load_success_count", "load_event_count"),
            "unload_success_rate": ("unload_success_count", "unload_event_count"),
            "unload_verified_success_rate": ("unload_verified_success_count", "unload_event_count"),
            "false_alarm_rate": ("false_alarm_count", "false_alarm_denominator"),
            "absolute_false_alarm_rate": ("absolute_false_alarm_count", "absolute_false_alarm_denominator"),
        }
        for (experiment, scenario, label), block in sorted(groups.items()):
            reference = groups.get((experiment, scenario, baseline_label))
            if label == baseline_label or not reference:
                continue
            expected = {(row["model_seed"], row["seed"], row["episode_id"]): row for row in reference}
            if len(expected) != len(reference):
                raise ValueError("Duplicate reference identity in Round 4 paired metrics")
            paired = [(row, expected.get((row["model_seed"], row["seed"], row["episode_id"]))) for row in block]
            for name, (field, denominator) in metrics.items():
                measurements = defaultdict(list)
                for candidate, baseline in paired:
                    if baseline is None or candidate.get(field) is None or baseline.get(field) is None:
                        continue
                    ca, ref = float(candidate[field]), float(baseline[field])
                    if denominator is not None:
                        if not candidate[denominator] or not baseline[denominator]:
                            continue
                        ca, ref = ca / candidate[denominator], ref / baseline[denominator]
                    measurements[(candidate["model_seed"], candidate["seed"])].append((ca, ref))
                if measurements:
                    intervals = _paired_interval([np.asarray(group) for group in measurements.values()],
                                                 bootstrap_draws, bootstrap_seed,
                                                 root_scale=name.startswith("speed_rmse"))
                    pairs.append({"experiment": experiment, "scenario": scenario, "label": label,
                                  "baseline_label": baseline_label, "metric": name, **intervals})
    return {"groups": completed, "by_seed": by_seed, "paired": pairs,
            "bootstrap": {"seed": bootstrap_seed, "draws": bootstrap_draws,
                          "cluster": "paired model and episode seed, then paired runs by environment row",
                          "difference": "candidate minus reference",
                          "speed_summary": "pooled finite boundaries, paired contrast uses equal episode weight"}}


# ---------- 事件对齐图与分组图 ----------

_COLORS = ("#243c5a", "#178172", "#a05233", "#7658a0", "#d49526", "#546575")
_SCENARIO_NAMES = {
    "step_0_to_5kg": "Load 0 → 5 kg",
    "step_5_to_0kg": "Unload 5 → 0 kg",
    "constant_0kg": "Constant 0 kg",
    "constant_5kg": "Constant 5 kg",
    "push_5kg": "85 N side push",
}
_LABEL_NAMES = {
    "local_low_q": "Round 2 non-overlap",
    "baseline": "Round 2 non-overlap",
    "round2": "Round 2 non-overlap",
    "sliding": "Sliding window",
    "fast": "Sliding + fast branch",
}


def _display(text: str, default: dict[str, str]) -> str:
    return default.get(text, text.replace("_", " "))


def _held_diagnostics(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """只在辨识边界读取诊断，并沿控制区间持有该边界的结果。"""
    positions = np.broadcast_to(np.arange(len(values))[:, None], valid.shape)
    recent = np.maximum.accumulate(np.where(valid, positions, -1), axis=0)
    selected = np.take_along_axis(values, np.maximum(recent, 0), axis=0)
    return np.where(recent >= 0, selected, np.nan)


def _aligned_series(payloads: Sequence, window_s: tuple[float, float], *, diagnostics: bool) -> tuple[np.ndarray, dict]:
    """同一方法下合并不同种子的环境行，按每行真实事件控制步移位。"""
    values = defaultdict(list)
    common_time = None
    for payload in payloads:
        run, estimate = payload if isinstance(payload, tuple) else (payload, None)
        metadata, steps, posterior, time, dt = _series(run, estimate)
        mean = _mean_mass(posterior)
        total, envs = mean.shape
        starts = _event_starts(metadata, envs, total)
        first = np.where(starts >= 0, starts, total).min(axis=0) if len(starts) else np.zeros(envs, dtype=int)
        env = np.flatnonzero(first < total)
        if not len(env):
            continue
        offsets = np.arange(math.ceil(window_s[0] / dt - 1e-9),
                            math.floor(window_s[1] / dt + 1e-9) + 1)
        relative_time = offsets * dt
        if common_time is None:
            common_time = relative_time
        elif common_time.shape != relative_time.shape or not np.allclose(common_time, relative_time):
            raise ValueError("Aligned trajectories must share the same control interval")
        indices = first[env, None] + offsets[None]
        visible = (0 <= indices) & (indices < total)
        rows = indices.clip(0, total - 1)
        series = {"mean": mean, "mass": _numpy(steps["true_mass_kg"]),
                  "velocity": _numpy(steps["tracking_velocity"])[..., 0],
                  "command": _numpy(steps["command"])[..., 0]}
        if diagnostics:
            evidence = _grid_evidence(posterior, mean.shape)
            if evidence is not None:
                grid_valid, mode, _ = evidence
                series["grid"] = _held_diagnostics(mode, grid_valid)
            if "update_valid" in posterior:
                valid_update = _numpy(posterior["update_valid"], bool)
                limited = _local_candidate(posterior)
                if limited is not None:
                    series["candidate"] = _held_diagnostics(limited, valid_update & np.isfinite(limited))
        for name, array in series.items():
            values[name].append(np.where(visible, array[rows, env[:, None]], np.nan))
    if common_time is None:
        raise ValueError("No recorded trajectory has a valid event boundary")
    return common_time, {name: np.concatenate(parts, axis=0) for name, parts in values.items()}


def _quantile_curve(values: np.ndarray) -> np.ndarray:
    curve = np.full((3, values.shape[1]), np.nan)
    finite = np.isfinite(values)
    columns = finite.any(axis=0)
    if columns.any():
        curve[:, columns] = np.nanquantile(
            np.where(finite[:, columns], values[:, columns], np.nan), [0.25, 0.50, 0.75], axis=0,
        )
    return curve


def _save_figure(figure, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=200, facecolor="white")
    return path


def _event_figure(cases: Mapping[str, Mapping[str, Sequence]], path: str | Path,
                  visible_rows: tuple[tuple[str, str], ...], *, diagnostics: bool,
                  window_s: tuple[float, float], label_names: Mapping[str, str] | None) -> Path:
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    if not cases or any(not methods for methods in cases.values()) or window_s[0] >= window_s[1]:
        raise ValueError("Event plots need the scenario-to-method mapping and a positive time span")
    all_labels = list(dict.fromkeys(label for methods in cases.values() for label in methods))
    titles = {**_LABEL_NAMES, **(label_names or {})}
    colors = {label: _COLORS[i % len(_COLORS)] for i, label in enumerate(all_labels)}
    figure = Figure(figsize=(4.05 * len(cases), 2.35 * len(visible_rows) + 0.8), layout="constrained")
    axes = figure.subplots(len(visible_rows), len(cases), squeeze=False, sharex=True, sharey="row")
    for column, (scenario, methods) in enumerate(cases.items()):
        reference = None
        for label, runs in methods.items():
            x, data = _aligned_series(runs, window_s, diagnostics=diagnostics)
            if reference is None:
                reference = (x, _quantile_curve(data["mass"])[1], _quantile_curve(data["command"])[1])
            for row, (name, _) in enumerate(visible_rows):
                if name not in data:
                    continue
                low, center, high = _quantile_curve(data[name])
                held = name in {"mean", "grid", "candidate"}
                axes[row, column].plot(x, center, color=colors[label], linewidth=1.6,
                                       drawstyle="steps-post" if held else "default")
                if np.any(np.isfinite(low) & (high > low)):
                    axes[row, column].fill_between(x, low, high, color=colors[label], alpha=0.13, linewidth=0,
                                                   step="post" if held else None)
        reference_x, truth, command = reference
        axes[0, column].set_title(_display(scenario, _SCENARIO_NAMES), loc="left", fontweight="bold")
        for row, (name, unit) in enumerate(visible_rows):
            ax = axes[row, column]
            target = command if name == "velocity" else truth
            ax.step(reference_x, target, where="post", linestyle="--", color="#4d545e", linewidth=0.95, zorder=2)
            ax.axvline(0, color="#9aa4b1", linewidth=0.9, zorder=0)
            if name in {"mean", "grid", "candidate"}:
                ax.set_ylim(-0.15, 6.2)
                if (truth[np.isfinite(truth)].size and np.nanmax(truth) > np.nanmin(truth)
                        and window_s[0] < ENTRY_DEADLINE_S < window_s[1]):
                    ax.axvline(ENTRY_DEADLINE_S, color="#9aa4b1", linewidth=0.8, linestyle=":", zorder=0)
            ax.grid(axis="y", color="#e3e7ec", linewidth=0.7, zorder=0)
            ax.spines[["top", "right"]].set_visible(False)
            if column == 0:
                ax.set_ylabel(unit)
        axes[-1, column].set_xlabel("Time from event (s)")
    handles = [Line2D([], [], color=colors[label], label=_display(label, titles), linewidth=1.8)
               for label in all_labels]
    handles.append(Line2D([], [], color="#4d545e", linestyle="--", label="Reference"))
    figure.legend(handles=handles, loc="outside lower center", ncols=min(len(handles), 4), frameon=False)
    return _save_figure(figure, path)


def plot_event_trajectories(cases: Mapping[str, Mapping[str, Sequence]], path: str | Path, *,
                            window_s: tuple[float, float] = (-1.0, 3.0),
                            label_names: Mapping[str, str] | None = None) -> Path:
    """绘制事件对齐的质量后验和前向速度。序列使用run或(run,replay)，阴影为回合间四分位区间。"""
    rows = (("mean", "Added mass (kg)"), ("velocity", "Forward speed (m/s)"))
    return _event_figure(cases, path, rows, window_s=window_s, diagnostics=False, label_names=label_names)


def plot_group_diagnostics(cases: Mapping[str, Mapping[str, Sequence]], path: str | Path, *,
                           window_s: tuple[float, float] = (-0.6, 1.8),
                           label_names: Mapping[str, str] | None = None) -> Path:
    """显示全局质量网格最优值、受约束候选、已发布后验三条证据轨迹。"""
    rows = (("grid", "Grid minimum (kg)"), ("candidate", "Candidate (kg)"), ("mean", "Published mass (kg)"))
    return _event_figure(cases, path, rows, window_s=window_s, diagnostics=True, label_names=label_names)


def plot_group_metrics(summary: dict, path: str | Path, *, label_names: Mapping[str, str] | None = None) -> Path:
    """按场景对照各辨识组的稳态MAE、速度、识别率和误报率。"""
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    groups = summary["groups"]
    if not groups:
        raise ValueError("Group metrics are empty")
    experiments = {row["experiment"] for row in groups}
    by_scenario = list(dict.fromkeys((row["experiment"], row["scenario"]) for row in groups))
    labels = list(dict.fromkeys(row["label"] for row in groups))
    lookup = {(row["experiment"], row["scenario"], row["label"]): row for row in groups}
    titles = {**_LABEL_NAMES, **(label_names or {})}
    colors = {label: _COLORS[i % len(_COLORS)] for i, label in enumerate(labels)}
    metrics = (
        ("mass_mae_steady_kg", "Mass MAE", "kg"),
        ("speed_rmse_xy_steady_mps", "Planar speed RMSE", "m/s"),
        ("event_rate", "Success rate", ""),
        ("false_alarm_rate", "False-alarm rate", ""),
    )
    fig = Figure(figsize=(13.2, max(3.6, 0.57 * len(by_scenario) + 1.4)), layout="constrained")
    axes = fig.subplots(1, len(metrics), sharey=True)
    positions = np.arange(len(by_scenario))
    for ax, (field, title, unit) in zip(axes, metrics, strict=True):
        for i, label in enumerate(labels):
            rows = [lookup.get((*key, label), {}) for key in by_scenario]
            if field == "event_rate":
                values = [row["load_success_rate"] if row.get("load_success_rate") is not None
                          else row.get("unload_verified_success_rate") for row in rows]
            else:
                values = [row.get(field) for row in rows]
            vertical_offset = 0.58 * (i - (len(labels) - 1) / 2) / max(1, len(labels) - 1)
            plotted = [(value, position + vertical_offset) for value, position in zip(values, positions, strict=True)
                       if value is not None]
            if plotted:
                x, y = zip(*plotted, strict=True)
                ax.scatter(x, y, color=colors[label], s=24, zorder=3)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel(unit)
        if field in {"event_rate", "false_alarm_rate"}:
            ax.set_xlim(-0.02, 1.02)
            ax.set_xticks(np.linspace(0.0, 1.0, 5))
            ax.xaxis.set_major_formatter(PercentFormatter(1.0))
        else:
            ax.set_xlim(left=0.0)
        ax.grid(axis="x", color="#e3e7ec", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    tick_labels = [_display(scenario, _SCENARIO_NAMES) for _, scenario in by_scenario]
    if len(experiments) > 1:
        tick_labels = [f"{experiment} · {case}" for (experiment, _), case in zip(by_scenario, tick_labels, strict=True)]
    axes[0].set_yticks(positions, tick_labels)
    axes[0].set_ylim(len(by_scenario) - 0.55, -0.45)
    handles = [Line2D([], [], marker="o", linestyle="none", color=colors[label], label=_display(label, titles))
               for label in labels]
    fig.legend(handles=handles, loc="outside lower center", ncols=min(len(handles), 4), frameon=False)
    return _save_figure(fig, path)
