# Copyright (c) 2026-2027 zh
"""内容：从第二轮T+1逐回合日志计算载荷辨识、控制、安全和配对统计。"""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any

import numpy as np
import torch
from torch import Tensor


def _cpu(value: Any) -> Any:
    return value.detach().cpu() if isinstance(value, Tensor) else value


def _finite_p99(value: Tensor) -> float | None:
    selected = value[torch.isfinite(value)]
    return float(torch.quantile(selected.float(), 0.99)) if selected.numel() else None


def _selected_mean(value: Tensor, mask: Tensor) -> tuple[float | None, int]:
    selected = mask & torch.isfinite(value)
    return (float(value[selected].mean()), int(selected.sum())) if selected.any() else (None, 0)


def _mass_events(run: dict) -> tuple[list[dict], float]:
    metadata = run["metadata"]
    scenario = metadata["scenario"]
    event_records = []
    for index, event in enumerate(scenario.get("events", [])):
        if event["kind"] == "mass_delta":
            event_records.append({"index": index, "step": int(event["step"]),
                                  "delta_kg": float(event["value"]), "duration_steps": int(event["duration_steps"]),
                                  "env_ids": event.get("env_ids"), "offsets": event.get("offsets")})
    return event_records, float(scenario.get("initial_mass_kg", 0.0))


def _event_step_for_env(event: dict, env_id: int, num_envs: int) -> int | None:
    ids = tuple(range(num_envs)) if event["env_ids"] is None else tuple(event["env_ids"])
    if env_id not in ids:
        return None
    offsets = (0,) * len(ids) if event["offsets"] is None else tuple(event["offsets"])
    return event["step"] + offsets[ids.index(env_id)]


def _published_boundaries(steps: dict[str, Tensor], env_id: int, start_step: int, stop_step: int,
                          *, publish_period_steps: int = 4, require_mass_stable: bool = True) -> list[int]:
    """返回此环境可评分的非重叠4步窗口发布边界。"""
    mean = steps["mean_kg"][:, env_id]
    available, valid = steps.get("update_available"), steps.get("update_valid")
    if available is not None and valid is not None:
        published = available[:, env_id].bool() & valid[:, env_id].bool()
    else:
        published = torch.arange(mean.numel()).remainder(publish_period_steps).eq(0)
    true_mass = steps["true_mass_kg"][:, env_id].float()
    boundaries = []
    lookback = 4 if available is not None and valid is not None else publish_period_steps
    for boundary in (published & torch.isfinite(mean)
                     & (torch.arange(mean.numel()) >= start_step + lookback)
                     & (torch.arange(mean.numel()) <= stop_step)).nonzero().flatten().tolist():
        # Update at boundary b consumes four transitions starting at b-4 through b-1;
        # an event scheduled at b happens after that causal window is closed.
        if require_mass_stable and float(true_mass[boundary - 4:boundary].max()
                                         - true_mass[boundary - 4:boundary].min()) > 0.05:
            continue
        boundaries.append(boundary)
    return boundaries


def _estimate_windows(steps: dict[str, Tensor], env_id: int, event_step: int, target_mass: float,
                      tolerance_kg: float, stop_step: int | None = None,
                      publish_period_steps: int = 4) -> tuple[float | None, float | None, list[int]]:
    """报告首次进入和持续0.4秒确认；滤波器按发布窗数，逐步GRU按逐帧样本计。"""
    mean = steps["mean_kg"][:, env_id].float()
    stop = mean.numel() - 1 if stop_step is None else stop_step
    boundaries = _published_boundaries(steps, env_id, event_step, stop,
                                       publish_period_steps=publish_period_steps)
    first_index = next((index for index in boundaries if abs(float(mean[index]) - target_mass) <= tolerance_kg), None)
    confirmed_index = None
    required_samples = max(1, math.ceil(20 / publish_period_steps))
    run_length, previous = 0, None
    for index in boundaries:
        on_target = abs(float(mean[index]) - target_mass) <= tolerance_kg
        consecutive = previous is not None and index - previous == publish_period_steps
        run_length = run_length + 1 if on_target and consecutive else (1 if on_target else 0)
        if run_length >= required_samples:
            confirmed_index = index
            break
        previous = index
    dt = float(steps["time_s"][1] - steps["time_s"][0])
    return ((float(steps["time_s"][first_index] - event_step * dt)
             if first_index is not None else None),
            (float(steps["time_s"][confirmed_index] - event_step * dt)
             if confirmed_index is not None else None),
            [index for index in boundaries if index <= (confirmed_index if confirmed_index is not None else -1)])


def _false_alarm_on_event(steps: dict[str, Tensor], env_id: int, event_step: int, event_value_kg: float,
                          event_duration: int, *, threshold_kg: float = 1.0,
                          publish_period_steps: int = 4) -> bool | None:
    """两连续有效新窗偏离扰动前估计基线>1kg；只用于恒载物理扰动。"""
    mean = steps["mean_kg"][:, env_id].float()
    published = torch.zeros(mean.numel(), dtype=torch.bool)
    published[_published_boundaries(steps, env_id, 0, mean.numel() - 1,
                                    publish_period_steps=publish_period_steps,
                                    require_mass_stable=False)] = True
    start = max(0, event_step - round(1.0 / float(steps["time_s"][1] - steps["time_s"][0])))
    prior = (published & torch.isfinite(mean) & (torch.arange(mean.numel()) >= max(start, 20))
             & (torch.arange(mean.numel()) < event_step))
    if not prior.any():
        return None
    reference = mean[prior].mean()
    post = published & torch.isfinite(mean) & (torch.arange(mean.numel()) >= event_step + event_duration)
    indices = post.nonzero().flatten().tolist()
    streak = 0
    last = None
    for index in indices:
        if abs(float(mean[index] - reference)) > threshold_kg:
            streak = streak + 1 if last is not None and index - last == publish_period_steps else 1
            if streak >= 2:
                return True
        else:
            streak = 0
        last = index
    return False


def episode_rows(run: dict, experiment: str, label: str, estimate: dict[str, Tensor] | None = None,
                 *, model_seed: int | None = None) -> list[dict]:
    """每个原始vector-env一行；estimate只覆盖估计/诊断张量，物理真值和事件取自run。

    质量MAE和速度分别报告全时间点、存活时间点及稳定段与对应分母。5窗确认使用
    5个连续、相隔4控制步的同质量完整窗口。未确认结果保留None，不删失败回合。
    """
    steps = {key: _cpu(value).clone() for key, value in run["steps"].items()}
    for key, value in (estimate or {}).items():
        if not isinstance(value, Tensor):
            continue
        if key == "time_s":
            if value.shape != steps["time_s"].shape or not torch.allclose(value.cpu(), steps["time_s"]):
                raise ValueError("Fixed-log replay time grid differs from its source run")
            continue
        if key not in ("mean_kg", "variance_kg2", "actor_variance_kg2", "estimate_age_steps",
                       "update_age_steps") and not key.startswith("update_"):
            raise ValueError(f"Fixed-log replay cannot override physical/event field {key}")
        expected = (steps["time_s"].shape[0], int(run["metadata"]["num_envs"]))
        if value.ndim < 2 or value.shape[:2] != expected:
            raise ValueError(f"Fixed-log estimate {key} must share [time,env]={expected} prefix")
        steps[key] = value.detach().cpu().clone()
    episode = run["episode"]
    metadata = run["metadata"]
    dt = float(metadata["control_dt_s"])
    seconds = float(metadata["scenario"]["seconds"])
    env_count = int(metadata["num_envs"])
    if steps["time_s"].shape != (int(math.ceil(seconds / dt)) + 1,):
        raise ValueError("Round 2 episode log must use T+1 action-boundary samples")
    mass_events, initial_mass = _mass_events(run)
    nonmass_events = [(index, event) for index, event in enumerate(metadata["scenario"].get("events", []))
                      if event["kind"] != "mass_delta"]
    true_mass = steps["true_mass_kg"].float()
    mean = steps.get("mean_kg", torch.full_like(true_mass, float("nan"))).float()
    publish_period = int(metadata.get("mass_estimate_publish_period_steps", 4))
    variance = steps.get("variance_kg2", torch.full_like(true_mass, float("nan"))).float().clamp_min(0)
    alive = steps["alive"].bool()
    finite = steps["finite"].bool() & torch.isfinite(true_mass)
    has_action = steps["has_action"].bool()
    vx = steps["velocity_error"][..., 0].float()
    xy_sq = steps["velocity_error"][..., :2].float().square().sum(-1)
    xy_sq = xy_sq.masked_fill(~torch.isfinite(xy_sq), float("nan"))
    roll, pitch, yaw_error = steps["roll_deg"].float(), steps["pitch_deg"].float(), steps["yaw_error_deg"].float()
    tilt = steps["tilt_deg"].float()
    episode_scenario = metadata["scenario"]
    load_events = [event for event in mass_events if event["delta_kg"] > 0]
    unload_events = [event for event in mass_events if event["delta_kg"] < 0]
    rows = []
    for env_id in range(env_count):
        this_mass = true_mass[:, env_id]
        row: dict[str, Any] = {
            "experiment": str(experiment), "scenario": str(episode_scenario["name"]),
            "label": str(label), "role": _comparison_role(run, label), "model_seed": model_seed,
            "seed": int(metadata["seed"]), "episode_id": env_id, "denominator": 1,
            "control_family": str(metadata["control_family"]),
            "method": str(metadata["method"]), "dt_s": dt, "duration_s": seconds,
            "initial_true_mass_kg": float(this_mass[0]), "initial_belief_kg": float(metadata.get("initial_belief_kg", 0.0)),
            "initial_variance_kg2": float(metadata.get("initial_variance_kg2", 1.0)),
            "failed": bool(episode["failed"][env_id]), "first_failure_step": int(episode["first_failure_step"][env_id]),
            "failed_episode_fraction": float(episode["failed"][env_id]),
            "first_failure_time_s": _maybe_float(episode["first_failure_time_s"][env_id]),
            "legacy_tilt_failed": bool(episode["legacy_tilt_failed"][env_id]),
            "base_contact_failed": bool(episode["base_contact_failed"][env_id]),
            "low_height_failed": bool(episode["low_height_failed"][env_id]),
            "early_terminated": bool(episode["early_terminated"][env_id]),
            "truncated": bool(episode["truncated"][env_id]),
            "valid_action_frames": int(episode["valid_action_frames"][env_id]),
            "alive_action_frames": int(episode["alive_action_frames"][env_id]),
            "mass_event_count": 0,
        }
        original_fall_deg = math.degrees(float(metadata.get("fall_angle_rad", math.radians(70.0))))
        metrics_mask = finite[:, env_id]
        alive_mask = metrics_mask & alive[:, env_id]
        pre_disturbance_start = 0
        pre_disturbance_end = min(this_mass.numel(), round(1.0 / dt))
        event_step = None
        event_delta = 0.0
        event_duration = 0
        matching_load, matching_unload = [], []
        for event in mass_events:
            start_step = _event_step_for_env(event, env_id, env_count)
            if start_step is None:
                continue
            actual_delta = (float(this_mass[0] - initial_mass) if start_step == 0 else
                            float(this_mass[min(start_step, this_mass.numel() - 1)]
                                  - this_mass[max(0, start_step - 1)]))
            if abs(actual_delta) < 1e-5:
                continue
            row["mass_event_count"] += 1
            if event_step is None or start_step < event_step:
                event_step, event_delta = start_step, actual_delta
                event_duration = event["duration_steps"]
            (matching_load if actual_delta > 0 else matching_unload).append((start_step, actual_delta, event))
        # The principal event is the first actual mass change; direction-specific rows still retain both counts.
        if event_step is None:
            post_start = 0
            row.update({"event_kind": "constant_load" if float(this_mass[0]) > 0 else "constant_nominal",
                        "event_step": None, "event_time_s": None, "event_delta_kg": 0.0,
                        "event_mass_before_kg": float(this_mass[0]), "event_mass_after_kg": float(this_mass[-1])})
            disturbance_step = next((_event_step_for_env(event, env_id, env_count)
                                     for _, event in nonmass_events
                                     if _event_step_for_env(event, env_id, env_count) is not None), None)
            if disturbance_step is not None:
                pre_disturbance_start = max(0, disturbance_step - round(1.0 / dt))
                pre_disturbance_end = disturbance_step
        else:
            post_start = min(event_step, this_mass.numel() - 1)
            row.update({"event_kind": "load" if event_delta > 0 else "unload", "event_step": event_step,
                        "event_time_s": event_step * dt, "event_delta_kg": event_delta,
                        "event_mass_before_kg": float(this_mass[max(0, event_step - 1)]),
                        "event_mass_after_kg": float(this_mass[event_step])})
            pre_disturbance_start = max(0, event_step - round(1.0 / dt))
            pre_disturbance_end = event_step
        post = torch.arange(this_mass.numel()) >= post_start
        stable = torch.arange(this_mass.numel()) >= post_start + round(1.0 / dt)
        pre1 = ((torch.arange(this_mass.numel()) >= pre_disturbance_start)
                & (torch.arange(this_mass.numel()) < pre_disturbance_end))
        for key, mask in (("all", metrics_mask), ("alive", alive_mask)):
            xy_mse, _ = _selected_mean(xy_sq[:, env_id], mask)
            xy_value = math.sqrt(max(0.0, xy_mse)) if xy_mse is not None else None
            xy_n = int((mask & torch.isfinite(xy_sq[:, env_id])).sum())
            vx_mse, _ = _selected_mean(vx[:, env_id].square(), mask)
            vx_rmse = math.sqrt(vx_mse) if vx_mse is not None else None
            row[f"speed_mse_xy_{key}"], row[f"speed_rmse_xy_{key}"], row[f"speed_rmse_vx_{key}"] = xy_mse, xy_value, vx_rmse
            row[f"speed_frames_{key}"] = xy_n
            for name, values in (("roll_abs_mean_deg", roll), ("pitch_abs_mean_deg", pitch),
                                 ("yaw_abs_error_mean_deg", yaw_error), ("tilt_mean_deg", tilt)):
                row[f"{name}_{key}"], row[f"{name}_frames_{key}"] = _selected_mean(values[:, env_id].abs()
                    if name != "tilt_mean_deg" else values[:, env_id], mask)
            covered = (mean[:, env_id] - 1.96 * variance[:, env_id].sqrt() <= true_mass[:, env_id]) & (
                mean[:, env_id] + 1.96 * variance[:, env_id].sqrt() >= true_mass[:, env_id])
            posterior_mask = mask & torch.isfinite(mean[:, env_id]) & torch.isfinite(variance[:, env_id])
            row[f"posterior_coverage95_{key}"], row[f"posterior_frames_{key}"] = _selected_mean(covered.float(), posterior_mask)
            width = 2.0 * 1.96 * variance[:, env_id].sqrt()
            row[f"posterior_interval_width95_mean_kg_{key}"], _ = _selected_mean(width, posterior_mask)
            mass_error = (mean[:, env_id] - true_mass[:, env_id]).abs()
            for suffix, submask in (("post", mask & post), ("stable", mask & stable), ("pre1s", mask & pre1)):
                row[f"mean_kg_{suffix}_mae_{key}"], row[f"mean_kg_{suffix}_frames_{key}"] = _selected_mean(mass_error, submask)
        base_frames = metrics_mask & has_action[:, env_id]
        alive_frames = base_frames & alive[:, env_id]
        action_sq = steps["applied_action"][:, env_id].float().square().mean(-1)
        for suffix, mask in (("all", base_frames), ("alive", alive_frames)):
            power, frames = _selected_mean(action_sq, mask)
            row[f"action_rms_{suffix}"] = math.sqrt(power) if power is not None else None
            row[f"action_frames_{suffix}"] = frames
            row[f"action_energy_{suffix}"] = (float(action_sq[mask].sum() * dt) if mask.any() else None)
            outside = steps["joint_target_outside_limits"][..., env_id, :].bool().any(-1)
            row[f"target_outside_joint_limits_fraction_{suffix}"], row[f"target_limit_frames_{suffix}"] = _selected_mean(outside.float(), mask)
        row["base_contact_steps"] = int(steps["base_contact"][:, env_id].sum())
        row["base_contact_failed_episode_fraction"] = float(episode["base_contact_failed"][env_id])
        row["legacy_tilt_failed_episode_fraction"] = float(episode["legacy_tilt_failed"][env_id])
        row["base_contact_events"] = int((steps["base_contact"][:, env_id] & ~torch.nn.functional.pad(
            steps["base_contact"][:-1, env_id], (1, 0), value=False)).sum())
        row["base_contact_max_penetration_m"] = float(steps["base_penetration_m"][:, env_id].max())
        for failure_name in ("legacy_tilt_failure", "low_height_failure", "base_contact", "terminated", "truncated"):
            row[f"{failure_name}_fraction"] = float(steps[failure_name][:, env_id].float().mean())
        row["roll_failure"] = bool((roll[:, env_id].abs() > original_fall_deg).any())
        row["pitch_failure"] = bool((pitch[:, env_id].abs() > original_fall_deg).any())
        row["yaw_error_failure_90deg"] = bool((yaw_error[:, env_id].abs() > 90.0).any())
        row["max_abs_roll_deg"] = float(roll[:, env_id].abs().max())
        row["max_abs_pitch_deg"] = float(pitch[:, env_id].abs().max())
        row["max_abs_yaw_error_deg"] = float(yaw_error[:, env_id].abs().max())
        row["max_tilt_deg"] = float(tilt[:, env_id].max())
        row["event_step"] = event_step
        row["mass_event_load_count"] = len(matching_load)
        row["mass_event_unload_count"] = len(matching_unload)
        # Direction-specific hit fields are independent even when one scenario has multiple steps.
        for direction_name, events in (("load", matching_load), ("unload", matching_unload)):
            if not events:
                row.update({f"{direction_name}_first_hit_delay_s": None,
                            f"{direction_name}_confirmed_hit_delay_s": None,
                            f"{direction_name}_hit_by_1s": None, f"{direction_name}_hit_by_2s": None,
                            f"{direction_name}_target_mass_kg": None, f"{direction_name}_confirmed": False})
                continue
            direction_start, delta, event = events[0]
            later_events = [start for start, _, _ in matching_load + matching_unload if start > direction_start]
            segment_end = min(later_events, default=this_mass.numel())
            segment = torch.arange(this_mass.numel()) >= direction_start
            segment &= torch.arange(this_mass.numel()) < segment_end
            segment_stable = segment & (torch.arange(this_mass.numel()) >= direction_start + round(1.0 / dt))
            segment_error = (mean[:, env_id] - true_mass[:, env_id]).abs()
            for part_name, part_mask in (("post", metrics_mask & segment),
                                         ("stable", metrics_mask & segment_stable)):
                row[f"{direction_name}_mass_{part_name}_mae_kg"], row[f"{direction_name}_mass_{part_name}_frames"] = _selected_mean(
                    segment_error, part_mask)
                speed_mse, speed_frames = _selected_mean(xy_sq[:, env_id], part_mask)
                row[f"{direction_name}_speed_{part_name}_rmse_xy_mps"] = (
                    math.sqrt(max(0.0, speed_mse)) if speed_mse is not None else None)
                row[f"{direction_name}_speed_{part_name}_frames"] = speed_frames
            target = float(this_mass[min(direction_start, this_mass.numel() - 1)])
            first, confirmed, _ = _estimate_windows(steps, env_id, direction_start, target, 0.5,
                                                    stop_step=segment_end - 1,
                                                    publish_period_steps=publish_period)
            row.update({f"{direction_name}_first_hit_delay_s": first,
                        f"{direction_name}_confirmed_hit_delay_s": confirmed,
                        f"{direction_name}_hit_by_1s": confirmed is not None and confirmed <= 1.0,
                        f"{direction_name}_hit_by_2s": confirmed is not None and confirmed <= 2.0,
                        f"{direction_name}_target_mass_kg": target, f"{direction_name}_confirmed": confirmed is not None})
        pre_identified = False
        if matching_unload:
            unload_start, _, _ = matching_unload[0]
            prior_load = next((item for item in reversed(matching_load) if item[0] < unload_start), None)
            prior_step = prior_load[0] if prior_load is not None else 20
            prior_target = float(this_mass[max(0, unload_start - 1)])
            _, pre_confirmed, _ = _estimate_windows(steps, env_id, prior_step, prior_target, 0.5,
                                                    stop_step=unload_start - 1,
                                                    publish_period_steps=publish_period)
            pre_identified = pre_confirmed is not None
            row["unload_preidentified_5kg"] = pre_identified
            row["unload_unconditional_success"] = pre_identified and bool(row["unload_confirmed"])
            row["unload_unconditional_success_by_1s"] = pre_identified and bool(row["unload_hit_by_1s"])
            row["unload_unconditional_success_by_2s"] = pre_identified and bool(row["unload_hit_by_2s"])
            row["unload_in_band_by_1s"] = bool(row["unload_hit_by_1s"])
            row["unload_in_band_by_2s"] = bool(row["unload_hit_by_2s"])
            row["unload_conditional_success"] = bool(row["unload_confirmed"]) if pre_identified else None
            row["unload_conditional_success_by_1s"] = bool(row["unload_hit_by_1s"]) if pre_identified else None
            row["unload_conditional_success_by_2s"] = bool(row["unload_hit_by_2s"]) if pre_identified else None
            row["unload_conditional_denominator"] = int(pre_identified)
        else:
            row["unload_preidentified_5kg"] = None
            row["unload_unconditional_success"] = None
            row["unload_unconditional_success_by_1s"] = None
            row["unload_unconditional_success_by_2s"] = None
            row["unload_in_band_by_1s"] = None
            row["unload_in_band_by_2s"] = None
            row["unload_conditional_success"] = None
            row["unload_conditional_success_by_1s"] = None
            row["unload_conditional_success_by_2s"] = None
            row["unload_conditional_denominator"] = 0
        false_alarm_events = []
        disturbance_events = 0
        if not matching_load and not matching_unload:
            for index, event in nonmass_events:
                start_step = _event_step_for_env(event, env_id, env_count)
                if start_step is not None:
                    disturbance_events += 1
                    false_alarm_events.append(_false_alarm_on_event(steps, env_id, start_step, initial_mass,
                                                                     event["duration_steps"]))
        valid_false = [value for value in false_alarm_events if value is not None]
        row["constant_mass_disturbance_event_count"] = disturbance_events
        row["constant_mass_false_alarm_denominator"] = len(valid_false)
        row["constant_mass_false_alarm_count"] = sum(valid_false)
        row["constant_mass_false_alarm_fraction"] = float(np.mean(valid_false)) if valid_false else None
        for name in ("actor_batch_seconds", "gru_batch_seconds", "estimator_batch_seconds", "diagnostics_batch_seconds"):
            row[f"{name}_p99"] = _finite_p99(steps[name][:, env_id]) if name in steps else None
        for name in ("estimate_age_steps", "update_age_steps"):
            row[f"{name}_p99_s"] = (_finite_p99(steps[name][:, env_id].float()) * dt) if name in steps else None
        row["mass_event_true_denominator"] = int(event_step is not None)
        rows.append(row)
    return rows


def _maybe_float(value: Any) -> float | None:
    value = float(value)
    return value if math.isfinite(value) else None


def _comparison_role(run: dict, label: str) -> str:
    metadata = run.get("metadata", {})
    explicit = metadata.get("comparison_role")
    if explicit:
        role = str(explicit).lower()
        return {"candidate": "new", "new_wm": "new", "world_model_new": "new",
                "old_wm": "old", "fixed_zero": "fixed", "payload_fixed_zero": "fixed",
                "payload_gru": "gru", "payload_oracle": "oracle"}.get(role, role)
    value = (str(label) + " " + str(metadata.get("method", ""))).lower().replace("-", "_")
    label_head = str(label).lower().split("_", 1)[0]
    if len(label_head) > 1 and label_head[0] == "s" and label_head[1:].isdigit():
        return "new"
    for role, terms in (("oracle", ("oracle", "ground_truth")), ("fixed", ("fixed", "no_adaptation", "zero")),
                        ("gru", ("gru", "supervised")), ("old", ("old", "original", "baseline")),
                        ("new", ("new", "candidate", "belief", "world_model", "new_wm", "b0", "c0"))):
        if any(term in value for term in terms):
            return role
    return "other"


def _metric_plan(row: dict) -> tuple[list[str], list[str]]:
    identifiers = {"experiment", "scenario", "label", "role", "method", "control_family", "model_seed",
                   "seed", "episode_id", "denominator", "dt_s", "duration_s", "initial_true_mass_kg",
                   "initial_belief_kg", "initial_variance_kg2", "event_step", "event_time_s", "event_delta_kg",
                   "event_mass_before_kg", "event_mass_after_kg", "mass_event_count"}
    numeric = [key for key, value in row.items()
               if isinstance(value, (int, float, np.number)) and not isinstance(value, bool)
               and key not in identifiers and value is not None and math.isfinite(float(value))]
    categorical = ["scenario", "label", "role", "method", "control_family"]
    return numeric, categorical


def _summarize_numeric(rows: list[dict], key: str) -> dict:
    values = np.asarray([float(row[key]) for row in rows if row.get(key) is not None
                         and math.isfinite(float(row[key]))], dtype=np.float64)
    if values.size == 0:
        return {"mean": None, "std": None, "n": 0}
    return {"mean": float(values.mean()), "std": float(values.std()), "n": int(values.size)}


def _hierarchical_interval(pairs: list[tuple[dict, float]], *, seed: int, draws: int) -> dict:
    """按训练seed聚类、回合配对向量化bootstrap，避免逐次Python循环。"""
    values = np.asarray([value for _, value in pairs], dtype=np.float64)
    if not len(values):
        return {"n_pairs": 0, "mean": None, "std": None, "ci95": [None, None], "bootstrap_draws": draws}
    model_groups: dict[Any, list[float]] = defaultdict(list)
    for row, value in pairs:
        model_groups[row.get("model_seed")].append(float(value))
    blocks = list(model_groups.values())
    cluster_count = len(blocks)
    lengths = np.asarray([len(block) for block in blocks], dtype=np.int64)
    width = int(lengths.max())
    matrix = np.full((cluster_count, width), np.nan, dtype=np.float64)
    for index, block in enumerate(blocks):
        matrix[index, :len(block)] = block
    generator = np.random.default_rng(seed)
    selected_clusters = generator.integers(0, cluster_count, size=(draws, cluster_count))
    selected_lengths = lengths[selected_clusters]
    episode_indices = (generator.random((draws, cluster_count, width))
                       * selected_lengths[:, :, None]).astype(np.int64)
    sampled = matrix[selected_clusters[:, :, None], episode_indices]
    samples = np.nanmean(sampled, axis=(1, 2))
    return {"n_pairs": int(values.size), "n_model_seeds": int(cluster_count), "mean": float(values.mean()),
            "std": float(values.std()), "ci95": [float(np.quantile(samples, .025)), float(np.quantile(samples, .975))],
            "bootstrap_draws": draws}

def summarize_rows(rows: list[dict], bootstrap_seed: int = 2125, bootstrap_draws: int = 5000) -> dict:
    """汇总不筛失败的逐环境行及同scenario/model-seed/episode的成对指标差。"""
    if bootstrap_draws < 1:
        raise ValueError("Bootstrap draw count must be positive")
    rows = [{**row, "role": {"original": "old", "candidate": "new", "new_actor": "new"}.get(
        str(row.get("role", "other")).lower(), str(row.get("role", "other")).lower())} for row in rows]
    groups = defaultdict(list)
    for row in rows:
        groups[(row["experiment"], row["scenario"], row["label"], row.get("role", "other"))].append(row)
    grouped = []
    for identity, block in sorted(groups.items(), key=lambda item: tuple(map(str, item[0]))):
        numeric, _ = _metric_plan(block[0])
        aggregate = {name: _summarize_numeric(block, name) for name in numeric}
        failures = sum(bool(row["failed"]) for row in block)
        aggregate.update({"episode_denominator": len(block), "failed_episodes": failures,
                          "failure_fraction": failures / len(block),
                          "unload_unconditional_successes": sum(bool(row.get("unload_unconditional_success")) for row in block),
                          "unload_unconditional_denominator": sum(row.get("mass_event_unload_count", 0) > 0 for row in block),
                          "unload_unconditional_success_fraction": (
                              sum(bool(row.get("unload_unconditional_success")) for row in block) /
                              max(1, sum(row.get("mass_event_unload_count", 0) > 0 for row in block))),
                          "unload_conditional_successes": sum(bool(row.get("unload_conditional_success")) for row in block),
                          "unload_conditional_denominator": sum(row.get("unload_conditional_denominator", 0) for row in block),
                          "unload_conditional_success_fraction": (
                              sum(bool(row.get("unload_conditional_success")) for row in block) /
                              max(1, sum(row.get("unload_conditional_denominator", 0) for row in block))),
                          "unload_conditional_by_1s_successes": sum(
                              bool(row.get("unload_conditional_success_by_1s")) for row in block),
                          "unload_conditional_by_1s_denominator": sum(
                              row.get("unload_conditional_denominator", 0) for row in block),
                          "unload_conditional_by_2s_successes": sum(
                              bool(row.get("unload_conditional_success_by_2s")) for row in block),
                          "unload_conditional_by_2s_denominator": sum(
                              row.get("unload_conditional_denominator", 0) for row in block),
                          "load_confirmed_by_1s_successes": sum(bool(row.get("load_hit_by_1s")) for row in block),
                          "load_confirmed_by_1s_denominator": sum(row.get("mass_event_load_count", 0) > 0 for row in block),
                          "load_confirmed_by_2s_successes": sum(bool(row.get("load_hit_by_2s")) for row in block),
                          "load_confirmed_by_2s_denominator": sum(row.get("mass_event_load_count", 0) > 0 for row in block),
                          "unload_confirmed_by_1s_successes": sum(bool(row.get("unload_unconditional_success_by_1s")) for row in block),
                          "unload_confirmed_by_1s_denominator": sum(row.get("mass_event_unload_count", 0) > 0 for row in block),
                          "unload_confirmed_by_2s_successes": sum(bool(row.get("unload_unconditional_success_by_2s")) for row in block),
                          "unload_confirmed_by_2s_denominator": sum(row.get("mass_event_unload_count", 0) > 0 for row in block),
                          "unload_preidentified_5kg_count": sum(bool(row.get("unload_preidentified_5kg")) for row in block),
                          "unload_preidentified_5kg_denominator": sum(row.get("mass_event_unload_count", 0) > 0 for row in block),
                          "constant_mass_disturbance_event_denominator": sum(
                              row.get("constant_mass_disturbance_event_count", 0) for row in block),
                          "constant_mass_false_alarm_evaluable_denominator": sum(
                              row.get("constant_mass_false_alarm_denominator", 0) for row in block),
                          "constant_mass_false_alarm_count": sum(
                              row.get("constant_mass_false_alarm_count", 0) for row in block),
                          "load_confirmed_by_1s_fraction": (
                              sum(bool(row.get("load_hit_by_1s")) for row in block) /
                              max(1, sum(row.get("mass_event_load_count", 0) > 0 for row in block))),
                          "load_confirmed_by_2s_fraction": (
                              sum(bool(row.get("load_hit_by_2s")) for row in block) /
                              max(1, sum(row.get("mass_event_load_count", 0) > 0 for row in block))),
                          "unload_confirmed_by_1s_fraction": (
                              sum(bool(row.get("unload_unconditional_success_by_1s")) for row in block) /
                              max(1, sum(row.get("mass_event_unload_count", 0) > 0 for row in block))),
                          "unload_confirmed_by_2s_fraction": (
                              sum(bool(row.get("unload_unconditional_success_by_2s")) for row in block) /
                              max(1, sum(row.get("mass_event_unload_count", 0) > 0 for row in block)))})
        grouped.append({"experiment": identity[0], "scenario": identity[1], "label": identity[2],
                        "role": identity[3], "aggregate": aggregate})

    controls = defaultdict(lambda: defaultdict(list))
    cross_family = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = (row["experiment"], row["scenario"], row.get("control_family"), row["seed"], row["episode_id"])
        controls[key][row.get("role", "other")].append(row)
        # Cross-controller comparisons pair on scenario/evaluation randomness; training
        # seeds differ by design and are retained as bootstrap clusters, not matched IDs.
        cross_key = (row["experiment"], row["scenario"], row["seed"], row["episode_id"])
        cross_family[cross_key][(row.get("role", "other"), row.get("control_family"))].append(row)
    contrasts = (("new", "fixed"), ("new", "gru"), ("oracle", "fixed"))
    paired_rows = []
    pair_values: dict[tuple, dict[str, list[tuple[dict, float]]]] = defaultdict(lambda: defaultdict(list))
    for key, alternatives in controls.items():
        for candidate_role, reference_role in contrasts:
            for candidate in alternatives.get(candidate_role, []):
                references = [reference for reference in alternatives.get(reference_role, [])
                              if reference.get("model_seed") in (None, candidate.get("model_seed"))]
                for reference in references:
                    for metric in ("speed_rmse_xy_all", "speed_rmse_xy_alive", "speed_rmse_vx_all",
                                   "mean_kg_post_mae_all", "mean_kg_stable_mae_all", "roll_abs_mean_deg_all",
                                   "pitch_abs_mean_deg_all", "tilt_mean_deg_all", "action_energy_all",
                                   "failed_episode_fraction", "base_contact_failed_episode_fraction",
                                   "legacy_tilt_failed_episode_fraction"):
                        if candidate.get(metric) is None or reference.get(metric) is None:
                            continue
                        difference = float(candidate[metric]) - float(reference[metric])
                        pair_identity = (key[0], key[1], key[2], candidate_role, reference_role, metric,
                                         candidate["label"], reference["label"])
                        pair_values[pair_identity]["pairs"].append((candidate, difference))
                        if metric == "speed_rmse_xy_all" and float(reference[metric]) != 0:
                            pair_values[pair_identity]["percentage"].append(
                                (candidate, 100.0 * difference / float(reference[metric])))
    for key, alternatives in cross_family.items():
        new_rows = [(label_family, row) for (role, label_family), block in alternatives.items()
                    if role == "new" for row in block]
        old_rows = [(label_family, row) for (role, label_family), block in alternatives.items()
                    if role == "old" for row in block]
        for new_family, candidate in new_rows:
            for old_family, reference in old_rows:
                for metric in ("speed_rmse_xy_all", "speed_rmse_xy_alive", "speed_rmse_vx_all",
                               "roll_abs_mean_deg_all", "pitch_abs_mean_deg_all", "tilt_mean_deg_all",
                               "action_energy_all", "failed_episode_fraction", "base_contact_failed_episode_fraction"):
                    if candidate.get(metric) is None or reference.get(metric) is None:
                        continue
                    difference = float(candidate[metric]) - float(reference[metric])
                    pair_identity = (key[0], key[1], f"cross_family:{new_family}:{old_family}",
                                     "new", "old", metric, candidate["label"], reference["label"])
                    pair_values[pair_identity]["pairs"].append((candidate, difference))
                    if metric == "speed_rmse_xy_all" and float(reference[metric]) != 0:
                        pair_values[pair_identity]["percentage"].append(
                            (candidate, 100.0 * difference / float(reference[metric])))
    for identity, measures in sorted(pair_values.items(), key=lambda item: tuple(map(str, item[0]))):
        aggregate = _hierarchical_interval(measures["pairs"], seed=bootstrap_seed, draws=bootstrap_draws)
        if measures.get("percentage"):
            aggregate["relative_change_percent"] = _hierarchical_interval(
                measures["percentage"], seed=bootstrap_seed + 1, draws=bootstrap_draws)
        paired_rows.append({"experiment": identity[0], "scenario": identity[1], "control_family": identity[2],
                            "candidate_role": identity[3], "reference_role": identity[4], "metric": identity[5],
                            "candidate_label": identity[6], "reference_label": identity[7],
                            "difference_candidate_minus_reference": aggregate})
    return {"groups": grouped, "paired": paired_rows,
            "bootstrap": {"seed": bootstrap_seed, "draws": bootstrap_draws,
                          "resampling": "model seed clusters, then paired episode differences within each sampled model seed",
                          "pair_key": ["experiment", "scenario", "control_family", "model_seed", "seed", "episode_id"],
                          "failure_policy": "all assigned episodes remain in denominator; survivor-only metrics have explicit alive frame counts"}}
