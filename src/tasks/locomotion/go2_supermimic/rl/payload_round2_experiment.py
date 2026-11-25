# Copyright (c) 2026-2027 zh
"""内容：第二轮仿真实验编排、留出滤波标定和逐回合产物。"""

from __future__ import annotations

from copy import deepcopy
import csv
from dataclasses import asdict, replace
from functools import partial
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from agents.supermimic.policy import Critic

from .checkpoints import build_playback_policy, load_playback_source
from .online_payload import BeliefActorAdapter, OnlineMassEstimator
from .payload_round2_eval import Round2Event, Round2Scenario, replay_fixed_log, run_closed_loop, standard_scenarios
from .payload_round2_filter import FILTER_OPTIONS, Round2MassEstimator
from .payload_round2_model import load_world
from .playback import make_playback
from .runner import algorithm_config


TASK_ID = "Unitree-Go2-SuperMimic-Flat"


def _json(path: Path, data) -> None:
    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return [clean(v) for v in value]
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    path.write_text(json.dumps(clean(data), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        keys = dict.fromkeys(key for row in rows for key in row)
        writer = csv.DictWriter(stream, fieldnames=list(keys))
        writer.writeheader()
        writer.writerows(rows)


def _save(path: Path, item) -> None:
    temporary = path.with_suffix(".pt.tmp")
    torch.save(item, temporary)
    temporary.replace(path)


def _policy_bundle(path: Path, device: str):
    source = load_playback_source(TASK_ID, path)
    env, _ = make_playback(TASK_ID, checkpoint_file=path, num_envs=1, device=device,
                           no_terminations=True, payload_context=True)
    try:
        actor = build_playback_policy(source, env.adapter)
        task = env.adapter.task
        algorithm = algorithm_config(source.cfg)
        spec = source.checkpoint["spec"]
        critic = Critic(spec["privileged_dim"], algorithm.critic_hidden).to(device)
        critic.load_state_dict(source.checkpoint["critic"], strict=True)
        return actor, task, critic.eval().requires_grad_(False), algorithm
    finally:
        env.close()


def _legacy_actor(actor, critic, checkpoint, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    adapter = BeliefActorAdapter(deepcopy(actor)).to(device)
    adapter.actor.load_state_dict(state["actor"], strict=True)
    adapter.source_actor.load_state_dict(state["source_actor"], strict=True)
    saved_critic = deepcopy(critic)
    saved_critic.load_state_dict(state["critic"], strict=True)
    return adapter.eval().requires_grad_(False), saved_critic, state["updates"]


def _run_saved(output, label, policy, scenario, *, method, seed, num_envs, device, model_seed=None,
               record_histories=False, **kwargs):
    target = output / scenario.name / label
    target.mkdir(parents=True, exist_ok=True)
    filename = f"seed_{seed}" if model_seed is None else f"model_{model_seed}_seed_{seed}"
    path = target / f"{filename}.pt"
    if path.is_file():
        return torch.load(path, map_location="cpu", weights_only=True)
    run = run_closed_loop(policy, scenario, method=method, seed=seed, num_envs=num_envs, device=device,
                          record_histories=record_histories, **kwargs)
    run["metadata"]["label"] = label
    run["metadata"]["model_seed"] = model_seed
    _save(path, run)
    return run


def _legacy_models(paths, device):
    world = load_world(paths["legacy_world_model"], device)
    payload = _policy_bundle(paths["payload_policy"], device)
    return world, payload


def run_baseline(paths, config, output, device):
    """原生策略及原质量策略的恒载和双向阶跃控制对照。"""
    directory = output / "baseline"
    evaluation = config["evaluation"]
    old = load_world(paths["legacy_world_model"], device)
    for scenario in standard_scenarios():
        for seed in evaluation["classic_seeds"]:
            common = dict(seed=seed, num_envs=evaluation["num_envs"], device=device, measure_timing=False)
            _run_saved(directory, "original", paths["original_policy"], scenario, method="baseline", **common)
            for label, method in (("fixed", "fixed"), ("oracle", "oracle"), ("gru", "gru"), ("old", "world_model")):
                _run_saved(directory, label, paths["payload_policy"], scenario, method=method,
                           world_model=old if label == "old" else None,
                           world_target_coordinate="physical" if label == "old" else "encoder",
                           record_histories=label == "gru" and seed == evaluation["classic_seeds"][0],
                           record_diagnostics=False, **common)
        print(f"Baseline complete: {scenario.name}", flush=True)


def _first_update_paths(directory: Path) -> list[Path]:
    files = sorted(directory.glob("belief_actor_update_*.pt"))
    final = directory / "belief_actor.pt"
    if not files or not final.is_file():
        raise FileNotFoundError(f"Missing reconstructed checkpoints at {directory}")
    last = torch.load(files[-1], map_location="cpu", weights_only=True)["updates"]
    final_update = torch.load(final, map_location="cpu", weights_only=True)["updates"]
    return files + ([final] if final_update != last else [])


def run_legacy_curve(paths, config, output, device):
    """在等初值仿真上比较零步和训练中的旧策略及 P 输入。"""
    directory = output / "legacy_curve"
    directory.mkdir(exist_ok=True)
    old, (actor, task, initial_critic, _) = _legacy_models(paths, device)
    eval_cfg = config["evaluation"]
    scenario = standard_scenarios()[2]
    stage_b = _first_update_paths(output / "legacy_b")
    stage_c = _first_update_paths(output / "legacy_c")
    stage_0, _, _ = _legacy_actor(actor, initial_critic, stage_b[0], device)
    old_b, _, _ = _legacy_actor(actor, initial_critic, paths["legacy_belief_actor_b"], device)
    stage_c0, _, _ = _legacy_actor(actor, initial_critic, stage_c[0], device)
    target_scale = torch.tensor([task.cfg.control.action_scales[joint] for joint in ("hip", "thigh", "calf")] * 4,
                                device=device)
    parity = {}
    for seed in eval_cfg["diagnostic_seeds"]:
        common = dict(seed=seed, num_envs=eval_cfg["num_envs"], device=device, measure_timing=False,
                      payload_context=True)
        oracle = _run_saved(directory, "payload_oracle", paths["payload_policy"], scenario, method="oracle",
                            record_histories=True, critic_override=lambda state: initial_critic(task.privileged(state)),
                            variance_override=0.02, **common)
        report = {}
        history = oracle["steps"]["actor_history"][:-1:4].flatten(0, 1).to(device)
        for mass in (0.0, 2.5, 5.0, 6.0):
            mean = history.new_full((len(history),), mass)
            with torch.no_grad():
                native = actor.forward_with_embodiment(history, mean)
                adapted = stage_0.forward_belief(history, mean, torch.full_like(mean, 0.02))
                difference = native - adapted
                c_low = stage_c0.forward_belief(history, mean, torch.full_like(mean, 0.02))
                c_high = stage_c0.forward_belief(history, mean, torch.full_like(mean, 9))
                pre_c = old_b.forward_belief(history, mean, torch.full_like(mean, 0.02))
            report[str(mass)] = {"B0_action_max_abs": difference.abs().max().item(),
                                 "B0_goal_max_abs_rad": (difference * target_scale).abs().max().item(),
                                 "C0_action_max_abs": (c_low - pre_c).abs().max().item(),
                                 "C0_P_action_rms": (c_low - c_high).square().mean().sqrt().item()}
        parity[str(seed)] = report
        if max(row["B0_action_max_abs"] for row in report.values()) >= 1e-5:
            raise RuntimeError("B0 failed FP32 action parity")
        for stage, files in (("B", stage_b), ("C", stage_c)):
            for path in files:
                candidate, critic, update = _legacy_actor(actor, initial_critic, path, device)
                options = {"actor_override": candidate,
                           "critic_override": lambda state: critic(task.privileged(state))}
                label = f"{stage}_{update:05d}"
                loop = _run_saved(directory, label + "_oracle", paths["payload_policy"], scenario, method="oracle",
                                  variance_override=0.02, **options, **common)
                if stage == "B" and update == 0:
                    difference = oracle["steps"]["encoder_target_issued"][:20] - loop["steps"]["encoder_target_issued"][:20]
                    parity[str(seed)]["rollout_first_20_goal_max_abs_rad"] = difference.abs().max().item()
                    parity[str(seed)]["rollout_first_20_velocity_max_abs_mps"] = (
                        oracle["steps"]["tracking_velocity"][:21] - loop["steps"]["tracking_velocity"][:21]
                    ).abs().max().item()
                if stage == "C":
                    _run_saved(directory, label + "_old", paths["payload_policy"], scenario, method="world_model",
                               world_model=old, world_target_coordinate="physical", record_diagnostics=False, **options, **common)
                    if path in (files[0], files[-1]):
                        _run_saved(directory, label + "_oracle_high_P", paths["payload_policy"], scenario,
                                   method="oracle", variance_override=9.0, **options, **common)
        print(f"Legacy training checkpoints evaluated at seed {seed}", flush=True)
    _json(directory / "initialization_parity.json", parity)


def _disturbances(*, event_step=150, prefix=""):
    return (
        Round2Scenario(prefix + "push_5kg", initial_mass_kg=5.0,
                       events=(Round2Event(event_step, "push_force", (0.0, 85.0, 0.0), duration_steps=8),)),
        Round2Scenario(prefix + "low_friction_5kg", initial_mass_kg=5.0,
                       events=(Round2Event(event_step, "friction", 0.35),)),
        Round2Scenario(prefix + "delay_5kg", initial_mass_kg=5.0,
                       events=(Round2Event(event_step, "delay", 1),)),
        Round2Scenario(prefix + "standing_0_to_5kg", command=(0.0, 0.0, 0.0),
                       events=(Round2Event(event_step, "mass_delta", 5.0),)),
    )


def _configured_estimator(name):
    settings = FILTER_OPTIONS[name]
    return OnlineMassEstimator if settings is None else partial(Round2MassEstimator, config=settings)


def _next_window_gain(run, replay, model):
    """比较更新前后预测同一个独立未来窗的残差，离线排除跨载荷事件的窗口。"""
    source = run["steps"]
    valid = replay["update_valid"] & replay["update_accepted"]
    t, idx = valid.nonzero(as_tuple=True)
    keep = t + 4 < len(source["time_s"])
    t, idx = t[keep], idx[keep]
    offsets = torch.arange(4)
    truth = source["true_mass_kg"]
    stable = (truth[t - 4, idx] - truth[t + 3, idx]).abs() < 1e-5
    stable &= source["alive"][t + 4, idx]
    t, idx = t[stable], idx[stable]
    if not len(t):
        return {"next_count": 0, "next_improved": 0, "next_relative_gain_sum": 0.0}
    device = model.sensor_scale.device
    history = source["world_history"][t, idx].to(device)
    actions = source["encoder_target_applied"][t[:, None] + offsets, idx[:, None]].to(device)
    observed = source["sensor"][t[:, None] + offsets + 1, idx[:, None]].to(device)
    before, after = (replay[key][t, idx].to(device) for key in ("update_prior_mean_kg", "mean_kg"))
    if model.action_coordinates == "physical":
        bias = run["metadata"]["physics"]["encoder_bias"][idx].to(device)[:, None, :]
        history = torch.cat((history[..., :30], history[..., 30:] - bias), dim=-1)
        actions = actions - bias
    with torch.no_grad():
        costs = [((model.predict_window(history, actions, mass) - observed) / model.residual_scale)
                 .square().mean((1, 2)) for mass in (before, after)]
        relative = (costs[0] - costs[1]) / costs[0].clamp_min(1e-8)
    return {"next_count": len(t), "next_improved": int((relative > 0).sum()),
            "next_relative_gain_sum": relative.sum().item()}


def _run_replay(directory, label, run, model, *, setting, device, initial=(0.0, 1.0), timing=True, diagnostics=True):
    name = run["metadata"]["scenario"]["name"]
    seed = run["metadata"]["seed"]
    path = directory / name / label / f"seed_{seed}.pt"
    if path.is_file():
        return torch.load(path, map_location="cpu", weights_only=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    estimates = replay_fixed_log(run, model, device=device, estimator_factory=_configured_estimator(setting),
                                 initial_belief_kg=initial[0], initial_variance_kg2=initial[1],
                                 target_coordinate=model.action_coordinates, measure_timing=timing,
                                 record_diagnostics=diagnostics)
    _save(path, estimates)
    return estimates


def _calibration_cost(run, replay):
    steps = run["steps"]
    event = run["metadata"]["event_start_steps"][0]
    valid = steps["alive"] & steps["finite"] & steps["has_action"]
    offset = torch.arange(len(steps["alive"]))[:, None] - event
    error = (replay["mean_kg"] - steps["true_mass_kg"]).abs()
    mass_event = run["metadata"]["scenario"]["events"][0]["kind"] == "mass_delta"
    if mass_event:
        # 卸载前后都要准确，避免初始 0 kg 的结果得到虚高分。
        stable = valid & ((offset >= 50) | ((offset < 0) & (offset >= -50)))
        return error[stable].mean().item()
    before = replay["mean_kg"][(event - 1), torch.arange(len(event))]
    windows = ((replay["mean_kg"] - before).abs() > 1.0)[::4]
    post = offset[::4] >= 0
    false = (windows[1:] & windows[:-1] & post[:-1]).any(dim=0)
    return 2.0 * false.float().mean().item()


def _selected_paths(output):
    fit = json.loads((output / "world_model" / "training_summary.json").read_text())
    return {int(seed): (Path(row["path"]), row) for seed, row in fit["selected"].items()}


def run_calibration(paths, config, output, device):
    directory = output / "calibration"
    directory.mkdir(exist_ok=True)
    eval_cfg = config["evaluation"]
    scenarios = [replace(s, name="cal_" + s.name) for s in standard_scenarios(event_step=143)[2:]]
    scenarios.append(_disturbances(event_step=143, prefix="cal_")[0])
    runs = []
    for scenario in scenarios:
        for seed in eval_cfg["calibration_seeds"]:
            runs.append(_run_saved(directory / "carrier", "gru", paths["payload_policy"], scenario, method="gru",
                                   seed=seed, num_envs=eval_cfg["num_envs"], device=device, record_histories=True,
                                   measure_timing=False))
    summary, selected = [], {}
    for seed, (checkpoint, dev) in _selected_paths(output).items():
        model = load_world(checkpoint, device)
        scores = []
        for option in FILTER_OPTIONS:
            costs, future = [], []
            for run in runs:
                replay = _run_replay(directory / "replay", f"s{seed}_{option}", run, model, setting=option,
                                     device=device, timing=False, diagnostics=False)
                costs.append(_calibration_cost(run, replay))
                future.append(_next_window_gain(run, replay, model))
            count = sum(row["next_count"] for row in future)
            gain = sum(row["next_relative_gain_sum"] for row in future)
            row = {"model_seed": seed, "filter": option, "score": float(np.mean(costs)),
                   "next_gain_mean": gain / count if count else None,
                   "next_improved": sum(row["next_improved"] for row in future), "next_count": count}
            scores.append(row)
            summary.append(row)
        winner = min(scores, key=lambda row: (row["score"], -(row["next_gain_mean"] or 0)))
        selected[seed] = {"filter": winner["filter"], "checkpoint": str(checkpoint),
                          "passed_development": dev["passed_development"]}
        print(f"Calibration complete: seed {seed}, {winner['filter']}", flush=True)
    _csv(directory / "filter_calibration.csv", summary)
    _json(directory / "filter_selection.json", {
        "models": selected,
        "options": {name: None if cfg is None else asdict(cfg) for name, cfg in FILTER_OPTIONS.items()},
        "seeds": eval_cfg["calibration_seeds"], "scenarios": [asdict(scenario) for scenario in scenarios],
    })


def _blind_scenarios():
    main = [replace(s, name="blind_" + s.name) for s in standard_scenarios(event_step=163)]
    main.extend(_disturbances(event_step=163, prefix="blind_"))
    main.extend((
        Round2Scenario("blind_mid_load_turn", command=(0.63, 0.04, 0.28), initial_mass_kg=0.75,
                       events=(Round2Event(127, "mass_delta", 2.75),)),
        Round2Scenario("blind_mid_unload_turn", command=(0.42, -0.08, -0.26), initial_mass_kg=4.25,
                       events=(Round2Event(171, "mass_delta", -2.5),)),
        Round2Scenario("blind_unknown_wide_prior", command=(0.57, 0.0, 0.12), initial_mass_kg=3.65),
    ))
    return main


def _backend_parity(run, path, option, actor, output, device):
    if not device.startswith("cuda"):
        return
    gpu = load_world(path, device)
    cpu = load_world(path, "cpu")
    log = run["steps"]
    # 同一政策历史、相同低层动作和真实传感器，窗口起点已完成 20 帧暖机。
    h = log["world_history"][40, :4]
    u = log["encoder_target_applied"][40:44, :4].transpose(0, 1)
    y = log["sensor"][41:45, :4].transpose(0, 1)
    policy_history = log["actor_history"][44, :4]
    prior = torch.linspace(0, 4, len(h))
    outputs = []
    for model, target_device in ((cpu, "cpu"), (gpu, device)):
        m = prior.to(target_device)
        estimator = _configured_estimator(option)(model, len(m), target_device, initial_mean=0, initial_variance=1)
        estimator.mean.copy_(m)
        history, actions, measured = (value.to(target_device) for value in (h, u, y))
        with torch.no_grad():
            prediction, jacobian = torch.func.jvp(lambda mass: model.predict_window(history, actions, mass),
                                                  (m,), (torch.ones_like(m),))
            for _ in range(2):
                estimator.update(history, actions, measured)
            adapted_actor = deepcopy(actor).to(target_device)
            action = adapted_actor.forward_with_embodiment(policy_history.to(target_device), estimator.mean)
        outputs.append([item.cpu() for item in (prediction, jacobian, estimator.mean, estimator.variance, action)])
    names = ("prediction", "mass_jvp", "mean", "variance", "action")
    differences = {name: (a - b).abs().max().item() for name, a, b in zip(names, *outputs, strict=True)}
    _json(output, {"max_abs_cuda_cpu": differences, "shape_history": list(h.shape),
                   "finite": all(t.isfinite().all().item() for sequence in outputs for t in sequence)})


def run_blind(paths, config, output, device):
    directory = output / "blind"
    directory.mkdir(exist_ok=True)
    settings = json.loads((output / "calibration" / "filter_selection.json").read_text())
    eval_cfg = config["evaluation"]
    scenarios = _blind_scenarios()
    _json(directory / "protocol.json", {"scenarios": [asdict(scenario) for scenario in scenarios],
                                       "seeds": eval_cfg["blind_seeds"], "seeds_fit": settings["models"],
                                       "num_envs": eval_cfg["num_envs"], "paired_actor_variance": 1.0})
    old = load_world(paths["legacy_world_model"], device)
    models = {int(seed): (load_world(Path(row["checkpoint"]), device), row) for seed, row in settings["models"].items()}
    for scenario in scenarios:
        initial = (3.0, 9.0) if scenario.name == "blind_unknown_wide_prior" else (0.0, 1.0)
        unloaded = any(event.kind == "mass_delta" and event.value < 0 for event in scenario.events)
        for seed in eval_cfg["blind_seeds"]:
            common = dict(seed=seed, num_envs=eval_cfg["num_envs"], device=device,
                          initial_belief_kg=initial[0], initial_variance_kg2=initial[1], variance_override=1.0)
            carrier = _run_saved(directory / "closed", "gru", paths["payload_policy"], scenario, method="gru",
                                 record_histories=True, **common)
            _run_replay(directory / "replay", "old", carrier, old, setting="legacy_gate", device=device, initial=initial)
            control_cases = scenario.name in {"blind_constant_0kg", "blind_constant_5kg", "blind_step_0_to_5kg",
                                             "blind_step_5_to_0kg", "blind_push_5kg",
                                             "blind_mid_load_turn", "blind_mid_unload_turn"}
            if control_cases:
                _run_saved(directory / "closed", "original", paths["original_policy"], scenario,
                           method="baseline", **common)
                for label, method in (("fixed", "fixed"), ("oracle", "oracle"), ("old", "world_model")):
                    _run_saved(directory / "closed", label, paths["payload_policy"], scenario, method=method,
                               world_model=old if label == "old" else None,
                               world_target_coordinate="physical" if label == "old" else "encoder", **common)
            for model_seed, (model, spec) in models.items():
                _run_replay(directory / "replay", f"new_s{model_seed}", carrier, model, setting=spec["filter"],
                            device=device, initial=initial)
                if control_cases:
                    _run_saved(directory / "closed", "new", paths["payload_policy"], scenario, method="world_model",
                               model_seed=model_seed, world_model=model, estimator_factory=_configured_estimator(spec["filter"]),
                               **common)
                    if unloaded:
                        _run_saved(directory / "closed", "frozen", paths["payload_policy"], scenario, method="frozen",
                                   model_seed=model_seed, world_model=model,
                                   estimator_factory=_configured_estimator(spec["filter"]), **common)
            if scenario == scenarios[2] and seed == eval_cfg["blind_seeds"][0]:
                actor, _, _, _ = _policy_bundle(paths["payload_policy"], device)
                for model_seed, (_, spec) in models.items():
                    _backend_parity(carrier, Path(spec["checkpoint"]), spec["filter"], actor,
                                    directory / f"fp32_parity_s{model_seed}.json", device)
        print(f"Blind evaluation complete: {scenario.name}", flush=True)


def _summaries_from_runs(root, experiment, rows):
    """加载每个场景的完整原始episode张量，只在离线汇总阶段派生统计。"""
    from .payload_round2_metrics import episode_rows
    if not root.exists():
        return
    for path in sorted(root.rglob("*.pt")):
        try:
            run = torch.load(path, map_location="cpu", weights_only=True)
        except (KeyError, TypeError):
            continue
        if not isinstance(run, dict) or run.get("metadata", {}).get("format") != "go2_payload_round2_run_v1":
            continue
        label = run["metadata"].get("label", path.parent.name)
        model_seed = run["metadata"].get("model_seed")
        rows.extend(episode_rows(run, experiment, label, model_seed=model_seed))


def summarize(output, config):
    """导出长表、配对区间和清单，包含失败回合以及方法有效分母。"""
    from .payload_round2_metrics import episode_rows, summarize_rows

    rows = []
    _summaries_from_runs(output / "baseline", "round1_reproduction", rows)
    _summaries_from_runs(output / "legacy_curve", "legacy_controller_path", rows)
    _summaries_from_runs(output / "blind" / "closed", "locked_blind_closed_loop", rows)
    for directory, experiment in ((output / "blind" / "closed", "locked_blind_fixed_log"),):
        if not directory.exists():
            continue
        estimate_roots = [(directory.parent / "replay", directory)]
        for replay_root, carrier_root in estimate_roots:
            if not replay_root.exists():
                continue
            for carrier_path in sorted(carrier_root.rglob("*.pt")):
                try:
                    run = torch.load(carrier_path, map_location="cpu", weights_only=True)
                except (KeyError, TypeError):
                    continue
                if run.get("metadata", {}).get("format") != "go2_payload_round2_run_v1":
                    continue
                scenario = run["metadata"]["scenario"]["name"]
                seed = run["metadata"]["seed"]
                carrier_label = run["metadata"].get("label", carrier_path.parent.name)
                if carrier_label != "gru":
                    continue
                replay_paths = replay_root / scenario
                for candidate in sorted(replay_paths.glob(f"*/seed_{seed}.pt")):
                    estimate = torch.load(candidate, map_location="cpu", weights_only=True)
                    model_label = candidate.parent.name
                    if model_label.startswith("s") and "_" in model_label:
                        model_seed = int(model_label[1:].split("_", 1)[0])
                    else:
                        model_seed = None
                    rows.extend(episode_rows(run, experiment, model_label, estimate, model_seed=model_seed))
                rows.extend(episode_rows(run, experiment, carrier_label, model_seed=run["metadata"].get("model_seed")))
    from .payload_round2_metrics import _comparison_role
    for row in rows:
        role = row["role"]
        label = row["label"].lower()
        if label.startswith("original"):
            role = "original"
        elif label.startswith("fixed"):
            role = "fixed"
        elif label.startswith("oracle"):
            role = "oracle"
        elif label.startswith("gru"):
            role = "gru"
        elif label.startswith("old"):
            role = "old"
        elif label.startswith("new"):
            role = "new"
        elif label.startswith("frozen"):
            role = "frozen"
        row["role"] = role
    output.mkdir(exist_ok=True, parents=True)
    _csv(output / "episode_metrics.csv", rows)
    summary = summarize_rows(rows, config["evaluation"]["bootstrap_seed"],
                             config["evaluation"]["bootstrap_draws"])
    _json(output / "experiment_summary.json", summary)
    inventory = []
    for path in sorted(output.rglob("*")):
        if not path.is_file() or path.name in ("artifact_inventory.json",):
            continue
        inventory.append({"path": str(path.relative_to(output)), "bytes": path.stat().st_size})
    _json(output / "artifact_inventory.json", {"configuration": str((Path(__file__).resolve().parents[5] / "configs/go2_supermimic_payload_round2.json").resolve()),
                                                "experiments": inventory, "episode_rows": len(rows),
                                                "git_revision": __import__("subprocess").check_output(
                                                    ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[5], text=True).strip()})
    print(f"Summarized {len(rows)} per-episode metrics rows", flush=True)


def run_control_model(paths, config, output, device, probes):
    """用独立成对动作重放决定候选世界模型的控制梯度是否可用。"""
    from .payload_round2_control import diagnose_control_rollouts

    directory = output / "control_model"
    directory.mkdir(exist_ok=True)
    _, (actor, task, critic, algorithm) = _legacy_models(paths, device)
    selected = _selected_paths(output)
    candidates = {"legacy": paths["legacy_world_model"],
                  **{f"s{seed}": checkpoint for seed, (checkpoint, _) in selected.items()}}
    manifest = {"source_data": str((output / "walking_data/walking_seed310_1024.pt").resolve()),
                "trajectory_groups": probes["group"].unique().tolist(), "critic": "payload_policy/critic",
                "task_checkpoint": str(paths["payload_policy"].resolve()), "direction_threshold": 0.5,
                "zero_residual_train_gate": "4-step direction agreement lower bootstrap 95% > 0.50 and no >5% roll RMSE increase"}
    _json(directory / "protocol.json", manifest)
    results = {}
    for name, path in candidates.items():
        model = load_world(path, device)
        summary, detail = diagnose_control_rollouts(
            model, task, probes, critic=critic, gamma=algorithm.gamma, horizons=(1, 2, 4, 8, 32),
            action_coordinates=model.action_coordinates, bootstrap_samples=5000,
        )
        summary["input"] = {"world_model": str(path.resolve()), "update": torch.load(
            path, map_location="cpu", weights_only=True).get("update"),
            "action_coordinates": model.action_coordinates, "probe_count": len(probes["group"]),
            "mother_group_count": len(probes["group"].unique())}
        serialized = {}
        for horizon, values in summary["horizons"].items():
            no_value = values["perturbation_attribution"]["all"]["gradient_vs_simulation"]
            serialized[horizon] = {
                "reward_direction_agreement": no_value["direction_agreement"],
                "reward_direction_ci95": no_value["direction_agreement_ci95"],
                "roll_rmse_deg": values["state_trajectory"]["roll_deg"]["rmse"],
                "pitch_rmse_deg": values["state_trajectory"]["pitch_deg"]["rmse"],
                "foot_contact_mismatch_rate": values["foot_contact_mismatch_rate"],
                "body_contact_rate": values["simulated_body_contact_rate"],
                "critic_direction_agreement": values["perturbation_attribution"]["all"][
                    "gradient_vs_simulation_with_value"]["direction_agreement"] if critic is not None else None,
                "imagined_termination_rate": values["imagined_hard_termination_rate"],
                "simulated_termination_rate": values["simulated_hard_termination_rate"],
            }
        checkpoint = {"legacy": paths["legacy_world_model"]} if name == "legacy" else None
        summary["comparison"] = serialized
        _json(directory / f"{name}_summary.json", summary)
        _save(directory / f"{name}_directions.pt", detail)
        results[name] = serialized
        if name.startswith("s") and "4" in serialized:
            lower = serialized["4"]["reward_direction_ci95"][0]
            lower_pass = lower is not None and lower > 0.5
            roll_rmse = serialized["4"]["roll_rmse_deg"]
            pitch_rmse = serialized["4"]["pitch_rmse_deg"]
            manifest.setdefault("candidate_gate", {})[name] = {"four_step_direction_lower_ci95": lower,
                                                  "direction_pass": lower_pass,
                                                  "roll_rmse_deg": roll_rmse, "pitch_rmse_deg": pitch_rmse,
                                                  "residual_training": "not attempted unless direction lower CI exceeds 0.50"}
    _json(directory / "control_gradient_gate.json", manifest)
    _json(directory / "control_gradient_summary.json", results)
