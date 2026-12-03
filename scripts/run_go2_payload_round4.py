# Copyright (c) 2026-2027 zh
"""内容：配对回放、开发集选参、留出闭环和单机器人辨识计时。

用法：
    PYTHONPATH=. uv run --no-sync python scripts/run_go2_payload_round4.py development
    PYTHONPATH=. uv run --no-sync python scripts/run_go2_payload_round4.py heldout
    PYTHONPATH=. uv run --no-sync python scripts/run_go2_payload_round4.py timing
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
from functools import partial
import json
from pathlib import Path
import subprocess

import torch
from torch import nn

from src.tasks.locomotion.go2_supermimic.rl.deployment import checkpoint_actor
from src.tasks.locomotion.go2_supermimic.rl.payload_round2_eval import (
    Round2Event,
    Round2Scenario,
    _timed,
    replay_fixed_log,
    run_closed_loop,
    standard_scenarios,
)
from src.tasks.locomotion.go2_supermimic.rl.payload_round2_filter import FILTER_OPTIONS, Round2MassEstimator
from src.tasks.locomotion.go2_supermimic.rl.payload_round2_model import load_world
from src.tasks.locomotion.go2_supermimic.rl.payload_round4_filter import (
    FastMassEstimator,
    Round4FilterConfig,
    SlidingMassEstimator,
)
from src.tasks.locomotion.go2_supermimic.rl.payload_round4_metrics import (
    episode_rows,
    plot_event_trajectories,
    plot_group_diagnostics,
    plot_group_metrics,
    summarize_rows,
)

POLICIES = Path("logs/supermimic/go2_supermimic")
ORIGINAL = POLICIES / "2026-11-16_18-36-23_440223_local-4080-flat-20000/model_20000.pt"
GRU = POLICIES / "2026-11-20_00-44-13_501786_payload-posture-v2-s0-20k/model_15000.pt"
ACTOR = Path("logs/round3/truth_actor_continued/model_2500.pt")
WORLD = Path("logs/round2/go2_payload_20261125/world_model/s31/world_model_selected.pt")
DEVELOPMENT = Path("logs/round3/truth_trajectory/raw")
DEV_SEEDS = (170, 171, 172, 173)
HELDOUT_SEEDS = (190, 191, 192, 193)
NUM_ENVS = 16
METHODS = ("original", "sliding", "fast", "gru")
SCORE_VERSION = "disturbance-onset-v1"


class ConditionedActor(nn.Module):
    """按闭环引擎接口用外部发布质量调用同一个 Actor。"""

    def __init__(self, actor):
        super().__init__()
        self.actor = actor
        self.history_length = actor.history_length

    def forward(self, history, mean, variance):
        return self.actor.forward_with_embodiment(history, mean)


def load_actor(path: Path, device: str, *, conditioned: bool = False):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if conditioned:
        # 兼容有相同推理结构但没有该训练开关的旧代码。部署只调用显式质量入口。
        checkpoint["config"].pop("train_with_true_mass", None)
    return checkpoint_actor(checkpoint)[0].to(device)


def cases(seed: int):
    cases = (*standard_scenarios(seconds=8.0, event_step=160),
             Round2Scenario("push_5kg", initial_mass_kg=5.0,
                            events=(Round2Event(160, "push_force", (0., 85., 0.), duration_steps=8),)))
    rng = torch.Generator().manual_seed(seed + 10_000)
    offsets = tuple(torch.randint(-10, 11, (NUM_ENVS,), generator=rng).tolist())
    return [replace(case, physics_seed=90_000 + seed,
                    events=tuple(replace(event, offsets=offsets) for event in case.events))
            for case in cases]


def candidates(*, extended=False):
    base = Round4FilterConfig()
    grid = {
        "fast_default": base,
        "fast_two": replace(base, fast_required_new_frames=2),
        "fast_four": replace(base, fast_required_new_frames=4),
        "fast_conservative": replace(base, fast_proposal_min_gain=0.15, fast_required_new_frames=4,
                                     fast_new_frame_min_gain=0.04, fast_aggregate_min_gain=0.10),
    }
    if extended:
        grid["fast_short"] = replace(base, fast_proposal_min_gain=0.025, fast_new_frame_min_gain=0.005,
                                     fast_aggregate_min_gain=0.015, fast_required_new_frames=2,
                                     fast_max_age_steps=6)
        grid["fast_stable"] = replace(base, fast_proposal_min_gain=0.08, fast_new_frame_min_gain=0.03,
                                      fast_aggregate_min_gain=0.06, fast_required_new_frames=5)
    return grid


def factories(fast: Round4FilterConfig):
    return {
        "original": partial(Round2MassEstimator, config=FILTER_OPTIONS["local_low_q"]),
        "sliding": SlidingMassEstimator,
        "fast": partial(FastMassEstimator, config=fast),
    }


def json_save(path: Path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def save(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def read(path: Path):
    return torch.load(path, map_location="cpu", weights_only=True)


def experiment_protocol(args):
    return {
        "checkpoints": {key: str(getattr(args, key).resolve()) for key in ("world", "gru", "actor", "original")},
        "development_source": str(args.development.resolve()),
        "development_seeds": list(DEV_SEEDS),
        "heldout_seeds": list(args.heldout_seeds),
        "episodes_per_seed": NUM_ENVS,
        "development_grid": {name: asdict(config) for name, config in candidates(extended=args.extended_grid).items()},
        "original": asdict(FILTER_OPTIONS["local_low_q"]),
        "sliding": asdict(Round4FilterConfig()),
        "simulation_device": args.device,
    }


def check_protocol(args):
    path = args.output / "protocol.json"
    spec = experiment_protocol(args)
    if args.phase == "development" and not path.exists():
        json_save(path, spec)
    recorded = json.loads(path.read_text())
    if args.phase == "timing":
        spec["simulation_device"] = recorded["simulation_device"]
    if recorded != spec:
        raise ValueError(f"Experiment protocol changed; choose a fresh --output directory: {path}")


@torch.no_grad()
def replay_gru(run, gru, device, *, timing=False):
    history = run["steps"]["actor_history"][:, :, -gru.history_length:].to(device)
    time_s, n = history.shape[:2]
    if timing:
        # 与世界模型计时一样，在设备上同步实测 N=1 每次调用。
        estimate, seconds = zip(*(_timed(lambda: gru.estimate_embodiment(frame), history.device, True)
                                  for frame in history), strict=True)
        return {"mean_kg": torch.stack(estimate).cpu(),
                "update_gru_seconds": torch.tensor(seconds).view(time_s, n)}
    mean = torch.cat([gru.estimate_embodiment(frames) for frames in history.flatten(0, 1).split(512)])
    return {"mean_kg": mean.reshape(time_s, n).cpu()}


def save_replay(base, run, scenario, seed, label, world, args, factory=None, gru=None):
    file = base / scenario / label / f"seed_{seed}.pt"
    if file.exists():
        return read(file)
    replay = (replay_gru(run, gru, args.device) if gru is not None else
              replay_fixed_log(run, world, device=args.device, estimator_factory=factory,
                               measure_timing=False, record_diagnostics=False))
    save(file, replay)
    return replay


def lock_selection(args, grid, rows, path):
    summaries = {(row["scenario"], row["label"]): row for row in summarize_rows(rows)["groups"]}
    constant = ("constant_0kg", "constant_5kg", "push_5kg")
    scores = {}
    for label in grid:
        load = summaries["step_0_to_5kg", label]["load_success_rate"]
        unload = summaries["step_5_to_0kg", label]["unload_verified_success_rate"]
        regressions = [summaries[scenario, label]["false_alarm_rate"] -
                       summaries[scenario, "sliding"]["false_alarm_rate"] for scenario in constant]
        excess = sum(max(0., drift - 0.10) for drift in regressions)
        mae = sum(summaries[case.name, label]["mass_mae_steady_kg"] for case in cases(DEV_SEEDS[0])) / 5
        scores[label] = {"alarm_regression": regressions, "excess": excess, "load": load, "verified_unload": unload,
                         "steady_mae_kg": mae, "config": asdict(grid[label])}
    label = min(scores, key=lambda key: (scores[key]["excess"] > 0, scores[key]["excess"],
                                         -min(scores[key]["load"], scores[key]["verified_unload"]),
                                         -scores[key]["load"] - scores[key]["verified_unload"],
                                         scores[key]["steady_mae_kg"]))
    lock = {"locked_at": datetime.now(timezone.utc).isoformat(), "score_version": SCORE_VERSION,
            "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "checkpoints": {key: str(getattr(args, key).resolve()) for key in ("world", "gru", "actor", "original")},
            "dev_source": str(args.development.resolve()), "development_seeds": DEV_SEEDS,
            "heldout_seeds": args.heldout_seeds, "episodes_per_seed": NUM_ENVS,
            "rule": "Prefer <=10pp alarm regression versus sliding on each constant case, then minimize excess, "
                    "maximize worst-direction success, maximize total success, minimize mean steady MAE.",
            "candidates": scores, "selected": {"name": label, **scores[label]}}
    json_save(path, lock)
    print(f"Locked on development: {label}", flush=True)


def read_lock(args):
    lock = json.loads((args.output / "selection_locked.json").read_text())
    if lock.get("score_version") != SCORE_VERSION:
        raise ValueError("Development lock must be generated with the current scoring protocol")
    if any(str(getattr(args, key).resolve()) != path for key, path in lock["checkpoints"].items()):
        raise ValueError("Checkpoint paths differ from the locked development protocol")
    return lock


def tune(args, world, gru):
    selection = args.output / "selection_locked.json"
    if selection.exists():
        read_lock(args)
        print(f"Using existing development lock: {selection}", flush=True)
        return
    grid = candidates(extended=args.extended_grid)
    methods = factories(Round4FilterConfig())
    methods.pop("fast")
    methods.update({label: partial(FastMassEstimator, config=config) for label, config in grid.items()})
    rows = []
    for case in cases(DEV_SEEDS[0]):
        for seed in DEV_SEEDS:
            run = read(args.development / case.name / f"seed_{seed}" / "trained_oracle.pt")
            for label in (*methods, "gru"):
                replay = save_replay(args.output / "development", run, case.name, seed, label, world, args,
                                     factory=methods.get(label), gru=gru if label == "gru" else None)
                rows.extend(episode_rows(run, "development", label, replay, model_seed=args.model_seed))
            print(f"Completed development replay {case.name} seed={seed}", flush=True)
    json_save(args.output / "development_episodes.json", rows)
    json_save(args.output / "development_summary.json", summarize_rows(rows))
    lock_selection(args, grid, rows, selection)


def heldout(args, world, actor, gru):
    lock = read_lock(args)
    methods = factories(Round4FilterConfig(**lock["selected"]["config"]))
    replay_rows, closed_rows = [], []
    for seed in args.heldout_seeds:
        for case in cases(seed):
            file = args.output / "fixed_source" / case.name / f"seed_{seed}.pt"
            if not file.exists():
                save(file, simulate(args, actor, case, seed, method="oracle", record_histories=True))
            fixed = read(file)
            for label in METHODS:
                replay = save_replay(args.output / "heldout_replay", fixed, case.name, seed, label, world, args,
                                     factory=methods.get(label), gru=gru if label == "gru" else None)
                replay_rows.extend(episode_rows(fixed, "heldout_replay", label, replay, model_seed=args.model_seed))
                path = args.output / "heldout_closed" / case.name / label / f"seed_{seed}.pt"
                if not path.exists():
                    method = "gru" if label == "gru" else "world_model"
                    run = simulate(args, actor, case, seed, method=method, world_model=world,
                                   gru_reference=gru, estimator_factory=methods.get(label))
                    run["metadata"].update(estimator_variant=label, selection_locked_at=lock["locked_at"])
                    save(path, run)
                closed_rows.extend(episode_rows(read(path), "heldout_closed", label, model_seed=args.model_seed))
                print(f"Completed held-out replay and closed loop {case.name} {label} seed={seed}", flush=True)
    for name, rows in (("heldout_replay", replay_rows), ("heldout_closed", closed_rows)):
        json_save(args.output / f"{name}_episodes.json", rows)
        json_save(args.output / f"{name}_summary.json", summarize_rows(rows, baseline_label="original"))
    plots(args)


def simulate(args, actor, scenario, seed, *, record_histories=False, **kwargs):
    return run_closed_loop(
        args.original, scenario, seed=seed, num_envs=NUM_ENVS, device=args.device, actor_override=actor,
        payload_context=True, record_histories=record_histories, record_diagnostics=False,
        measure_timing=False, variance_override=1.0, **kwargs,
    )


def reference_replay(args):
    """固定 80 ms 更新规则，比较只替换世界模型前后的同轨迹表现。"""
    read_lock(args)
    old_world = load_world(WORLD, args.device)
    if old_world.action_coordinates != "encoder":
        raise ValueError("The original reference must use encoder targets")
    rows = []
    traces = {name: {"old_world": [], "matched_world": []}
              for name in ("step_0_to_5kg", "step_5_to_0kg", "push_5kg")}
    factory = factories(Round4FilterConfig())["original"]
    for seed in args.heldout_seeds:
        for case in cases(seed):
            run = read(args.output / "fixed_source" / case.name / f"seed_{seed}.pt")
            old = save_replay(args.output / "heldout_replay", run, case.name, seed, "old_world",
                              old_world, args, factory=factory)
            matched = read(args.output / "heldout_replay" / case.name / "original" / f"seed_{seed}.pt")
            # model_seed 在这里标识配对实验组，两个方法共享仿真回合编号。
            rows.extend(episode_rows(run, "model_comparison", "old_world", old, model_seed=args.model_seed))
            rows.extend(episode_rows(run, "model_comparison", "matched_world", matched, model_seed=args.model_seed))
            if case.name in traces:
                traces[case.name]["old_world"].append((run, old))
                traces[case.name]["matched_world"].append((run, matched))
    json_save(args.output / "world_comparison_episodes.json", rows)
    json_save(args.output / "world_comparison_summary.json", summarize_rows(rows, baseline_label="old_world"))
    names = {"old_world": "Previous world model", "matched_world": "Matched world model"}
    plot_group_diagnostics(traces, args.output / "world_comparison_grid_local_published.png", label_names=names)


def plots(args):
    names = {"original": "Original 80 ms", "sliding": "Sliding 20 ms", "fast": "Sliding + fast", "gru": "GRU"}
    scenarios = ("step_0_to_5kg", "step_5_to_0kg", "push_5kg")
    for phase in ("heldout_replay", "heldout_closed"):
        traces = {}
        for scenario in scenarios:
            traces[scenario] = {label: [] for label in METHODS}
            for seed in args.heldout_seeds:
                if phase == "heldout_replay":
                    fixed = read(args.output / "fixed_source" / scenario / f"seed_{seed}.pt")
                for label in METHODS:
                    result = read(args.output / phase / scenario / label / f"seed_{seed}.pt")
                    traces[scenario][label].append((fixed, result) if phase == "heldout_replay" else result)
        plot_event_trajectories(traces, args.output / f"{phase}_events.png", label_names=names)
        projected = {scenario: {label: grouped[label] for label in METHODS if label != "gru"}
                     for scenario, grouped in traces.items()}
        plot_group_diagnostics(projected, args.output / f"{phase}_grid_local_published.png", label_names=names)
        summary = json.loads((args.output / f"{phase}_summary.json").read_text())
        plot_group_metrics(summary, args.output / f"{phase}_metrics.png", label_names=names)


def benchmark(args, world, gru):
    lock = read_lock(args)
    methods = factories(Round4FilterConfig(**lock["selected"]["config"]))
    results = {}
    for label in METHODS:
        samples = []
        seed = args.heldout_seeds[0]
        for case in cases(seed):
            run = read(args.output / "fixed_source" / case.name / f"seed_{seed}.pt")
            # 只传入接口需要的本体量。辅助元数据、事件类型及真值均不送入计时器。
            source = run["steps"]
            inputs = {key: source[key][:, :1] for key in
                      ("sensor", "actor_history", "world_history", "encoder_target_applied",
                       "reset", "reset_encoder_target")}
            inputs["time_s"] = source["time_s"]
            single = {"steps": inputs}
            if label == "gru":
                replay = replay_gru(single, gru, args.device, timing=True)
                seconds = replay["update_gru_seconds"].flatten()
            else:
                replay = replay_fixed_log(single, world, device=args.device, estimator_factory=methods[label],
                                          measure_timing=True, record_diagnostics=False)
                seconds = replay["update_estimator_batch_seconds"][replay["update_valid"]]
            samples.append(seconds[torch.isfinite(seconds)][10:] * 1_000)
        elapsed = torch.cat(samples)
        results[label] = {"n": elapsed.numel(), "p50_ms": elapsed.quantile(0.50).item(),
                          "p95_ms": elapsed.quantile(0.95).item(), "p99_ms": elapsed.quantile(0.99).item(),
                          "over_20ms_rate": (elapsed > 20).float().mean().item()}
        print(f"Single-robot latency {args.device} {label} {results[label]}", flush=True)
    json_save(args.output / f"timing_{args.device.replace(':', '_')}.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("development", "heldout", "reference", "timing", "plots"))
    parser.add_argument("--output", type=Path, default=Path("logs/round4/go2_payload_fast"))
    parser.add_argument("--development", type=Path, default=DEVELOPMENT)
    parser.add_argument("--original", type=Path, default=ORIGINAL)
    parser.add_argument("--actor", type=Path, default=ACTOR)
    parser.add_argument("--gru", type=Path, default=GRU)
    parser.add_argument("--world", type=Path, default=WORLD)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--heldout-seeds", type=int, nargs="+", default=HELDOUT_SEEDS)
    parser.add_argument("--extended-grid", action="store_true")
    args = parser.parse_args()
    if (len(set(args.heldout_seeds)) != len(args.heldout_seeds)
            or set(args.heldout_seeds) & set(DEV_SEEDS)
            or min(args.heldout_seeds) < 0):
        parser.error("Held-out seeds must be unique, nonnegative and disjoint from development")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    if args.phase == "plots":
        plots(args)
        return
    check_protocol(args)
    args.model_seed = read(args.world).get("seed")
    if args.phase == "reference":
        reference_replay(args)
        return
    world = load_world(args.world, args.device)
    if world.action_coordinates != "encoder":
        raise ValueError("Round 4 requires an encoder-target world model")
    gru = load_actor(args.gru, args.device)
    if args.phase == "development":
        tune(args, world, gru)
    elif args.phase == "heldout":
        actor = ConditionedActor(load_actor(args.actor, args.device, conditioned=True))
        heldout(args, world, actor, gru)
    else:
        benchmark(args, world, gru)


if __name__ == "__main__":
    main()
