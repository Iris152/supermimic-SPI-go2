# Copyright (c) 2026-2027 zh
"""内容：在锁定质量事件、独立评测种子与原始Go2任务中对照短视界残差策略。

用法：
    uv run --no-sync python scripts/evaluate_go2_payload_round2_residual.py --device cuda:0
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.tasks.locomotion.go2_supermimic.rl.payload_round2_control import BoundedResidualActor
from src.tasks.locomotion.go2_supermimic.rl.payload_round2_eval import (
    Round2Event, Round2Scenario, run_closed_loop, standard_scenarios,
)
from src.tasks.locomotion.go2_supermimic.rl.payload_round2_experiment import _policy_bundle
from src.tasks.locomotion.go2_supermimic.rl.payload_round2_filter import FILTER_OPTIONS, Round2MassEstimator
from src.tasks.locomotion.go2_supermimic.rl.payload_round2_model import load_world


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the trained short-horizon residual policy in Go2.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", type=Path, default=Path("logs/round2/go2_payload_20261125"))
    parser.add_argument("--seeds", type=int, nargs="+", default=(70, 71, 72, 73))
    parser.add_argument("--num-envs", type=int, default=16)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    folder = output / "blind" / "closed"
    policy = Path("logs/supermimic/go2_supermimic/2026-11-16_18-36-23_440223_local-4080-flat-20000/model_20000.pt")
    model_path = output / "world_model/s31/world_model_selected.pt"
    checkpoint = output / "residual_B/actor_update_09453.pt"
    if not all(path.is_file() for path in (policy, model_path, checkpoint)):
        parser.error("The locked short-horizon model and trained residual checkpoint are required")
    teacher, _, _, _ = _policy_bundle(policy, args.device)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    candidate = BoundedResidualActor(teacher, residual_scale=float(payload["config"]["residual_scale"])).to(args.device)
    candidate.load_state_dict(payload["actor"], strict=True)
    candidate.eval().requires_grad_(False)
    model = load_world(model_path, args.device)
    config = FILTER_OPTIONS["local_low_q"]
    scenarios = [
        replace(standard_scenarios(event_step=163)[2], name="blind_step_0_to_5kg"),
        replace(standard_scenarios(event_step=163)[3], name="blind_step_5_to_0kg"),
        replace(standard_scenarios(event_step=163)[0], name="blind_constant_0kg"),
        replace(standard_scenarios(event_step=163)[1], name="blind_constant_5kg"),
        Round2Scenario("blind_mid_load_turn", command=(0.63, 0.04, 0.28), initial_mass_kg=0.75,
                       events=(Round2Event(127, "mass_delta", 2.75),)),
        Round2Scenario("blind_mid_unload_turn", command=(0.42, -0.08, -0.26), initial_mass_kg=4.25,
                       events=(Round2Event(171, "mass_delta", -2.5),)),
    ]
    for scenario in scenarios:
        for seed in args.seeds:
            prior = 1.0
            initial_mean = 0.0
            if scenario.name == "blind_unknown_wide_prior":
                initial_mean, prior = 3.0, 9.0
            for label, method in (("residual_B_fixed", "fixed"), ("residual_B_oracle", "oracle"),
                                  ("residual_B_online", "world_model")):
                path = folder / scenario.name / label / f"model_31_seed_{seed}.pt"
                if path.is_file():
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                run = run_closed_loop(
                    policy, scenario, method=method, seed=seed, num_envs=args.num_envs, device=args.device,
                    actor_override=candidate, control_family="native_velocity_residual_B",
                    world_model=model if method == "world_model" else None,
                    estimator_factory=lambda world, count, device, initial_mean=0.0, initial_variance=1.0: Round2MassEstimator(
                        world, count, device, initial_mean=initial_mean, initial_variance=initial_variance,
                        config=config),
                    initial_belief_kg=initial_mean, initial_variance_kg2=prior, variance_override=0.02,
                    fixed_mass_kg=0.0, record_diagnostics=False, measure_timing=False,
                )
                run["metadata"]["label"] = label
                run["metadata"]["model_seed"] = 31
                run["metadata"]["comparison_role"] = "new"
                run["metadata"]["residual_training"] = str(checkpoint.resolve())
                run["metadata"]["world_model"] = str(model_path.resolve())
                run["metadata"]["residual_stage"] = "B measured mass, 4-step no critic bootstrap"
                temporary = path.with_suffix(".pt.tmp")
                torch.save(run, temporary)
                temporary.replace(path)
        print(f"Residual policy evaluation complete: {scenario.name}", flush=True)


if __name__ == "__main__":
    main()
