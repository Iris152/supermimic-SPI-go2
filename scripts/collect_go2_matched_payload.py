# Copyright (c) 2026-2027 zh
"""
内容：
    从真值质量条件策略采集独立 Go2 母回合，将四步常规与质量分叉窗口合并为训练数据。

用法：
    uv run --no-sync python scripts/collect_go2_matched_payload.py --device cpu --workers 4
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import sys
import tempfile
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.tasks.locomotion.go2_supermimic.rl.payload_round2_data import MATCHED_SCENARIOS, collect_matched_payload_data


ORIGINAL = Path("logs/supermimic/go2_supermimic/2026-11-16_18-36-23_440223_local-4080-flat-20000/model_20000.pt")
ACTOR = Path("logs/round3/truth_actor_continued/model_2500.pt")
OUTPUT = Path("logs/round4/go2_payload_matched")


def _collect_batch(args, index, directory):
    torch.set_num_threads(2)
    seed = args.seed + index
    physics_seed = args.physics_seed + index
    start = time.monotonic()
    regular, pairs, probes = collect_matched_payload_data(
        args.original, args.actor, device=args.device, num_envs=args.num_envs, steps=args.steps,
        pairs=args.pairs, seed=seed, physics_seed=physics_seed,
    )
    for bank in (regular, pairs):
        bank["group"] += index * args.num_envs
        if not all(torch.isfinite(values).all() for values in bank.values() if values.is_floating_point()):
            raise ValueError(f"Collection seed {seed} produced a non-finite window")
    path = directory / f"batch_{index}.pt"
    torch.save({"regular": regular, "pairs": pairs, "probes": probes}, path)
    summary = {"seed": seed, "physics_seed": physics_seed, "regular": len(regular["group"]),
               "pairs": len(pairs["group"]), "groups": regular["group"].unique().numel(),
               "elapsed_seconds": time.monotonic() - start}
    print(f"Collected batch {index}: {summary}", flush=True)
    return path, summary


def _coverage(bank):
    summary = {}
    for scenario, label in enumerate(MATCHED_SCENARIOS):
        rows = bank["scenario"] == scenario
        age = bank["event_age"][rows]
        summary[label] = {
            "groups": bank["group"][rows].unique().numel(),
            "windows": int(rows.sum()),
            "exact_0_5_mps_windows": int((bank["command"][rows] == torch.tensor([0.5, 0., 0.])).all(-1).sum()),
            "post_event_windows": int((age >= 0).sum()),
            "first_0_5_seconds_windows": int(((age >= 0) & (age < 25)).sum()),
            "first_1_second_windows": int(((age >= 0) & (age < 50)).sum()),
        }
    return summary


def _check_and_summarize(regular, pairs, steps):
    # 每个分叉必须与同一母回合、同一边界下实际执行的动作和输入历史对应。
    regular_key = regular["group"] * steps + regular["step"]
    pair_key = pairs["group"] * steps + pairs["step"]
    if regular_key.unique().numel() != len(regular_key) or pair_key.unique().numel() != len(pair_key):
        raise ValueError("Dataset has repeated mother-episode decisions")
    order = regular_key.argsort()
    index = torch.searchsorted(regular_key[order], pair_key)
    if (index >= len(order)).any() or not torch.equal(regular_key[order[index]], pair_key):
        raise ValueError("One or more paired snapshots lack a mother window")
    matched = order[index]
    for name in ("history", "actions", "encoder_bias", "scenario", "event_step", "event_age"):
        if not torch.equal(regular[name][matched], pairs[name]):
            raise ValueError(f"Paired {name} differs from the recorded mother window")
    if not torch.equal(regular["mass"][matched], pairs["parent_mass"]):
        raise ValueError("Paired mother mass differs from its recorded mother window")
    if (pairs["snapshot_error"] != 0).any():
        raise ValueError("Paired initial integration state mismatch")
    gap = pairs["mass_high"] - pairs["mass_low"]
    if (gap <= 0).any() or (pairs["mass_low"] < 0).any() or (pairs["mass_high"] > 6.00001).any():
        raise ValueError("Paired mass labels must be ordered and inside 0–6 kg")
    event = regular["event_step"]
    if ((regular["step"] < event) & (event < regular["step"] + 4)).any():
        raise ValueError("A constant-mass target spans a mass event")
    expected_mass = torch.where(
        (regular["scenario"] == 1)
        | ((regular["scenario"] == 2) & (regular["event_age"] >= 0))
        | ((regular["scenario"] == 3) & (regular["event_age"] < 0)), 5.0, 0.0,
    )
    fixed = regular["scenario"] < 4
    if not torch.allclose(regular["mass"][fixed], expected_mass[fixed], atol=1e-6, rtol=0):
        raise ValueError("Collected added masses do not match the mother episode schedule")
    repeat_error = (pairs["targets_low"] - pairs["targets_repeat"]).square().mean((1, 2)).sqrt()
    mass_response = (pairs["targets_low"] - pairs["targets_high"]).square().mean((1, 2)).sqrt()
    parent_errors = []
    for bank in ("low", "high"):
        same_mass = torch.isclose(pairs[f"mass_{bank}"], pairs["parent_mass"])
        parent_errors.append((regular["targets"][matched[same_mass]] - pairs[f"targets_{bank}"][same_mass]).flatten())
    mother_replay = torch.cat(parent_errors)
    return {
        "regular": {"windows": len(regular_key), "groups": regular["group"].unique().numel(),
                    "physical_targets_shape": list(regular["physical_targets"].shape), "coverage": _coverage(regular)},
        "pairs": {
            "windows": len(pair_key), "groups": pairs["group"].unique().numel(), "coverage": _coverage(pairs),
            "mother_history_actions_match": True, "snapshot_max_abs": float(pairs["snapshot_error"].max()),
            "duplicate_max_abs": float((pairs["targets_low"] - pairs["targets_repeat"]).abs().max()),
            "duplicate_rmse": float(repeat_error.square().mean().sqrt()),
            "duplicate_p95_window_rmse": float(repeat_error.quantile(0.95)),
            "between_mass_rmse": float(mass_response.square().mean().sqrt()),
            "pairs_with_signal_exceeding_10x_duplicate_rmse": int((mass_response > 10.0 * repeat_error).sum()),
            "mother_mass_replay_count": mother_replay.numel() // (4 * 30),
            "mother_mass_replay_max_abs": float(mother_replay.abs().max()) if mother_replay.numel() else None,
            "mother_mass_replay_rmse": float(mother_replay.square().mean().sqrt()) if mother_replay.numel() else None,
            "wide_0_to_5_pairs": int((gap == 5).sum()), "local_pairs": int((gap < 5).sum()),
            "minimum_mass_kg": float(pairs["mass_low"].min()), "maximum_mass_kg": float(pairs["mass_high"].max()),
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Collect four-step Go2 windows using a frozen true-mass Actor.")
    parser.add_argument("--original", type=Path, default=ORIGINAL)
    parser.add_argument("--actor", type=Path, default=ACTOR)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-envs", type=int, default=64, help="Mother worlds in an independent batch.")
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--pairs", type=int, default=3072, help="Retained same-state pairs in each batch.")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--seed", type=int, default=401)
    parser.add_argument("--physics-seed", type=int, default=40401)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.batches < 1 or args.workers < 1 or args.seed < 0 or args.physics_seed < 0:
        parser.error("Batches and workers must be positive and seeds must be nonnegative")
    args.output.mkdir(parents=True, exist_ok=True)
    data_path = args.output / "dataset.pt"
    if data_path.exists():
        raise FileExistsError(data_path)
    torch.set_num_threads(2)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=".collecting-", dir=args.output) as temporary:
        directory = Path(temporary)
        if args.workers == 1:
            results = [_collect_batch(args, index, directory) for index in range(args.batches)]
        else:
            with ProcessPoolExecutor(max_workers=min(args.workers, args.batches),
                                     mp_context=multiprocessing.get_context("spawn")) as pool:
                futures = [pool.submit(_collect_batch, args, index, directory) for index in range(args.batches)]
                results = [future.result() for future in futures]
        batches = [torch.load(path, map_location="cpu", weights_only=True) for path, _ in results]
        dataset = {
            name: {field: torch.cat([batch[name][field] for batch in batches]) for field in batches[0][name]}
            for name in ("regular", "pairs", "probes")
        }
        del batches
        settings = {
            "environment_checkpoint": str(args.original), "actor_checkpoint": str(args.actor),
            "device": args.device, "num_envs_per_batch": args.num_envs, "attempted_groups": args.num_envs * args.batches,
            "steps": args.steps, "control_dt_seconds": 0.02, "pairs_per_batch": args.pairs,
            "history_steps": 20, "window_steps": 4, "action_coordinate": "encoder",
            "scenario_ids": dict(enumerate(MATCHED_SCENARIOS)),
            "batches": [summary for _, summary in results],
        }
        summary = {**settings, **_check_and_summarize(dataset["regular"], dataset["pairs"], args.steps)}
        dataset["regular"]["physical_delta"] = dataset["regular"]["physical_targets"]
        summary["elapsed_seconds"] = time.monotonic() - start
        artifact = directory / data_path.name
        metadata = directory / "dataset.json"
        torch.save(dataset, artifact)
        metadata.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        metadata.rename(args.output / metadata.name)
        artifact.rename(data_path)
    print(f"Saved matched walking data to {data_path}", flush=True)


if __name__ == "__main__":
    main()
