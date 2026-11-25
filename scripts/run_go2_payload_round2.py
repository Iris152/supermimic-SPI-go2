# Copyright (c) 2026-2027 zh
"""内容：按独立阶段运行 Go2 第二轮载荷辨识实验并保存配置与原始证据。

用法：
    uv run --no-sync python scripts/run_go2_payload_round2.py collect --device cpu --output-dir logs/round2/go2_payload_20261125
    uv run --no-sync python scripts/run_go2_payload_round2.py fit --device cuda:0 --output-dir logs/round2/go2_payload_20261125
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.tasks.locomotion.go2_supermimic.rl.payload_round2_model import (
    PARTS, check_locked_models, convert_reset_pairs, fit_world_cohort, group_partition,
)


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a stage of the Go2 Round 2 payload experiment.")
    parser.add_argument("stage", choices=("collect", "fit", "baseline", "legacy-curve", "calibrate", "blind",
                                          "control-model", "summarize"))
    parser.add_argument("--config", type=Path, default=ROOT / "configs/go2_supermimic_payload_round2.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke", action="store_true", help="Fit a two-update smoke into output-dir/world_smoke.")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    checkpoint_root = ROOT / config["checkpoint_root"]
    paths = {key: checkpoint_root / config[key] for key in ("original_policy", "payload_policy", "legacy_world_model",
                                                           "legacy_belief_actor_b", "legacy_belief_actor_c")}
    datasets = output / "walking_data"
    collections = config["initial_collection"], config["expanded_collection"]

    def data_path(settings: dict) -> Path:
        return datasets / f"walking_seed{settings['seed']}_{settings['pairs']}.pt"

    if args.stage == "collect":
        from src.tasks.locomotion.go2_supermimic.rl.payload_round2_data import collect_round2_data
        datasets.mkdir(exist_ok=True)
        for settings in collections:
            path = data_path(settings)
            if path.exists():
                raise FileExistsError(path)
            print(f"Collecting {settings['pairs']} walking mass pairs", flush=True)
            started = time.monotonic()
            regular, pairs, probes = collect_round2_data(paths["payload_policy"], device=args.device, **settings)
            artifact = {"regular": regular, "pairs": pairs, "probes": probes}
            torch.save(artifact, path)
            write_json(path.with_suffix(".json"), {
                "config": settings, "device": args.device, "duration_s": time.monotonic() - started,
                "rows": {name: len(bank.get("group", [])) for name, bank in artifact.items()},
                "groups": {name: bank["group"].unique().tolist() for name, bank in artifact.items() if bank},
                "same_mass_max_abs": (pairs["targets_repeat"] - pairs["targets_low"]).abs().max().item(),
            })
        return

    if args.stage == "fit":
        small, expanded = (torch.load(data_path(settings), map_location="cpu", weights_only=True) for settings in collections)
        regular, pairs = expanded["regular"], expanded["pairs"]
        partition = group_partition(regular["group"], config["group_split_seed"])
        if any(not torch.isin(bank["group"], regular["group"]).all() for bank in (small["pairs"], pairs)):
            raise ValueError("A pair group has no corresponding regular collection group")
        if any(not torch.isin(bank["group"], bank["group"].new_tensor(partition[part])).any()
               for part in PARTS for bank in (small["pairs"], pairs)):
            raise ValueError("A pair bank has an empty rollout partition")
        old_data = torch.load(paths["legacy_world_model"].with_name("training_data.pt"),
                              map_location="cpu", weights_only=True)
        old_pairs = convert_reset_pairs(old_data["paired"], regular["default_joint_pos"][0])
        settings = config["world_model"].copy()
        target = output / ("world_smoke" if args.smoke else "world_model")
        if args.smoke:
            settings.update(training_seeds=settings["training_seeds"][:1], updates=2, validate_every=1,
                            minimum_training_seconds=0.0)
        if target.exists():
            raise FileExistsError(target)
        manifest = output / ("partition_smoke.json" if args.smoke else "partition.json")
        write_json(manifest, {"group_seed": config["group_split_seed"], "groups": partition,
                              "datasets": [data_path(entry) for entry in collections],
                              "reset_pairs": paths["legacy_world_model"].with_name("training_data.pt")})
        fit_world_cohort(regular, pairs, small["pairs"], old_pairs, paths["legacy_world_model"],
                         partition, settings, target, args.device)
        return


    if args.stage == "baseline":
        from src.tasks.locomotion.go2_supermimic.rl.payload_round2_experiment import run_baseline
        run_baseline(paths, config, output, args.device)
    elif args.stage == "legacy-curve":
        from src.tasks.locomotion.go2_supermimic.rl.payload_round2_experiment import run_legacy_curve
        run_legacy_curve(paths, config, output, args.device)
    elif args.stage == "calibrate":
        from src.tasks.locomotion.go2_supermimic.rl.payload_round2_experiment import run_calibration
        run_calibration(paths, config, output, args.device)
    elif args.stage == "blind":
        if not (output / "calibration" / "filter_selection.json").is_file():
            raise ValueError("Freeze filter selection with the calibration stage before blind evaluation")
        from src.tasks.locomotion.go2_supermimic.rl.payload_round2_experiment import run_blind
        from src.tasks.locomotion.go2_supermimic.rl.payload_round2_model import check_locked_models
        expanded = torch.load(data_path(collections[-1]), map_location="cpu", weights_only=True)
        partition = json.loads((output / "partition.json").read_text())["groups"]
        check_locked_models(expanded["regular"], expanded["pairs"], paths["legacy_world_model"],
                            output / "world_model", partition, args.device)
        run_blind(paths, config, output, args.device)
    elif args.stage == "control-model":
        from src.tasks.locomotion.go2_supermimic.rl.payload_round2_experiment import run_control_model
        expanded = torch.load(data_path(collections[-1]), map_location="cpu", weights_only=True)
        run_control_model(paths, config, output, args.device, expanded["probes"])
    else:
        from src.tasks.locomotion.go2_supermimic.rl.payload_round2_experiment import summarize
        summarize(output, config)


if __name__ == "__main__":
    main()
