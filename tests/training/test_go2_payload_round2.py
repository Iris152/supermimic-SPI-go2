# Copyright (c) 2026-2027 zh
"""内容：显式执行第二轮训练复验，检查零步、中间和最终权重及实际时长。

用法：
    GO2_ROUND2_TRAINING=legacy-smoke uv run --no-sync python -m unittest discover -s tests/training -p test_go2_payload_round2.py
    GO2_ROUND2_TRAINING=legacy GO2_ROUND2_OUTPUT=logs/round2/go2_payload_20261125 uv run --no-sync python -m unittest discover -s tests/training -p test_go2_payload_round2.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/go2_supermimic_payload_round2.json"
MODE = os.getenv("GO2_ROUND2_TRAINING")


class TestRound2Training(unittest.TestCase):
    @unittest.skipUnless(MODE in {"legacy-smoke", "legacy", "legacy-c"}, "Explicit opt-in to legacy actor reconstruction")
    def test_legacy_checkpoints(self) -> None:
        config = json.loads(CONFIG.read_text())
        checkpoints = ROOT / config["checkpoint_root"]
        smoke = MODE == "legacy-smoke"
        with tempfile.TemporaryDirectory(prefix="go2-round2-") as temporary:
            output = Path(os.getenv("GO2_ROUND2_OUTPUT", temporary)).resolve()
            output.mkdir(parents=True, exist_ok=True)
            stages = ("C",) if MODE == "legacy-c" else ("B", "C")
            for stage in stages:
                settings = config["legacy"][stage]
                initial_b = checkpoints / config["legacy_belief_actor_b"]
                old = checkpoints / config[f"legacy_belief_actor_{stage.lower()}"]
                directory = output / f"legacy_{stage.lower()}"
                directory.mkdir(exist_ok=False)
                updates = 2 if smoke else settings["updates"]
                save_steps = (0, 1, 2) if smoke else settings["save_updates"]
                args = [
                    sys.executable, "scripts/train_go2_belief_actor.py", "--stage", stage,
                    "--policy-checkpoint", str(checkpoints / config["payload_policy"]),
                    "--world-model-checkpoint", str(checkpoints / config["legacy_world_model"]),
                    "--collection-data", str(old.with_name("belief_actor_data.pt")),
                    "--output-dir", str(directory), "--updates", str(updates), "--batch-size", "64",
                    "--minimum-training-seconds", "0" if smoke else "600",
                    "--learning-rate", str(settings["learning_rate"]), "--seed", str(settings["seed"]),
                    "--save-updates", *(str(step) for step in save_steps),
                ]
                if stage == "C":
                    args.extend(("--initial-actor-checkpoint", str(initial_b)))
                (directory / "command.json").write_text(json.dumps(args, indent=2) + "\n")
                print(f"Running Stage {stage} at {directory}", flush=True)
                with (directory / "train.log").open("w") as log:
                    result = subprocess.run(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                            timeout=3600, check=False)
                self.assertEqual(result.returncode, 0, (directory / "train.log").read_text()[-9000:])
                summary = json.loads((directory / "belief_actor_summary.json").read_text())
                self.assertGreaterEqual(summary["updates"], updates)
                self.assertGreaterEqual(summary["duration_s"], 0.0 if smoke else 600.0)
                for step in save_steps:
                    snapshot = torch.load(directory / f"belief_actor_update_{step:05d}.pt",
                                          map_location="cpu", weights_only=True)
                    self.assertEqual(snapshot["updates"], step)
                    self.assertEqual(snapshot["stage"], stage)
                    self.assertTrue(all(parameter.isfinite().all() for parameter in snapshot["actor"].values()))
                if stage == "C":
                    zero = torch.load(directory / "belief_actor_update_00000.pt",
                                      map_location="cpu", weights_only=True)
                    old_b = torch.load(initial_b, map_location="cpu", weights_only=True)
                    for key in ("actor", "source_actor", "critic"):
                        for name, parameter in zero[key].items():
                            torch.testing.assert_close(parameter, old_b[key][name], rtol=0, atol=0)

    @unittest.skipUnless(MODE in {"world-smoke", "world"}, "Explicit opt-in to Round 2 world-model fitting")
    def test_world_models(self) -> None:
        output = Path(os.environ["GO2_ROUND2_OUTPUT"]).resolve()
        smoke = MODE == "world-smoke"
        stage = "world_smoke" if smoke else "world_model"
        args = [sys.executable, "scripts/run_go2_payload_round2.py", "fit", "--output-dir", str(output)]
        if smoke:
            args.extend(("--smoke", "--device", "cpu"))
        (output / f"{stage}_command.json").write_text(json.dumps(args, indent=2) + "\n")
        log_path = output / f"{stage}.log"
        with log_path.open("w") as log:
            result = subprocess.run(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                    timeout=5400, check=False)
        self.assertEqual(result.returncode, 0, log_path.read_text()[-9000:])
        summary = json.loads((output / stage / "training_summary.json").read_text())
        self.assertGreaterEqual(summary["updates_per_model"], 2 if smoke else 2500)
        self.assertGreaterEqual(summary["training_s"], 0 if smoke else 600)
        self.assertEqual(len(summary["selected"]), 1 if smoke else 3)
        self.assertEqual(summary["reset_pairs"], 32)
        self.assertTrue(all(len(rows) == 4 for rows in summary["candidates"].values()))
        for model in summary["selected"].values():
            path = Path(model["path"])
            saved = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(saved["action_coordinates"], "encoder")
            self.assertTrue(torch.isfinite(saved["model"]["residual_scale"]).all())
        partition_name = "partition_smoke.json" if smoke else "partition.json"
        parts = json.loads((output / partition_name).read_text())["groups"].values()
        self.assertEqual(len({group for ids in parts for group in ids}), sum(map(len, parts)))

    @unittest.skipUnless(MODE in {"residual-smoke", "residual", "residual-verify"}, "Explicit opt-in to residual actor training")
    def test_residual_actor(self) -> None:
        output = Path(os.environ["GO2_ROUND2_OUTPUT"]).resolve() / (
            "residual_smoke" if MODE == "residual-smoke" else "residual_B"
        )
        smoke = MODE == "residual-smoke"
        if MODE == "residual-verify":
            output = Path(os.environ["GO2_ROUND2_OUTPUT"]).resolve() / "residual_B"
            summary = json.loads((output / "training_summary.json").read_text())
            self.assertGreaterEqual(summary["updates"], 1500)
            self.assertGreaterEqual(summary["duration_s"], 600.0)
            checkpoints = sorted(output.glob("actor_update_*.pt"))
            self.assertGreaterEqual(len(checkpoints), 4)
            first = torch.load(output / "actor_update_00000.pt", map_location="cpu", weights_only=True)
            final = torch.load(checkpoints[-1], map_location="cpu", weights_only=True)
            self.assertEqual(first["updates"], 0)
            self.assertEqual(final["updates"], summary["updates"])
            self.assertFalse(final["config"]["critic_bootstrap"])
            self.assertTrue(all(parameter.isfinite().all() for parameter in final["actor"].values()))
            return
        args = [
            sys.executable, "scripts/train_go2_payload_round2_residual.py", "--output-dir", str(output),
            "--device", "cpu" if smoke else "cuda:0",
            "--updates", "2" if smoke else "1500",
            "--minimum-training-seconds", "0" if smoke else "600",
            "--batch-size", "2" if smoke else "32",
            "--horizon", "2" if smoke else "4",
        ]
        if not smoke:
            args[args.index("--output-dir") + 1] = str(output)
        output.mkdir(parents=True, exist_ok=False)
        (output.parent / f"{output.name}_command.json").write_text(json.dumps(args, indent=2) + "\n")
        log_path = output.parent / f"{output.name}_test.log"
        with log_path.open("w") as log:
            result = subprocess.run(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                    timeout=1800, check=False)
        self.assertEqual(result.returncode, 0, log_path.read_text()[-9000:])
        summary = json.loads((output / "training_summary.json").read_text())
        self.assertGreaterEqual(summary["updates"], 2 if smoke else 1500)
        self.assertGreaterEqual(summary["duration_s"], 0 if smoke else 600)
        steps = [0, summary["updates"]] if smoke else [0, 100, 1500, summary["updates"]]
        for step in set(steps):
            checkpoint = torch.load(output / f"actor_update_{step:05d}.pt",
                                    map_location="cpu", weights_only=True)
            self.assertEqual(checkpoint["updates"], step)
            self.assertEqual(checkpoint["format"], "go2_payload_round2_residual_v1")
            self.assertTrue(all(parameter.isfinite().all() for parameter in checkpoint["actor"].values()))
        zero = torch.load(output / "actor_update_00000.pt", map_location="cpu", weights_only=True)
        initial = torch.load(output / f"actor_update_{summary['updates']:05d}.pt",
                             map_location="cpu", weights_only=True)
        self.assertTrue(torch.equal(zero["actor"]["residual.2.weight"], torch.zeros_like(
            zero["actor"]["residual.2.weight"])))
        self.assertEqual(initial["config"]["critic_bootstrap"], False)
