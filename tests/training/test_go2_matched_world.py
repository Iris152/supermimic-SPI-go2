# Copyright (c) 2026-2027 zh
"""
内容：
    验证分叉排序梯度与模型选定、独立标定和盲测的产物。

用法：
    PYTHONPATH=. .venv/bin/python -m unittest discover -s tests/training -p test_go2_matched_world.py
    GO2_MATCHED_WORLD_TRAIN=1 PYTHONPATH=. .venv/bin/python -m unittest discover -s tests/training -p test_go2_matched_world.py -k test_full_training
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest

import torch

from src.tasks.locomotion.go2_supermimic.rl.online_payload import ObservationWorldModel
from src.tasks.locomotion.go2_supermimic.rl.payload_matched_model import (
    MatchedWorldConfig,
    VARIANTS,
    _balanced_indices,
    _fork_rank_loss,
    fit_matched_world,
)
from src.tasks.locomotion.go2_supermimic.rl.payload_round2_model import MODEL_CONFIG, _save_model, load_world


class TestMatchedWorld(unittest.TestCase):
    def test_sampling_groups_float_roundoff_at_nominal_mass(self) -> None:
        buckets = _balanced_indices(torch.tensor([0.0, 0.0000005, 1.5, 5.0, 4.999999523, 5.2]))
        self.assertCountEqual([bucket.tolist() for bucket in buckets], [[0, 1], [2], [3, 4], [5]])

    def test_rank_prefers_correct_mass(self) -> None:
        observed_low = torch.zeros(2, 4, 30)
        observed_high = torch.ones_like(observed_low)
        measure_correct = _fork_rank_loss(observed_low, observed_high, observed_low, observed_high)
        wrong_low = observed_high.clone().requires_grad_()
        wrong_high = observed_low.clone().requires_grad_()
        measure_reversed = _fork_rank_loss(wrong_low, wrong_high, observed_low, observed_high)
        self.assertEqual(measure_correct.item(), 0.0)
        self.assertGreater(measure_reversed.item(), 0.0)
        measure_reversed.backward()
        self.assertTrue((wrong_low.grad > 0).all())
        self.assertTrue((wrong_high.grad < 0).all())

    def test_artifacts_on_grouped_smoke(self) -> None:
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        rng = torch.Generator().manual_seed(62)
        groups = torch.arange(16).repeat_interleave(2)
        count = len(groups)
        mass = torch.tensor([0.0, 5.0]).repeat(16)
        ordinary = {"history": torch.randn(count, 20, 42, generator=rng),
                    "actions": torch.randn(count, 4, 12, generator=rng),
                    "targets": torch.randn(count, 4, 30, generator=rng) + mass[:, None, None] * 0.03,
                    "physical_targets": torch.randn(count, 4, 80, generator=rng),
                    "mass": mass, "group": groups, "encoder_bias": torch.zeros(count, 12)}
        paired = {key: ordinary[key] for key in ("history", "actions", "group", "encoder_bias")}
        paired.update(mass_low=mass, mass_high=mass + 0.5, targets_low=ordinary["targets"],
                      targets_high=ordinary["targets"] + 0.05, targets_repeat=ordinary["targets"].clone())
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset, legacy, output = root / "dataset.pt", root / "legacy.pt", root / "world"
            torch.save({"regular": ordinary, "pairs": paired, "probes": {}}, dataset)
            baseline = ObservationWorldModel(**MODEL_CONFIG)
            _save_model(baseline, legacy, update=0, seed=0, variant="smoke", metrics={})
            config = MatchedWorldConfig(batch_size=4, minimum_updates=2, minimum_training_seconds=0.0,
                                        validation_interval=1)
            summary = fit_matched_world(dataset, legacy, output, device="cpu", config=config)
            self.assertEqual(summary["updates_per_model"], 2)
            self.assertEqual(set(summary["candidates"]), set(VARIANTS))
            split = json.loads((output / "group_partition.json").read_text())
            merged = [group for groups in split.values() for group in groups]
            self.assertCountEqual(merged, range(16))
            blind = json.loads((output / "world_model_blind.json").read_text())
            self.assertEqual(set(blind), {"legacy_s31", *VARIANTS})
            for variant in VARIANTS:
                actual = torch.load(output / f"blind_{variant}.pt", weights_only=True)
                self.assertEqual(set(actual["regular_metadata"]["group"].tolist()), set(split["blind"]))
            initial = [load_world(output / name / "update_000000.pt", "cpu") for name in VARIANTS]
            for first, second in zip(initial[0].parameters(), initial[1].parameters(), strict=True):
                torch.testing.assert_close(first, second)
            selected = load_world(output / "world_model_selected.pt", "cpu")
            published_scale = summary["calibration"][summary["selected"]["variant"]]["residual_scale"]
            torch.testing.assert_close(selected.residual_scale, torch.tensor(published_scale))
            self.assertTrue(torch.isfinite(selected.residual_scale).all())

    @unittest.skipUnless(os.getenv("GO2_MATCHED_WORLD_TRAIN") == "1", "Explicit opt-in to full world-model training")
    def test_full_training(self) -> None:
        root = Path("logs/round4/go2_payload_matched")
        legacy = Path("logs/round2/go2_payload_20261125/world_model/s31/world_model_selected.pt")
        config = MatchedWorldConfig()
        summary = fit_matched_world(root / "dataset.pt", legacy, root / "world", device="cuda:0", config=config)
        self.assertGreaterEqual(summary["training_s"], config.minimum_training_seconds)
        self.assertGreaterEqual(summary["updates_per_model"], config.minimum_updates)
        self.assertTrue((root / "world" / "world_model_blind.json").is_file())
        load_world(root / "world" / "world_model_selected.pt", "cpu")
