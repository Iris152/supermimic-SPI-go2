# Copyright (c) 2026-2027 zh
"""完整载荷策略训练的显式长时验证；普通测试运行时跳过训练。"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.tasks.locomotion.go2_supermimic.rl.payload_evaluation import _roll_pitch_degrees

RUN_NAME = "payload-posture-v2-s0-20k"


class TestGo2PayloadEvaluationMetrics(unittest.TestCase):
    def test_roll_pitch_from_projected_gravity(self) -> None:
        """投影重力角度解码与标准roll-pitch方向及正负号一致。"""
        roll_target, pitch_target = torch.deg2rad(torch.tensor(10.0)), torch.deg2rad(torch.tensor(-5.0))
        physical = torch.zeros((1, 125))
        physical[:, 1] = pitch_target.sin()
        physical[:, 2] = -roll_target.sin() * pitch_target.cos()
        physical[:, 3] = -roll_target.cos() * pitch_target.cos()
        roll, pitch = _roll_pitch_degrees(physical)
        self.assertAlmostEqual(float(roll[0]), 10.0, places=4)
        self.assertAlmostEqual(float(pitch[0]), -5.0, places=4)


@unittest.skipUnless(os.environ.get("RUN_GO2_PAYLOAD_TRAINING") == "1",
                     "Set RUN_GO2_PAYLOAD_TRAINING=1 to explicitly launch the 20k-iteration CUDA run")
class TestGo2PayloadPostureTraining(unittest.TestCase):
    def test_full_training(self) -> None:
        """用任务原训练入口训练20k轮，并检查训练墙钟、最终模型和运行摘要。"""
        task_config = ROOT / "configs/go2_payload_posture_v2.json"
        console_log = ROOT / "logs/supermimic/training_tests/go2_payload_posture_v2_console.log"
        self.assertTrue(task_config.is_file())
        settings = json.loads(task_config.read_text(encoding="utf-8"))
        self.assertEqual(settings["runner"]["max_iterations"], 20000)
        self.assertTrue(settings["payload"]["enabled"])
        self.assertEqual(settings["reward"]["scales"]["body_orientation_l2"], -2.0)
        console_log.parent.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable, "scripts/train.py", "Unitree-Go2-SuperMimic-Flat",
            "--task-config", str(task_config), "--device", "cuda:0", "--num-envs", "1024",
            "--seed", "0", "--max-iterations", "20000", "--save-interval", "5000",
            "--run-name", RUN_NAME,
        ]
        with console_log.open("w", encoding="utf-8") as log:
            completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
        self.assertEqual(completed.returncode, 0, f"Training failed; inspect {console_log}")

        experiment_root = ROOT / "logs/supermimic/go2_supermimic"
        matches = sorted(experiment_root.glob(f"*_{RUN_NAME}"), key=lambda path: path.stat().st_mtime)
        self.assertTrue(matches, f"No run directory ending in {RUN_NAME} under {experiment_root}")
        run_dir = matches[-1]
        checkpoint = run_dir / "model_20000.pt"
        summary_file = run_dir / "timing_summary.json"
        self.assertTrue(checkpoint.is_file(), f"Missing final checkpoint: {checkpoint}")
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        run = summary["run"]
        training_seconds = run["runner_internal_seconds"]
        self.assertGreaterEqual(training_seconds, 600.0,
                                f"Training work must run at least 10 minutes; observed {training_seconds:.1f}s")
        self.assertTrue(run["training_completed"])
        self.assertEqual(run["final_iteration"], 20000)
        self.assertTrue(run["success"])


if __name__ == "__main__":
    unittest.main()
