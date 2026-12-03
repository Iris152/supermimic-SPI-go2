# Copyright (c) 2026-2027 zh
"""内容：验证事件起点、持续时间、前置辨识和配对汇总的边界。

用法：
    uv run --no-sync python -m unittest discover -s tests/training -p test_go2_payload_round4_metrics.py
"""

from __future__ import annotations

import unittest

import torch

from src.tasks.locomotion.go2_supermimic.rl.payload_round4_metrics import (
    MASS_GRID_KG,
    episode_rows,
    summarize_rows,
)


def _run(*, envs=2, event=None, initial_mass=0.0, seconds=3.5):
    arrivals = int(seconds / 0.02) + 1
    shape = (arrivals, envs)
    truth = torch.full(shape, initial_mass)
    if event and event["kind"] == "mass_delta":
        truth[event["step"]:] += event["value"]
    valid = torch.ones(shape, dtype=torch.bool)
    has_action = valid.clone()
    has_action[-1] = False
    velocity_error = torch.zeros((*shape, 3))
    velocity_error[..., 0] = 0.3
    velocity_error[..., 1] = 0.4
    return {
        "metadata": {
            "seed": 17, "control_dt_s": 0.02,
            "event_start_steps": torch.full((int(event is not None), envs), event["step"] if event else -1),
            "scenario": {"name": "scenario", "initial_mass_kg": initial_mass, "events": (event,) if event else ()},
        },
        "steps": {
            "time_s": torch.arange(arrivals, dtype=torch.float64) * 0.02,
            "mean_kg": torch.full(shape, initial_mass),
            "true_mass_kg": truth, "finite": valid, "alive": valid.clone(), "has_action": has_action,
            "applied_action": torch.zeros((*shape, 12)), "velocity_error": velocity_error,
            "roll_deg": torch.zeros(shape), "pitch_deg": torch.zeros(shape),
        },
        "episode": {
            "failed": torch.zeros(envs, dtype=torch.bool), "legacy_tilt_failed": torch.zeros(envs, dtype=torch.bool),
            "base_contact_failed": torch.zeros(envs, dtype=torch.bool),
            "low_height_failed": torch.zeros(envs, dtype=torch.bool), "first_failure_step": torch.full((envs,), -1),
        },
    }


def _mass_event(step, delta):
    return {"step": step, "kind": "mass_delta", "value": delta, "duration_steps": 1}


class TestRound4Metrics(unittest.TestCase):
    def test_inclusive_deadline_and_hold_must_span_eleven_boundaries(self):
        event = 75
        run = _run(envs=4, event=_mass_event(event, 5.0))
        mean = run["steps"]["mean_kg"]
        mean[event + 25:event + 36, 0] = 4.5
        mean[event + 26:event + 37, 1] = 5.0
        mean[event + 12:event + 22, 2] = 5.0
        mean[event + 14:event + 25, 3] = 5.0
        run["steps"]["alive"][event + 23:, 3] = False
        rows = episode_rows(run, "test", "method")
        self.assertEqual([row["load_entry_by_0p5_count"] for row in rows], [1, 0, 1, 1])
        self.assertEqual([row["load_success_count"] for row in rows], [1, 0, 0, 0])
        self.assertAlmostEqual(rows[0]["load_first_entry_delay_s"], 0.5)
        self.assertAlmostEqual(rows[0]["load_confirmed_delay_s"], 0.7)
        self.assertEqual(rows[0]["load_confirmed_by_0p5_count"], 0)

    def test_unload_unconditional_and_preverified_rates_use_distinct_denominators(self):
        event = 75
        run = _run(event=_mass_event(event, -5.0), initial_mass=5.0)
        mean = run["steps"]["mean_kg"]
        mean[:, :] = 0.0
        mean[event - 11:event, 0] = 4.5
        mean[event - 10:event, 1] = 5.5
        rows = episode_rows(run, "test", "method")
        group = summarize_rows(rows)["groups"][0]
        self.assertEqual(group["unload_success_rate"], 1.0)
        self.assertEqual(group["unload_preidentified_rate"], 0.5)
        self.assertEqual(group["unload_verified_success_rate"], 0.5)
        self.assertEqual(group["unload_conditional_success_rate"], 1.0)
        self.assertEqual(group["unload_conditional_success_denominator"], 1)

    def test_absolute_false_alarm_uses_eight_intervals_and_ignores_final_boundary(self):
        run = _run(envs=4)
        mean = run["steps"]["mean_kg"]
        mean[60:68, 0] = 1.01
        mean[60:67, 1] = 1.01
        mean[60:80, 2] = 1.0
        mean[-8:, 3] = 1.1
        rows = episode_rows(run, "test", "method")
        self.assertEqual([row["false_alarm_count"] for row in rows], [1, 0, 0, 0])
        self.assertEqual([row["false_alarm_denominator"] for row in rows], [1, 1, 1, 1])

    def test_push_false_alarm_relative_to_before_push_is_distinct_from_absolute(self):
        event = {"step": 105, "kind": "push_force", "value": (0, 85, 0), "duration_steps": 8}
        run = _run(event=event, initial_mass=5.0)
        mean = run["steps"]["mean_kg"]
        mean[:] = 3.5
        mean[event["step"]:, 1] = 5.0
        rows = episode_rows(run, "test", "method")
        self.assertEqual([row["false_alarm_count"] for row in rows], [0, 1])
        self.assertEqual([row["absolute_false_alarm_count"] for row in rows], [1, 0])
        self.assertEqual(rows[0]["mass_mae_steady_kg"], 1.5)
        self.assertEqual(rows[1]["mass_mae_steady_kg"], 0.0)

    def test_alarm_during_push_counts_even_if_it_resolves_at_push_end(self):
        start = 105
        event = {"step": start, "kind": "push_force", "value": (0, 85, 0), "duration_steps": 8}
        run = _run(event=event, initial_mass=5.0)
        run["steps"]["mean_kg"][start:start + 8, 0] = 3.0
        run["steps"]["mean_kg"][start:start + 7, 1] = 3.0
        rows = episode_rows(run, "test", "method")
        self.assertEqual([row["false_alarm_count"] for row in rows], [1, 0])
        self.assertEqual([row["absolute_false_alarm_count"] for row in rows], [1, 0])

    def test_raw_grid_requires_post_event_window_and_local_candidate_branch(self):
        event = 75
        run = _run(event=_mass_event(event, 5.0))
        mean = run["steps"]["mean_kg"]
        total, envs = mean.shape
        grid = torch.as_tensor(MASS_GRID_KG).expand(total, envs, -1)
        centers = torch.ones_like(mean)
        centers[event + 2] = 5.0
        centers[event + 4, 1] = 5.0
        valid = torch.zeros_like(mean, dtype=torch.bool)
        valid[event + 2:event + 5] = True
        local = torch.zeros_like(mean)
        local[event + 4, 0] = 5.0
        replay = {
            "mean_kg": mean,
            "update_valid": valid,
            "update_window_start_step": (torch.arange(total)[:, None] - 4).expand_as(mean),
            "update_candidate_grid_kg": grid,
            "update_candidate_grid_mse": (grid - centers[..., None]).square(),
            "update_candidate_mass_kg": torch.full_like(mean, 5.0),
            "update_local_candidate_mass_kg": local,
        }
        rows = episode_rows(run, "test", "method", replay)
        self.assertEqual([row["load_raw_grid_entry_by_0p5_count"] for row in rows], [0, 1])
        self.assertEqual([row["load_local_candidate_entry_by_0p5_count"] for row in rows], [1, 0])
        self.assertEqual([row["load_entry_by_0p5_count"] for row in rows], [0, 0])
        group = summarize_rows(rows)["groups"][0]
        self.assertEqual(group["load_raw_grid_entry_by_0p5_rate"], 0.5)
        self.assertEqual(group["load_local_candidate_entry_by_0p5_rate"], 0.5)
        self.assertAlmostEqual(rows[0]["load_local_candidate_entry_delay_s"], 0.08)

    def test_pairing_reports_signed_reduction_in_physical_units(self):
        run = _run()
        candidate_estimate = {"mean_kg": torch.zeros_like(run["steps"]["mean_kg"])}
        run["steps"]["mean_kg"][:] = 2.0
        rows = episode_rows(run, "test", "baseline") + episode_rows(run, "test", "candidate", candidate_estimate)
        summary = summarize_rows(rows, baseline_label="baseline", bootstrap_draws=100)
        group = summary["groups"][0]
        self.assertAlmostEqual(group["speed_rmse_xy_steady_mps"], 0.5)
        contrast = next(item for item in summary["paired"] if item["metric"] == "mass_mae_steady_kg")
        self.assertEqual(contrast["difference"], -2.0)
        self.assertEqual(contrast["paired_episodes"], 2)
        self.assertEqual(contrast["ci95"], [-2.0, -2.0])


if __name__ == "__main__":
    unittest.main()
