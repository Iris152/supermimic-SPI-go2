# Copyright (c) 2026-2027 zh
"""内容：验证滑窗及快变质量估计的候选评分、新观测确认、去重、方差和环境隔离。

用法：
    CUDA_VISIBLE_DEVICES='' .venv/bin/python -m unittest discover -s tests/training -p test_go2_round4_mass_filter.py -v
"""

from dataclasses import replace
import unittest

import torch

from src.tasks.locomotion.go2_supermimic.rl.online_payload import ObservationWorldModel
from src.tasks.locomotion.go2_supermimic.rl.payload_round2_filter import FilterConfig, Round2MassEstimator
from src.tasks.locomotion.go2_supermimic.rl.payload_round4_filter import (
    FastMassEstimator, Round4FilterConfig, SlidingMassEstimator,
)


class _LinearMassSensor(torch.nn.Module):
    history_length = 20
    max_mass_kg = 6.0
    slope = 0.05

    def __init__(self):
        super().__init__()
        self.register_buffer("sensor_scale", torch.ones(30))
        self.register_buffer("residual_scale", torch.ones(4, 30))

    def predict_window(self, history, actions, mass):
        return (mass * self.slope)[:, None, None].expand(-1, 4, 30)


def _update(estimator, target, boundary, valid=None, latest=None):
    target = torch.as_tensor(target, dtype=torch.float32).reshape(-1)
    history = torch.zeros(len(target), 20, 42)
    actions = torch.zeros(len(target), 4, 12)
    observations = (target * estimator.model.slope)[:, None, None].expand(-1, 4, 30).clone()
    if latest is not None:
        observations[:, -1] = torch.as_tensor(latest, dtype=torch.float32).reshape(-1, 1) * estimator.model.slope
    return estimator.update(history, actions, observations, valid, boundary_step=boundary)


class TestRound4MassFilter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_fast_requires_following_new_frames_in_both_directions(self):
        for initial, target in ((0.0, 5.0), (5.0, 0.0)):
            with self.subTest(initial=initial):
                estimator = FastMassEstimator(_LinearMassSensor(), 1, "cpu", initial_mean=initial)
                first = _update(estimator, [target], 24)
                self.assertTrue(first['fast_proposed'][0])
                self.assertEqual(int(first['fast_new_frames'][0]), 0)
                self.assertEqual(float(estimator.mean[0]), initial)
                for boundary in (25, 26):
                    diagnostic = _update(estimator, [target], boundary)
                    self.assertFalse(diagnostic['accepted'][0])
                    self.assertEqual(float(estimator.mean[0]), initial)
                last = _update(estimator, [target], 27)
                self.assertTrue(last['fast_accepted'][0])
                self.assertEqual(int(last['fast_new_frames'][0]), 3)
                self.assertEqual(float(estimator.mean[0]), target)

    def test_sliding_local_large_change_cannot_reconfirm_from_three_old_samples(self):
        estimator = SlidingMassEstimator(_LinearMassSensor(), 1, "cpu")
        first = _update(estimator, [5.0], 24)
        self.assertTrue(first['local_proposed'][0])
        self.assertEqual(float(estimator.mean[0]), 0.0)
        opposing_latest = _update(estimator, [5.0], 25, latest=[0.0])
        self.assertFalse(opposing_latest['accepted'][0])
        self.assertEqual(int(opposing_latest['local_gain_streak'][0]), 0)
        supported_latest = _update(estimator, [0.0], 26, latest=[5.0])
        self.assertTrue(supported_latest['local_accepted'][0])
        self.assertEqual(float(estimator.mean[0]), float(first['local_candidate_mass_kg'][0]))

    def test_duplicate_boundary_does_not_add_process_noise_or_confirmation(self):
        estimator = FastMassEstimator(_LinearMassSensor(), 1, "cpu")
        _update(estimator, [5.0], 24)
        _update(estimator, [5.0], 25)
        mean, variance = estimator.mean.clone(), estimator.variance.clone()
        duplicate = _update(estimator, [5.0], 25)
        torch.testing.assert_close(estimator.mean, mean, rtol=0, atol=0)
        torch.testing.assert_close(estimator.variance, variance, rtol=0, atol=0)
        self.assertEqual(int(duplicate['fast_new_frames'][0]), 1)
        self.assertEqual(int(duplicate['round4_reason_code'][0]), 2)
        self.assertFalse(duplicate['fast_accepted'][0])

    def test_non_support_resets_consecutive_losses_and_information(self):
        cfg = replace(Round4FilterConfig(), variance_floor=1e-6)
        estimator = FastMassEstimator(_LinearMassSensor(), 1, "cpu", config=cfg)
        _update(estimator, [5.0], 24)
        good = _update(estimator, [5.0], 25)
        one_frame_information = float(good['round4_latest_information'][0])
        bad = _update(estimator, [5.0], 26, latest=[0.0])
        self.assertEqual(int(bad['fast_gain_streak'][0]), 0)
        self.assertEqual(float(bad['fast_evidence_information'][0]), 0.0)
        for boundary in (27, 28):
            diagnostic = _update(estimator, [5.0], boundary)
            self.assertFalse(diagnostic['accepted'][0])
        final = _update(estimator, [5.0], 29)
        self.assertEqual(int(final['fast_new_frames'][0]), 5)
        self.assertEqual(int(final['fast_gain_streak'][0]), 3)
        self.assertAlmostEqual(float(final['fast_evidence_information'][0]), 3 * one_frame_information, places=6)
        expected = 1 / (1 / (1 + 6 * 0.005) + 3 * one_frame_information)
        self.assertAlmostEqual(float(estimator.variance[0]), expected, places=6)

    def test_fast_freezes_mass_pair_while_grid_optimum_moves(self):
        estimator = FastMassEstimator(_LinearMassSensor(), 1, "cpu")
        _update(estimator, [5.0], 24)
        for boundary in (25, 26, 27):
            diagnostic = _update(estimator, [4.0], boundary)
            self.assertEqual(float(diagnostic['round4_global_mass_kg'][0]), 4.0)
            self.assertEqual(float(diagnostic['fast_frozen_candidate_kg'][0]), 5.0)
            self.assertEqual(float(diagnostic['fast_frozen_old_kg'][0]), 0.0)
        self.assertEqual(float(estimator.mean[0]), 5.0)

    def test_global_proposal_is_raw_grid_loss_optimum_and_local_candidate_is_separate(self):
        estimator = FastMassEstimator(_LinearMassSensor(), 1, "cpu", initial_variance=0.001,
                                      config=replace(Round4FilterConfig(), prior_strength=1000.0))
        diagnostic = _update(estimator, [5.0], 24)
        self.assertTrue(diagnostic['fast_proposed'][0])
        self.assertEqual(float(diagnostic['round4_global_mass_kg'][0]), 5.0)
        self.assertEqual(float(diagnostic['candidate_mass_kg'][0]), 5.0)
        self.assertLessEqual(float(diagnostic['local_candidate_mass_kg'][0]), 1.0)

    def test_gap_discards_pending_evidence_and_scales_Q_by_elapsed_control_steps(self):
        estimator = FastMassEstimator(_LinearMassSensor(), 1, "cpu")
        _update(estimator, [5.0], 24)
        _update(estimator, [5.0], 25)
        restarted = _update(estimator, [5.0], 28)
        self.assertEqual(int(restarted['fast_new_frames'][0]), 0)
        self.assertTrue(restarted['fast_proposed'][0])
        self.assertAlmostEqual(float(estimator.variance[0]), 1.025, places=6)
        self.assertFalse(restarted['fast_accepted'][0])
        for boundary in (29, 30, 31):
            diagnostic = _update(estimator, [5.0], boundary)
        self.assertTrue(diagnostic['fast_accepted'][0])

    def test_masked_invalid_and_reset_preserve_other_environment(self):
        estimator = FastMassEstimator(_LinearMassSensor(), 2, "cpu")
        _update(estimator, [5.0, 5.0], 24)
        for boundary in (25, 26, 27):
            diagnostic = _update(estimator, [5.0, 5.0], boundary, valid=torch.tensor([True, False]))
        torch.testing.assert_close(estimator.mean, torch.tensor([5.0, 0.0]))
        self.assertTrue(diagnostic['fast_accepted'][0])
        self.assertFalse(diagnostic['fast_active'][1])
        estimator.reset(torch.tensor([True, False]))
        torch.testing.assert_close(estimator.mean, torch.zeros(2))
        self.assertEqual(int(estimator.last_boundary[0]), -1)
        self.assertAlmostEqual(float(estimator.variance[1]), 1.005, places=6)

    def test_nonfinite_row_isolated_before_prediction_and_candidate_math(self):
        estimator = FastMassEstimator(_LinearMassSensor(), 2, "cpu")
        history = torch.zeros(2, 20, 42)
        actions = torch.zeros(2, 4, 12)
        observed = torch.full((2, 4, 30), 0.25)
        history[1, 0, 0], actions[1, 0, 0], observed[1, 0, 0] = float('nan'), float('inf'), float('nan')
        for boundary in range(24, 28):
            estimator.update(history, actions, observed, boundary_step=boundary)
        torch.testing.assert_close(estimator.mean, torch.tensor([5.0, 0.0]))
        self.assertTrue(estimator.variance.isfinite().all())
        self.assertFalse(estimator.fast_evidence.active[1])

    def test_invalidate_drops_evidence_without_changing_mean_or_variance(self):
        estimator = FastMassEstimator(_LinearMassSensor(), 1, "cpu")
        _update(estimator, [5.0], 24)
        _update(estimator, [5.0], 25)
        mean, variance = estimator.mean.clone(), estimator.variance.clone()
        estimator.invalidate_evidence()
        torch.testing.assert_close(estimator.mean, mean, rtol=0, atol=0)
        torch.testing.assert_close(estimator.variance, variance, rtol=0, atol=0)
        self.assertFalse(estimator.fast_evidence.active[0])
        self.assertEqual(int(estimator.fast_evidence.clock[0, 2]), 0)

    def test_deadline_acceptance_and_expiration_are_mutually_exclusive(self):
        estimator = FastMassEstimator(_LinearMassSensor(), 1, 'cpu', config=replace(
            Round4FilterConfig(), fast_required_new_frames=3, fast_max_age_steps=3))
        for boundary in range(24, 28):
            diagnostic = _update(estimator, [5.0], boundary)
        self.assertTrue(diagnostic['fast_accepted'][0])
        self.assertFalse(diagnostic['fast_expired'][0])
        other = FastMassEstimator(_LinearMassSensor(), 1, 'cpu', config=replace(
            Round4FilterConfig(), fast_required_new_frames=3, fast_max_age_steps=3))
        _update(other, [5.0], 24)
        for boundary in range(25, 28):
            failed = _update(other, [0.0], boundary)
        self.assertFalse(failed['fast_accepted'][0])
        self.assertTrue(failed['fast_expired'][0])
        self.assertFalse(other.fast_evidence.active[0])

    def test_all_mass_candidates_fit_poorly_cannot_start_fast(self):
        estimator = FastMassEstimator(_LinearMassSensor(), 1, 'cpu')
        diagnostic = _update(estimator, [1000.0], 24)
        self.assertFalse(diagnostic['fast_proposed'][0])
        self.assertGreater(float(diagnostic['round4_global_mse'][0]), estimator.config.fast_maximum_mse)

    def test_small_step_P_uses_latest_information_once(self):
        cfg = replace(Round4FilterConfig(), variance_floor=1e-6)
        estimator = SlidingMassEstimator(_LinearMassSensor(), 1, "cpu", config=cfg)
        diagnostic = _update(estimator, [0.5], 24)
        self.assertTrue(diagnostic['accepted'][0])
        latest = float(diagnostic['round4_latest_information'][0])
        self.assertAlmostEqual(float(diagnostic['information'][0]), 4 * latest, places=6)
        self.assertAlmostEqual(float(estimator.variance[0]), 1 / (1 / 1.005 + latest), places=6)

    def test_local_candidate_scoring_matches_round2_before_confirmation(self):
        model = _LinearMassSensor()
        estimator = SlidingMassEstimator(model, 3, 'cpu')
        baseline = Round2MassEstimator(model, 3, 'cpu', config=FilterConfig(
            process_variance=0.005, likelihood_memory=0.0, maximum_step_kg=1.0))
        history, actions = torch.zeros(3, 20, 42), torch.zeros(3, 4, 12)
        observed = torch.tensor([0.5, 2.0, 5.0])[:, None, None].expand(-1, 4, 30) * model.slope
        original = baseline.update(history, actions, observed)
        new = estimator.update(history, actions, observed, boundary_step=24)
        torch.testing.assert_close(new['local_candidate_mass_kg'], original['candidate_mass_kg'], rtol=0, atol=0)
        torch.testing.assert_close(new['candidate_grid_mse'][:, :27], original['candidate_grid_mse'], rtol=0, atol=0)
        torch.testing.assert_close(new['candidate_grid_score'][:, :27], original['candidate_grid_score'], rtol=0, atol=0)

    def test_shared_encoding_preserves_world_model_predictions_and_mass_JVP(self):
        torch.manual_seed(3405)
        model = ObservationWorldModel(hidden_dim=16, physical_delta_dim=80).eval().requires_grad_(False)
        estimator = FastMassEstimator(model, 2, 'cpu')
        history, actions = torch.randn(2, 20, 42), torch.randn(2, 4, 12)
        observed = model.predict_window(history, actions, torch.tensor([2.0, 4.0]))
        original_h, original_u, original_y = history.clone(), actions.clone(), observed.clone()
        diagnostic = estimator.update(history, actions, observed, boundary_step=24)
        masses = diagnostic['candidate_grid_kg']
        count = masses.shape[1]
        predictions = model.predict_window(history.repeat_interleave(count, 0), actions.repeat_interleave(count, 0),
                                            masses.flatten()).reshape(2, count, 4, 30)
        expected_cost = ((observed[:, None] - predictions) / estimator.scale).square().mean(dim=(2, 3))
        torch.testing.assert_close(diagnostic['candidate_grid_mse'], expected_cost, rtol=1e-5, atol=1e-6)
        _, jacobian = torch.func.jvp(lambda mass: model.predict_window(history, actions, mass),
                                     (torch.zeros(2),), (torch.ones(2),))
        torch.testing.assert_close(diagnostic['whitened_jacobian'], jacobian / estimator.scale, rtol=1e-5, atol=1e-6)
        for actual, expected in ((history, original_h), (actions, original_u), (observed, original_y)):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
