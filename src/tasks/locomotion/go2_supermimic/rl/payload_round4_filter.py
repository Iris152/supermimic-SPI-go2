# Copyright (c) 2026-2027 zh
"""内容：20ms滑窗质量滤波，以及仅用提出后新观测确认的冻结质量快变假设。"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor

from .online_payload import ObservationWorldModel, OnlineMassEstimator


@dataclass(frozen=True)
class Round4FilterConfig:
    minimum_information: float = 0.01
    minimum_new_information: float = 0.0025
    minimum_explained_fraction: float = 0.015
    prior_strength: float = 0.1
    variance_floor: float = 0.25
    local_step_kg: float = 1.0
    local_large_kg: float = 0.75
    local_required_new_frames: int = 1
    local_new_frame_min_gain: float = 0.015
    local_aggregate_min_gain: float = 0.015
    local_max_age_steps: int = 8
    local_maximum_mse: float | None = None
    fast_proposal_min_gain: float = 0.05
    fast_new_frame_min_gain: float = 0.015
    fast_aggregate_min_gain: float = 0.03
    fast_required_new_frames: int = 3
    fast_max_age_steps: int = 12
    fast_maximum_mse: float = 4.0
    fast_min_mass_delta_kg: float = 1.25

    def __post_init__(self):
        for name, value in self.__dict__.items():
            if value is None and name == "local_maximum_mse":
                continue
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Round 4 parameter {name} must be finite and nonnegative")
        for name in ("local_required_new_frames", "local_max_age_steps", "fast_required_new_frames", "fast_max_age_steps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"Round 4 parameter {name} must be a positive integer")
        if not 0 < self.local_large_kg <= self.local_step_kg or not 0 < self.variance_floor <= 36:
            raise ValueError("Local step, large-change boundary, and variance floor are inconsistent")
        if self.local_max_age_steps < self.local_required_new_frames or self.fast_max_age_steps < self.fast_required_new_frames:
            raise ValueError("Hypothesis deadlines must allow the required new observations")
        if self.fast_maximum_mse <= 0 or (self.local_maximum_mse is not None and self.local_maximum_mse <= 0):
            raise ValueError("Fit limits must be positive")
        if self.fast_min_mass_delta_kg <= self.local_step_kg:
            raise ValueError("Fast proposals must lie outside the local step range")
        if any(getattr(self, name) >= 1 for name in (
                "minimum_explained_fraction", "local_new_frame_min_gain", "local_aggregate_min_gain",
                "fast_proposal_min_gain", "fast_new_frame_min_gain", "fast_aggregate_min_gain")):
            raise ValueError("Relative improvement thresholds must be smaller than one")


class _PairEvidence:
    """冻结两个质量，仅累加提出之后尚未计入的最新观测残差。"""

    def __init__(self, num_envs: int, device):
        self.active = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.masses = torch.zeros(num_envs, 2, device=device)  # 候选、旧质量
        self.sums = torch.zeros(num_envs, 3, device=device)  # 旧MSE、新MSE、最新观测JVP信息
        self.clock = torch.zeros(num_envs, 4, dtype=torch.long, device=device)  # 提出、最后计入、数量、连胜

    def clear(self, mask: Tensor):
        self.active &= ~mask
        self.masses.masked_fill_(mask[:, None], 0.0)
        self.sums.masked_fill_(mask[:, None], 0.0)
        self.clock.masked_fill_(mask[:, None], 0)

    def start(self, mask: Tensor, candidate: Tensor, old: Tensor, boundary: Tensor):
        self.active |= mask
        self.masses.copy_(torch.where(mask[:, None], torch.stack((candidate, old), 1), self.masses))
        self.sums.masked_fill_(mask[:, None], 0.0)
        new_clock = torch.stack((boundary, boundary, torch.zeros_like(boundary), torch.zeros_like(boundary)), 1)
        self.clock.copy_(torch.where(mask[:, None], new_clock, self.clock))

    def observe(self, predictions: Tensor, observed: Tensor, scale: Tensor, information: Tensor,
                valid: Tensor, boundary: Tensor, *, frame_min_gain: float, maximum_mse: float,
                minimum_information: float):
        # predictions为[N,2,30]，只含当前四步滚动预测的末端；前三个重叠Y不进入证据。
        cost = ((predictions - observed[:, None]) / scale).square().mean(-1)
        new_mse, old_mse = cost[:, 0], cost[:, 1]
        finite = torch.isfinite(cost).all(1) & torch.isfinite(information)
        fresh = (self.active & valid & finite & (boundary > self.clock[:, 0])
                 & (boundary > self.clock[:, 1]))
        gain = (old_mse - new_mse) / old_mse.clamp_min(1e-8)
        good = (fresh & (gain >= frame_min_gain) & (new_mse <= maximum_mse)
                & (old_mse > 1e-6) & (information >= minimum_information))
        increment = torch.stack((old_mse, new_mse, information), 1)
        frames = self.clock[:, 2] + fresh.long()
        streak = torch.where(good, self.clock[:, 3] + 1, 0)
        # 不支持候选的新帧会打断连续段；MSE与信息只属于当前连续支持段，不能拼接旧证据。
        segment_sums = torch.where(good[:, None], self.sums + increment, 0.0)
        self.sums.copy_(torch.where(fresh[:, None], segment_sums, self.sums))
        updated_clock = torch.stack((self.clock[:, 0], boundary, frames, streak), 1)
        self.clock.copy_(torch.where(fresh[:, None], updated_clock, self.clock))
        aggregate_gain = (self.sums[:, 0] - self.sums[:, 1]) / self.sums[:, 0].clamp_min(1e-8)
        aggregate_mse = self.sums[:, 1] / self.clock[:, 3].clamp_min(1)
        return {"fresh": fresh, "gain": gain, "aggregate_gain": aggregate_gain,
                "aggregate_new_mse": aggregate_mse, "finite": finite}

    def diagnostics(self, prefix: str, observation: dict[str, Tensor]):
        active = self.active
        nan = torch.full_like(self.masses[:, 0], float("nan"))
        return {f"{prefix}_active": active.clone(),
                f"{prefix}_frozen_candidate_kg": torch.where(active, self.masses[:, 0], nan),
                f"{prefix}_frozen_old_kg": torch.where(active, self.masses[:, 1], nan),
                f"{prefix}_proposal_step": torch.where(active, self.clock[:, 0], -1),
                f"{prefix}_last_observation_step": torch.where(active, self.clock[:, 1], -1),
                f"{prefix}_new_frames": self.clock[:, 2].clone(), f"{prefix}_gain_streak": self.clock[:, 3].clone(),
                f"{prefix}_evidence_information": self.sums[:, 2].clone(),
                f"{prefix}_new_frame_gain": torch.where(observation["fresh"], observation["gain"], nan),
                f"{prefix}_aggregate_gain": torch.where(active, observation["aggregate_gain"], nan),
                f"{prefix}_aggregate_new_mse": torch.where(active, observation["aggregate_new_mse"], nan)}


class SlidingMassEstimator(OnlineMassEstimator):
    """复用local_low_q评分，每20ms用四步滑窗提出候选，用新到的末端观测确认大步。

    update(H_s,U[s:s+4],Y[s+1:s+5],valid,boundary_step=s+4)在每个控制步调用。
    H/U/Y的四步用于GN和候选评分；P校正及冻结候选确认只使用最新Y[-1]。
    boundary_step为全局动作边界int或[N]整数张量；重复边界不更新Q或确认，跳帧清证据。
    不传boundary_step时，调用方必须保证每次调用恰好前进一个20ms控制步。
    """

    window_stride_steps = 1
    process_variance_per_step = 0.005
    fast_enabled = False
    reason_codes = {0: "small_local_accepted", 1: "invalid", 2: "duplicate_boundary",
                    3: "local_confirmation", 4: "local_large_accepted", 5: "fast_confirmation",
                    6: "fast_accepted", 7: "low_information", 8: "low_window_gain", 9: "poor_fit",
                    10: "tiny_residual", 11: "no_change", 12: "hypothesis_expired"}

    def __init__(self, model, num_envs: int, device, *, initial_mean: float = 0.0,
                 initial_variance: float = 1.0, config: Round4FilterConfig = Round4FilterConfig()):
        if (isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs < 1
                or not math.isfinite(model.max_mass_kg) or model.max_mass_kg <= 0):
            raise ValueError("Round 4 needs a positive environment count and mass range")
        if not math.isfinite(initial_mean) or not 0 <= initial_mean <= model.max_mass_kg:
            raise ValueError("Initial mean must lie inside the world-model mass range")
        if not math.isfinite(initial_variance) or initial_variance <= 0:
            raise ValueError("Initial variance must be finite and positive")
        super().__init__(model, num_envs, device, initial_mean=initial_mean, initial_variance=initial_variance,
                         process_variance=self.process_variance_per_step, minimum_information=config.minimum_information,
                         minimum_explained_fraction=config.minimum_explained_fraction,
                         maximum_step_kg=config.local_step_kg, large_change_kg=config.local_large_kg)
        self.config = config
        self.grid = torch.arange(25, device=self.device) * (model.max_mass_kg / 24)
        self.scale = getattr(model, "residual_scale", model.sensor_scale).expand(4, 30)
        if not bool(torch.isfinite(self.scale).all()) or not bool((self.scale > 0).all()):
            raise ValueError("World-model residual scales must be finite and positive")
        self.local_evidence = _PairEvidence(num_envs, self.device)
        self.fast_evidence = _PairEvidence(num_envs, self.device)
        self.last_boundary = torch.full((num_envs,), -1, dtype=torch.long, device=self.device)
        self.implicit_boundary = 0
        self.shared_encoder = type(model) is ObservationWorldModel

    @torch.no_grad()
    def invalidate_evidence(self, mask: Tensor | None = None):
        mask = torch.ones_like(self.mean, dtype=torch.bool) if mask is None else mask
        self.local_evidence.clear(mask)
        self.fast_evidence.clear(mask)
        self.pending_count[mask] = 0
        self.pending_sign[mask] = 0.0

    @torch.no_grad()
    def reset(self, mask: Tensor | None = None):
        super().reset(mask)
        self.invalidate_evidence(mask)
        self.last_boundary[slice(None) if mask is None else mask] = -1

    def _clock(self, boundary_step):
        self.implicit_boundary += 1
        if boundary_step is None:
            return torch.full_like(self.last_boundary, self.implicit_boundary)
        if isinstance(boundary_step, int) and not isinstance(boundary_step, bool):
            return torch.full_like(self.last_boundary, boundary_step)
        if (not isinstance(boundary_step, Tensor) or boundary_step.shape != self.last_boundary.shape
                or boundary_step.dtype not in (torch.int32, torch.int64)):
            raise ValueError("boundary_step must be an integer or an [N] integer tensor")
        return boundary_step.to(self.device)

    def _rollout(self, latent: Tensor, sensor: Tensor, actions: Tensor, mass: Tensor):
        predictions = []
        for action in actions.unbind(1):
            latent, sensor, _, _ = self.model.advance(latent, sensor, action, mass)
            predictions.append(sensor)
        return torch.stack(predictions, 1)

    @torch.no_grad()
    def update(self, history: Tensor, actions: Tensor, observations: Tensor, valid: Tensor | None = None,
               *, boundary_step: int | Tensor | None = None):
        if (history.shape != (len(self.mean), self.model.history_length, 42)
                or actions.shape != (len(self.mean), 4, 12) or observations.shape != (len(self.mean), 4, 30)):
            raise ValueError("Round 4 needs history [N,L,42], actions [N,4,12], observations [N,4,30]")
        cfg, local, fast = self.config, self.local_evidence, self.fast_evidence
        boundary = self._clock(boundary_step)
        elapsed = torch.where(self.last_boundary >= 0, boundary - self.last_boundary, 1)
        fresh_boundary = elapsed > 0
        valid = torch.ones_like(self.mean, dtype=torch.bool) if valid is None else valid.bool().clone()
        sample_valid = (valid & torch.isfinite(history).all(dim=(1, 2)) & torch.isfinite(actions).all(dim=(1, 2))
                        & torch.isfinite(observations).all(dim=(1, 2)))
        self.invalidate_evidence(~sample_valid | (fresh_boundary & (elapsed > 1)))
        valid = sample_valid & fresh_boundary
        # 无效行先隔离，以免混合批次中的NaN传入JVP或候选索引。
        history = torch.where(valid[:, None, None], history, 0.0)
        actions = torch.where(valid[:, None, None], actions, 0.0)
        observations = torch.where(valid[:, None, None], observations, 0.0)
        mean = self.mean.clone()
        prior = (self.variance + self.process_variance_per_step * elapsed.clamp_min(0)).clamp(max=36.0)
        latent = self.model.encode(history) if self.shared_encoder else None

        def predict(mass):
            if latent is None:
                return self.model.predict_window(history, actions, mass)
            return self._rollout(latent, history[:, -1, :30], actions, mass)

        prediction, derivative = torch.func.jvp(predict, (mean,), (torch.ones_like(mean),))
        residual, jacobian = (observations - prediction) / self.scale, derivative / self.scale
        information, numerator = jacobian.square().sum(dim=(1, 2)), (jacobian * residual).sum(dim=(1, 2))
        latest_information = jacobian[:, -1].square().sum(-1)
        valid &= torch.isfinite(information) & torch.isfinite(numerator) & torch.isfinite(latest_information)
        numerator = torch.where(valid, numerator, 0.0)
        safe_information = torch.where(valid, information, 0.0)
        gn = (numerator / (safe_information + prior.reciprocal() + self.ridge)).clamp(-cfg.local_step_kg, cfg.local_step_kg)
        proposal = (mean + gn).clamp(0, self.model.max_mass_kg)
        pairs = (local, fast) if self.fast_enabled else (local,)
        frozen = [torch.where(pair.active[:, None], pair.masses, mean[:, None]) for pair in pairs]
        candidates = torch.cat((self.grid.expand(len(mean), -1), proposal[:, None], mean[:, None], *frozen), 1)
        count = candidates.shape[1]
        batched_actions = actions.repeat_interleave(count, 0)
        if latent is None:
            predictions = self.model.predict_window(history.repeat_interleave(count, 0), batched_actions, candidates.flatten())
        else:
            predictions = self._rollout(latent.repeat_interleave(count, 0), history[:, -1, :30].repeat_interleave(count, 0),
                                        batched_actions, candidates.flatten())
        predictions = predictions.reshape(len(mean), count, 4, 30)
        cost = ((observations[:, None] - predictions) / self.scale).square().mean(dim=(2, 3))
        valid &= torch.isfinite(cost).all(1)
        self.invalidate_evidence(~valid & fresh_boundary)
        score = cost + cfg.prior_strength * (candidates - mean[:, None]).square() / (prior[:, None] * 120)
        local_score = score.masked_fill((candidates - mean[:, None]).abs() > cfg.local_step_kg + 1e-6, float("inf"))
        local_index = local_score[:, :27].argmin(1)
        global_index = cost[:, :25].argmin(1)
        global_mass = candidates.gather(1, global_index[:, None]).squeeze(1)
        old_mse = cost[:, 26]
        local_mse = cost.gather(1, local_index[:, None]).squeeze(1)
        global_mse = cost.gather(1, global_index[:, None]).squeeze(1)
        local_gain = (old_mse - local_mse) / old_mse.clamp_min(1e-8)
        global_gain = (old_mse - global_mse) / old_mse.clamp_min(1e-8)
        local_candidate = candidates.gather(1, local_index[:, None]).squeeze(1)
        local_fit_limit = float("inf") if cfg.local_maximum_mse is None else cfg.local_maximum_mse
        local_supported = (valid & (information >= cfg.minimum_information) & (local_gain >= cfg.minimum_explained_fraction)
                           & (old_mse > 1e-6) & (local_mse <= local_fit_limit))
        local_observation = local.observe(predictions[:, 27:29, -1], observations[:, -1], self.scale[-1], latest_information,
                                          valid, boundary, frame_min_gain=cfg.local_new_frame_min_gain,
                                          maximum_mse=local_fit_limit, minimum_information=cfg.minimum_new_information)
        local_confirmed = (local.active & local_observation["fresh"]
                           & (local.clock[:, 3] >= cfg.local_required_new_frames)
                           & (local_observation["aggregate_gain"] >= cfg.local_aggregate_min_gain)
                           & (local_observation["aggregate_new_mse"] <= local_fit_limit))
        local_expired = local.active & valid & (boundary - local.clock[:, 0] >= cfg.local_max_age_steps)
        fast_was_active = fast.active.clone()
        fast_accepted = torch.zeros_like(valid)
        fast_proposed = torch.zeros_like(valid)
        fast_expired = torch.zeros_like(valid)
        fast_observation = None
        if self.fast_enabled:
            fast_observation = fast.observe(predictions[:, 29:31, -1], observations[:, -1], self.scale[-1], latest_information,
                                            valid, boundary, frame_min_gain=cfg.fast_new_frame_min_gain,
                                            maximum_mse=cfg.fast_maximum_mse, minimum_information=cfg.minimum_new_information)
            fast_accepted = (fast.active & fast_observation["fresh"] & (fast.clock[:, 3] >= cfg.fast_required_new_frames)
                             & (fast_observation["aggregate_gain"] >= cfg.fast_aggregate_min_gain)
                             & (fast_observation["aggregate_new_mse"] <= cfg.fast_maximum_mse))
            fast_expired = fast.active & valid & (boundary - fast.clock[:, 0] >= cfg.fast_max_age_steps)
            fast_expired &= ~fast_accepted
            fast_proposed = (valid & ~fast_was_active & (information >= cfg.minimum_information)
                             & (global_gain >= cfg.fast_proposal_min_gain) & (global_mse <= cfg.fast_maximum_mse)
                             & ((global_mass - mean).abs() >= cfg.fast_min_mass_delta_kg) & (old_mse > 1e-6))
            fast.start(fast_proposed, global_mass, mean, boundary)
        fast_holding = (fast_was_active & ~fast_expired) | fast_proposed
        local_accepted = local_confirmed & ~fast_holding & ~fast_accepted
        small_accepted = (local_supported & ((local_candidate - mean).abs() < cfg.local_large_kg)
                          & ~fast_holding & ~fast_accepted & ~local_accepted)
        accepted = fast_accepted | local_accepted | small_accepted
        local_expired &= ~local_accepted
        chosen_index = torch.where(local_accepted, 27, local_index)
        if self.fast_enabled:
            chosen_index = torch.where(fast_was_active & ~fast_expired, 29, chosen_index)
            chosen_index = torch.where(fast_proposed, global_index, chosen_index)
            chosen_index = torch.where(fast_accepted, 29, chosen_index)
        candidate = candidates.gather(1, chosen_index[:, None]).squeeze(1)
        final_mse = cost.gather(1, chosen_index[:, None]).squeeze(1)
        final_gain = (old_mse - final_mse) / old_mse.clamp_min(1e-8)
        accepted_information = torch.where(local_accepted, local.sums[:, 2], latest_information)
        accepted_information = torch.where(fast_accepted, fast.sums[:, 2], accepted_information)
        posterior = (prior.reciprocal() + accepted_information).reciprocal().clamp(cfg.variance_floor, 36.0)
        self.mean.copy_(torch.where(accepted, candidate, mean))
        self.variance.copy_(torch.where(valid, torch.where(accepted, posterior, prior), self.variance))
        start_local = (local_supported & ~local.active & ~fast_holding & ~accepted
                       & ((local_candidate - mean).abs() >= cfg.local_large_kg))
        local.start(start_local, local_candidate, mean, boundary)
        result = {"candidate_mass_kg": candidate, "gauss_newton_mass_kg": proposal, "delta_mass_kg": candidate - mean,
                  "information": information, "signed_jtr": numerator, "explained_fraction": final_gain,
                  "residual_mse": old_mse, "candidate_mse": final_mse, "accepted": accepted,
                  "candidate_grid_kg": candidates, "candidate_grid_mse": cost, "candidate_grid_score": local_score,
                  "whitened_residual": residual, "whitened_jacobian": jacobian,
                  "round4_boundary_step": boundary.clone(), "round4_fresh_observation": valid.clone(),
                  "round4_elapsed_steps": elapsed.clamp_min(0), "round4_latest_information": latest_information,
                  "round4_posterior_information": torch.where(accepted, accepted_information, 0.0),
                  "round4_global_mass_kg": global_mass, "round4_global_gain": global_gain,
                  "round4_global_mse": global_mse, "local_proposed": start_local,
                  "local_candidate_mass_kg": local_candidate,
                  "local_accepted": local_accepted, "local_expired": local_expired,
                  "fast_proposed": fast_proposed, "fast_accepted": fast_accepted, "fast_expired": fast_expired}
        result.update(local.diagnostics("local", local_observation))
        if self.fast_enabled:
            result.update(fast.diagnostics("fast", fast_observation))
        reason = torch.full_like(boundary, 11)
        reason[information < cfg.minimum_information] = 7
        reason[local_gain < cfg.minimum_explained_fraction] = 8
        reason[local_mse > local_fit_limit] = 9
        reason[old_mse <= 1e-6] = 10
        reason[local.active] = 3
        reason[local_expired | fast_expired] = 12
        reason[fast_holding] = 5
        reason[small_accepted] = 0
        reason[local_accepted] = 4
        reason[fast_accepted] = 6
        reason[~sample_valid] = 1
        reason[~fresh_boundary & sample_valid] = 2
        result["round4_reason_code"] = reason
        local.clear(accepted | local_expired | fast_holding)
        fast.clear(accepted | fast_expired)
        self.pending_count.copy_(local.clock[:, 3])
        self.pending_sign.copy_((local.masses[:, 0] - local.masses[:, 1]).sign())
        self.last_boundary.copy_(torch.where(valid, boundary, self.last_boundary))
        return result


class FastMassEstimator(SlidingMassEstimator):
    """允许全局质量快变提案；冻结期间保持旧belief，独立新观测连续支持后一次发布。"""

    fast_enabled = True
