# Copyright (c) 2026-2027 zh
"""
内容：在CUDA MuJoCo Warp环境中验证PACE分支快照的积分状态和重复响应。

用法：
    uv run --no-sync python -m unittest tests.pace.test_pace_snapshot -v
"""

import unittest

import torch

from src.config.go2.go2_reference_supermimic_config import Go2ReferenceCfg
from src.tasks.locomotion.go2_supermimic.rl.pace_snapshot import PaceSnapshot
from src.tasks.locomotion.go2_supermimic.rl.transition_adapter import Go2TransitionAdapter


class PaceSnapshotTest(unittest.TestCase):
    def test_integral_snapshot_and_repeated_closed_loop_are_identical(self):
        if not torch.cuda.is_available():
            self.skipTest("PACE snapshot parity requires CUDA MuJoCo Warp")

        torch.set_num_threads(1)
        cfg = Go2ReferenceCfg()
        cfg.env.num_envs = 3
        cfg.terrain.mode = "flat"
        cfg.terrain.curriculum = False
        cfg.domain_randomization.enabled = False
        cfg.noise.add_noise = False
        cfg.experiment.pace_enabled = True
        cfg.control.delay_min_lag = 0
        cfg.control.delay_max_lag = 0
        cfg.control.delay_hold_prob = 0.0

        adapter = Go2TransitionAdapter(cfg, device="cuda:0", play=True, no_terminations=True)
        try:
            command = torch.tensor(((0.45, 0.1, 0.0),) * 3, device=adapter.device)
            adapter.set_play_commands(command)
            adapter.reset()
            snapshot = PaceSnapshot(adapter)
            raw = adapter.raw_env
            data = raw.sim.data
            source = torch.tensor((0, 0), dtype=torch.long, device=adapter.device)
            target = torch.tensor((1, 2), dtype=torch.long, device=adapter.device)

            data.qpos[1, 2] += 0.025
            data.qpos[2, 2] += 0.040
            data.qvel[1, 0] = 0.375
            data.qvel[2, 1] = -0.225
            raw.sim.forward()
            adapter._state.physical[1, 0] = -1.0
            adapter._state.physical[2, 0] = -2.0
            adapter._state.memory[1, 0] = 0.75
            adapter._state.memory[2, 0] = -0.75
            raw.scene["robot"].data.joint_pos_target[1:] = 0.2
            adapter.pace.eta[1:] = 1.0
            adapter.pace.disturbance[1:] = 0.5
            raw.pace_torque_peak[1:] = 0.7
            for name in ("ctrl", "qfrc_applied", "xfrc_applied", "qacc_warmstart"):
                getattr(data, name)[1:] = 0.15
            adapter._episode_reward_sums[next(iter(adapter._episode_reward_sums))][1:] = 3.0
            raw.action_manager._action[1:] = 1.0
            raw.action_manager._prev_action[1:] = 0.8
            raw.action_manager._prev_prev_action[1:] = 0.6
            action_term = raw.action_manager.get_term("joint_pos")
            action_term._raw_actions[1:] = 0.4
            action_term._processed_actions[1:] = 0.3
            foot_air = raw.scene["feet_ground_contact"]._air_time_state
            foot_air.current_air_time[0] = 0.12
            foot_air.current_air_time[1] = 0.44
            foot_air.current_air_time[2] = 0.36
            leg_force_history = raw.scene["leg_ground_contact"]._history_state["force"]
            leg_force_history[0] = 0.35
            leg_force_history[1:] = 0.95

            integration_error, physical_error = snapshot.fork(source, target)
            torch.testing.assert_close(integration_error, torch.zeros(2, device=adapter.device), atol=0, rtol=0)
            torch.testing.assert_close(physical_error, torch.zeros(2, device=adapter.device), atol=0, rtol=0)
            torch.testing.assert_close(data.qpos[:1].expand_as(data.qpos[1:]), data.qpos[1:], atol=0, rtol=0)
            torch.testing.assert_close(data.qvel[:1].expand_as(data.qvel[1:]), data.qvel[1:], atol=0, rtol=0)
            for name in ("ctrl", "qfrc_applied", "xfrc_applied", "qacc_warmstart"):
                values = getattr(data, name)
                torch.testing.assert_close(values[:1].expand_as(values[1:]), values[1:], atol=0, rtol=0)
            torch.testing.assert_close(adapter._state.data[:1].expand_as(adapter._state.data[1:]),
                                       adapter._state.data[1:], atol=0, rtol=0)
            torch.testing.assert_close(adapter.pace.eta[:1].expand_as(adapter.pace.eta[1:]),
                                       adapter.pace.eta[1:], atol=0, rtol=0)
            torch.testing.assert_close(adapter.pace.disturbance[:1].expand_as(adapter.pace.disturbance[1:]),
                                       adapter.pace.disturbance[1:], atol=0, rtol=0)
            torch.testing.assert_close(raw.pace_torque_peak[:1].expand_as(raw.pace_torque_peak[1:]),
                                       raw.pace_torque_peak[1:], atol=0, rtol=0)
            torch.testing.assert_close(foot_air.current_air_time[:1].expand_as(foot_air.current_air_time[1:]),
                                       foot_air.current_air_time[1:], atol=0, rtol=0)
            torch.testing.assert_close(leg_force_history[:1].expand_as(leg_force_history[1:]),
                                       leg_force_history[1:], atol=0, rtol=0)
            for name in ("_action", "_prev_action", "_prev_prev_action"):
                values = getattr(raw.action_manager, name)
                torch.testing.assert_close(values[:1].expand_as(values[1:]), values[1:], atol=0, rtol=0)
            for name in ("_raw_actions", "_processed_actions"):
                values = getattr(action_term, name)
                torch.testing.assert_close(values[:1].expand_as(values[1:]), values[1:], atol=0, rtol=0)

            rollout_errors = []
            torque_errors = []
            actions = torch.zeros(3, adapter.task.spec.action_dim, device=adapter.device)
            for _ in range(6):
                transition = adapter.step(actions)
                rollout_errors.append((transition.final_state.data[:1] - transition.final_state.data[1:])
                                      .abs().amax())
                torque_errors.append((raw.pace_torque_peak[:1] - raw.pace_torque_peak[1:]).abs().amax())

            torch.testing.assert_close(torch.stack(rollout_errors), torch.zeros(6, device=adapter.device),
                                       atol=1e-7, rtol=0)
            torch.testing.assert_close(torch.stack(torque_errors), torch.zeros(6, device=adapter.device),
                                       atol=1e-7, rtol=0)
        finally:
            adapter.close()


if __name__ == "__main__":
    unittest.main()
