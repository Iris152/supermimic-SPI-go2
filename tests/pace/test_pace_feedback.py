# Copyright (c) 2026-2027 zh
"""
内容：用虚拟读数验证Go2速度反馈的惯导、支撑足修正和跨分支状态同步。

用法：
    uv run --no-sync python -m unittest discover -s tests/pace -p 'test_pace_feedback.py' -v
"""

from types import SimpleNamespace
import unittest

import numpy as np
import torch

from src.tasks.locomotion.go2_supermimic.mdp.reference_kinematics import Go2Kinematics
from src.tasks.locomotion.go2_supermimic.mdp.state_spec import FOOT_NAMES
from src.tasks.locomotion.go2_supermimic.rl.pace_feedback import PaceFeedback


class VirtualReadings:
    """仅提供估计器所需的机载读数，保留MJCF传感器地址布局。"""

    def __init__(self):
        self.sensors = torch.zeros(2, 6)
        self.sensors[:, 2] = 9.81
        self.model = SimpleNamespace(
            sensor={"robot/imu_lin_acc": SimpleNamespace(adr=[0], dim=[3]),
                    "robot/imu_ang_vel": SimpleNamespace(adr=[3], dim=[3])}.__getitem__,
            site={"robot/imu": SimpleNamespace(pos=np.array([-0.02557, 0., 0.04232]),
                                               quat=np.array([1., 0., 0., 0.]))}.__getitem__,
            geom={f"robot/{leg}_foot_collision": SimpleNamespace(size=[0.022])
                  for leg in FOOT_NAMES}.__getitem__,
            opt=SimpleNamespace(gravity=np.array([0., 0., -9.81])),
        )
        self.contacts = SimpleNamespace(
            primary_names=[f"{leg}_foot_collision" for leg in FOOT_NAMES],
            data=SimpleNamespace(force=torch.zeros(2, 4, 3), found=torch.zeros(2, 4)),
        )
        self.pose_reading = SimpleNamespace(physical=torch.tensor([[1., 0., 0., 0.]]).repeat(2, 1))
        self.joints = SimpleNamespace(joint_pos_biased=torch.zeros(2, 12), joint_vel=torch.zeros(2, 12))
        self.adapter = SimpleNamespace(
            task=SimpleNamespace(root_quat=slice(0, 4), joint_ids=torch.arange(12), kinematics=Go2Kinematics()),
            robot=SimpleNamespace(data=self.joints),
            raw_env=SimpleNamespace(
                sim=SimpleNamespace(mj_model=self.model, data=SimpleNamespace(sensordata=self.sensors)),
                scene={"feet_ground_contact": self.contacts},
            ),
            num_envs=2, step_dt=0.02, get_state=lambda: self.pose_reading,
        )


class PaceFeedbackTest(unittest.TestCase):
    def setUp(self):
        self.readings = VirtualReadings()
        self.feedback = PaceFeedback(self.readings.adapter)

    def test_inertial_propagation_uses_body_accelerometer_and_rotates_velocity(self):
        self.readings.pose_reading.physical[:] = torch.tensor([2**-0.5, 0., 0., 2**-0.5])
        self.readings.sensors[:, 0] = 2.0
        self.feedback.reset()
        self.feedback.update(self.readings.pose_reading)
        self.feedback.update(self.readings.pose_reading)
        torch.testing.assert_close(self.feedback.velocity_xy, torch.tensor([[0.08, 0.], [0.08, 0.]]), atol=1e-7, rtol=0)
        torch.testing.assert_close(self.feedback.reliability, torch.zeros(2, 1))
        torch.testing.assert_close(self.feedback.specific_force, self.readings.sensors[:, :3])

    def test_lever_arm_does_not_appear_as_body_translation_at_reset(self):
        self.readings.sensors[:, 5] = 1.0
        self.feedback.reset()
        self.feedback.update(self.readings.pose_reading)
        torch.testing.assert_close(self.feedback.velocity_xy, torch.zeros(2, 2), atol=1e-7, rtol=0)

    def test_support_constraints_correct_only_loaded_feet(self):
        self.readings.joints.joint_vel[:, 1::3] = 0.6
        self.readings.contacts.data.found[0] = 1.0
        self.readings.contacts.data.force[0, :, 2] = -40.0
        self.feedback.reset()
        for _ in range(20):
            self.feedback.update(self.readings.pose_reading)
        # 两段腿长及足半径合计0.448 m，竖直腿的支撑点速度为-0.448·qdot。
        expected = torch.tensor([[0.448 * 0.6, 0.], [0., 0.]])
        torch.testing.assert_close(self.feedback.velocity_xy, expected, atol=1e-5, rtol=0)
        torch.testing.assert_close(self.feedback.reliability, torch.tensor([[1.0], [0.0]]), atol=1e-5, rtol=0)

    def test_copy_rows_synchronizes_propagation_and_current_outputs(self):
        self.readings.sensors[:, :2] = torch.tensor([[2., 3.], [0., 0.]])
        self.feedback.reset()
        self.feedback.update(self.readings.pose_reading)
        self.feedback.copy_rows(torch.tensor([0]), torch.tensor([1]))
        torch.testing.assert_close(self.feedback.velocity_xy[0], self.feedback.velocity_xy[1], atol=0, rtol=0)
        torch.testing.assert_close(self.feedback.specific_force[0], self.feedback.specific_force[1], atol=0, rtol=0)
        self.readings.sensors[1] = self.readings.sensors[0]
        self.feedback.update(self.readings.pose_reading)
        torch.testing.assert_close(self.feedback.velocity_xy[0], self.feedback.velocity_xy[1], atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
