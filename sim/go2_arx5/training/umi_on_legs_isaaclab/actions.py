"""Official PositionControllerWithExtraFixedAction.

The official controller has control_dim=18 and num_actions=12: the policy
controls the 12 leg joints and the 6 arm joints are a fixed zero extra action.
The official task also sets ctrl_delay = 0.02 s (one 50 Hz control step) for
the 12 leg joints. The arm target remains the zero extra action immediately.

Torque computation is done by Isaac Lab's explicit IdealPDActuator with the
official kp/kd/torque limits, which matches the official
``kp * (target - q) - kd * qdot`` controller.
"""

from __future__ import annotations

import torch

from isaaclab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from isaaclab.utils import configclass


class PositionControllerWithExtraFixedAction(JointPositionAction):
    """12 policy-controlled leg joints (one control-step delayed) + 6 fixed arms."""

    def __init__(self, cfg: "PositionControllerWithExtraFixedActionCfg", env):
        super().__init__(cfg, env)
        self.fixed_action = torch.zeros(
            self.num_envs, self.cfg.fixed_action_dim, device=self.device
        )
        # Official extra fixed action: arm targets = controller offset every step.
        self._fixed_joint_ids, _ = self._asset.find_joints(
            self.cfg.fixed_joint_names, preserve_order=True
        )
        self._fixed_joint_positions = torch.tensor(
            self.cfg.fixed_joint_positions, device=self.device, dtype=torch.float32
        ).unsqueeze(0).repeat(self.num_envs, 1)
        # Official ctrl_delay: one 50 Hz step. The buffer is zeroed on reset,
        # so the first target after reset is the controller offset.
        self._prev_actions = torch.zeros(
            self.num_envs, self.action_dim, device=self.device
        )

    def process_actions(self, actions: torch.Tensor):
        # Store the current raw action for policy observations and action_rate.
        self._raw_actions[:] = actions
        # Apply the previous raw action (official ctrl.buffer[1]).
        self._processed_actions = self._prev_actions * self._scale + self._offset
        self._prev_actions[:] = actions

    def apply_actions(self) -> None:
        # Apply the 12 delayed leg targets, then hold the 6 arm joints at the
        # official zero extra fixed action.
        super().apply_actions()
        self._asset.set_joint_position_target(
            self._fixed_joint_positions, joint_ids=self._fixed_joint_ids
        )

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            self._prev_actions[:] = 0.0
        else:
            self._prev_actions[env_ids] = 0.0

    @property
    def last_control(self) -> torch.Tensor:
        return torch.cat([self.action, self.fixed_action], dim=-1)


@configclass
class PositionControllerWithExtraFixedActionCfg(JointPositionActionCfg):
    fixed_action_dim: int = 6
    fixed_joint_names: list[str] = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
    # Official extra_action is torch.full(6, 0.0) and the fixed-task
    # controller offset for the arm is also all zeros.
    fixed_joint_positions: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    class_type: type = PositionControllerWithExtraFixedAction
