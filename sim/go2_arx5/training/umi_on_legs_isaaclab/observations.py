"""Observation terms for the official Link6DVelocity task.

The official observation is:
    state (42): local root ang vel (3), local gravity (3), dof pos (18), dof vel (18)
    task  (7):  target planar lin vel (2), target yaw rate (1), z height (1), target gravity (3)
    controller (18): last control (12 leg actions + 6 fixed arm actions)
Total: 67.
"""

from __future__ import annotations

import torch


def target_lin_vel(env, command_name: str = "base_velocity") -> torch.Tensor:
    """Official target_lin_vel[:, :2] * lin_vel_obs_scale (2.0)."""
    command = env.command_manager.get_term(command_name)
    return command.command[:, 0:2] * 2.0


def target_ang_vel(env, command_name: str = "base_velocity") -> torch.Tensor:
    """Official target_ang_vel[:, [2]] * ang_vel_obs_scale (0.25)."""
    command = env.command_manager.get_term(command_name)
    return command.command[:, 2:3] * 0.25


def target_z_height(env, command_name: str = "base_velocity") -> torch.Tensor:
    command = env.command_manager.get_term(command_name)
    return command.command[:, 3:4]


def target_local_gravity(env, command_name: str = "base_velocity") -> torch.Tensor:
    command = env.command_manager.get_term(command_name)
    return command.target_local_gravity


def position_controller_control(env) -> torch.Tensor:
    """Last 18-dim control of PositionControllerWithExtraFixedAction.

    The policy produces 12 leg actions; the 6 arm actions are the official
    fixed zero extra_action.
    """
    leg_actions = env.action_manager.action
    fixed_actions = torch.zeros(
        leg_actions.shape[0], 6, device=leg_actions.device, dtype=leg_actions.dtype
    )
    return torch.cat([leg_actions, fixed_actions], dim=-1)


# Official controller/DOF order: FR, FL, RR, RL (hip, thigh, calf) + arm.
OFFICIAL_JOINT_NAMES = [
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
]


def _official_joint_ids(env):
    asset = env.scene["robot"]
    joint_ids, _ = asset.find_joints(OFFICIAL_JOINT_NAMES, preserve_order=True)
    return asset, joint_ids


def joint_pos_official(env) -> torch.Tensor:
    """dof_pos in the official controller/DOF order, relative to default."""
    asset, joint_ids = _official_joint_ids(env)
    return asset.data.joint_pos[:, joint_ids] - asset.data.default_joint_pos[:, joint_ids]


def joint_vel_official(env) -> torch.Tensor:
    """dof_vel in the official controller/DOF order."""
    asset, joint_ids = _official_joint_ids(env)
    return asset.data.joint_vel[:, joint_ids]
