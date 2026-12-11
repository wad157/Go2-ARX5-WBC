"""Reward terms ported from the official UMI-on-Legs Link6DVelocity task.

Official sources:
    mani-centric-wbc/legged_gym/env/isaacgym/task.py
    mani-centric-wbc/legged_gym/env/isaacgym/constraints.py
    mani-centric-wbc/config/env/tasks/locomotion6d.yaml

The official env computes the total reward, then clips it to >= 0
(``rewards.only_positive_rewards``) and multiplies by ``reward_dt_scale``
(sim dt * decimation = 0.02). The clipping/scaling is done by
``UmiManagerBasedRLEnv`` so the terms below keep their official raw values.
"""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import ManagerTermBase, SceneEntityCfg


def lin_vel(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    """Official task/lin_vel: exp(-||v_target_xy - v_base_xy||^2 / 0.25)."""
    command = env.command_manager.get_term(command_name)
    asset = env.scene["robot"]
    error = torch.norm(command.command[:, :2] - asset.data.root_lin_vel_b[:, :2], dim=-1)
    return torch.exp(-torch.square(error) / 0.25)


def yaw(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    """Official task/yaw: exp(-(wz_target - w_base_z)^2 / 0.25)."""
    command = env.command_manager.get_term(command_name)
    asset = env.scene["robot"]
    error = torch.abs(command.command[:, 2] - asset.data.root_ang_vel_b[:, 2])
    return torch.exp(-torch.square(error) / 0.25)


def z_height(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    """Official task/z_height: exp(-(z_target - z_base)^2 / 0.01)."""
    command = env.command_manager.get_term(command_name)
    asset = env.scene["robot"]
    error = torch.square(command.command[:, 3] - asset.data.root_pos_w[:, 2])
    return torch.exp(-error / 0.01)


def gravity(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    """Official task/gravity: exp(-||g_target - projected_gravity||^2 / 0.05)."""
    command = env.command_manager.get_term(command_name)
    asset = env.scene["robot"]
    error = torch.sum(
        torch.square(command.target_local_gravity - asset.data.projected_gravity_b), dim=-1
    )
    return torch.exp(-error / 0.05)


class joint_acc_control(ManagerTermBase):
    """Official constraint/joint_acc: sum((prev_dof_vel - dof_vel) / control_dt)^2.

    The official env computes a finite difference between consecutive 50 Hz
    joint velocities, not the physics-engine acceleration at 200 Hz.
    """

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.asset = env.scene[cfg.params["asset_cfg"].name]
        self.prev_joint_vel = torch.zeros_like(self.asset.data.joint_vel)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        joint_vel = self.asset.data.joint_vel[:, asset_cfg.joint_ids]
        acc = (self.prev_joint_vel[:, asset_cfg.joint_ids] - joint_vel) / env.step_dt
        self.prev_joint_vel = self.asset.data.joint_vel.clone()
        return torch.sum(torch.square(acc), dim=1)

    def reset(self, env_ids=None):
        if env_ids is None:
            self.prev_joint_vel[:] = 0.0
        else:
            self.prev_joint_vel[env_ids] = 0.0


def feet_air_time(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    threshold: float,
) -> torch.Tensor:
    """Official task/feet_air_time using the 4 foot force sensors.

    Mirrors isaaclab_tasks.manager_based.locomotion.velocity.mdp.feet_air_time
    but lives here to avoid importing the isaaclab_tasks extension.
    """
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    reward = torch.sum((last_air_time - threshold) * first_contact, dim=1)
    reward *= torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1
    return reward
