"""Official Link6DVelocity command (locomotion6d) for the Go2+ARX5 WBC.

Mirrors mani-centric-wbc/legged_gym/env/isaacgym/task.py:
    Link6DVelocity.observe / reward

The policy command is 6D: (vx, vy, wz, z_height, roll, pitch). The observation
exposes 7 task dims: vx,vy (scaled), wz (scaled), z_height, and target gravity.
"""

from __future__ import annotations

import torch
from collections.abc import Sequence

from isaaclab.envs.mdp.commands import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.utils import configclass


class Link6DVelocityCommand(UniformVelocityCommand):
    """Official locomotion6d command, extending the planar velocity command."""

    cfg: "Link6DVelocityCommandCfg"

    def __init__(self, cfg: "Link6DVelocityCommandCfg", env):
        # Allocate extensions before super().__init__ in case the command base
        # performs a reset during construction.
        self.z_height_command = torch.zeros(env.num_envs, device=env.device)
        self.roll_command = torch.zeros(env.num_envs, device=env.device)
        self.pitch_command = torch.zeros(env.num_envs, device=env.device)
        self.target_local_gravity = torch.zeros(env.num_envs, 3, device=env.device)
        self.target_local_gravity[:, 2] = -1.0
        super().__init__(cfg, env)

    @property
    def command(self) -> torch.Tensor:
        """6D command: (vx, vy, wz, z_height, roll, pitch)."""
        return torch.cat(
            [
                self.vel_command_b,
                self.z_height_command.unsqueeze(-1),
                self.roll_command.unsqueeze(-1),
                self.pitch_command.unsqueeze(-1),
            ],
            dim=-1,
        )

    def _resample_command(self, env_ids: Sequence[int]):
        super()._resample_command(env_ids)
        if len(env_ids) == 0:
            return

        r = torch.empty(len(env_ids), device=self.device)
        self.z_height_command[env_ids] = r.uniform_(*self.cfg.z_height_range)
        self.roll_command[env_ids] = r.uniform_(*self.cfg.roll_range)
        self.pitch_command[env_ids] = r.uniform_(*self.cfg.pitch_range)

        # Official Link6DVelocity uses tan(roll), tan(pitch), -1, then normalizes.
        gravity = torch.stack(
            [
                torch.tan(self.roll_command[env_ids]),
                torch.tan(self.pitch_command[env_ids]),
                -torch.ones_like(self.roll_command[env_ids]),
            ],
            dim=-1,
        )
        self.target_local_gravity[env_ids] = gravity / gravity.norm(dim=-1, keepdim=True)

        # Official min_target_lin_vel: zero tiny planar commands.
        small = torch.norm(self.vel_command_b[env_ids, :2], dim=-1) < self.cfg.min_target_lin_vel
        self.vel_command_b[env_ids[small], :2] = 0.0


@configclass
class Link6DVelocityCommandCfg(UniformVelocityCommandCfg):
    """Configuration for the official locomotion6d command."""

    z_height_range: tuple[float, float] = (0.1, 0.4)
    roll_range: tuple[float, float] = (-0.3, 0.3)
    pitch_range: tuple[float, float] = (-0.3, 0.3)
    min_target_lin_vel: float = 0.1
    class_type: type = Link6DVelocityCommand
