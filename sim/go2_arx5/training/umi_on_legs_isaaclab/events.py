"""Event terms ported from the official UMI-on-Legs legged_gym environment.

Official sources:
    mani-centric-wbc/legged_gym/env/isaacgym/env.py
    mani-centric-wbc/config/env/env_base.yaml
    mani-centric-wbc/config/env/env_go2ARX5.yaml

These are only used when the official configuration calls for a behavior that
Isaac Lab's stock event term does not reproduce exactly (absolute root-velocity
pushes, per-reset PD gain ratios, and the Gaussian joint reset).
"""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedEnv
from isaaclab.managers import ManagerTermBase, SceneEntityCfg


def gaussian_joint_reset(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """Official _reset_dofs: default + 0.05 * randn * joint_range, clipped."""
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    joint_ids = asset_cfg.joint_ids
    default_pos = asset.data.default_joint_pos[env_ids][:, joint_ids]
    limits = asset.data.joint_pos_limits[env_ids][:, joint_ids]
    joint_range = limits[..., 1] - limits[..., 0]
    noise = 0.05 * torch.randn_like(default_pos) * joint_range
    joint_pos = torch.clamp(default_pos + noise, min=limits[..., 0], max=limits[..., 1])
    joint_vel = torch.zeros_like(joint_pos)
    asset.write_joint_state_to_sim(joint_pos, joint_vel, joint_ids=joint_ids, env_ids=env_ids)


class push_robot_umi(ManagerTermBase):
    """Official push_robots: set root velocity to uniform(-max_push_vel, max)."""

    def __init__(self, cfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.asset = env.scene[cfg.params["asset_cfg"].name]

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | None,
        velocity_range: dict[str, tuple[float, float]],
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ):
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        keys = ["x", "y", "z", "roll", "pitch", "yaw"]
        ranges = torch.tensor(
            [velocity_range.get(key, (0.0, 0.0)) for key in keys],
            device=env.device,
        )
        num_envs = len(env_ids)
        vel = torch.rand(num_envs, 6, device=env.device) * (ranges[:, 1] - ranges[:, 0]) + ranges[:, 0]
        self.asset.write_root_velocity_to_sim(vel, env_ids=env_ids)


class randomize_umi_pd_gains(ManagerTermBase):
    """Official per-reset kp/kd ratio randomization.

    Official code samples kp = uniform(kp_ratio) * init_kp and
    kd = uniform(kd_ratio) * init_kd for all 18 controller joints on every
    reset. The extreme task additionally samples a passive dof damping
    (0.5-1.5) once at startup; with an explicit PD torque controller that is
    exactly an additive term in the damping gain.
    """

    def __init__(self, cfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.asset = env.scene[cfg.params["asset_cfg"].name]
        self._init_stiffness = {name: act.stiffness.clone() for name, act in self.asset.actuators.items()}
        self._init_damping = {name: act.damping.clone() for name, act in self.asset.actuators.items()}
        dof_damping_range = cfg.params.get("dof_damping_range", None)
        if dof_damping_range is None:
            self._passive_damping = None
        else:
            self._passive_damping = {}
            for name, act in self.asset.actuators.items():
                num_joints = act.stiffness.shape[1]
                self._passive_damping[name] = (
                    torch.rand(self.asset.num_instances, num_joints, device=self.asset.device)
                    * (dof_damping_range[1] - dof_damping_range[0])
                    + dof_damping_range[0]
                )

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | None,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        kp_ratio_range: tuple[float, float] = (0.5, 1.5),
        kd_ratio_range: tuple[float, float] = (0.5, 1.5),
        dof_damping_range: tuple[float, float] | None = None,
    ):
        if env_ids is None:
            env_ids = slice(None)
        num_envs = self.asset.num_instances if isinstance(env_ids, slice) else len(env_ids)
        for name, act in self.asset.actuators.items():
            num_joints = act.stiffness.shape[1]
            kp_ratio = (
                torch.rand(num_envs, num_joints, device=self.asset.device)
                * (kp_ratio_range[1] - kp_ratio_range[0])
                + kp_ratio_range[0]
            )
            kd_ratio = (
                torch.rand(num_envs, num_joints, device=self.asset.device)
                * (kd_ratio_range[1] - kd_ratio_range[0])
                + kd_ratio_range[0]
            )
            stiffness = self._init_stiffness[name][env_ids] * kp_ratio
            damping = self._init_damping[name][env_ids] * kd_ratio
            if self._passive_damping is not None:
                damping = damping + self._passive_damping[name][env_ids]
            act.stiffness[env_ids] = stiffness
            act.damping[env_ids] = damping
