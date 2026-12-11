"""Trace the first 40 control steps of the official initial stance."""

from __future__ import annotations

import os

import numpy as np
import torch

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
from isaaclab.utils.math import euler_xyz_from_quat  # noqa: E402

import umi_on_legs_isaaclab  # noqa: F401,E402
from umi_on_legs_isaaclab.env_cfg import Go2ARX5FixedExtremeLocomotion6dEnvCfg  # noqa: E402

TASK = "combo_go2ARX5_fixed_extreme_locomotion6d"


def main() -> None:
    cfg = Go2ARX5FixedExtremeLocomotion6dEnvCfg()
    cfg.scene.num_envs = 1
    cfg.sim.device = "cuda:0"
    cfg.umi_init_at_random_ep_len = False
    init_z = float(os.environ.get("DIAG_Z", "0.34"))
    cfg.scene.robot.init_state.pos = (-0.5, 0.0, init_z)
    cfg.events.reset_base.params = {
        "pose_range": {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)},
        "velocity_range": {k: (0.0, 0.0) for k in ["x", "y", "z", "roll", "pitch", "yaw"]},
    }
    cfg.actions.joint_pos.fixed_joint_positions = (0.0,) * 6
    # Keep the official friction randomization (env_base.yaml).
    cfg.events.add_base_mass = None
    cfg.events.add_arm_mass = None
    cfg.events.base_com = None
    cfg.events.arm_com = None
    cfg.events.push_robot = None
    cfg.terminations.base_contact = None
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
    cfg.commands.base_velocity.z_height_range = (init_z, init_z)
    cfg.commands.base_velocity.roll_range = (0.0, 0.0)
    cfg.commands.base_velocity.pitch_range = (0.0, 0.0)

    env = gym.make(TASK, cfg=cfg)
    env.reset()
    robot = env.unwrapped.scene["robot"]
    contact = env.unwrapped.scene["contact_forces"]
    masses = robot.root_physx_view.get_masses()[0].to(robot.device)
    material = robot.root_physx_view.get_material_properties()[0].cpu()
    print("material_friction_first10:", material[:10].numpy().round(3))
    print(
        "foot_material:",
        {n: material[i].numpy().round(3).tolist() for n, i in zip(
            ["FR_foot", "FL_foot", "RR_foot", "RL_foot"],
            robot.find_bodies(["FR_foot", "FL_foot", "RR_foot", "RL_foot"], preserve_order=True)[0],
        )},
    )
    foot_ids, foot_names = robot.find_bodies(
        ["FR_foot", "FL_foot", "RR_foot", "RL_foot"], preserve_order=True
    )
    action = torch.zeros(
        env.unwrapped.num_envs,
        env.unwrapped.action_manager.total_action_dim,
        device=env.unwrapped.device,
    )
    for step in range(40):
        env.step(action)
        pos = robot.data.body_pos_w[0]
        com = (pos * masses[:, None]).sum(0) / masses.sum()
        roll, pitch, yaw = euler_xyz_from_quat(robot.data.root_quat_w)
        forces = contact.data.net_forces_w[0]
        active = [
            (name, round(float(torch.linalg.norm(forces[i])), 1))
            for i, name in enumerate(contact.body_names)
            if float(torch.linalg.norm(forces[i])) > 1.0
        ]
        feet_xy = [
            (n, round(float(pos[i, 0]), 3), round(float(pos[i, 1]), 3), round(float(pos[i, 2]), 4))
            for n, i in zip(foot_names, foot_ids)
        ]
        print(
            f"step={step:02d} z={float(robot.data.root_pos_w[0, 2]):.4f} "
            f"roll={float(roll[0]):.3f} pitch={float(pitch[0]):.3f} "
            f"com=({float(com[0]):.3f},{float(com[1]):.3f},{float(com[2]):.3f})"
        )
        print("  feet(x,y,z):", feet_xy)
        print("  contacts:", active)
        if step < 10 or step % 5 == 0:
            print("  joints:", robot.data.joint_pos[0].cpu().numpy().round(3))
            print("  targets:", robot.data.joint_pos_target[0].cpu().numpy().round(3))
            print("  torque:", robot.data.applied_torque[0].cpu().numpy().round(2))
        if bool(torch.any(torch.isnan(robot.data.root_pos_w))):
            print("NaN detected")
            break
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
