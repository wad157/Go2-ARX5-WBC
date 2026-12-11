"""Physics sanity check for the official fixed-arm initial state.

This is NOT a training task and does not change any official configuration. It
resets the robot exactly like the official env_go2ARX5.yaml fixed-arm task
(z=0.3, official leg offsets, arm=0), disables domain randomization and
termination, applies zero policy actions, and reports whether the PD-controlled
default stance holds for one 10 s episode.
"""

from __future__ import annotations

import os

import numpy as np
import torch

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402

import umi_on_legs_isaaclab  # noqa: F401,E402
from umi_on_legs_isaaclab.env_cfg import Go2ARX5FixedExtremeLocomotion6dEnvCfg  # noqa: E402

TASK = "combo_go2ARX5_fixed_extreme_locomotion6d"


def main() -> None:
    cfg = Go2ARX5FixedExtremeLocomotion6dEnvCfg()
    cfg.scene.num_envs = 1
    cfg.sim.device = "cuda:0"
    cfg.umi_init_at_random_ep_len = False

    # Official init_state.pos and no reset pose/velocity noise.
    init_z = float(os.environ.get("DIAG_Z", "0.3"))
    cfg.scene.robot.init_state.pos = (-0.5, 0.0, init_z)
    cfg.events.reset_base.params = {
        "pose_range": {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)},
        "velocity_range": {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        },
    }

    # Official fixed-arm task: arm target is the zero extra action.
    cfg.actions.joint_pos.fixed_joint_positions = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    # Isolate the initial stance.
    cfg.events.physics_material = None
    cfg.events.add_base_mass = None
    cfg.events.add_arm_mass = None
    cfg.events.base_com = None
    cfg.events.arm_com = None
    cfg.events.push_robot = None
    cfg.terminations.base_contact = None

    # Zero command: the command does not enter the physics with zero actions.
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
    cfg.commands.base_velocity.z_height_range = (0.3, 0.3)
    cfg.commands.base_velocity.roll_range = (0.0, 0.0)
    cfg.commands.base_velocity.pitch_range = (0.0, 0.0)

    env = gym.make(TASK, cfg=cfg)
    obs, _ = env.reset()
    policy_obs = obs["policy"]
    robot = env.unwrapped.scene["robot"]
    contact = env.unwrapped.scene["contact_forces"]

    print("action_dim:", env.unwrapped.action_manager.total_action_dim, "obs_dim:", policy_obs.shape)
    print("joint_names:", robot.joint_names)
    print("body_names:", robot.body_names)
    print("default_joint_pos:", robot.data.default_joint_pos[0].detach().cpu().numpy().round(4))

    foot_names = ["FR_foot", "FL_foot", "RR_foot", "RL_foot"]
    foot_ids, _ = robot.find_bodies(foot_names, preserve_order=True)
    total_mass = float(robot.root_physx_view.get_masses().sum().item())
    print(f"total_mass: {total_mass:.3f} kg")
    print(
        "foot_body_z_at_reset:",
        robot.data.body_pos_w[0, foot_ids, 2].detach().cpu().numpy().round(4),
    )
    link_ids, link_names = robot.find_bodies(
        ["base", "link1", "link2", "link3", "link4", "link5", "link6", "end_effector"],
        preserve_order=True,
    )
    print(
        "link_z_at_reset:",
        {n: round(float(z), 4) for n, z in zip(link_names, robot.data.body_pos_w[0, link_ids, 2])},
    )

    action = torch.zeros(
        env.unwrapped.num_envs,
        env.unwrapped.action_manager.total_action_dim,
        device=env.unwrapped.device,
    )
    for step in range(200):
        obs, reward, terminated, truncated, info = env.step(action)
        if step % 25 == 0:
            z = float(robot.data.root_pos_w[0, 2])
            joints = robot.data.joint_pos[0].detach().cpu().numpy().round(3)
            targets = robot.data.joint_pos_target[0].detach().cpu().numpy().round(3)
            forces = contact.data.net_forces_w[0].detach().cpu().numpy()
            active = [
                (name, round(float(np.linalg.norm(forces[i])), 1))
                for i, name in enumerate(contact.body_names)
                if float(np.linalg.norm(forces[i])) > 1.0
            ]
            print(f"step={step:3d} z={z:.4f} terminated={bool(terminated.any())}")
            print("  joints :", joints)
            print("  targets:", targets)
            print("  contacts:", active)
        if bool(terminated.any()):
            break

    final_z = float(robot.data.root_pos_w[0, 2])
    print(f"final_z: {final_z:.4f} (official init z=0.3000)")
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
