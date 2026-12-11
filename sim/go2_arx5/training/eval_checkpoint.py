"""Deterministic rollout of a trained RSL-RL checkpoint (diagnostic only)."""

from __future__ import annotations

import argparse

import torch
import torch.nn as nn

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--task", type=str, default="combo_go2ARX5_fixed_locomotion6d")
parser.add_argument("--vx", type=float, default=0.0)
args = parser.parse_args()

app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402

import umi_on_legs_isaaclab  # noqa: F401,E402
from umi_on_legs_isaaclab.env_cfg import (  # noqa: E402
    Go2ARX5FixedExtremeLocomotion6dEnvCfg,
    Go2ARX5FixedLocomotion6dEnvCfg,
)


def build_actor(path: str) -> nn.Sequential:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"]
    actor = nn.Sequential(
        nn.Linear(67, 128), nn.ELU(),
        nn.Linear(128, 64), nn.ELU(),
        nn.Linear(64, 32), nn.ELU(),
        nn.Linear(32, 12),
    )
    actor.load_state_dict(
        {k[len("actor."):]: v for k, v in state.items() if k.startswith("actor.")}
    )
    actor.eval()
    return actor


def main() -> None:
    cfg = (
        Go2ARX5FixedExtremeLocomotion6dEnvCfg()
        if "extreme" in args.task
        else Go2ARX5FixedLocomotion6dEnvCfg()
    )
    cfg.scene.num_envs = 1
    cfg.sim.device = "cuda:0"
    cfg.umi_init_at_random_ep_len = False
    cfg.observations.policy.enable_corruption = False

    # Clean stance / fixed command test.
    cfg.events.physics_material = None
    cfg.events.add_base_mass = None
    cfg.events.add_arm_mass = None
    cfg.events.base_com = None
    cfg.events.arm_com = None
    cfg.events.dof_friction = None
    cfg.events.pd_gains = None
    cfg.events.push_robot = None
    cfg.events.reset_joints = None
    cfg.terminations.base_contact = None

    cfg.commands.base_velocity.ranges.lin_vel_x = (args.vx, args.vx)
    cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
    cfg.commands.base_velocity.z_height_range = (0.3, 0.3)
    cfg.commands.base_velocity.roll_range = (0.0, 0.0)
    cfg.commands.base_velocity.pitch_range = (0.0, 0.0)
    cfg.episode_length_s = 20.0

    env = gym.make(args.task, cfg=cfg)
    obs, _ = env.reset()
    robot = env.unwrapped.scene["robot"]
    contact = env.unwrapped.scene["contact_forces"]
    actor = build_actor(args.checkpoint).to(env.unwrapped.device)

    for step in range(1000):
        with torch.no_grad():
            action = actor(obs["policy"])
        obs, reward, terminated, truncated, info = env.step(action)
        if step % 100 == 0:
            z = float(robot.data.root_pos_w[0, 2])
            forces = contact.data.net_forces_w[0]
            active = [
                (name, round(float(torch.linalg.norm(forces[i])), 1))
                for i, name in enumerate(contact.body_names)
                if float(torch.linalg.norm(forces[i])) > 1.0
            ]
            x = float(robot.data.root_pos_w[0, 0])
            vx = float(robot.data.root_lin_vel_b[0, 0])
            print(
                f"step={step:4d} x={x:.3f} z={z:.4f} vx={vx:.3f} "
                f"cmd=({args.vx:.2f},0,0) term={bool(terminated.any())} "
                f"r={float(reward[0]):.5f} contacts={active}"
            )
        if bool(terminated.any()) or bool(truncated.any()):
            print(f"episode ended at step {step}, z={float(robot.data.root_pos_w[0,2]):.4f}")
            break
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
