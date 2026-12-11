"""Zero-action stand test for combo_go2ARX5_fixed_extreme_locomotion6d."""

from __future__ import annotations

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
    # Isolate the initial stand: Go2 reference height, no startup randomization.
    cfg.scene.robot.init_state.pos = (0.0, 0.0, 0.4)
    cfg.events.physics_material = None
    cfg.events.add_base_mass = None
    cfg.events.add_arm_mass = None
    cfg.events.base_com = None
    cfg.events.arm_com = None
    cfg.events.push_robot = None
    env = gym.make(TASK, cfg=cfg)
    obs, _ = env.reset()
    policy_obs = obs["policy"] if isinstance(obs, dict) else obs
    robot = env.unwrapped.scene["robot"]
    contact = env.unwrapped.scene["contact_forces"]
    print("action_dim:", env.action_space.shape, "obs_dim:", policy_obs.shape)
    print("joint_names:", robot.joint_names)
    print("body_names:", robot.body_names)
    print("contact_body_names:", contact.body_names)
    action_dim = env.unwrapped.action_manager.total_action_dim
    action = torch.zeros(env.unwrapped.num_envs, action_dim, device=env.unwrapped.device)
    for step in range(100):
        obs, reward, terminated, truncated, info = env.step(action)
        if step % 10 == 0 or bool(terminated.any()):
            z = float(robot.data.root_pos_w[0, 2])
            joints = robot.data.joint_pos[0].detach().cpu().numpy().round(3)
            forces = contact.data.net_forces_w[0].detach().cpu().numpy()
            active = [
                (name, float(np.linalg.norm(forces[i])))
                for i, name in enumerate(contact.body_names)
                if float(np.linalg.norm(forces[i])) > 1.0
            ]
            print(f"step={step} z={z:.3f} terminated={bool(terminated.any())} joints={joints}")
            print("  default:", robot.data.default_joint_pos[0].detach().cpu().numpy().round(3))
            if hasattr(robot.data, "joint_pos_target"):
                print("  target:", robot.data.joint_pos_target[0].detach().cpu().numpy().round(3))
            print("  contacts:", active)
        if bool(terminated.any()):
            break
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
