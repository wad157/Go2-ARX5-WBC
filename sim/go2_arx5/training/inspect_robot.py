"""Inspect the imported articulation joint order and actuator state."""

from __future__ import annotations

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
    cfg.events.physics_material = None
    cfg.events.add_base_mass = None
    cfg.events.add_arm_mass = None
    cfg.events.base_com = None
    cfg.events.arm_com = None
    cfg.events.push_robot = None
    cfg.terminations.base_contact = None
    # Official fixed-arm task: arm target is the zero extra action.
    cfg.actions.joint_pos.fixed_joint_positions = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    # Free-fall check: no ground contact. If the legs cannot hold their targets
    # here, the PD/actuator mapping is wrong rather than the spawn height.
    cfg.scene.robot.init_state.pos = (0.0, 0.0, 1.0)
    env = gym.make(TASK, cfg=cfg)
    env.reset()
    robot = env.unwrapped.scene["robot"]
    print("joint_names:", robot.joint_names)
    print("body_names:", robot.body_names)
    print("default_joint_pos:", robot.data.default_joint_pos[0].cpu().numpy().round(4))
    print("joint_pos:", robot.data.joint_pos[0].cpu().numpy().round(4))
    print("joint_pos_target:", robot.data.joint_pos_target[0].cpu().numpy().round(4))
    masses = robot.root_physx_view.get_masses()[0].cpu().numpy()
    print("total_mass:", round(float(masses.sum()), 3))
    print("body_masses:", {n: round(float(m), 3) for n, m in zip(robot.body_names, masses)})
    for name, act in robot.actuators.items():
        print(
            "actuator", name,
            type(act).__name__,
            "joint_names=", act.joint_names,
            "stiffness=", act.stiffness[0].cpu().numpy().round(2),
            "damping=", act.damping[0].cpu().numpy().round(3),
            "effort_limit=", act.effort_limit[0].cpu().numpy().round(2),
        )
    # +1.0 action => +0.25 rad offset from the default leg targets.
    # In free fall there is no external load, so this isolates the PD sign.
    action = torch.ones(
        env.unwrapped.num_envs,
        env.unwrapped.action_manager.total_action_dim,
        device=env.unwrapped.device,
    )
    for step in range(20):
        env.step(action)
        print(f"step={step}")
        print("  pos   :", robot.data.joint_pos[0].cpu().numpy().round(4))
        print("  target:", robot.data.joint_pos_target[0].cpu().numpy().round(4))
        print("  torque:", robot.data.applied_torque[0].cpu().numpy().round(2))
        print("  z:", round(float(robot.data.root_pos_w[0, 2]), 4))
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
