"""Check policy observation/action consistency (diagnostic only)."""

from __future__ import annotations

import torch

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402

import umi_on_legs_isaaclab  # noqa: F401,E402
from umi_on_legs_isaaclab.env_cfg import Go2ARX5FixedLocomotion6dEnvCfg  # noqa: E402
from umi_on_legs_isaaclab.observations import OFFICIAL_JOINT_NAMES  # noqa: E402

TASK = "combo_go2ARX5_fixed_locomotion6d"


def main() -> None:
    cfg = Go2ARX5FixedLocomotion6dEnvCfg()
    cfg.scene.num_envs = 1
    cfg.sim.device = "cuda:0"
    cfg.umi_init_at_random_ep_len = False
    cfg.observations.policy.enable_corruption = False
    cfg.events.physics_material = None
    cfg.events.add_base_mass = None
    cfg.events.add_arm_mass = None
    cfg.events.base_com = None
    cfg.events.arm_com = None
    cfg.events.dof_friction = None
    cfg.events.pd_gains = None
    cfg.events.push_robot = None
    cfg.terminations.base_contact = None
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.5, 0.5)
    cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
    cfg.commands.base_velocity.z_height_range = (0.3, 0.3)
    cfg.commands.base_velocity.roll_range = (0.0, 0.0)
    cfg.commands.base_velocity.pitch_range = (0.0, 0.0)

    env = gym.make(TASK, cfg=cfg)
    obs, _ = env.reset()
    robot = env.unwrapped.scene["robot"]
    print("joint_names(asset):", robot.joint_names)
    print("policy_obs_shape:", obs["policy"].shape)
    print("action_dim:", env.unwrapped.action_manager.total_action_dim)

    def dump_obs(obs_vec):
        o = obs_vec[0].detach().cpu()
        print("  base_ang_vel:", o[0:3].numpy().round(4))
        print("  projected_gravity:", o[3:6].numpy().round(4))
        print("  joint_pos:", o[6:24].numpy().round(4))
        print("  joint_vel:", o[24:42].numpy().round(4))
        print("  target_lin_vel:", o[42:44].numpy().round(4))
        print("  target_ang_vel:", o[44:45].numpy().round(4))
        print("  target_z_height:", o[45:46].numpy().round(4))
        print("  target_gravity:", o[46:49].numpy().round(4))
        print("  controller_control:", o[49:67].numpy().round(4))

    print("=== reset (training reset_joints enabled) ===")
    print("default_joint_pos:", dict(zip(robot.joint_names, robot.data.default_joint_pos[0].cpu().numpy().round(4))))
    print("actual_joint_pos:", dict(zip(robot.joint_names, robot.data.joint_pos[0].cpu().numpy().round(4))))
    dump_obs(obs["policy"])
    print(
        "  official_joint_pos(relative):",
        dict(
            zip(
                OFFICIAL_JOINT_NAMES,
                (robot.data.joint_pos[0].cpu() - robot.data.default_joint_pos[0].cpu()).numpy()[
                    [robot.joint_names.index(n) for n in OFFICIAL_JOINT_NAMES]
                ].round(4),
            )
        ),
    )
    term = env.unwrapped.action_manager.get_term("joint_pos")
    print("action_term_joint_names:", term._joint_names)

    zero = torch.zeros(env.unwrapped.num_envs, 12, device=env.unwrapped.device)
    obs, *_ = env.step(zero)
    print("=== after zero action ===")
    dump_obs(obs["policy"])

    a = zero.clone()
    a[0, 0] = 1.0  # action index 0 = FR_hip_joint (official action order)
    obs, *_ = env.step(a)
    print("=== after action[0]=+1 ===")
    target = dict(zip(robot.joint_names, robot.data.joint_pos_target[0].cpu().numpy().round(4)))
    print("targets:", {k: target[k] for k in OFFICIAL_JOINT_NAMES})
    dump_obs(obs["policy"])

    a = zero.clone()
    a[0, 3] = 1.0  # action index 3 = FL_hip_joint
    obs, *_ = env.step(a)
    print("=== after action[3]=+1 ===")
    target = dict(zip(robot.joint_names, robot.data.joint_pos_target[0].cpu().numpy().round(4)))
    print("targets:", {k: target[k] for k in OFFICIAL_JOINT_NAMES})
    dump_obs(obs["policy"])

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
