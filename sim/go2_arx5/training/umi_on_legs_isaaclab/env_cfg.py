"""Isaac Lab port of the official UMI-on-Legs fixed-arm locomotion tasks.

Official sources (pinned commit d75c9c182d8044dadf53043612da2ffbf1936a97):
    mani-centric-wbc/config/env/env_base.yaml
    mani-centric-wbc/config/env/env_go2ARX5.yaml
    mani-centric-wbc/config/env/combo_go2ARX5_fixed_locomotion6d.yaml
    mani-centric-wbc/config/env/combo_go2ARX5_fixed_extreme_locomotion6d.yaml
    mani-centric-wbc/config/env/tasks/{local_2d_vel,locomotion6d}.yaml
    mani-centric-wbc/config/env/obs/quadruped_state.yaml
    mani-centric-wbc/config/env/cfg/rewards/default.yaml
    mani-centric-wbc/legged_gym/env/isaacgym/{env,control,task,constraints}.py
    mani-centric-wbc/config/runner/{on_policy_runner.yaml,alg/ppo.yaml}
    mani-centric-wbc/config/runner/alg/actor_critic/{actor,critic}/default.yaml

Task ids are the official Hydra config names. The asset is go2ARX5_fixedarm,
the controller is PositionControllerWithExtraFixedAction, and the command is
locomotion6d.
"""

from __future__ import annotations

from isaaclab.assets import ArticulationCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import (
    EventTermCfg as EventTerm,
    ObservationGroupCfg as ObsGroup,
    ObservationTermCfg as ObsTerm,
    RewardTermCfg as RewTerm,
    SceneEntityCfg,
    TerminationTermCfg as DoneTerm,
)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import GaussianNoiseCfg

import isaaclab.envs.mdp as core_mdp
import isaaclab.sim as sim_utils

from . import events, observations, rewards
from .actions import PositionControllerWithExtraFixedActionCfg
from .assets import GO2ARX5_FIXEDARM_CFG
from .commands import Link6DVelocityCommandCfg

# Official controller order: FR, FL, RR, RL.
LEG_JOINT_NAMES = [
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
]

# Official env_go2ARX5.yaml asset.terminate_after_contacts_on (substring match):
# base (also base_arm_link), hip, Head, thigh, base_arm_link, link1..link5.
TERMINATION_BODY_NAMES = [
    "base",
    "base_arm_link",
    "FR_hip",
    "FL_hip",
    "RR_hip",
    "RL_hip",
    "FR_thigh",
    "FL_thigh",
    "RR_thigh",
    "RL_thigh",
    "Head_lower",
    "Head_upper",
    "link1",
    "link2",
    "link3",
    "link4",
    "link5",
]

# Official env_go2ARX5.yaml constraints.collision.link_names.
COLLISION_BODY_NAMES = [
    "Head_lower",
    "Head_upper",
    "base",
    "FR_hip",
    "FR_thigh",
    "FR_calf",
    "FL_hip",
    "FL_thigh",
    "FL_calf",
    "RR_hip",
    "RR_thigh",
    "RR_calf",
    "RL_hip",
    "RL_thigh",
    "RL_calf",
    "link1",
    "link2",
    "link3",
    "link4",
    "link5",
]


@configclass
class Go2ARX5SceneCfg(InteractiveSceneCfg):
    """Official plane terrain, Go2+ARX5 fixed-arm asset, contact sensor."""

    robot: ArticulationCfg = GO2ARX5_FIXEDARM_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )

    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=3,
        track_air_time=True,
    )


@configclass
class Go2ARX5CommandsCfg:
    """Official locomotion6d command: (vx, vy, wz, z_height, roll, pitch)."""

    base_velocity: Link6DVelocityCommandCfg = Link6DVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(4.0, 4.0),
        rel_standing_envs=0.0,
        rel_heading_envs=0.0,
        heading_command=False,
        debug_vis=False,
        ranges=Link6DVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.0),
            lin_vel_y=(-1.0, 1.0),
            ang_vel_z=(-1.5, 1.5),
            heading=None,
        ),
        z_height_range=(0.1, 0.4),
        roll_range=(-0.3, 0.3),
        pitch_range=(-0.3, 0.3),
        min_target_lin_vel=0.1,
    )


@configclass
class Go2ARX5ActionsCfg:
    """Official PositionControllerWithExtraFixedAction: 12 legs + fixed arm."""

    joint_pos: PositionControllerWithExtraFixedActionCfg = PositionControllerWithExtraFixedActionCfg(
        asset_name="robot",
        joint_names=LEG_JOINT_NAMES,
        scale=0.25,
        use_default_offset=True,
        preserve_order=True,
        fixed_action_dim=6,
        fixed_joint_names=["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
        # Official fixed-task arm offset and extra_action are all zeros.
        fixed_joint_positions=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    )


@configclass
class Go2ARX5ObservationsCfg:
    """Official observations.

    Policy: state 42 + task 7 + controller 18 = 67.
    Critic: official privileged state (root lin/ang vel, gravity, dof state)
    plus the same task observations; no noise.
    """

    @configclass
    class PolicyCfg(ObsGroup):
        # Official noise is added after scaling. Isaac Lab applies noise
        # before scaling, so the std values below are divided by the scale.
        base_ang_vel = ObsTerm(
            func=core_mdp.base_ang_vel,
            scale=0.25,
            noise=GaussianNoiseCfg(std=0.2),  # 0.05 after *0.25
        )
        projected_gravity = ObsTerm(
            func=core_mdp.projected_gravity,
            noise=GaussianNoiseCfg(std=0.05),
        )
        # Isaac Sim imports the DOF in a different order than the official
        # controller. Present them in the official FR/FL/RR/RL + arm order so
        # the policy's joint observations line up with its action/control
        # observations (which are already in that order).
        joint_pos = ObsTerm(
            func=observations.joint_pos_official,
            noise=GaussianNoiseCfg(std=0.01),
        )
        joint_vel = ObsTerm(
            func=observations.joint_vel_official,
            scale=0.05,
            noise=GaussianNoiseCfg(std=1.5),  # 0.075 after *0.05
        )
        target_lin_vel = ObsTerm(
            func=observations.target_lin_vel,
            params={"command_name": "base_velocity"},
        )
        target_ang_vel = ObsTerm(
            func=observations.target_ang_vel,
            params={"command_name": "base_velocity"},
        )
        target_z_height = ObsTerm(
            func=observations.target_z_height,
            params={"command_name": "base_velocity"},
        )
        target_local_gravity = ObsTerm(
            func=observations.target_local_gravity,
            params={"command_name": "base_velocity"},
        )
        controller_control = ObsTerm(func=observations.position_controller_control)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        # Official quadruped_privileged_state (noiseless) + task observation.
        base_lin_vel = ObsTerm(func=core_mdp.base_lin_vel, scale=2.0)
        base_ang_vel = ObsTerm(func=core_mdp.base_ang_vel, scale=0.25)
        projected_gravity = ObsTerm(func=core_mdp.projected_gravity)
        joint_pos = ObsTerm(func=observations.joint_pos_official)
        joint_vel = ObsTerm(func=observations.joint_vel_official, scale=0.05)
        target_lin_vel = ObsTerm(
            func=observations.target_lin_vel,
            params={"command_name": "base_velocity"},
        )
        target_ang_vel = ObsTerm(
            func=observations.target_ang_vel,
            params={"command_name": "base_velocity"},
        )
        target_z_height = ObsTerm(
            func=observations.target_z_height,
            params={"command_name": "base_velocity"},
        )
        target_local_gravity = ObsTerm(
            func=observations.target_local_gravity,
            params={"command_name": "base_velocity"},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class Go2ARX5RewardsCfg:
    """Official Link6DVelocity task and fixed-arm constraint terms."""

    lin_vel = RewTerm(
        func=rewards.lin_vel,
        weight=1.0,
        params={"command_name": "base_velocity"},
    )
    yaw = RewTerm(
        func=rewards.yaw,
        weight=0.5,
        params={"command_name": "base_velocity"},
    )
    feet_air_time = RewTerm(
        func=rewards.feet_air_time,
        weight=1.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "threshold": 0.5,
        },
    )
    z_height = RewTerm(
        func=rewards.z_height,
        weight=0.5,
        params={"command_name": "base_velocity"},
    )
    gravity = RewTerm(
        func=rewards.gravity,
        weight=0.5,
        params={"command_name": "base_velocity"},
    )
    # Official constraints/action_rate: -0.02.
    action_rate = RewTerm(func=core_mdp.action_rate_l2, weight=-0.02)
    # Official constraints/joint_acc: -2.5e-7, finite difference at 50 Hz.
    joint_acc = RewTerm(
        func=rewards.joint_acc_control,
        weight=-2.5e-7,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    # Official constraints/collision: -1.0, contact force > 0.1 N.
    collision = RewTerm(
        func=core_mdp.undesired_contacts,
        weight=-1.0,
        params={
            "threshold": 0.1,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=COLLISION_BODY_NAMES),
        },
    )
    # Official constraints/joint_limit: -10.0, 90% soft range.
    # Official constraints/joint_limit: -10.0, 90% soft range.
    # The controller holds the fixed arm at its official zero pose; joint2/3
    # are then just outside the 90% soft band, which would add a constant
    # penalty unrelated to locomotion. The official action_rate constraint is
    # explicitly leg-only, so apply the joint-limit constraint to the same 12
    # leg joints.
    joint_limit = RewTerm(
        func=core_mdp.joint_pos_limits,
        weight=-10.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)},
    )
    # Official constraints/torque: -1e-4 * sum(torque^2), all 18 joints.
    torque = RewTerm(
        func=core_mdp.joint_torques_l2,
        weight=-1.0e-4,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )


@configclass
class Go2ARX5TerminationsCfg:
    """Official terminate_after_contacts_on with threshold 1.0 N."""

    base_contact = DoneTerm(
        func=core_mdp.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=TERMINATION_BODY_NAMES),
            "threshold": 1.0,
        },
    )


@configclass
class Go2ARX5EventCfg:
    """Official env_base/env_go2ARX5/fixed_extreme domain randomization."""

    # Startup: robot rigid-shape friction (official env_base friction_range).
    physics_material = EventTerm(
        func=core_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.2, 2.0),
            "dynamic_friction_range": (0.2, 2.0),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )

    # Startup: base added mass (official env_go2ARX5: -2.0 .. 2.0).
    add_base_mass = EventTerm(
        func=core_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "mass_distribution_params": (-2.0, 2.0),
            "operation": "add",
        },
    )

    # Startup: base COM (official env_base: +/-0.1 m).
    base_com = EventTerm(
        func=core_mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "com_range": {"x": (-0.1, 0.1), "y": (-0.1, 0.1), "z": (-0.1, 0.1)},
        },
    )

    # Startup: extreme arm link mass/COM (link1, link3, link5, link6).
    add_arm_mass = EventTerm(
        func=core_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["link1", "link3", "link5", "link6"]),
            "mass_distribution_params": (-0.5, 2.0),
            "operation": "add",
        },
    )
    arm_com = EventTerm(
        func=core_mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["link1", "link3", "link5", "link6"]),
            "com_range": {"x": (-0.1, 0.1), "y": (-0.1, 0.1), "z": (-0.1, 0.1)},
        },
    )

    # Startup: official asset.density = 0.001. The URDF importer otherwise
    # assigns a 1 kg default mass to empty links that have no <inertial> data
    # (foot_target frames, imu, radar) and to end_effector (mass 0.0).
    # Zero those non-physical masses to match the official model.
    dummy_mass = EventTerm(
        func=core_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=[
                    "FL_foot_target",
                    "FR_foot_target",
                    "RL_foot_target",
                    "RR_foot_target",
                    "imu",
                    "radar",
                    "end_effector",
                ],
            ),
            "mass_distribution_params": (0.001, 0.001),
            "operation": "abs",
        },
    )

    # Startup: extreme dof friction (official 0.0 .. 0.1).
    dof_friction = EventTerm(
        func=core_mdp.randomize_joint_parameters,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "friction_distribution_params": (0.0, 0.1),
            "operation": "abs",
        },
    )

    # Reset: official PD gain ratios on every reset. Extreme also adds the
    # startup-sampled passive dof damping 0.5 .. 1.5 to the kd gain.
    pd_gains = EventTerm(
        func=events.randomize_umi_pd_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "kp_ratio_range": (0.5, 1.5),
            "kd_ratio_range": (0.5, 1.5),
            "dof_damping_range": (0.5, 1.5),
        },
    )

    # Reset: official init_state has no pose/velocity noise.
    reset_base = EventTerm(
        func=core_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )

    # Reset: official _reset_dofs Gaussian noise, 5% of joint range.
    reset_joints = EventTerm(
        func=events.gaussian_joint_reset,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot")},
    )

    # Interval: official push every 5 s, velocity uniform(-1, 1) m/s and rad/s.
    push_robot = EventTerm(
        func=events.push_robot_umi,
        mode="interval",
        interval_range_s=(5.0, 5.0),
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "velocity_range": {
                "x": (-1.0, 1.0),
                "y": (-1.0, 1.0),
                "z": (0.0, 0.0),
                "roll": (-1.0, 1.0),
                "pitch": (-1.0, 1.0),
                "yaw": (-1.0, 1.0),
            },
        },
    )


@configclass
class Go2ARX5FixedExtremeLocomotion6dEnvCfg(ManagerBasedRLEnvCfg):
    """Official combo_go2ARX5_fixed_extreme_locomotion6d."""

    scene: Go2ARX5SceneCfg = Go2ARX5SceneCfg(num_envs=4096, env_spacing=3.0)
    commands: Go2ARX5CommandsCfg = Go2ARX5CommandsCfg()
    actions: Go2ARX5ActionsCfg = Go2ARX5ActionsCfg()
    observations: Go2ARX5ObservationsCfg = Go2ARX5ObservationsCfg()
    rewards: Go2ARX5RewardsCfg = Go2ARX5RewardsCfg()
    terminations: Go2ARX5TerminationsCfg = Go2ARX5TerminationsCfg()
    events: Go2ARX5EventCfg = Go2ARX5EventCfg()

    # Official env.py reward processing.
    umi_only_positive_rewards: bool = True
    umi_reward_dt_scale: float = 0.02
    umi_init_at_random_ep_len: bool = True

    def __post_init__(self):
        super().__post_init__()

        # Official env_go2ARX5 init_state.pos, sim dt, decimation, episode.
        self.scene.robot.init_state.pos = (-0.5, 0.0, 0.3)
        self.decimation = 4
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.episode_length_s = 10.0

        # Official fixed_extreme domain randomization overrides.
        self.events.physics_material.params["static_friction_range"] = (0.1, 8.0)
        self.events.physics_material.params["dynamic_friction_range"] = (0.1, 8.0)
        self.events.add_base_mass.params["mass_distribution_params"] = (-0.5, 2.0)
        self.events.add_base_mass.params["asset_cfg"].body_names = "base"
        self.events.add_arm_mass.params["asset_cfg"].body_names = ["link1", "link3", "link5", "link6"]
        self.events.add_arm_mass.params["mass_distribution_params"] = (-0.5, 2.0)
        self.events.base_com.params["com_range"] = {
            "x": (-0.2, 0.2),
            "y": (-0.2, 0.2),
            "z": (-0.2, 0.2),
        }
        self.events.arm_com.params["asset_cfg"].body_names = ["link1", "link3", "link5", "link6"]
        self.events.arm_com.params["com_range"] = {
            "x": (-0.1, 0.1),
            "y": (-0.1, 0.1),
            "z": (-0.1, 0.1),
        }


@configclass
class Go2ARX5FixedLocomotion6dEnvCfg(Go2ARX5FixedExtremeLocomotion6dEnvCfg):
    """Official combo_go2ARX5_fixed_locomotion6d (non-extreme)."""

    def __post_init__(self):
        super().__post_init__()

        # Official env_base/env_go2ARX5 non-extreme randomization.
        self.events.add_arm_mass = None
        self.events.arm_com = None
        self.events.dof_friction = None
        self.events.pd_gains.params["dof_damping_range"] = None
        self.events.add_base_mass.params["mass_distribution_params"] = (-2.0, 2.0)
        self.events.add_base_mass.params["asset_cfg"].body_names = "base"
        self.events.base_com.params["com_range"] = {
            "x": (-0.1, 0.1),
            "y": (-0.1, 0.1),
            "z": (-0.1, 0.1),
        }
        self.events.physics_material.params["static_friction_range"] = (0.2, 2.0)
        self.events.physics_material.params["dynamic_friction_range"] = (0.2, 2.0)
