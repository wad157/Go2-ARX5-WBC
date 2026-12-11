"""Asset declarations for the UMI-on-Legs Go2+ARX5 fixed-arm WBC.

Official source: mani-centric-wbc/config/env/env_go2ARX5.yaml
    asset.name: go2ARX5_fixedarm
    asset.file: resources/robots/go2_arx5/go2_arx5_finray_x85_z94.urdf

The fixed-arm controller is PositionControllerWithExtraFixedAction: 12 leg
actions plus 6 fixed (zero) arm actions. The arm joints are held by implicit
attitude at the official controller offsets.
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.actuators import IdealPDActuatorCfg
from isaaclab.assets import ArticulationCfg

# The staged URDF keeps the upstream `resources/robots/...` mesh layout.
GO2ARX5_URDF_PATH = "/home/wuangda/RoboHarness/sim/go2_arx5/assets/robot/go2_arx5.urdf"

# Official controller offsets from env_go2ARX5.yaml (FR/FL/RR/RL + arm).
GO2ARX5_FIXEDARM_INIT_JOINT_POS = {
    # Front Right
    "FR_hip_joint": 0.1,
    "FR_thigh_joint": 0.8,
    "FR_calf_joint": -1.5,
    # Front Left
    "FL_hip_joint": -0.1,
    "FL_thigh_joint": 0.8,
    "FL_calf_joint": -1.5,
    # Rear Right
    "RR_hip_joint": 0.1,
    "RR_thigh_joint": 1.0,
    "RR_calf_joint": -1.5,
    # Rear Left
    "RL_hip_joint": -0.1,
    "RL_thigh_joint": 1.0,
    "RL_calf_joint": -1.5,
    # ARX5 arm, fixed by PositionControllerWithExtraFixedAction.
    # Official combo_go2ARX5_fixed_locomotion6d.yaml overrides the arm
    # controller offset to all zeros (the [0, 0.3, 0.5, ...] pose belongs to
    # the 18-action nominal controller in env_go2ARX5.yaml).
    "joint1": 0.0,
    "joint2": 0.0,
    "joint3": 0.0,
    "joint4": 0.0,
    "joint5": 0.0,
    "joint6": 0.0,
}


GO2ARX5_FIXEDARM_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        asset_path=GO2ARX5_URDF_PATH,
        fix_base=False,
        merge_fixed_joints=False,
        # Official env_base.yaml: asset.density = 0.001. Links without URDF
        # inertial properties (foot_target, imu, radar, end_effector) must not
        # receive the importer's default 1 kg mass.
        link_density=0.001,
        self_collision=False,
        collision_from_visuals=False,
        activate_contact_sensors=True,
        # Gains are provided by the Isaac Lab actuators below.
        joint_drive=None,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=0,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(-0.5, 0.0, 0.30),  # official env_go2ARX5 init_state.pos
        joint_pos=GO2ARX5_FIXEDARM_INIT_JOINT_POS,
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        # Official kp/kd for the quadruped is 40/1 and effort limits are
        # 35.278 (hip/thigh) and 44.4 (calf).
        "hips": IdealPDActuatorCfg(
            joint_names_expr=[".*_hip_joint"],
            effort_limit=35.278,
            effort_limit_sim=35.278,
            velocity_limit_sim=30.1,
            stiffness=40.0,
            damping=1.0,
            friction=0.0,
            armature=0.0,
        ),
        "thighs": IdealPDActuatorCfg(
            joint_names_expr=[".*_thigh_joint"],
            effort_limit=35.278,
            effort_limit_sim=35.278,
            velocity_limit_sim=30.1,
            stiffness=40.0,
            damping=1.0,
            friction=0.0,
            armature=0.0,
        ),
        "calves": IdealPDActuatorCfg(
            joint_names_expr=[".*_calf_joint"],
            effort_limit=44.4,
            effort_limit_sim=44.4,
            velocity_limit_sim=20.07,
            stiffness=40.0,
            damping=1.0,
            friction=0.0,
            armature=0.0,
        ),
        # Official arm gains: kp = [100, 100, 100, 20, 20, 5],
        # kd = [3, 3, 3, 2, 1, 0.5], torque limits from env_go2ARX5.yaml.
        "arm": IdealPDActuatorCfg(
            joint_names_expr=["joint[1-6]"],
            effort_limit={
                "joint1": 20.0,
                "joint2": 20.0,
                "joint3": 15.0,
                "joint4": 7.0,
                "joint5": 5.0,
                "joint6": 5.0,
            },
            stiffness={
                "joint1": 100.0,
                "joint2": 100.0,
                "joint3": 100.0,
                "joint4": 20.0,
                "joint5": 20.0,
                "joint6": 5.0,
            },
            damping={
                "joint1": 3.0,
                "joint2": 3.0,
                "joint3": 3.0,
                "joint4": 2.0,
                "joint5": 1.0,
                "joint6": 0.5,
            },
        ),
    },
)
"""Official go2ARX5_fixedarm asset, with the 6 arm joints held at the trained pose."""
