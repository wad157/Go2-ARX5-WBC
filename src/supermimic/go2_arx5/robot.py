"""Floating Go2+ARX5 asset and physically plausible reset configurations."""

from itertools import product
from pathlib import Path

import mujoco
import numpy as np
from mjlab.actuator import BuiltinPdActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from scipy.optimize import least_squares

from supermimic.go2_arx5.asset import FOOT_GEOMS, JAW_BODIES, JAW_SLIDES, physics_xml

ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 7))
ARM_GAINS = ((100, 3, 20), (100, 3, 20), (100, 3, 15), (20, 2, 7), (20, 1, 5), (5, 0.5, 5))
UMI_JOINT_OFFSETS = {
  "FL_hip_joint": -0.1, "FL_thigh_joint": 0.8, "FL_calf_joint": -1.5,
  "FR_hip_joint": 0.1, "FR_thigh_joint": 0.8, "FR_calf_joint": -1.5,
  "RL_hip_joint": -0.1, "RL_thigh_joint": 1.0, "RL_calf_joint": -1.5,
  "RR_hip_joint": 0.1, "RR_thigh_joint": 1.0, "RR_calf_joint": -1.5,
  **dict(zip(ARM_JOINTS, (0.0, 0.3, 0.5, 0.0, 0.0, 0.0), strict=True)),
}


def _reset_bank(model: mujoco.MjModel, evaluation: bool) -> tuple[list[str], np.ndarray]:
  """Generate distinct joint configurations with all four foot bottoms above the floor."""
  joint_names = [model.joint(i).name for i in range(1, model.njnt)]
  leg_ids = [i for i in range(1, model.njnt)
             if model.joint(i).name not in (*ARM_JOINTS, *JAW_SLIDES)]
  leg_qpos = model.jnt_qposadr[leg_ids]
  foot_ids = [model.geom(name).id for name in FOOT_GEOMS]
  foot_radii = model.geom_size[foot_ids, 0]
  seed = np.array([
    0.0 if "_hip_" in name else 0.8 if "_thigh_" in name else -1.6
    for name in (model.joint(i).name for i in leg_ids)
  ])
  data = mujoco.MjData(model)
  heights = (0.318, 0.336) if evaluation else (0.310, 0.328, 0.344)
  widths = (0.138, 0.144) if evaluation else (0.132, 0.148)
  resets = []
  for height, width in product(heights, widths):
    data.qpos[:] = model.qpos0
    data.qpos[2] = height
    for name in ARM_JOINTS:
      data.qpos[model.jnt_qposadr[model.joint(name).id]] = UMI_JOINT_OFFSETS[name]
    targets = np.array([
      [0.187, width, 0.002], [0.187, -width, 0.002],
      [-0.198, width, 0.002], [-0.198, -width, 0.002],
    ])
    targets[:, 2] += foot_radii

    def error(angles: np.ndarray, targets: np.ndarray = targets) -> np.ndarray:
      data.qpos[leg_qpos] = angles
      mujoco.mj_kinematics(model, data)
      return (data.geom_xpos[foot_ids] - targets).ravel()

    fit = least_squares(error, seed, bounds=model.jnt_range[leg_ids].T)
    if np.max(np.abs(error(fit.x))) > 0.0005:
      raise ValueError(f"No usable reset pose at height {height}, width {width}")
    resets.append(data.qpos.copy())
  if len(leg_ids) != 12 or set(joint_names) != set(UMI_JOINT_OFFSETS) | set(JAW_SLIDES):
    raise ValueError(f"Expected 18 hinges and two coupled slides, found {joint_names}")
  return joint_names, np.stack(resets)


def make_robot(urdf: Path, evaluation: bool = False, visual: bool = False) -> tuple[EntityCfg, dict[str, list]]:
  xml = physics_xml(urdf, visual=visual)
  model = mujoco.MjSpec.from_string(xml).compile()
  names, poses = _reset_bank(model, evaluation)
  offsets = [UMI_JOINT_OFFSETS.get(name, 0.0) for name in names]
  _check_arm_hold(model, poses)
  actuators = (
    BuiltinPdActuatorCfg(
      target_names_expr=(".*_hip_joint", ".*_thigh_joint"),
      stiffness=40.0, damping=1.0, effort_limit=35.278,
    ),
    BuiltinPdActuatorCfg(
      target_names_expr=(".*_calf_joint",),
      stiffness=40.0, damping=1.0, effort_limit=44.4,
    ),
    *(BuiltinPdActuatorCfg(
      target_names_expr=(name,), stiffness=kp, damping=kd, effort_limit=limit,
    ) for name, (kp, kd, limit) in zip(ARM_JOINTS, ARM_GAINS, strict=True)),
    BuiltinPdActuatorCfg(
      target_names_expr=(JAW_SLIDES[0],), stiffness=500.0, damping=6.0, effort_limit=18.0,
    ),
  )
  cfg = EntityCfg(
    spec_fn=lambda: mujoco.MjSpec.from_string(xml),
    init_state=EntityCfg.InitialStateCfg(
      pos=(0.0, 0.0, float(poses[:, 2].mean())),
      joint_pos=dict(zip(names, offsets, strict=True)),
    ),
    articulation=EntityArticulationInfoCfg(
      actuators=actuators, soft_joint_pos_limit_factor=0.9,
    ),
  )
  data = mujoco.MjData(model)
  tcp_poses = []
  for pose in poses:
    data.qpos[:] = pose
    mujoco.mj_kinematics(model, data)
    tcp = data.body("end_effector")
    tcp_poses.append(np.r_[tcp.xpos, tcp.xquat].tolist())
  bank = {"names": names, "heights": poses[:, 2].tolist(), "joints": poses[:, 7:].tolist(), "tcp": tcp_poses}
  return cfg, bank


def _check_arm_hold(model: mujoco.MjModel, poses: np.ndarray) -> None:
  """Check the held arm in each standing pose against the URDF geoms."""
  data = mujoco.MjData(model)
  joints = [model.joint(name).id for name in ARM_JOINTS]
  qpos_ids = model.jnt_qposadr[joints]
  lower, upper = model.jnt_range[joints].T
  held = poses[:, qpos_ids]
  if np.any((held < lower) | (held > upper)):
    raise ValueError("The arm hold target is outside the URDF joint limits")
  arm_bodies = [model.body(f"link{i}").id for i in range(1, 7)]
  arm_order = {body: index for index, body in enumerate(arm_bodies)}
  arm_order.update({model.body(name).id: arm_order[arm_bodies[-1]] for name in JAW_BODIES})
  mount = model.body("base_arm_link").id
  collidable = (model.geom_contype | model.geom_conaffinity) != 0
  pairs = [
    (i, j)
    for i, first in enumerate(model.geom_bodyid)
    if first in arm_order and collidable[i]
    for j, second in enumerate(model.geom_bodyid)
    if second != mount and collidable[j] and (
      second not in arm_order or arm_order[second] - arm_order[first] > 1
    )
  ]
  for pose in poses:
    data.qpos[:] = pose
    mujoco.mj_kinematics(model, data)
    for first, second in pairs:
      if mujoco.mj_geomDistance(model, data, first, second, 0.1, None) <= 0.0:
        raise ValueError(f"Arm hold collision: {model.geom(first).name} and {model.geom(second).name}")
