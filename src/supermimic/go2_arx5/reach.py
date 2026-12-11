"""Calibrate Cartesian gripper goals against the Go2+ARX5 asset."""

from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from supermimic.go2_arx5.asset import FOOT_GEOMS, JAW_BODIES
from supermimic.go2_arx5.robot import UMI_JOINT_OFFSETS

NOMINAL_BODY_HEIGHT_M = 0.328
POSE_VARIANTS = 16
WORKSPACE_FLOOR_Z_M = .26
WORKSPACE_TRAIN_BOUNDS = ((.16, -.37, .06), (.76, .37, 1.04))
WORKSPACE_EVAL_BOUNDS = ((.12, -.47, .05), (.83, .47, 1.10))
WORKSPACE_TRAIN_RPY_DEG = (115., 80., 115.)
WORKSPACE_EVAL_RPY_DEG = (165., 89., 165.)
WORKSPACE_TRAIN_SIZE = 8192
WORKSPACE_REFRESH_STEPS = 8192


@dataclass(frozen=True)
class GripperTarget:
  name: str
  arm_pose: tuple[float, ...]
  body_height_m: float = NOMINAL_BODY_HEIGHT_M
  pitch_rad: float = 0.0
  group: str = "reach"


# Local seeds for continuous training samples, paired with held-out evaluation poses.
_DIRECTIONAL_ANCHORS = (
  ("forward", (0., .8715, .7039, .2556, 0., 0.), (0., .7123, .6278, .2004, 0., 0.)),
  ("backward", (0., .10, .8057, -.6518, 0., 0.), (0., .10, .7073, -.5038, 0., 0.)),
  ("left", (.3078, .3902, .5151, .0590, -.0086, -.0450), (.2208, .3489, .5073, .0331, -.0156, -.0329)),
  ("right", (-.3078, .3868, .5143, .0572, .0090, .0451), (-.2207, .3465, .5068, .0316, .0158, .0329)),
  ("up", (0., .4401, .7039, .0212, 0., 0.), (0., .4010, .6459, .0160, 0., 0.)),
  ("down", (0., .1146, .2590, -.0537, 0., 0.), (0., .1546, .3069, -.0373, 0., 0.)),
  ("forward_left", (.2211, .7893, .6623, .2292, .0472, -.0236), (.1690, .6337, .5947, .1706, .0241, -.0206)),
  ("forward_right", (-.2224, .7872, .6613, .2285, -.0489, .0238), (-.1702, .6320, .5941, .1699, -.0257, .0208)),
  ("forward_up", (0., .7482, .7621, .1775, 0., 0.), (0., .6480, .6926, .1464, 0., 0.)),
  ("forward_down", (0., .7356, .4377, .2677, 0., 0.), (0., .5753, .4195, .1948, 0., 0.)),
)

GRIPPER_TARGET_SEEDS = tuple(GripperTarget(name, train) for name, train, _ in _DIRECTIONAL_ANCHORS) + (
  GripperTarget("far_forward", (.0236, 1.5812, 1.0145, .5007, .0258, .1073)),
  GripperTarget("far_forward_left", (.2951, 1.5013, .7901, .5482, .1957, -.0405)),
  GripperTarget("far_forward_right", (-.298, 1.5013, .7901, .5482, -.196, .0405)),
  GripperTarget("lower", (0., .36, .44, 0., 0., 0.), .270, group="stance"),
  GripperTarget("lean_forward", (0., .36, .55, 0., 0., 0.), .302, .115, "stance"),
  GripperTarget("lean_backward", (0., .32, .55, 0., 0., 0.), .309, -.115, "stance"),
  GripperTarget("floor_forward", (-.0021, 2.7180, 1.9084, -.7189, -.0001, 0.), .235, group="floor"),
  GripperTarget("floor_left", (.1792, 2.5917, 1.6345, -.5840, -.0006, 0.), .235, group="floor"),
  GripperTarget("floor_right", (-.1838, 2.5917, 1.6345, -.5840, .0005, 0.), .235, group="floor"),
)

GRIPPER_EVAL_TARGETS = tuple(GripperTarget(name, evaluate) for name, _, evaluate in _DIRECTIONAL_ANCHORS) + (
  GripperTarget("far_forward", (-.1319, 1.6161, .8708, .7774, -.2783, -.0481)),
  GripperTarget("far_forward_left", (.3456, 1.5675, .7847, .7009, .2804, .0240)),
  GripperTarget("far_forward_right", (-.349, 1.5675, .7847, .7009, -.2804, -.0240)),
  GripperTarget("wrist_positive", (0., .3, .5, 0., 0., .46)),
  GripperTarget("wrist_negative", (0., .3, .5, 0., 0., -.46)),
  GripperTarget("lower", (0., .32, .48, 0., 0., .12), .262, group="stance"),
  GripperTarget("lean_forward", (0., .33, .53, 0., 0., -.12), .298, .100, "stance"),
  GripperTarget("lean_backward", (0., .32, .53, 0., 0., .12), .306, -.100, "stance"),
  GripperTarget("floor_forward", (-.0023, 2.4944, 1.5828, -.6304, 0., 0.), .235, group="floor"),
  GripperTarget("floor_left", (.1611, 2.6694, 1.9448, -.8007, -.0005, .18), .235, group="floor"),
  GripperTarget("floor_right", (-.1653, 2.6694, 1.9448, -.8007, .0004, -.18), .235, group="floor"),
)


class PlantedPoseSampler:
  """Use FK and explicit geometry distances to screen sampled configurations."""

  def __init__(self, model: mujoco.MjModel, arm_names: tuple[str, ...]):
    self.model = model
    self.data = mujoco.MjData(model)
    self.root = int(model.joint("robot/root").qposadr[0])
    arm = [model.joint(f"robot/{name}").id for name in arm_names]
    legs = [j for j in range(model.njnt)
            if model.joint(j).name.startswith("robot/") and "_joint" in model.joint(j).name and j not in arm]
    self.arm_qpos, self.leg_qpos = model.jnt_qposadr[arm], model.jnt_qposadr[legs]
    self.arm_min, self.arm_max = model.jnt_range[arm].T
    self.leg_min, self.leg_max = model.jnt_range[legs].T
    self.end = model.body("robot/end_effector").id
    arm_bodies = {model.body(f"robot/link{i}").id: i for i in range(1, 7)}
    arm_bodies.update({model.body(f"robot/{name}").id: 6 for name in JAW_BODIES})
    mount = model.body("robot/base_arm_link").id
    self.feet = [model.geom(f"robot/{name}").id for name in FOOT_GEOMS]
    self.ground_feet = np.array([[.187, .14, .003], [.187, -.14, .003],
                                 [-.198, .14, .003], [-.198, -.14, .003]])
    self.ground_feet[:, 2] += model.geom_size[self.feet, 0]
    self.leg_seed = np.array([
      0.0 if "_hip_" in model.joint(j).name else .8 if "_thigh_" in model.joint(j).name else -1.6
      for j in legs
    ])
    collidable = (model.geom_contype | model.geom_conaffinity) != 0
    self.floor_geoms = [
      g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE and collidable[g]
    ]
    self.clearance_pairs = []
    self._workspace_stances = {}
    for a, body in enumerate(model.geom_bodyid):
      link = arm_bodies.get(body, 0)
      if not link or not collidable[a]:
        continue
      for b, other in enumerate(model.geom_bodyid):
        other_link = arm_bodies.get(other, 0)
        against_ground = b in self.floor_geoms
        against_robot = (
          link >= 3 and other != mount and (
            other_link == 0 or (abs(link - other_link) > 1 and (other_link < 3 or link > other_link))
          )
        )
        if collidable[b] and (against_ground or against_robot):
          self.clearance_pairs.append((a, b))
    stance = self.stance(NOMINAL_BODY_HEIGHT_M, 0.)
    home = self.pose(np.array([UMI_JOINT_OFFSETS[joint] for joint in arm_names]), stance)
    if home is None:
      raise ValueError("Cannot calibrate the nominal wrist reference")
    self.wrist_reference = Rotation.from_quat(np.roll(home[3:7], -1)).inv()

  def orientation_degrees(self, poses: np.ndarray) -> np.ndarray:
    rotation = Rotation.from_quat(np.roll(poses[..., 3:7], -1, axis=-1))
    return (self.wrist_reference * rotation).as_euler("xyz", degrees=True)

  def stance(self, height: float, pitch: float) -> np.ndarray | None:
    data, model = self.data, self.model
    data.qpos[:] = model.qpos0
    data.qpos[self.root:self.root + 3] = (0., 0., height)
    data.qpos[self.root + 3:self.root + 7] = (np.cos(pitch / 2), 0., np.sin(pitch / 2), 0.)

    def foot_error(q: np.ndarray) -> np.ndarray:
      data.qpos[self.leg_qpos] = q
      mujoco.mj_kinematics(model, data)
      return (data.geom_xpos[self.feet] - self.ground_feet).ravel()

    fit = least_squares(foot_error, self.leg_seed, bounds=(self.leg_min + .03, self.leg_max - .03), max_nfev=25)
    return data.qpos.copy() if np.abs(foot_error(fit.x)).max() <= .001 else None

  def pose(
    self, joints: np.ndarray, stance: np.ndarray | None, bounds: tuple | None = None,
  ) -> np.ndarray | None:
    if stance is None:
      return None
    data, model = self.data, self.model
    data.qpos[:] = stance
    data.qpos[self.arm_qpos] = joints
    mujoco.mj_kinematics(model, data)
    position = data.xpos[self.end]
    if position[2] < .05 or (bounds is not None and (np.any(position < bounds[0]) or np.any(position > bounds[1]))):
      return None
    if any(mujoco.mj_geomDistance(model, data, a, b, .008, None) < .002 for a, b in self.clearance_pairs):
      return None
    # Root rotation in the stance bank is a pure pitch about the task Y axis.
    height = stance[self.root + 2]
    pitch = 2. * np.arcsin(stance[self.root + 5])
    return np.r_[position, data.xquat[self.end], height, pitch]

  def workspace(
    self, rng: np.random.Generator, count: int, *, evaluation: bool,
  ) -> np.ndarray:
    """Sample an independent set of reachable endpoints from wide joint ranges."""
    bounds = WORKSPACE_EVAL_BOUNDS if evaluation else WORKSPACE_TRAIN_BOUNDS
    angle_limits = np.asarray(WORKSPACE_EVAL_RPY_DEG if evaluation else WORKSPACE_TRAIN_RPY_DEG)
    if evaluation not in self._workspace_stances:
      heights = (.228, .240, .255, .272, .297, .328, .343) if evaluation else (.235, .25, .27, .30, .328)
      pitches = (-.22, -.11, 0., .11, .22) if evaluation else (-.16, -.08, 0., .08, .16)
      self._workspace_stances[evaluation] = [
        (height, stance) for height in heights for pitch in pitches
        if (stance := self.stance(height, pitch)) is not None
      ]
    low_stances = [q for height, q in self._workspace_stances[evaluation] if height <= .272]
    all_stances = [q for _, q in self._workspace_stances[evaluation]]
    floor_count = rng.binomial(count, .30)
    samples = []
    for size, floor in ((count - floor_count, False), (floor_count, True)):
      if not size:
        continue
      stances = low_stances if floor else all_stances
      lower = (-1.30, 1.92, 1.05, -1.46, -1.42, -1.42) if floor else (-1.65, .07, .09, -1.42, -1.39, -1.40)
      upper = (1.30, 3.29, 2.45, .48, 1.42, 1.42) if floor else (1.65, 3.12, 2.79, 1.42, 1.39, 1.40)
      expansion = .09 if evaluation else 0.
      lower = np.maximum(np.asarray(lower) - expansion, self.arm_min + .04)
      upper = np.minimum(np.asarray(upper) + expansion, self.arm_max - .04)
      accepted = []
      attempts = 0
      while len(accepted) < size and attempts < 100 * size + 2048:
        proposals = min(1024, max(64, 3 * (size - len(accepted))))
        joints = rng.uniform(lower, upper, size=(proposals, len(lower)))
        supports = rng.integers(len(stances), size=proposals)
        candidates = []
        for joint_pos, support in zip(joints, supports, strict=True):
          pose = self.pose(joint_pos, stances[support], bounds)
          if pose is not None and (pose[2] <= WORKSPACE_FLOOR_Z_M) == floor:
            candidates.append(pose)
        if candidates:
          batch = np.stack(candidates)
          valid = (np.abs(self.orientation_degrees(batch)) <= angle_limits).all(axis=1)
          accepted.extend(batch[valid][:size - len(accepted)])
        attempts += proposals
      if len(accepted) != size:
        raise RuntimeError(f"Only generated {len(accepted)}/{size} workspace poses (floor={floor})")
      samples.extend(accepted)
    return np.asarray(samples, dtype=np.float32)[rng.permutation(count)]


def workspace_sampling_weights(poses: np.ndarray, orientation_deg: np.ndarray) -> np.ndarray:
  """Increase representation of sparse position and orientation combinations."""
  position_cells = np.floor(poses[:, :3] / .09)
  rotation_cells = np.floor((orientation_deg + 180.) / 60.)
  cells = np.concatenate((position_cells, rotation_cells), axis=1)
  _, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
  return (1.0 / np.sqrt(counts[inverse])).astype(np.float32)


def gripper_pose_bank(
  model: mujoco.MjModel, arm_names: tuple[str, ...],
  targets: tuple[GripperTarget, ...], *, evaluation: bool,
) -> np.ndarray:
  """Build the smaller pose neighborhoods for the beginning of the curriculum."""
  sampler = PlantedPoseSampler(model, arm_names)
  rng = np.random.default_rng(2026)
  bank = []
  for target in targets:
    joints = np.asarray(target.arm_pose)
    seed_pose = sampler.pose(joints, sampler.stance(target.body_height_m, target.pitch_rad))
    if seed_pose is None:
      raise ValueError(f"Cannot calibrate planted gripper target {target.name}")
    around_seed = [seed_pose]
    if not evaluation:
      for _ in range(100):
        if len(around_seed) == POSE_VARIANTS:
          break
        delta = rng.uniform(-1, 1, size=len(sampler.arm_qpos))
        arm_width = np.array([.20, .21, .23, .30, .26, .65])
        if target.group == "stance":
          arm_width = np.array([.08, .09, .10, .11, .10, .22])
        arm_pose = np.clip(joints + delta * arm_width, sampler.arm_min + .05, sampler.arm_max - .05)
        height = target.body_height_m
        pitch = target.pitch_rad
        if target.group != "reach":
          height += rng.uniform(-.012, .020)
          pitch += rng.uniform(-.065, .065)
        candidate = sampler.pose(arm_pose, sampler.stance(height, pitch))
        if candidate is not None:
          around_seed.append(candidate)
      if len(around_seed) != POSE_VARIANTS:
        raise ValueError(f"Not enough feasible pose samples near {target.name}")
    bank.append(around_seed)
  return np.asarray(bank, dtype=np.float32)
