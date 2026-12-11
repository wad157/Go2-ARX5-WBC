"""Shared Go2+ARX5 locomotion and gripper trajectory task."""

from dataclasses import dataclass
from itertools import zip_longest
from math import pi, sqrt, tau
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.event_manager import EventTermCfg, requires_model_fields
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.lab_api.math import (
  euler_xyz_from_quat,
  matrix_from_quat,
  quat_apply,
  quat_apply_inverse,
  quat_apply_yaw,
  quat_conjugate,
  quat_mul,
  wrap_to_pi,
  yaw_quat,
)

from supermimic.go2_arx5.asset import FOOT_GEOMS, GRIPPER_TRAVEL_M, JAW_SLIDES
from supermimic.go2_arx5.carry import (
  CARRY_ARM_ACTION_GAIN,
  CARRY_ARM_ACTION_LIMIT,
  CARRY_SEATING_S,
  JAW_CONTACT,
  PAYLOAD,
  PAYLOAD_MASS_KG,
  PAYLOAD_MIN_CLEARANCE_M,
  PAYLOAD_TCP_OFFSET_M,
  PAYLOAD_TILT_RAD,
  ROBUST_CASES,
  ROBUST_DURATION_S,
  ROBUST_MASS_KG,
  ROBUST_TWISTS,
  carry_stability_cost,
  cylinder_bottom,
  payload_entity,
  robust_case_indices,
)
from supermimic.go2_arx5.curriculum import training_curriculum
from supermimic.go2_arx5.reach import (
  GRIPPER_EVAL_TARGETS,
  GRIPPER_TARGET_SEEDS,
  WORKSPACE_FLOOR_Z_M,
  WORKSPACE_TRAIN_SIZE,
  PlantedPoseSampler,
  gripper_pose_bank,
  workspace_sampling_weights,
)
from supermimic.go2_arx5.robot import ARM_JOINTS, UMI_JOINT_OFFSETS, make_robot
from supermimic.representations import GOAL_FRAME_STRIDE, NUM_GOAL_FRAMES
from supermimic.tasks import env_cfgs as upstream_observations

TASK = "command"
# Command metadata stays in the task and replay buffer. Actor inputs are still fixed-width.
GOAL_SIZE = 76
GOAL_OBS_SIZE = 2 + NUM_GOAL_FRAMES * 12 + 2 + 2
VEL, USE_VEL, DURATION, RAMP_DURATION, ELAPSED = slice(0, 3), 3, 19, 20, GOAL_SIZE - 1
QUATERNION_SCALAR_COLUMNS = (11, 15)
USE_POSE_GOAL, CROSS_TRACK, START_HEADING, HEADING, TARGET, PROGRESS = 4, 5, 16, 17, 18, 21
USE_GRIPPER, LOW_REACH, EE_TRACK_ID = 6, 7, 8
EE_NEAR_GROUND, EE_EXTENDED = 9, 10
EE_START, EE_END = slice(22, 29), slice(36, 43)
EE_BODY_TARGET, EE_START_PITCH = slice(29, 31), 31
EE_POSTURE, USE_CARRY, EE_HOLD, EE_SETTLE_TIME = 32, 33, 34, 35
BASE_START = slice(43, 46)
FOOT_START = slice(46, 54)
EE_NEXT, EE_NEXT_BODY = slice(54, 61), slice(61, 63)
EE_FIRST_DURATION, EE_NEXT_GROUND = 63, 64
EE_HOLD_WIDTH = slice(65, 69)  # position and rotation for regular and near-ground goals
NEXT_VEL, VEL_SWITCH_TIME = slice(69, 72), 72
TURN_OFFSET = slice(73, 75)
EE_SEQUENCE_DWELL_S = .50
EE_PRECISION_POSITION_M = (.10, .055, .030, .018, .012)
EE_PRECISION_ROTATION_RAD = (.52, .35, .23, .14, .09)
EE_PRECISION_POSITION_GATE_M = (.058, .036, .022, .014, .014)
EE_PRECISION_ROTATION_GATE_RAD = (.35, .24, .16, .10, .10)
MAX_TRAIN_DURATION_S = 65.0
EE_MAX_DURATION_S = 7.0
EE_POSITION_WIDTH_M = 0.14
EE_ORIENTATION_WIDTH_RAD = 0.9
EE_BODY_FLOOR_M = 0.20


DIRECTIONS = ("forward", "backward", "left", "right", "turn_left", "turn_right")
# Translation in m/s, yaw in rad/s.
LOCOMOTION_SPEED_RANGES = ((0.15, 0.35), (0.12, 0.28), (0.30, 0.65))
LOCOMOTION_EVAL_SPEEDS = ((0.20, 0.32), (0.16, 0.25), (0.35, 0.60))
EVAL_DISTANCES_M = (0.5, 1.0, 2.0, 3.0, 5.0, 6.0, 10.0)
EVAL_TURN_ANGLES_RAD = (pi / 12, pi / 4, pi / 2, 3 * pi / 4, pi)
TWIST_EVAL_CASES = (
  ("diagonal_left", (.20, .16, 0.)),
  ("diagonal_right", (.20, -.16, 0.)),
  ("back_diagonal_left", (-.20, .16, 0.)),
  ("back_diagonal_right", (-.20, -.16, 0.)),
  ("forward_turn_left", (.20, 0., .35)),
  ("forward_turn_right", (.20, 0., -.35)),
  ("strafe_turn_left", (0., .16, .35)),
  ("strafe_turn_right", (0., -.16, -.35)),
)
TURN_COMMAND_PROBABILITY = 0.20
STAND_COMMAND_PROBABILITY = 0.05
TRAIN_DURATION_S = (3.0, 8.0)
SHORT_TRAIN_DURATION_S = (0.55, 2.0)
LONG_TRAIN_DURATION_S = 20.0
SHORT_COMMAND_PROBABILITY = 0.15
LONG_COMMAND_PROBABILITY = 0.20
PLANAR_CORRECTION_PROBABILITY = 0.20
SETTLE_TIME_S = 0.50
GOAL_TIME_FACTOR = 1.25
GOAL_TIME_MARGIN_S = 1.0
DISTANCE_DEADBAND_M = 0.035
ANGLE_DEADBAND_RAD = pi / 45
HEADING_DEADBAND_RAD = pi / 120
HEADING_CORRECTION_LIMIT_RAD_S = 0.30
# Unitree Go2 flat rewards, with a narrower linear width for our slow commands.
LOCOMOTION_LINEAR_WIDTH = 0.25
LOCOMOTION_ANGULAR_WIDTH = sqrt(0.5)
WALKING_THRESHOLD = 0.1
TROT_PERIOD = 0.6
TROT_STANCE_FRACTION = 0.56
TROT_PHASE_SMOOTHING = 0.07
TROT_DIAGONALS = (0, 1, 1, 0)
SWING_CLEARANCE_M = 0.04
FEET_CONTACT = "feet_ground_contact"
NONFOOT_CONTACT = "nonfoot_ground_contact"
CONTROL_DECIMATION = 4
GRIPPER_MAX_SPEED_M_S = 0.08

# Unitree's standard deviations of joint position deviations, in rad.
STANDING_STD = {"hip": 0.05, "thigh": 0.10, "calf": 0.15}
WALKING_STD = {"hip": 0.15, "thigh": 0.35, "calf": 0.50}



def advance(command: torch.Tensor, dt: float | torch.Tensor) -> torch.Tensor:
  return torch.cat((command[..., :ELAPSED], command[..., ELAPSED:] + dt), dim=-1)


def update_heading(command: torch.Tensor, root_quat: torch.Tensor) -> torch.Tensor:
  _, _, heading = euler_xyz_from_quat(root_quat)
  updated = command.clone()
  updated[..., HEADING] = heading
  return updated


def update_motion(command: torch.Tensor, previous_pose: torch.Tensor, pose: torch.Tensor) -> torch.Tensor:
  """Accumulate signed translation in the start frame and unwrapped turn progress."""
  _, _, heading = euler_xyz_from_quat(pose[..., 3:7])
  _, _, previous_heading = euler_xyz_from_quat(previous_pose[..., 3:7])
  yaw_delta = wrap_to_pi(heading - previous_heading)
  xy_delta = pose[..., :2] - previous_pose[..., :2]
  start = command[..., START_HEADING]
  x, y = xy_delta.unbind(dim=-1)
  local_x = start.cos() * x + start.sin() * y
  local_y = -start.sin() * x + start.cos() * y
  lateral = command[..., 1].ne(0)
  planar_delta = torch.where(lateral, local_y, local_x)
  cross_delta = torch.where(lateral, local_x, local_y)
  motion = command.clone()
  motion[..., HEADING] = heading
  motion[..., PROGRESS] = command[..., PROGRESS] + torch.where(command[..., 2].ne(0), yaw_delta, planar_delta)
  motion[..., CROSS_TRACK] = command[..., CROSS_TRACK] + cross_delta
  motion[..., TURN_OFFSET] = command[..., TURN_OFFSET] + xy_delta
  return motion


def target_velocity(command: torch.Tensor) -> torch.Tensor:
  """Translate a pose goal or a timed training command into a bounded body twist."""
  elapsed = command[..., ELAPSED]
  remaining_time = command[..., DURATION] - elapsed
  elapsed = elapsed - CARRY_SEATING_S * command[..., USE_CARRY]
  ramp_seconds = command[..., RAMP_DURATION].clamp_min(1e-3)
  velocity = command[..., VEL]
  switch_time = command[..., VEL_SWITCH_TIME]
  switch = smooth_unit((elapsed - switch_time) / .6) * (switch_time > 0.0)
  timed_velocity = torch.lerp(velocity, command[..., NEXT_VEL], switch[..., None])
  timed_scale = (torch.minimum(elapsed, remaining_time) / ramp_seconds).clamp(0.0, 1.0)
  turning = velocity[..., 2].ne(0)
  lateral = velocity[..., 1].ne(0)
  error = command[..., TARGET] - command[..., PROGRESS]
  cross_error = -command[..., CROSS_TRACK]
  cap = velocity.abs().amax(dim=-1)
  along_speed = (2.5 * error).clamp(-cap, cap)
  # Keep lateral corrections small at cruise and allow larger corrections at the goal.
  cross_cap = cap - 0.8 * along_speed.abs()
  cross_speed = (2.5 * cross_error).clamp(-cross_cap, cross_cap)
  x = torch.where(lateral, cross_speed, along_speed)
  y = torch.where(lateral, along_speed, cross_speed)
  speed = torch.linalg.vector_norm(torch.stack((x, y), dim=-1), dim=-1)
  distance = torch.linalg.vector_norm(torch.stack((error, cross_error), dim=-1), dim=-1)
  planar_scale = (cap / speed.clamp_min(1e-6)).clamp_max(1.0)
  planar_scale = planar_scale * (~turning & (distance > DISTANCE_DEADBAND_M))
  turn_yaw = (2.0 * error).clamp(-cap, cap) * (turning & (error.abs() > ANGLE_DEADBAND_RAD))
  # Express the fixed start-frame goal in the robot's current body frame.
  heading = command[..., HEADING] - command[..., START_HEADING]
  heading_error = wrap_to_pi(-heading)
  hold_yaw = (2.0 * heading_error).clamp(-HEADING_CORRECTION_LIMIT_RAD_S, HEADING_CORRECTION_LIMIT_RAD_S)
  hold_yaw = hold_yaw * (heading_error.abs() > HEADING_DEADBAND_RAD)
  translating = velocity[..., :2].ne(0.0).any(dim=-1)
  pose_yaw = torch.where(turning, turn_yaw, hold_yaw * translating)
  next_velocity = command[..., NEXT_VEL]
  straight = ~turning & ((switch_time <= 0.0) | next_velocity[..., 2].eq(0.0))
  timed_translation = translating | ((switch_time > 0.0) & next_velocity[..., :2].ne(0.0).any(dim=-1))
  timed_yaw = timed_velocity[..., 2] + hold_yaw * (straight & timed_translation)
  timed_velocity = torch.cat((timed_velocity[..., :2], timed_yaw[..., None]), dim=-1)
  s, c = heading.sin(), heading.cos()
  xy = torch.stack((planar_scale * (c * x + s * y), planar_scale * (-s * x + c * y)), dim=-1)
  drift = command[..., TURN_OFFSET]
  drift_x, drift_y = drift.unbind(dim=-1)
  heading = command[..., HEADING]
  body_drift = torch.stack((heading.cos() * drift_x + heading.sin() * drift_y,
                            -heading.sin() * drift_x + heading.cos() * drift_y), dim=-1)
  drift_size = drift.norm(dim=-1)
  correction = ((drift_size - .018).clamp_min(0.0) * 2.0).clamp_max(.12)
  centering = -body_drift * (correction / drift_size.clamp_min(1e-6))[..., None]
  xy = torch.where(turning[..., None], centering, xy)
  pose_velocity = torch.cat((xy, pose_yaw[..., None]), dim=-1)
  pose_scale = (elapsed / ramp_seconds).clamp(0.0, 1.0) * (remaining_time > 0)
  return torch.where(
    command[..., USE_POSE_GOAL, None] > 0, pose_velocity * pose_scale[..., None], timed_velocity * timed_scale[..., None],
  )


def gripper_progress(command: torch.Tensor) -> torch.Tensor:
  t = (command[..., ELAPSED] / command[..., DURATION].clamp_min(1e-3)).clamp(0.0, 1.0)
  return smooth_pose_progress(t)


def smooth_pose_progress(t: torch.Tensor) -> torch.Tensor:
  t = t.clamp(0.0, 1.0)
  return t**3 * (10.0 + t * (-15.0 + 6.0 * t))


def smooth_unit(progress: torch.Tensor) -> torch.Tensor:
  progress = progress.clamp(0.0, 1.0)
  return progress.square() * (3.0 - 2.0 * progress)


def interpolate_rotation(start: torch.Tensor, end: torch.Tensor, progress: torch.Tensor) -> torch.Tensor:
  dot = (start * end).sum(dim=-1, keepdim=True)
  end = torch.where(dot < 0.0, -end, end)
  angle = dot.abs().clamp(0.0, 1.0 - 1e-6).acos()
  fraction = progress[..., None]
  spherical = ((1.0 - fraction) * angle).sin() * start + (fraction * angle).sin() * end
  linear = torch.lerp(start, end, fraction)
  rotation = torch.where(dot.abs() > .9995, linear, spherical)
  return rotation / rotation.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def gripper_segment(command: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  first_duration = command[..., EE_FIRST_DURATION]
  has_next = first_duration > 0.0
  elapsed = command[..., ELAPSED]
  next_start = first_duration + EE_SEQUENCE_DWELL_S
  second = has_next & (elapsed >= next_start)
  duration = command[..., DURATION]
  first = torch.where(has_next, first_duration, duration)
  segment_end = torch.where(second, duration, first)
  segment_start = torch.where(second, next_start, 0.0)
  fraction = (elapsed - segment_start) / (segment_end - segment_start).clamp_min(1e-3)
  return second, fraction


def gripper_reference(command: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """Sample the active pose segment. Consecutive segments share the first target as a knot."""
  second, fraction = gripper_segment(command)
  start, end = (command[..., span] for span in (EE_START, EE_END))
  source = torch.where(second[..., None], end, start)
  target = torch.where(second[..., None], command[..., EE_NEXT], end)
  progress = smooth_pose_progress(fraction)
  position = torch.lerp(source[..., :3], target[..., :3], progress[..., None])
  return position, interpolate_rotation(source[..., 3:], target[..., 3:], progress)


def gripper_body_reference(command: torch.Tensor) -> torch.Tensor:
  second, fraction = gripper_segment(command)
  start = torch.stack((command[:, BASE_START][:, 2], command[:, EE_START_PITCH]), dim=1)
  end = command[:, EE_BODY_TARGET]
  source = torch.where(second[:, None], end, start)
  target = torch.where(second[:, None], command[:, EE_NEXT_BODY], end)
  return torch.lerp(source, target, smooth_pose_progress(fraction)[:, None])


def gripper_error(
  command: torch.Tensor, position: torch.Tensor, rotation: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  target_p, target_q = gripper_reference(command)
  position_squared = (position - target_p).square().sum(dim=-1)
  alignment = (rotation * target_q).sum(dim=-1).square().clamp(0.0, 1.0)
  # 2*sin(angle/2) gives the angular error near the goal and is smooth when squared.
  return position_squared, 4.0 * (1.0 - alignment)


def gripper_duration(start: torch.Tensor, end: torch.Tensor) -> torch.Tensor:
  distance = (end[:, :3] - start[:, :3]).norm(dim=1)
  angle = 2.0 * (start[:, 3:] * end[:, 3:]).sum(dim=1).abs().clamp_max(1.0).acos()
  return torch.maximum(distance / .13, angle / .7).clamp_min(1.5)


def goal_features(
  command: torch.Tensor, dt: float, pending_action: torch.Tensor, previous_applied: torch.Tensor,
  root_pose: torch.Tensor | None = None,
) -> torch.Tensor:
  offsets = torch.arange(NUM_GOAL_FRAMES, device=command.device, dtype=command.dtype)
  frames = command[:, None, :].expand(-1, NUM_GOAL_FRAMES, -1)
  frames = advance(frames, offsets[None, :, None] * (GOAL_FRAME_STRIDE * dt))
  velocity = target_velocity(frames)
  gripper = velocity.new_zeros((*velocity.shape[:-1], 9))
  if root_pose is not None:
    position, rotation = gripper_reference(frames)
    active = command[:, USE_GRIPPER, None, None] > 0
    root = root_pose[:, None, 3:].expand_as(rotation)
    position = quat_apply_inverse(root, position - root_pose[:, None, :3])
    relative = quat_mul(quat_conjugate(root), torch.where(active, rotation, root))
    rotation_6d = matrix_from_quat(relative)[..., :, :2].flatten(start_dim=-2)
    gripper = torch.where(active, torch.cat((position, rotation_6d), dim=-1), gripper)
  preview = torch.cat((velocity, gripper), dim=-1).flatten(1)
  activity, phase = gait_phase(command)
  clock = activity[:, None] * torch.stack((phase.sin(), phase.cos()), dim=1)
  flags = torch.stack((command[:, USE_VEL], command[:, USE_GRIPPER]), dim=-1)
  carry = command[:, USE_CARRY:USE_CARRY + 1]
  return torch.cat((flags, preview, clock, pending_action, previous_applied, carry, torch.zeros_like(carry)), dim=1)


def actor_supports_carry(actor) -> bool:
  # Older checkpoints always observed zero in this reserved column.
  return bool(actor.goal_normalizers[TASK]._mean[0, -2] > 0.0)


def gait_phase(command: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  velocity = target_velocity(command)
  speed = torch.linalg.vector_norm(velocity[:, :2], dim=-1) + velocity[:, 2].abs()
  walking = (speed > WALKING_THRESHOLD) & (command[:, USE_VEL] > 0)
  return walking, (tau / TROT_PERIOD) * command[:, ELAPSED]


def swing_targets(phase: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """RoboDuet's smooth swing weight and triangular foot-bottom height."""
  # Build both phases from device data so CUDA graph capture needs no host copy.
  base_cycle = phase / tau
  cycle = torch.stack((base_cycle, base_cycle + 0.5), dim=1).remainder(1.0)
  clock = torch.where(
    cycle < TROT_STANCE_FRACTION,
    0.5 * cycle / TROT_STANCE_FRACTION,
    0.5 + 0.5 * (cycle - TROT_STANCE_FRACTION) / (1.0 - TROT_STANCE_FRACTION),
  )
  kappa = TROT_PHASE_SMOOTHING
  stance = (
    torch.special.ndtr(clock / kappa) * torch.special.ndtr((0.5 - clock) / kappa)
    + torch.special.ndtr((clock - 1.0) / kappa) * torch.special.ndtr((1.5 - clock) / kappa)
  )
  swing_phase = (2.0 * clock - 1.0).clamp(0.0, 1.0)
  height = SWING_CLEARANCE_M * (1.0 - (2.0 * swing_phase - 1.0).abs())
  swing_weight = (1.0 - stance).clamp(0.0, 1.0)
  diagonal_heights = height.unbind(dim=1)
  diagonal_weights = swing_weight.unbind(dim=1)
  return (
    torch.stack([diagonal_heights[group] for group in TROT_DIAGONALS], dim=1),
    torch.stack([diagonal_weights[group] for group in TROT_DIAGONALS], dim=1),
  )


def contact_probability(foot_height: torch.Tensor) -> torch.Tensor:
  """Differentiable floor contact approximation for a model without contact forces."""
  return torch.sigmoid((0.008 - foot_height) / 0.004)


def swing_clearance_cost(phase: torch.Tensor, foot_height: torch.Tensor) -> torch.Tensor:
  target_height, weight = swing_targets(phase)
  return ((target_height - foot_height).square() * weight).sum(dim=1)


def gait_contact_cost(phase: torch.Tensor, contact: torch.Tensor) -> torch.Tensor:
  _, swing = swing_targets(phase)
  return (contact - (1.0 - swing)).square().mean(dim=1)


def slip_cost(foot_velocity: torch.Tensor, contact: torch.Tensor) -> torch.Tensor:
  return (foot_velocity[..., :2].square().sum(dim=-1) * contact).sum(dim=1)


def locomotion_slip_cost(command: torch.Tensor, foot_velocity: torch.Tensor, contact: torch.Tensor) -> torch.Tensor:
  walking, _ = gait_phase(command)
  return walking * slip_cost(foot_velocity, contact)


def stand_stability_cost(
  command: torch.Tensor, feet_xy: torch.Tensor, contact: torch.Tensor,
) -> torch.Tensor:
  """Anchor explicit stand commands, while letting feet move on stops and turns."""
  explicit_stand = (command[:, VEL] == 0.).all(dim=1) & (command[:, NEXT_VEL] == 0.).all(dim=1)
  foot_error = (feet_xy - command[:, FOOT_START].reshape_as(feet_xy)).norm(dim=-1)
  excess = ((foot_error - .012).clamp_min(0.) / .04).square().mean(dim=-1)
  support = ((4.0 - contact.sum(dim=-1)) / 2.0).square()
  settling = smooth_unit((command[:, ELAPSED] - .18) / .30)
  return command[:, USE_VEL] * explicit_stand * settling * (excess.clamp_max(4.) + .35 * support)


def hold_arm_action(actions: torch.Tensor, arm_mask: torch.Tensor) -> torch.Tensor:
  return actions.masked_fill(arm_mask, 0.0)


def constrain_joint_actions(
  actions: torch.Tensor, arm_mask: torch.Tensor, action_limits: torch.Tensor,
  gripper_active: torch.Tensor | None = None, carry_active: torch.Tensor | None = None,
) -> torch.Tensor:
  lower, upper = action_limits.unbind(dim=-1)
  actions = actions.clamp(min=lower, max=upper)
  if carry_active is not None:
    carry_joints = arm_mask & carry_active[:, None]
    residual = (actions * CARRY_ARM_ACTION_GAIN).clamp(-CARRY_ARM_ACTION_LIMIT, CARRY_ARM_ACTION_LIMIT)
    actions = torch.where(carry_joints, residual.clamp(min=lower, max=upper), actions)
    arm_mask = arm_mask & ~carry_active[:, None]
  if gripper_active is not None:
    arm_mask = arm_mask & ~gripper_active[:, None]
  return hold_arm_action(actions, arm_mask)


def action_rate_cost(current: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
  return (current - previous).square().sum(dim=-1)


class Go2PositionAction(JointPositionAction):
  """Apply joint limits and the shared one-step delay to both task types."""

  def __init__(self, cfg: "Go2PositionActionCfg", env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.arm_mask = torch.tensor(
      [name in ARM_JOINTS for name in self.target_names], device=env.device,
    )
    # Go2 uses the same joint limits, offsets and scales in all environments.
    scale = torch.as_tensor(self.scale, device=env.device).expand_as(self.raw_action)[0]
    offset = torch.as_tensor(self.offset, device=env.device).expand_as(self.raw_action)[0]
    joint_limits = self._entity.data.joint_pos_limits[0, self.target_ids]
    self.action_limits = ((joint_limits - offset[:, None]) / scale[:, None]).sort(dim=1).values
    self.applied_action = torch.zeros_like(self.raw_action)
    self.jaw_ids = torch.tensor([self._entity.joint_names.index(name) for name in JAW_SLIDES],
                               device=env.device)
    self.jaw_position = torch.zeros(env.num_envs, 1, device=env.device)
    self.jaw_target = torch.zeros_like(self.jaw_position)
    self.carry_control_enabled = True

  def process_actions(self, actions: torch.Tensor) -> None:
    command = command_obs(self._env)
    actions = constrain_joint_actions(actions, self.arm_mask, self.action_limits,
                                      command[:, USE_GRIPPER] > 0,
                                      (command[:, USE_CARRY] > 0) & self.carry_control_enabled)
    self.applied_action.copy_(self.raw_action)
    super().process_actions(self.applied_action)
    self.raw_action.copy_(actions)
    jaw_step = 0.5 * GRIPPER_MAX_SPEED_M_S * self._env.step_dt
    self.jaw_position.add_((self.jaw_target - self.jaw_position).clamp(-jaw_step, jaw_step))

  def apply_actions(self) -> None:
    super().apply_actions()
    self._entity.set_joint_position_target(self.jaw_position, joint_ids=self.jaw_ids[:1])

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    self.applied_action[env_ids] = 0.0
    self.jaw_position[env_ids] = 0.0
    self.jaw_target[env_ids] = 0.0


@dataclass(kw_only=True)
class Go2PositionActionCfg(JointPositionActionCfg):
  def build(self, env: ManagerBasedRlEnv) -> Go2PositionAction:
    return Go2PositionAction(self, env)


def locomotion_tracking_scores(
  command: torch.Tensor, linear: torch.Tensor, angular: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  target = target_velocity(command)
  xy_error = (linear[:, :2] - target[:, :2]).square().sum(dim=1)
  z_error = (angular[:, 2] - target[:, 2]).square()
  lin_error = xy_error + 2.0 * (1.0 - command[:, USE_GRIPPER]) * linear[:, 2].square()
  ang_error = z_error + 0.05 * angular[:, :2].square().sum(dim=1)
  return torch.exp(-lin_error / LOCOMOTION_LINEAR_WIDTH**2), torch.exp(
    -ang_error / LOCOMOTION_ANGULAR_WIDTH**2,
  )


def orientation_cost(gravity: torch.Tensor) -> torch.Tensor:
  return gravity[:, :2].square().sum(dim=1)


def posture_score(
  walking: torch.Tensor, joint_pos: torch.Tensor, default_joint_pos: torch.Tensor,
  standing_std: torch.Tensor, walking_std: torch.Tensor,
) -> torch.Tensor:
  std = torch.where(walking[:, None], walking_std, standing_std)
  deviation = (joint_pos - default_joint_pos) / std
  return torch.exp(-deviation.square().mean(dim=1))


def joint_limit_cost(joint_pos: torch.Tensor, limits: torch.Tensor) -> torch.Tensor:
  lower, upper = limits.unbind(dim=-1)
  return ((lower - joint_pos).clamp_min(0.0) + (joint_pos - upper).clamp_min(0.0)).sum(dim=1)


def failure_margin(
  height: torch.Tensor, upright: torch.Tensor, gripper_active: torch.Tensor | None = None,
) -> torch.Tensor:
  """Positive indicates a fallen robot. Shared by physics and imagined rollouts."""
  minimum_height = 0.22 if gripper_active is None else 0.22 - (0.22 - EE_BODY_FLOOR_M) * gripper_active
  return torch.maximum(1.0 - height / minimum_height, (0.82 - upright) / 0.18)


def gripper_tracking(command: torch.Tensor, position: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
  position_sq, rotation_sq = gripper_error(command, position, rotation)
  second, fraction = gripper_segment(command)
  floor = torch.where(second, command[:, EE_NEXT_GROUND], command[:, EE_NEAR_GROUND])
  widths = command[:, EE_HOLD_WIDTH].reshape(-1, 2, 2)
  hold_position = torch.where(floor > 0.0, widths[:, 1, 0], widths[:, 0, 0])
  hold_rotation = torch.where(floor > 0.0, widths[:, 1, 1], widths[:, 0, 1])
  move_position = EE_POSITION_WIDTH_M + .10 * floor
  hold_position = torch.where(hold_position > 0.0, hold_position, move_position)
  hold_rotation = torch.where(hold_rotation > 0.0, hold_rotation, EE_ORIENTATION_WIDTH_RAD)
  settle = smooth_unit((fraction - .80) / .20)
  position_width = torch.lerp(move_position, hold_position, settle)
  rotation_width = torch.lerp(torch.full_like(settle, EE_ORIENTATION_WIDTH_RAD), hold_rotation, settle)
  detailed = torch.exp(-position_sq / position_width.square() - rotation_sq / rotation_width.square())
  coarse = torch.exp(-position_sq / move_position.square() - rotation_sq / EE_ORIENTATION_WIDTH_RAD**2)
  # Keep a gradient toward the target when a tight terminal scale would saturate.
  return command[:, USE_GRIPPER] * (.25 * coarse + .75 * detailed)


def turn_drift_cost(command: torch.Tensor, root_position: torch.Tensor) -> torch.Tensor:
  velocity = command[:, VEL]
  turning = (command[:, USE_VEL] > 0) & (velocity[:, 2] != 0.0) & (velocity[:, :2] == 0.0).all(dim=1)
  drift = (root_position[:, :2] - command[:, BASE_START][:, :2]).norm(dim=1)
  return turning * (1.0 - torch.exp(-((drift - .02).clamp_min(0.0) / .10).square()))


def gripper_posture_cost(command: torch.Tensor, height: torch.Tensor, gravity: torch.Tensor) -> torch.Tensor:
  desired_height, desired_pitch = gripper_body_reference(command).unbind(dim=1)
  height_error = ((height - desired_height).abs() - .012).clamp_min(0.0) / .05
  pitch_error = ((gravity[:, 0] - desired_pitch.sin()).abs() - .035).clamp_min(0.0) / .15
  roll_error = gravity[:, 1] / .20
  return command[:, USE_GRIPPER] * (command[:, EE_POSTURE] * (height_error.square() + pitch_error.square())
                                    + .3 * roll_error.square())


def gripper_base_drift(command: torch.Tensor, root_position: torch.Tensor, root_rotation: torch.Tensor) -> torch.Tensor:
  offset = (root_position[:, :2] - command[:, BASE_START][:, :2]).norm(dim=-1)
  _, _, yaw = euler_xyz_from_quat(root_rotation)
  heading_error = wrap_to_pi(yaw - command[:, START_HEADING]).abs()
  free_translation = 0.035 + 0.020 * command[:, EE_EXTENDED]
  planar_penalty = ((offset - free_translation).clamp_min(0.0) / 0.10).square()
  heading_penalty = ((heading_error - pi / 36).clamp_min(0.0) / (pi / 6)).square()
  return command[:, USE_GRIPPER] * (planar_penalty + heading_penalty)


def gripper_support_cost(
  command: torch.Tensor, feet_xy: torch.Tensor, feet_velocity: torch.Tensor, contact: torch.Tensor,
) -> torch.Tensor:
  """Prefer four planted feet and allow a brief adjustment early in a wide reach."""
  initial_xy = command[:, FOOT_START].reshape_as(feet_xy)
  drift = (feet_xy - initial_xy).norm(dim=-1)
  free_placement = 0.025 + 0.010 * command[:, EE_EXTENDED, None]
  excess_drift = ((drift - free_placement).clamp_min(0.0) / 0.05).square().mean(dim=1)
  _, fraction = gripper_segment(command)
  moving = (fraction < .35).to(command.dtype)
  wanted = 4.0 - .5 * command[:, EE_EXTENDED] * (1.0 - command[:, LOW_REACH]) * moving
  missing_support = (wanted - contact.sum(dim=1)).clamp_min(0.0).square()
  slip = slip_cost(feet_velocity, contact) / (0.10**2 * len(FOOT_GEOMS))
  planted = command[:, LOW_REACH] > 0
  worst_foot = ((drift.amax(dim=1) - .025).clamp_min(0.) / .05).square()
  return command[:, USE_GRIPPER] * (slip + 2.0 * excess_drift + missing_support + planted * worst_foot)


def evaluation_cases(distances_m: tuple[float, ...]) -> list[tuple[int, float, float]]:
  """Return direction, goal magnitude and speed cap for each evaluation case."""
  cases = [
    (direction, magnitude, LOCOMOTION_EVAL_SPEEDS[direction // 2][speed_level])
    for distance, angle in zip_longest(distances_m, EVAL_TURN_ANGLES_RAD)
    for speed_level in range(len(LOCOMOTION_EVAL_SPEEDS[0]))
    for direction, magnitude in enumerate((distance,) * 4 + (angle,) * 2)
    if magnitude is not None
  ]
  return [*cases, (0, 0.0, LOCOMOTION_EVAL_SPEEDS[0][0])]


def evaluation_case_count(distances_m: tuple[float, ...], suite: str) -> int:
  if suite == "robustness":
    return ROBUST_CASES
  if suite == "locomotion_twist":
    return len(TWIST_EVAL_CASES)
  locomotion = 0 if suite in ("gripper", "gripper_sequence") else len(evaluation_cases(distances_m))
  gripper = 0 if suite == "locomotion" else len(GRIPPER_EVAL_TARGETS)
  return locomotion + gripper


def locomotion_commands(
  ids: torch.Tensor, *, evaluation: bool, distances_m: tuple[float, ...] = EVAL_DISTANCES_M,
  curriculum: float = 0.0,
) -> torch.Tensor:
  row = torch.zeros((ids.numel(), GOAL_SIZE - 1), device=ids.device)
  if evaluation:
    cases = row.new_tensor(evaluation_cases(distances_m))
    direction, magnitude, speed = cases[ids % len(cases)].unbind(dim=1)
    direction = direction.long()
    row[:, TARGET] = (1 - 2 * (direction % 2)) * magnitude
    row[:, USE_POSE_GOAL] = 1.0
    row[:, DURATION] = GOAL_TIME_FACTOR * magnitude / speed + GOAL_TIME_MARGIN_S
    row[:, RAMP_DURATION] = 0.52
  else:
    translation = torch.randint(4, ids.shape, device=ids.device)
    turn = torch.randint(4, 6, ids.shape, device=ids.device)
    direction = torch.where(
      torch.rand(ids.shape, device=ids.device) < TURN_COMMAND_PROBABILITY, turn, translation,
    )
    low, high = row.new_tensor(LOCOMOTION_SPEED_RANGES)[direction // 2].unbind(dim=1)
    speed = low + torch.rand_like(low) * (high - low)
    speed *= torch.rand_like(speed) >= STAND_COMMAND_PROBABILITY
    start, end = TRAIN_DURATION_S
    duration = start + (end - start) * torch.rand_like(speed)
    long_duration = end + (LONG_TRAIN_DURATION_S - end) * torch.rand_like(speed)
    short_start, short_end = SHORT_TRAIN_DURATION_S
    short_duration = short_start + (short_end - short_start) * torch.rand_like(speed)
    draw = torch.rand_like(speed)
    duration = torch.where(draw < LONG_COMMAND_PROBABILITY, long_duration, duration)
    row[:, DURATION] = torch.where(draw > 1.0 - SHORT_COMMAND_PROBABILITY, short_duration, duration)
    row[:, RAMP_DURATION] = 0.50
    planar_axis = (direction // 2).clamp_max(1)
    correct = (direction < 4) & (torch.rand_like(speed) < PLANAR_CORRECTION_PROBABILITY)
    cross_axis = (1 - planar_axis)[:, None]
    correction = 0.20 * speed * (2.0 * torch.rand_like(speed) - 1.0) * correct
    row[:, VEL].scatter_(1, cross_axis, correction[:, None])
  sign = 1 - 2 * (direction % 2)
  signed_speed = sign * speed
  row[:, VEL].scatter_(1, (direction // 2)[:, None], signed_speed[:, None])
  if not evaluation and curriculum > 0.0:
    mixed = (speed > 0.0) & (torch.rand_like(speed) < .35 * curriculum)
    limits = row.new_tensor((.35, .28, .65))
    initial = (2.0 * torch.rand_like(row[:, VEL]) - 1.0) * limits
    follow = (2.0 * torch.rand_like(initial) - 1.0) * limits
    initial[:, 2] *= torch.rand_like(speed) < .75
    follow[:, 2] *= torch.rand_like(speed) < .75
    changing = mixed & (torch.rand_like(speed) < .60)
    row[:, VEL] = torch.where(mixed[:, None], initial, row[:, VEL])
    row[:, NEXT_VEL] = torch.where(changing[:, None], follow, 0.0)
    switch_time = 2.0 + 2.0 * torch.rand_like(speed)
    row[:, VEL_SWITCH_TIME] = torch.where(changing, switch_time, 0.0)
    row[:, DURATION] = torch.where(changing, row[:, DURATION].clamp_min(6.5), row[:, DURATION])
    endurance = (~mixed & (signed_speed != 0) & (direction < 4)
                 & (torch.rand_like(speed) < .055 * curriculum))
    row[:, DURATION] = torch.where(endurance, 25.0 + (MAX_TRAIN_DURATION_S - 25.0) * torch.rand_like(speed),
                                    row[:, DURATION])
  row[:, USE_VEL] = 1.0
  row[:, QUATERNION_SCALAR_COLUMNS] = 1.0
  return row


@dataclass(kw_only=True)
class CommandCfg(CommandTermCfg):
  evaluation: bool = False
  whole_body: bool = False
  load_finetune: bool = False
  eval_wrist_load_kg: float | None = None
  distances_m: tuple[float, ...] = EVAL_DISTANCES_M
  eval_suite: str = "all"

  def build(self, env: ManagerBasedRlEnv) -> "Go2Command":
    return Go2Command(self, env)


class Go2Command(CommandTerm):
  """Supply a velocity reference and track pose goals during evaluation."""

  def __init__(self, cfg: CommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot = env.scene["robot"]
    foot_ids = [self.robot.geom_names.index(name) for name in FOOT_GEOMS]
    self.foot_ids = torch.tensor(foot_ids, device=env.device)
    leg_joints = [(i, name) for i, name in enumerate(self.robot.joint_names)
                  if name not in (*ARM_JOINTS, *JAW_SLIDES)]
    self.leg_ids = torch.tensor([i for i, _ in leg_joints], device=env.device)
    self.arm_ids = torch.tensor([self.robot.joint_names.index(name) for name in ARM_JOINTS], device=env.device)
    self.ee_id = self.robot.body_names.index("end_effector")
    self.payload = env.scene.entities.get(PAYLOAD)
    self.carry_episode = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    self.wrist_load = torch.zeros(env.num_envs, device=env.device)
    self.payload_failed = torch.zeros_like(self.carry_episode)
    self.payload_missing_steps = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
    self.previous_tcp_velocity = torch.zeros((env.num_envs, 3), device=env.device)
    types = [name.split("_")[1] for _, name in leg_joints]
    self.standing_std = torch.tensor([STANDING_STD[kind] for kind in types], device=env.device)
    self.walking_std = torch.tensor([WALKING_STD[kind] for kind in types], device=env.device)
    model = env.sim.mj_model
    model_ids = [model.geom(f"robot/{name}").id for name in FOOT_GEOMS]
    self.foot_radii = torch.tensor(model.geom_size[model_ids, 0], device=env.device, dtype=torch.float32)
    feet_sensor = env.scene[FEET_CONTACT]
    self.foot_contact_order = [feet_sensor.primary_names.index(name) for name in FOOT_GEOMS]
    self._params = torch.zeros((env.num_envs, GOAL_SIZE - 1), device=env.device)
    self._pending = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    self._start_step = torch.zeros_like(env.episode_length_buf)
    self.training = training_curriculum(0., whole_body=cfg.whole_body, load_finetune=cfg.load_finetune)
    self.precision_levels = torch.zeros(2, 2, dtype=torch.long, device=env.device)
    if cfg.load_finetune:
      # Final position/rotation reward widths in the validated December 1 run.
      self.precision_levels[0].fill_(EE_PRECISION_POSITION_M.index(.055))
      self.precision_levels[1].fill_(EE_PRECISION_ROTATION_RAD.index(.14))
    self.precision_widths = self._params.new_tensor((EE_PRECISION_POSITION_M, EE_PRECISION_ROTATION_RAD))
    self.precision_gates = self._params.new_tensor((EE_PRECISION_POSITION_GATE_M, EE_PRECISION_ROTATION_GATE_RAD))
    self._evaluation = cfg.evaluation
    self.distances_m = cfg.distances_m
    self.eval_suite = cfg.eval_suite
    self._eval_locomotion_count = 0 if cfg.eval_suite in (
      "gripper", "gripper_sequence", "robustness",
    ) else len(evaluation_cases(cfg.distances_m))
    self._eval_case_count = evaluation_case_count(cfg.distances_m, cfg.eval_suite)
    targets = GRIPPER_EVAL_TARGETS if cfg.evaluation else GRIPPER_TARGET_SEEDS
    self._poses = torch.as_tensor(
      gripper_pose_bank(model, ARM_JOINTS, targets, evaluation=cfg.evaluation), device=env.device,
    )
    if cfg.whole_body:
      self._workspace_sampler = PlantedPoseSampler(model, ARM_JOINTS)
      self._workspace_rng = np.random.default_rng(2026 + (env.cfg.seed or 0))
      self.refresh_workspace()
    self._stance_targets, self._floor_targets = (
      torch.tensor([target.group == group for target in targets], device=env.device)
      for group in ("stance", "floor")
    )
    self._reach_ids = (~(self._stance_targets | self._floor_targets)).nonzero(as_tuple=True)[0]
    self._stance_ids = self._stance_targets.nonzero(as_tuple=True)[0]
    self._floor_ids = self._floor_targets.nonzero(as_tuple=True)[0]
    names = [target.name for target in targets]
    complements = {"left": "right", "right": "left"}
    opposite = []
    for index, name in enumerate(names):
      prefix, delimiter, side = name.rpartition("_")
      partner = prefix + delimiter + complements.get(side, side)
      opposite.append(names.index(partner) if partner in names else index)
    self._opposite = torch.tensor(opposite, device=env.device)
    self._previous_pose = self.robot.data.root_link_pose_w.clone()

  def gripper_pose(self) -> tuple[torch.Tensor, torch.Tensor]:
    pose = self.robot.data.body_link_pose_w[:, self.ee_id]
    return pose[:, :3] - self._env.scene.env_origins, pose[:, 3:]

  def reset_payload(self, ids: torch.Tensor, tcp: torch.Tensor, joints: torch.Tensor) -> None:
    if self.payload is None:
      return
    _, mass_index, _ = robust_case_indices(ids)
    carrying = mass_index > 0
    self.carry_episode[ids] = carrying
    self.payload_failed[ids] = False
    self.payload_missing_steps[ids] = 0
    # Place the cylinder between partially open fingers. From the first
    # physics step it is a free rigid body held only by contact and jaw PD.
    offset = torch.zeros_like(tcp[:, :3])
    offset[:, 2] = PAYLOAD_TCP_OFFSET_M
    tilt_low, tilt_high = PAYLOAD_TILT_RAD
    if self._evaluation:
      tilt = torch.full_like(offset[:, 0], .87)
    else:
      offset[:, 0] = .005 * (2 * torch.rand_like(offset[:, 0]) - 1.)
      offset[:, 2] += .012 * (2 * torch.rand_like(offset[:, 2]) - 1.)
      tilt = tilt_low + (tilt_high - tilt_low) * torch.rand_like(offset[:, 0])
    # TCP X follows the jaw closing axis. Rotate around it to seat the object
    # across the finger pads while preserving a 42 mm pinching width.
    relative = torch.zeros_like(tcp[:, 3:])
    relative[:, 0], relative[:, 1] = (tilt / 2.).cos(), (tilt / 2.).sin()
    orientation = quat_mul(tcp[:, 3:], relative)
    state = self.payload.data.default_root_state[ids].clone()
    state[:, :3] = torch.where(carrying[:, None], tcp[:, :3] + quat_apply(tcp[:, 3:], offset), state[:, :3])
    state[:, 3:7] = torch.where(carrying[:, None], orientation, state[:, 3:7])
    state[:, :3] += self._env.scene.env_origins[ids]
    self.payload.write_root_state_to_sim(state, env_ids=ids)
    jaw_indices = [self.robot.joint_names.index(name) for name in JAW_SLIDES]
    joints[:, jaw_indices] = .0183 * carrying[:, None]

  def payload_status(self) -> tuple[torch.Tensor, torch.Tensor]:
    assert self.payload is not None
    contacts = self._env.scene[JAW_CONTACT].data
    bilateral = ((contacts.found > 0) & (contacts.force.norm(dim=-1) >= .2)).all(dim=1)
    data = self.payload.data
    position = data.root_link_pos_w - self._env.scene.env_origins
    axis = torch.zeros_like(position)
    axis[:, 2] = 1.
    bottom = cylinder_bottom(position[:, 2], quat_apply(data.root_link_quat_w, axis)[:, 2])
    return bilateral, bottom

  def gripper_width(self) -> torch.Tensor:
    """Measure the increase in jaw separation from the nominal closed position, in metres."""
    action = self._env.action_manager.get_term("joints")
    return self.robot.data.joint_pos[:, action.jaw_ids].sum(dim=1)

  @torch.no_grad()
  def set_gripper_width(
    self, width_m: float | torch.Tensor, env_ids: torch.Tensor | None = None,
  ) -> None:
    """Command a jaw opening in metres. Zero denotes the nominal closed position."""
    action = self._env.action_manager.get_term("joints")
    ids = slice(None) if env_ids is None else torch.as_tensor(env_ids, device=self._env.device, dtype=torch.long)
    count = self._env.num_envs if env_ids is None else ids.numel()
    target = torch.as_tensor(width_m, device=self._env.device, dtype=action.jaw_target.dtype)
    if target.ndim == 0:
      target = target.expand(count)
    valid = torch.isfinite(target) & (target >= 0.0) & (target <= GRIPPER_TRAVEL_M)
    if target.shape != (count,) or not valid.all():
      raise ValueError(f"Expected one jaw opening in [0, {GRIPPER_TRAVEL_M}] m per environment")
    action.jaw_target[ids, 0] = 0.5 * target

  @property
  def command(self) -> torch.Tensor:
    length = (self._env.episode_length_buf - self._start_step)[:, None].to(self._params.dtype)
    command = torch.cat((self._params, length * self._env.step_dt), dim=-1)
    if self._evaluation:
      command = update_motion(command, self._previous_pose, self.robot.data.root_link_pose_w)
      return command
    return update_heading(command, self.robot.data.root_link_quat_w)

  def timed_out(self) -> torch.Tensor:
    elapsed = self._env.episode_length_buf - self._start_step
    settle = self._params[:, EE_SETTLE_TIME]
    settle = torch.where(settle > 0.0, settle, SETTLE_TIME_S)
    end_step = ((self._params[:, DURATION] + settle) / self._env.step_dt).ceil()
    return (self._params[:, EE_HOLD] == 0.0) & (elapsed >= end_step)

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    self._pending[env_ids] = True

  def _update_metrics(self) -> None:
    pass

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    del env_ids
    if self._evaluation:
      pose = self.robot.data.root_link_pose_w
      self._params.copy_(update_motion(self._params, self._previous_pose, pose))
      self._previous_pose.copy_(pose)
    ids = self._pending.nonzero(as_tuple=True)[0]
    if ids.numel():
      _, _, heading = euler_xyz_from_quat(self.robot.data.root_link_quat_w[ids])
      self._params[ids] = self._sample_goals(ids)
      self._start_step[ids] = self._env.episode_length_buf[ids]
      self._params[ids, START_HEADING] = heading
      self._params[ids, HEADING] = heading
      self._pending[ids] = False
    if self.payload is not None:
      self.previous_tcp_velocity.copy_(self.robot.data.body_link_vel_w[:, self.ee_id, :3])

  def _pose_command(self, ids: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    command = self._params.new_zeros((ids.numel(), GOAL_SIZE - 1))
    command[:, USE_GRIPPER] = 1.0
    start_pos, start_rot = self.gripper_pose()
    command[:, EE_START] = torch.cat((start_pos[ids], start_rot[ids]), dim=1)
    command[:, EE_END] = target
    command[:, DURATION] = gripper_duration(command[:, EE_START], target)
    near_floor = target[:, 2] <= WORKSPACE_FLOOR_Z_M
    command[:, EE_NEAR_GROUND] = near_floor
    command[:, LOW_REACH] = near_floor
    command[:, BASE_START] = self.robot.data.root_link_pos_w[ids] - self._env.scene.env_origins[ids]
    _, pitch, heading = euler_xyz_from_quat(self.robot.data.root_link_quat_w[ids])
    command[:, EE_START_PITCH] = wrap_to_pi(pitch)
    command[:, START_HEADING] = command[:, HEADING] = heading
    command[:, FOOT_START] = self.foot_anchor(ids)
    command[:, EE_BODY_TARGET] = torch.stack((command[:, BASE_START][:, 2], command[:, EE_START_PITCH]), dim=1)
    command[:, EE_EXTENDED] = ((target[:, :3] - start_pos[ids]).norm(dim=1) > .15).to(command.dtype)
    return command

  @torch.no_grad()
  def set_gripper_pose(
    self, pose: torch.Tensor | list[float], env_ids: torch.Tensor | None = None, *, hold: bool = True,
    settle_seconds: float = SETTLE_TIME_S,
  ) -> None:
    """Set an absolute task-frame pose (xyz metres, wxyz). A fresh command starts at the measured pose."""
    if not np.isfinite(settle_seconds) or settle_seconds <= 0.0:
      raise ValueError("Settling time must be finite and positive")
    if env_ids is None:
      env_ids = torch.arange(self._env.num_envs, device=self._params.device)
    else:
      env_ids = torch.as_tensor(env_ids, device=self._params.device, dtype=torch.long)
    target = torch.as_tensor(pose, device=self._params.device, dtype=self._params.dtype)
    if target.shape == (7,):
      target = target.expand(env_ids.numel(), -1)
    if target.shape != (env_ids.numel(), 7) or not torch.isfinite(target).all():
      raise ValueError("Expected a finite xyz + wxyz target pose per environment")
    norm = target[:, 3:].norm(dim=1, keepdim=True)
    if (norm < 1e-6).any() or not torch.isfinite(norm).all():
      raise ValueError("The target orientation must be a nonzero quaternion")
    target = torch.cat((target[:, :3], target[:, 3:] / norm), dim=1)
    command = self._pose_command(env_ids, target)
    if not torch.isfinite(command[:, DURATION]).all():
      raise ValueError("Target duration is outside the numeric range")
    command[:, EE_TRACK_ID] = -1.0
    command[:, EE_HOLD] = float(hold)
    command[:, EE_SETTLE_TIME] = settle_seconds
    self._params[env_ids] = command
    self._start_step[env_ids] = self._env.episode_length_buf[env_ids]
    self._pending[env_ids] = False
    self._previous_pose[env_ids] = self.robot.data.root_link_pose_w[env_ids]
    # A command can arrive between sim steps, when the observation manager is cached.
    self._env.observation_manager.compute()["goal"] = self.command

  def _sample_pose(self, track_ids: torch.Tensor) -> torch.Tensor:
    samples = self._poses[track_ids]
    if self._evaluation:
      return samples[:, 0]
    indices = torch.arange(track_ids.numel(), device=track_ids.device)
    variants = torch.randint(1, samples.shape[1], (2, track_ids.numel()), device=track_ids.device)
    a, b = samples[indices[None], variants].unbind()
    bias = (.35 + .65 * self.training.workspace) * torch.rand_like(a[:, 0])
    mix = torch.rand_like(a[:, 0])
    neighbor = torch.lerp(a, b, mix[:, None])
    neighbor[:, 3:7] = interpolate_rotation(a[:, 3:7], b[:, 3:7], mix)
    sample = torch.lerp(samples[:, 0], neighbor, bias[:, None])
    sample[:, 3:7] = interpolate_rotation(samples[:, 0, 3:7], neighbor[:, 3:7], bias)
    return sample

  def _sample_workspace(self, floor: torch.Tensor) -> torch.Tensor:
    draw = torch.rand(floor.shape, device=floor.device)
    indices = [
      pool[torch.searchsorted(cdf, draw * cdf[-1]).clamp_max(len(pool) - 1)]
      for pool, cdf in zip(self._workspace_indices, self._workspace_cdf, strict=True)
    ]
    return self._workspace_poses[torch.where(floor, indices[1], indices[0])]

  def refresh_workspace(self) -> None:
    """Refresh screened proposals for future resets. Active commands store their own poses."""
    poses = self._workspace_sampler.workspace(self._workspace_rng, WORKSPACE_TRAIN_SIZE, evaluation=False)
    device = self._params.device
    self._workspace_poses = torch.as_tensor(poses, device=device)
    floor = poses[:, 2] <= WORKSPACE_FLOOR_Z_M
    weights = workspace_sampling_weights(poses, self._workspace_sampler.orientation_degrees(poses))
    self._workspace_indices = [torch.as_tensor(np.flatnonzero(mask), device=device) for mask in (~floor, floor)]
    self._workspace_cdf = [torch.as_tensor(np.cumsum(weights[mask]), device=device) for mask in (~floor, floor)]

  def _task_pose(self, ids: torch.Tensor, sample: torch.Tensor) -> torch.Tensor:
    root = self.robot.data.root_link_pose_w[ids]
    pos = quat_apply_yaw(root[:, 3:], sample[:, :3])
    pos[:, :2] += root[:, :2] - self._env.scene.env_origins[ids, :2]
    return torch.cat((pos, quat_mul(yaw_quat(root[:, 3:]), sample[:, 3:7])), dim=1)

  def _add_followup(
    self, ids: torch.Tensor, gripper: torch.Tensor, tracks: torch.Tensor, use_workspace: torch.Tensor,
  ) -> None:
    if self._evaluation:
      sequence = torch.ones_like(tracks, dtype=torch.bool)
      change_side = (tracks % 2 == 1) & (self._opposite[tracks] != tracks)
      return_home = ~change_side
      next_tracks = self._opposite[tracks]
    else:
      draw = torch.rand_like(gripper[:, DURATION])
      sequence = draw < .65 * self.training.workspace
      transition = torch.rand_like(draw)
      return_home = transition < .45
      next_tracks = torch.where(transition < .80, self._opposite[tracks], tracks)
    sample = self._sample_pose(next_tracks)
    if not self._evaluation:
      sample = torch.where(use_workspace[:, None], self._sample_workspace(self._floor_targets[tracks]), sample)
    target = self._task_pose(ids, sample)
    first = gripper[:, EE_END]
    separation = (target[:, :3] - first[:, :3]).norm(dim=1)
    alignment = (target[:, 3:] * first[:, 3:]).sum(dim=1).abs()
    return_home |= use_workspace & ((separation > .35) | (alignment < .60))
    target = torch.where(return_home[:, None], gripper[:, EE_START], target)
    base_start = torch.stack((gripper[:, BASE_START][:, 2], gripper[:, EE_START_PITCH]), dim=1)
    next_body = torch.where(return_home[:, None], base_start, sample[:, 7:])
    gripper[:, EE_FIRST_DURATION] = torch.where(sequence, gripper[:, DURATION], 0.0)
    gripper[:, EE_NEXT] = target
    gripper[:, EE_NEXT_BODY] = next_body
    gripper[:, EE_NEXT_GROUND] = (self._floor_targets[next_tracks] & ~return_home).to(gripper.dtype)
    gripper[:, DURATION] += sequence * (EE_SEQUENCE_DWELL_S + gripper_duration(gripper[:, EE_END], target))

  def _sample_goals(self, ids: torch.Tensor) -> torch.Tensor:
    if self.eval_suite == "robustness":
      command = self._params.new_zeros((ids.numel(), GOAL_SIZE - 1))
      twist, _, _ = robust_case_indices(ids)
      command[:, VEL] = command.new_tensor([velocity for _, velocity in ROBUST_TWISTS])[twist]
      command[:, DURATION] = ROBUST_DURATION_S
      command[:, RAMP_DURATION] = .55
      command[:, USE_VEL] = 1.
      # Physical regression still supports checkpoints trained with the old flag.
      action = self._env.action_manager.get_term("joints")
      command[:, USE_CARRY] = self.carry_episode[ids] & action.carry_control_enabled
      command[:, BASE_START] = self.robot.data.root_link_pos_w[ids] - self._env.scene.env_origins[ids]
      command[:, FOOT_START] = self.foot_anchor(ids)
      return command
    if self._evaluation and self.eval_suite == "locomotion_twist":
      command = self._params.new_zeros((ids.numel(), GOAL_SIZE - 1))
      cases = command.new_tensor([twist for _, twist in TWIST_EVAL_CASES])
      command[:, VEL] = cases[ids % len(cases)]
      command[:, NEXT_VEL] = -command[:, VEL]
      command[:, VEL_SWITCH_TIME] = 2.8
      command[:, DURATION] = 6.5
      command[:, RAMP_DURATION] = .50
      command[:, USE_VEL] = 1.0
      return command
    cases = ids % self._eval_case_count if self._evaluation else ids
    locomotion = locomotion_commands(cases, evaluation=self._evaluation, distances_m=self.distances_m,
                                     curriculum=self.training.locomotion)
    locomotion[:, BASE_START] = self.robot.data.root_link_pos_w[ids] - self._env.scene.env_origins[ids]
    locomotion[:, FOOT_START] = self.foot_anchor(ids)
    if not self._evaluation and self.training.gripper_fraction == 0.:
      return locomotion
    workspace = self.training.workspace
    if self._evaluation:
      use_gripper = cases >= self._eval_locomotion_count
      track_ids = (cases - self._eval_locomotion_count) % len(self._poses)
    else:
      use_gripper = torch.rand(ids.shape, device=ids.device) < self.training.gripper_fraction
      ordinary = self._reach_ids[torch.randint(len(self._reach_ids), ids.shape, device=ids.device)]
      stance = self._stance_ids[torch.randint(len(self._stance_ids), ids.shape, device=ids.device)]
      floor = self._floor_ids[torch.randint(len(self._floor_ids), ids.shape, device=ids.device)]
      draw = torch.rand(ids.shape, device=ids.device)
      track_ids = torch.where(draw < .72 - .47 * workspace, stance, ordinary)
      track_ids = torch.where(draw > 1.0 - .35 * workspace, floor, track_ids)
    sample = self._sample_pose(track_ids)
    floor = self._floor_targets[track_ids]
    use_workspace = torch.zeros_like(use_gripper)
    if not self._evaluation and workspace > 0.0:
      use_workspace = (~self._stance_targets[track_ids]) & (torch.rand_like(sample[:, 0]) < .75 * workspace)
      sample = torch.where(use_workspace[:, None], self._sample_workspace(floor), sample)
    gripper = self._pose_command(ids, self._task_pose(ids, sample))
    gripper[:, LOW_REACH] = (self._stance_targets[track_ids] | floor).to(gripper.dtype)
    gripper[:, EE_NEAR_GROUND] = floor.to(gripper.dtype)
    gripper[:, EE_TRACK_ID] = track_ids.to(gripper.dtype)
    gripper[:, EE_BODY_TARGET] = sample[:, 7:]
    gripper[:, EE_POSTURE] = 1.0
    width = self.precision_widths.gather(1, self.precision_levels.T).T
    gripper[:, EE_HOLD_WIDTH] = width.flatten()
    if not self._evaluation:
      gripper[:, DURATION] *= .95 + .13 * torch.rand_like(gripper[:, DURATION])
    if (not self._evaluation and workspace > 0.0) or self.eval_suite == "gripper_sequence":
      self._add_followup(ids, gripper, track_ids, use_workspace)
    return torch.where(use_gripper[:, None], gripper, locomotion)

  def foot_anchor(self, ids: torch.Tensor) -> torch.Tensor:
    pos = self.robot.data.geom_pos_w[ids][:, self.foot_ids, :2]
    return (pos - self._env.scene.env_origins[ids, None, :2]).flatten(1)


def reset_from_bank(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor, bank: dict[str, list],
) -> None:
  robot = env.scene["robot"]
  count = env_ids.numel()
  chosen = torch.randint(len(bank["heights"]), (count,), device=env.device)
  indices = [bank["names"].index(name) for name in robot.joint_names]
  all_joints = torch.tensor(bank["joints"], device=env.device)
  heights = torch.tensor(bank["heights"], device=env.device)
  joint_pos = all_joints[chosen][:, indices]
  root = torch.zeros((count, 13), device=env.device)
  root[:, :3] = env.scene.env_origins[env_ids]
  root[:, 2] += heights[chosen]
  root[:, 3] = 1.0
  term = env.command_manager.get_term(TASK)
  if term.payload is not None:
    tcp = root.new_tensor(bank["tcp"])[chosen]
    term.reset_payload(env_ids, tcp, joint_pos)
  robot.write_root_state_to_sim(root, env_ids=env_ids)
  robot.write_joint_state_to_sim(joint_pos, torch.zeros_like(joint_pos), env_ids=env_ids)


def command_obs(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.command_manager.get_command(TASK)


def policy_joint_state(env: ManagerBasedRlEnv, field: str) -> torch.Tensor:
  action = env.action_manager.get_term("joints")
  return getattr(env.scene["robot"].data, field)[:, action.target_ids]


def locomotion_tracking_reward(env: ManagerBasedRlEnv, component: int) -> torch.Tensor:
  data = env.scene["robot"].data
  return locomotion_tracking_scores(
    command_obs(env), data.root_link_lin_vel_b, data.root_link_ang_vel_b,
  )[component]


def upright(env: ManagerBasedRlEnv) -> torch.Tensor:
  return -env.scene["robot"].data.projected_gravity_b[:, 2]


def turn_drift_reward(env: ManagerBasedRlEnv) -> torch.Tensor:
  return turn_drift_cost(command_obs(env), upstream_observations.root_pos(env))


def body_orientation_reward(env: ManagerBasedRlEnv) -> torch.Tensor:
  return (1.0 - command_obs(env)[:, USE_GRIPPER]) * orientation_cost(env.scene["robot"].data.projected_gravity_b)


def posture_reward(env: ManagerBasedRlEnv) -> torch.Tensor:
  term = env.command_manager.get_term(TASK)
  data = term.robot.data
  walking, _ = gait_phase(term.command)
  return (1.0 - term.command[:, USE_GRIPPER]) * posture_score(
    walking, data.joint_pos[:, term.leg_ids], data.default_joint_pos[:, term.leg_ids],
    term.standing_std, term.walking_std,
  )


def joint_limits_reward(env: ManagerBasedRlEnv) -> torch.Tensor:
  term = env.command_manager.get_term(TASK)
  data = term.robot.data
  return joint_limit_cost(
    data.joint_pos[:, term.leg_ids], data.soft_joint_pos_limits[:, term.leg_ids],
  ) + ((term.command[:, USE_GRIPPER] > 0) | (term.command[:, USE_CARRY] > 0)) * joint_limit_cost(
    data.joint_pos[:, term.arm_ids], data.soft_joint_pos_limits[:, term.arm_ids],
  )


def foot_state(env: ManagerBasedRlEnv) -> tuple[torch.Tensor, torch.Tensor]:
  command = env.command_manager.get_term(TASK)
  data = command.robot.data
  height = data.geom_pos_w[:, command.foot_ids, 2] - env.scene.env_origins[:, 2:3]
  return height - command.foot_radii, data.geom_lin_vel_w[:, command.foot_ids]


def swing_clearance_reward(env: ManagerBasedRlEnv) -> torch.Tensor:
  walking, phase = gait_phase(command_obs(env))
  height, _ = foot_state(env)
  return walking * swing_clearance_cost(phase, height)


def foot_slip_reward(env: ManagerBasedRlEnv) -> torch.Tensor:
  height, velocity = foot_state(env)
  return locomotion_slip_cost(command_obs(env), velocity, contact_probability(height))


def loaded_feet(env: ManagerBasedRlEnv) -> torch.Tensor:
  term = env.command_manager.get_term(TASK)
  contacts = env.scene[FEET_CONTACT].data
  order = term.foot_contact_order
  return ((contacts.found[:, order] > 0) & (contacts.force[:, order, 2].abs() >= 5.)).float()


def stand_stability_reward(env: ManagerBasedRlEnv) -> torch.Tensor:
  term = env.command_manager.get_term(TASK)
  xy = term.robot.data.geom_pos_w[:, term.foot_ids, :2] - env.scene.env_origins[:, None, :2]
  return stand_stability_cost(term.command, xy, loaded_feet(env))


def carry_stability_reward(env: ManagerBasedRlEnv) -> torch.Tensor:
  term = env.command_manager.get_term(TASK)
  command = term.command
  p, _ = term.gripper_pose()
  velocity = term.robot.data.body_link_vel_w[:, term.ee_id]
  smoothness = carry_stability_cost(p, velocity, term.previous_tcp_velocity, env.step_dt)
  active = (command[:, USE_CARRY] > 0.) & (command[:, ELAPSED] > CARRY_SEATING_S)
  return active * smoothness


def payload_lost(env: ManagerBasedRlEnv) -> torch.Tensor:
  term = env.command_manager.get_term(TASK)
  bilateral, bottom = term.payload_status()
  armed = term.carry_episode & (term.command[:, ELAPSED] > CARRY_SEATING_S)
  missing = armed & (~bilateral | (bottom < PAYLOAD_MIN_CLEARANCE_M))
  term.payload_missing_steps.copy_(torch.where(missing, term.payload_missing_steps + 1, 0))
  term.payload_failed.copy_(term.payload_missing_steps >= round(.16 / env.step_dt))
  return term.payload_failed


@requires_model_fields("body_mass", "body_inertia")
def set_robust_payload_mass(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None) -> None:
  ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
  _, mass_index, _ = robust_case_indices(ids)
  model = env.sim.model
  nominal = env.sim.get_default_field("body_mass")
  mass = nominal.new_tensor(ROBUST_MASS_KG)[mass_index].clamp_min(PAYLOAD_MASS_KG)
  body = int(env.scene[PAYLOAD].indexing.body_ids[0])
  model.body_mass[ids, body] = mass
  model.body_inertia[ids, body] = env.sim.get_default_field("body_inertia")[body] * (mass / nominal[body])[:, None]


@requires_model_fields("body_mass", "body_inertia")
def reset_wrist_load(env: ManagerBasedRlEnv, env_ids: torch.Tensor) -> None:
  """Apply the episode's extra mass to the last actuated arm link."""
  term = env.command_manager.get_term(TASK)
  if term.cfg.eval_wrist_load_kg is not None:
    load = torch.full_like(term.wrist_load[env_ids], term.cfg.eval_wrist_load_kg)
  else:
    draw = torch.rand_like(term.wrist_load[env_ids])
    loaded = draw < term.training.wrist_load_fraction
    lower = term.training.wrist_load_min_kg
    load = (lower + torch.rand_like(draw) * (term.training.wrist_load_kg - lower)) * loaded
  term.wrist_load[env_ids] = load
  body = term.robot.indexing.body_ids[term.robot.body_names.index("link6")]
  mass = env.sim.get_default_field("body_mass")[body]
  inertia = env.sim.get_default_field("body_inertia")[body]
  env.sim.model.body_mass[env_ids, body] = mass + load
  env.sim.model.body_inertia[env_ids, body] = inertia * (1. + load[:, None] / mass)


def gait_contact_reward(env: ManagerBasedRlEnv) -> torch.Tensor:
  walking, phase = gait_phase(command_obs(env))
  height, _ = foot_state(env)
  return walking * gait_contact_cost(phase, contact_probability(height))


def gripper_support_reward(env: ManagerBasedRlEnv) -> torch.Tensor:
  term = env.command_manager.get_term(TASK)
  data = term.robot.data
  feet_xy = data.geom_pos_w[:, term.foot_ids, :2] - env.scene.env_origins[:, None, :2]
  velocity = data.geom_lin_vel_w[:, term.foot_ids]
  command = term.command
  contacts = env.scene[FEET_CONTACT].data.found[:, term.foot_contact_order] > 0
  return gripper_support_cost(command, feet_xy, velocity, contacts)


def gripper_tracking_reward(env: ManagerBasedRlEnv) -> torch.Tensor:
  term = env.command_manager.get_term(TASK)
  return gripper_tracking(term.command, *term.gripper_pose())


def gripper_posture_reward(env: ManagerBasedRlEnv) -> torch.Tensor:
  gravity = env.scene["robot"].data.projected_gravity_b
  return gripper_posture_cost(command_obs(env), upstream_observations.root_pos(env)[:, 2], gravity)


def gripper_drift_reward(env: ManagerBasedRlEnv) -> torch.Tensor:
  return gripper_base_drift(command_obs(env), upstream_observations.root_pos(env), upstream_observations.root_ori(env))


def action_rate_reward(env: ManagerBasedRlEnv) -> torch.Tensor:
  action = env.action_manager.get_term("joints")
  # With a one-step delay the applied action is also the previous command.
  return action_rate_cost(action.raw_action, action.applied_action)


def fallen(env: ManagerBasedRlEnv) -> torch.Tensor:
  gripper = command_obs(env)[:, USE_GRIPPER] > 0
  return failure_margin(upstream_observations.root_pos(env)[:, 2], upright(env), gripper) > 0


def gripper_ground_hit(env: ManagerBasedRlEnv) -> torch.Tensor:
  contact = env.scene[NONFOOT_CONTACT].data.force_history
  hit = (contact.norm(dim=-1) > 10.0).any(dim=(1, 2))
  command = command_obs(env)
  return hit & ((command[:, USE_GRIPPER] > 0) | (command[:, USE_CARRY] > 0))


def command_time_out(env: ManagerBasedRlEnv) -> torch.Tensor:
  # Use the individual goal's budget in batched rollouts.
  term = env.command_manager.get_term(TASK)
  return term.timed_out()


def make_env_cfg(
  urdf: Path, evaluation: bool = False, distances_m: tuple[float, ...] = EVAL_DISTANCES_M,
  eval_suite: str = "all", visual: bool = False, *, whole_body: bool = False,
  load_finetune: bool = False,
  eval_wrist_load_kg: float | None = None,
) -> ManagerBasedRlEnvCfg:
  robot, bank = make_robot(urdf, evaluation, visual=visual)
  robust_eval = evaluation and eval_suite == "robustness"
  rewards = {
    "track_planar_velocity": RewardTermCfg(
      func=locomotion_tracking_reward, weight=1.0, params={"component": 0},
    ),
    "track_yaw_rate": RewardTermCfg(
      func=locomotion_tracking_reward, weight=1.0, params={"component": 1},
    ),
    "body_orientation": RewardTermCfg(func=body_orientation_reward, weight=-1.0),
    "turn_drift": RewardTermCfg(func=turn_drift_reward, weight=-.20),
    "joint_posture": RewardTermCfg(func=posture_reward, weight=1.0),
    "joint_pos_limits": RewardTermCfg(func=joint_limits_reward, weight=-10.0),
    "swing_clearance": RewardTermCfg(func=swing_clearance_reward, weight=-30.0),
    "gait_contact": RewardTermCfg(func=gait_contact_reward, weight=-0.5),
    "foot_slip": RewardTermCfg(func=foot_slip_reward, weight=-0.25),
    "stand_stability": RewardTermCfg(func=stand_stability_reward, weight=-0.55),
    "action_rate": RewardTermCfg(func=action_rate_reward, weight=-0.05),
    "track_gripper": RewardTermCfg(func=gripper_tracking_reward, weight=4.0),
    "gripper_base_drift": RewardTermCfg(func=gripper_drift_reward, weight=-0.5),
    "gripper_support": RewardTermCfg(func=gripper_support_reward, weight=-0.90),
    "gripper_posture": RewardTermCfg(func=gripper_posture_reward, weight=-0.75),
  }
  ground = ContactMatch(mode="body", pattern="terrain")
  sensors = (
    ContactSensorCfg(
      name=NONFOOT_CONTACT,
      primary=ContactMatch(mode="geom", entity="robot", pattern=r".*_collision(?:_\d+)?", exclude=FOOT_GEOMS),
      secondary=ground, fields=("found", "force"), reduce="maxforce", history_length=CONTROL_DECIMATION,
    ),
    ContactSensorCfg(
      name=FEET_CONTACT, primary=ContactMatch(mode="geom", entity="robot", pattern=FOOT_GEOMS),
      secondary=ground, fields=("found", "force"), reduce="netforce",
    ),
  )
  entities = {"robot": robot}
  events = {
    "reset_from_bank": EventTermCfg(mode="reset", func=reset_from_bank, params={"bank": bank}),
    "foot_friction": EventTermCfg(
      mode="startup", func=dr.geom_friction, params={
        "asset_cfg": SceneEntityCfg("robot", geom_names=FOOT_GEOMS),
        "ranges": (0.95, 1.05),
        "shared_random": True,
      },
    ),
  }
  terminations = {
    "fall": TerminationTermCfg(func=fallen),
    "gripper_ground_hit": TerminationTermCfg(func=gripper_ground_hit),
    "time_out": TerminationTermCfg(func=command_time_out, time_out=True),
  }
  if robust_eval:
    entities[PAYLOAD] = payload_entity()
    sensors += (ContactSensorCfg(
      name=JAW_CONTACT, primary=ContactMatch(mode="geom", entity="robot",
                                            pattern=("link6_collision_2", "link6_collision_3")),
      secondary=ContactMatch(mode="geom", entity=PAYLOAD, pattern="object_collision"),
      fields=("found", "force"), reduce="netforce",
    ),)
    rewards["carry_stability"] = RewardTermCfg(func=carry_stability_reward, weight=-.45)
    terminations["payload_lost"] = TerminationTermCfg(func=payload_lost)
    events["payload_mass"] = EventTermCfg(mode="startup", func=set_robust_payload_mass)
  elif whole_body or eval_wrist_load_kg is not None:
    events["wrist_load"] = EventTermCfg(mode="reset", func=reset_wrist_load)
  obs = upstream_observations
  full_state = ObservationGroupCfg(terms={
    "root_pos": ObservationTermCfg(func=obs.root_pos),
    "root_ori": ObservationTermCfg(func=obs.root_ori),
    "joint_pos": ObservationTermCfg(func=policy_joint_state, params={"field": "joint_pos"}),
    "root_lin_vel": ObservationTermCfg(func=obs.root_lin_vel),
    "root_ang_vel": ObservationTermCfg(func=obs.root_ang_vel),
    "joint_vel": ObservationTermCfg(func=policy_joint_state, params={"field": "joint_vel"}),
  }, concatenate_terms=True)
  duration = MAX_TRAIN_DURATION_S
  if evaluation:
    duration = 2 * EE_MAX_DURATION_S + EE_SEQUENCE_DWELL_S if eval_suite == "gripper_sequence" else EE_MAX_DURATION_S
    if robust_eval:
      duration = ROBUST_DURATION_S
    elif eval_suite not in ("gripper", "gripper_sequence", "locomotion_twist"):
      locomotion = max(magnitude / speed for _, magnitude, speed in evaluation_cases(distances_m))
      duration = max(duration, GOAL_TIME_FACTOR * locomotion + GOAL_TIME_MARGIN_S)
  # Match the contact settings of the validated December 1 pick policy.
  physics_cfg = MujocoCfg(timestep=.005, cone="pyramidal", impratio=1.)
  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      entities=entities, terrain=TerrainEntityCfg(terrain_type="plane"),
      env_spacing=2.0, sensors=sensors,
    ),
    sim=SimulationCfg(mujoco=physics_cfg),
    decimation=CONTROL_DECIMATION,
    episode_length_s=duration + SETTLE_TIME_S + 0.02,
    actions={"joints": Go2PositionActionCfg(
      entity_name="robot", actuator_names=tuple(UMI_JOINT_OFFSETS), scale={".*": 0.25}, use_default_offset=True,
    )},
    observations={
      "full_state": full_state,
      "goal": ObservationGroupCfg(
        terms={"command": ObservationTermCfg(func=command_obs)}, concatenate_terms=True,
      ),
    },
    commands={TASK: CommandCfg(
      resampling_time_range=(1e6, 1e6), evaluation=evaluation, distances_m=distances_m,
      eval_suite=eval_suite, whole_body=whole_body, load_finetune=load_finetune,
      eval_wrist_load_kg=eval_wrist_load_kg,
    )},
    events=events,
    rewards=rewards,
    terminations=terminations,
  )
