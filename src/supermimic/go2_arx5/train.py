"""Train and evaluate one policy for Go2+ARX5 locomotion and gripper tracking."""

import argparse
import json
import sys
from math import ceil, degrees, isfinite, radians
from pathlib import Path

import numpy as np
import torch
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.utils.lab_api.math import (
  euler_xyz_from_quat,
  quat_apply_yaw,
  quat_conjugate,
  wrap_to_pi,
)

from supermimic.go2_arx5.asset import FOOT_GEOMS, GRIPPER_TRAVEL_M
from supermimic.go2_arx5.carry import (
  PAYLOAD_MIN_CLEARANCE_M,
  ROBUST_DURATION_S,
  ROBUST_MASS_KG,
  ROBUST_PUSH_DELTA_M_S,
  ROBUST_PUSH_SIGNS,
  ROBUST_PUSH_TIME_S,
  ROBUST_TWISTS,
  WRIST_LOAD_MAX_KG,
  robust_case_indices,
)
from supermimic.go2_arx5.reach import (
  GRIPPER_EVAL_TARGETS,
  WORKSPACE_FLOOR_Z_M,
  WORKSPACE_TRAIN_BOUNDS,
  WORKSPACE_TRAIN_RPY_DEG,
  PlantedPoseSampler,
)
from supermimic.go2_arx5.robot import ARM_JOINTS
from supermimic.go2_arx5.runner import Go2Runner
from supermimic.go2_arx5.task import (
  DIRECTIONS,
  DURATION,
  EE_BODY_TARGET,
  EE_END,
  EE_EXTENDED,
  EE_FIRST_DURATION,
  EE_NEAR_GROUND,
  EE_NEXT,
  EE_NEXT_BODY,
  EE_POSTURE,
  EE_START,
  EE_TRACK_ID,
  ELAPSED,
  EVAL_DISTANCES_M,
  FEET_CONTACT,
  GOAL_OBS_SIZE,
  LOCOMOTION_EVAL_SPEEDS,
  LOW_REACH,
  NONFOOT_CONTACT,
  SETTLE_TIME_S,
  START_HEADING,
  TARGET,
  TASK,
  TWIST_EVAL_CASES,
  USE_GRIPPER,
  VEL,
  VEL_SWITCH_TIME,
  actor_supports_carry,
  evaluation_case_count,
  gait_phase,
  gripper_reference,
  gripper_segment,
  loaded_feet,
  make_env_cfg,
  target_velocity,
)
from supermimic.representations import NUM_GOAL_FRAMES
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg
from supermimic.scripts.train_utils import create_env, setup_device
from supermimic.utils.gencoord_helpers import rep_state_offsets

TURN_DRIFT_LIMIT_M = 0.10
DISTANCE_TOLERANCE_M = 0.10
TRANSLATION_HEADING_TOLERANCE_RAD = radians(5.0)
TURN_TOLERANCE_RAD = radians(10.0)
STOP_LINEAR_LIMIT_M_S = 0.08
STOP_YAW_LIMIT_RAD_S = 0.10
EE_FINAL_ERROR_M = 0.05
EE_FINAL_ANGLE_RAD = radians(20.0)
EE_MEAN_ERROR_M = 0.08
EE_PEAK_FOOT_DRIFT_M = 0.08
EE_PEAK_BASE_DRIFT_M = 0.07
EE_MAX_SUPPORT_SLIDE_M = 0.04
EE_BASE_HEADING_LIMIT_RAD = radians(10.0)
EE_BODY_HEIGHT_TOLERANCE_M = 0.02
EE_BODY_PITCH_TOLERANCE_RAD = radians(3.0)
EE_MIN_SUPPORT_FORCE_N = 5.0
EE_STOP_SPEED_M_S = 0.10
EE_MIN_TRAVEL_FRACTION = 0.70
EE_PRECISE_POSITION_M = .01
EE_PRECISE_ANGLE_RAD = radians(5.0)
GRIPPER_WIDTH_TOLERANCE_M = .002
FROM_SCRATCH_STEPS = 40001
WARM_START_STEPS = 400001
WBC_FINETUNE_STEPS = 20001
WBC_FINETUNE_LR = 1e-5
WORKSPACE_HOLD_S = 2.0


def gripper_travel_fraction(start: torch.Tensor, target: torch.Tensor, actual: torch.Tensor) -> torch.Tensor:
  direction = target - start
  return ((actual - start) * direction).sum(dim=-1) / direction.square().sum(dim=-1).clamp_min(1e-8)


@torch.no_grad()
def initialize_from_locomotion(runner: Go2Runner, checkpoint: Path) -> None:
  """Warm start the shared actor from a fixed-arm checkpoint."""
  actor = runner.policy_learner.actor
  actor.load_state_dict(torch.load(checkpoint, map_location=runner.device, weights_only=True))
  normalizer = actor.goal_normalizers[TASK]
  arm_mask = runner.action_term.arm_mask
  num_actions = arm_mask.numel()
  arm_columns = arm_mask.nonzero(as_tuple=True)[0].tolist()
  # The fixed-arm actor saw zeros in the newly active inputs and arm actions.
  indices = [1, *(2 + frame * 12 + i for frame in range(NUM_GOAL_FRAMES) for i in range(3, 12))]
  action_start = GOAL_OBS_SIZE - 2
  indices += [action_start + i + stride for stride in (0, num_actions) for i in arm_columns]
  normalizer._mean[:, indices] = 0.0
  normalizer._var[:, indices] = 1.0
  normalizer._std[:, indices] = 1.0
  normalizer._var[:, 0] = 1.0
  normalizer._std[:, 0] = 1.0
  # Start the gripper episodes at the learned stance, then let these input weights learn.
  actor.encoders[TASK][0].weight[:, [0, *indices]] = 0.0
  # Broaden proprioceptive scales for the arm, which was held near one pose.
  joint_pos, joint_vel = rep_state_offsets(num_actions)
  for start, minimum in ((joint_pos, 0.15), (joint_vel, 0.5)):
    columns = [start + i for i in arm_columns]
    normalizer = actor.obs_normalizer
    normalizer._std[:, columns] = normalizer._std[:, columns].clamp_min(minimum)
    normalizer._var[:, columns] = normalizer._std[:, columns].square()
  actor.decoder[-1].weight[arm_mask] = 0.0
  actor.decoder[-1].bias[arm_mask] = 0.0


@torch.no_grad()
def remove_legacy_carry_input(actor) -> None:
  """Preserve the output for a zero carry command when initializing from an older actor."""
  normalizer = actor.goal_normalizers[TASK]
  encoder = actor.encoders[TASK][0]
  normalized_zero = normalizer(torch.zeros_like(normalizer._mean))[0, -2]
  encoder.bias.add_(encoder.weight[:, -2] * normalized_zero)
  encoder.weight[:, -2].zero_()
  normalizer._mean[:, -2] = 0.
  normalizer._var[:, -2] = normalizer._std[:, -2] = 1.


@torch.inference_mode()
def check_physics(env: RslRlVecEnvWrapper) -> dict:
  """Smoke-test the floating asset and reset bank before training any weights."""
  env.reset()
  zeros = torch.zeros((env.num_envs, env.num_actions), device=env.device)
  physics = env.unwrapped
  task = physics.command_manager.get_term(TASK)
  position, orientation = task.gripper_pose()
  task.set_gripper_pose(torch.cat((position, orientation), dim=1))
  jaw_steps = ceil(2.0 / physics.step_dt)
  task.set_gripper_width(GRIPPER_TRAVEL_M)
  for _ in range(jaw_steps):
    env.step(zeros)
  opened = task.gripper_width().clone()
  task.set_gripper_width(0.0)
  for _ in range(jaw_steps):
    env.step(zeros)
  closed = task.gripper_width().clone()
  jaw_passed = ((opened - GRIPPER_TRAVEL_M).abs() <= GRIPPER_WIDTH_TOLERANCE_M)
  jaw_passed &= closed.abs() <= GRIPPER_WIDTH_TOLERANCE_M
  env.reset()
  live = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
  for _ in range(env.max_episode_length):
    obs, _, dones, extras = env.step(zeros)
    if not torch.isfinite(obs["full_state"]).all():
      raise RuntimeError("Non-finite robot state during physics check")
    live &= ~(dones.bool() & ~extras["time_outs"])
  return {
    "environments": env.num_envs,
    "control_seconds": env.max_episode_length * env.unwrapped.step_dt,
    "survived": int(live.sum().item()),
    "action_dim": env.num_actions,
    "gripper_open_width_m": opened.tolist(),
    "gripper_closed_width_m": closed.tolist(),
    "gripper_open_close_passed": int(jaw_passed.sum().item()),
  }


@torch.inference_mode()
def evaluate(
  runner: Go2Runner, checkpoint: Path | None, target_pose: list[float] | None = None,
  *, workspace_poses: torch.Tensor | None = None, gripper_width_m: float | None = None,
) -> dict:
  """Measure final distance, turn angle and settling for each tested command."""
  actor = runner.policy_learner.actor
  if checkpoint is not None:
    actor.load_state_dict(torch.load(checkpoint, map_location=runner.device, weights_only=True))
  actor.eval()
  runner.action_term.carry_control_enabled = actor_supports_carry(actor)
  env = runner.env
  physics = env.unwrapped
  task = physics.command_manager.get_term(TASK)
  robot = task.robot.data
  feet_sensor = physics.scene[FEET_CONTACT]
  nonfoot_sensor = physics.scene[NONFOOT_CONTACT]
  contact_order = [feet_sensor.primary_names.index(name) for name in FOOT_GEOMS]
  side = robot.root_link_pos_w.new_tensor((1.0, -1.0, 1.0, -1.0))
  obs, _ = env.reset()
  settle_time = SETTLE_TIME_S
  if workspace_poses is not None:
    ids = torch.arange(env.num_envs, device=runner.device)
    targets = task._task_pose(ids, workspace_poses[ids % len(workspace_poses)])
    settle_time = WORKSPACE_HOLD_S
    task.set_gripper_pose(targets, hold=False, settle_seconds=settle_time)
    obs = env.get_observations()
  elif target_pose is not None:
    task.set_gripper_pose(target_pose, hold=False)
    obs = env.get_observations()
  if gripper_width_m is not None:
    task.set_gripper_width(gripper_width_m)
  command = obs["goal"]
  gripper = command[:, USE_GRIPPER] > 0
  low_reach = command[:, LOW_REACH] > 0
  floor_reach = command[:, EE_NEAR_GROUND] > 0
  extended = command[:, EE_EXTENDED]
  track_ids = command[:, EE_TRACK_ID].long()
  sequence = command[:, EE_FIRST_DURATION] > 0.0
  first_pos = command[:, EE_END][:, :3]
  ee_start = torch.where(sequence[:, None], first_pos, command[:, EE_START][:, :3])
  ee_end = torch.where(sequence[:, None], command[:, EE_NEXT][:, :3], first_pos)
  ee_path_length = (ee_end - ee_start).norm(dim=1)
  posture_required = low_reach & (command[:, EE_POSTURE] > 0)
  first_height, first_pitch = command[:, EE_BODY_TARGET].unbind(dim=1)
  last_body_target = torch.where(sequence[:, None], command[:, EE_NEXT_BODY], command[:, EE_BODY_TARGET])
  target_height, target_pitch = last_body_target.unbind(dim=1)
  has_gripper = bool(gripper.any())
  initial_feet = robot.geom_pos_w[:, task.foot_ids, :2].clone()
  previous_feet = initial_feet.clone()
  previous_contact = feet_sensor.data.found[:, contact_order] > 0
  initial_height = obs["full_state"][:, 2].clone()
  velocity = command[:, VEL]
  axis = velocity.abs().argmax(dim=1, keepdim=True)
  turning = axis.squeeze(1) == 2
  speed = velocity.gather(1, axis).squeeze(1)
  expected = command[:, TARGET]
  eval_twist = task.eval_suite == "locomotion_twist"
  twist_error = torch.zeros(env.num_envs, 2, 3, device=command.device)
  twist_frames = torch.zeros(env.num_envs, 2, device=command.device)
  end_steps = (command[:, DURATION] / physics.step_dt).ceil().to(torch.long)
  initial_xy = obs["full_state"][:, :2].clone()
  start_heading = command[:, START_HEADING]
  start_cos, start_sin = start_heading.cos(), start_heading.sin()
  _, _, previous_yaw = euler_xyz_from_quat(robot.root_link_quat_w)
  heading_change = torch.zeros_like(expected)
  peak_heading_error = torch.zeros_like(expected)
  peak_planar_drift = torch.zeros_like(expected)
  peak_cross_track = torch.zeros_like(expected)
  travelled = torch.zeros_like(expected)
  final_jaw_width = torch.zeros_like(expected)
  final_cross_track = torch.zeros_like(expected)
  active = torch.ones_like(expected, dtype=torch.bool)
  fell = torch.zeros_like(active)
  completed = torch.zeros_like(active)
  velocity_frames = torch.zeros_like(expected)
  velocity_errors = torch.zeros_like(expected)
  yaw_rate_errors = torch.zeros_like(expected)
  support_samples = torch.zeros_like(expected)
  support_slip = torch.zeros_like(expected)
  last_airborne_pair = torch.full_like(end_steps, -1)
  diagonal_switches = torch.zeros_like(end_steps)
  right_front_clearance = torch.zeros_like(expected)
  right_front_liftoff = torch.zeros_like(active)
  right_front_pair_swing = torch.zeros_like(active)
  crossed_support_samples = torch.zeros_like(expected)
  max_crossing_depth = torch.zeros_like(expected)
  nonfoot_contacts = torch.zeros_like(active)
  stop_frames = torch.zeros_like(expected)
  stop_speeds = torch.zeros_like(expected)
  stop_yaw_rates = torch.zeros_like(expected)
  position_error_sum = torch.zeros_like(expected)
  angle_error_sum = torch.zeros_like(expected)
  gripper_frames = torch.zeros_like(expected)
  final_gripper_error = torch.zeros_like(expected)
  final_travel_fraction = torch.zeros_like(expected)
  final_gripper_angle = torch.zeros_like(expected)
  final_body_drop = torch.zeros_like(expected)
  stop_body_height_error = torch.zeros_like(expected)
  stop_body_pitch_error = torch.zeros_like(expected)
  stop_body_pitch = torch.zeros_like(expected)
  stop_four_loaded_frames = torch.zeros_like(expected)
  min_stop_force = torch.full_like(expected, torch.inf)
  peak_foot_drift = torch.zeros_like(expected)
  peak_gripper_yaw_drift = torch.zeros_like(expected)
  four_foot_support_frames = torch.zeros_like(expected)
  three_foot_support_frames = torch.zeros_like(expected)
  support_slide = torch.zeros_like(initial_feet[..., 0])
  first_slide = torch.zeros_like(support_slide)
  first_hold = torch.zeros_like(expected)
  first_position_sum = torch.zeros_like(expected)
  first_angle_sum = torch.zeros_like(expected)
  first_loaded_sum = torch.zeros_like(expected)
  first_height_sum = torch.zeros_like(expected)
  first_pitch_sum = torch.zeros_like(expected)
  stop_position_sum = torch.zeros_like(expected)
  stop_angle_sum = torch.zeros_like(expected)
  lifted_feet = torch.zeros_like(previous_contact)
  gripper_adjustments = torch.zeros_like(end_steps)
  gripper_stop_speed_sum = torch.zeros_like(expected)

  evaluation_steps = ceil((command[:, DURATION].max().item() + settle_time) / physics.step_dt) + 1
  for step in range(evaluation_steps):
    actual = robot.root_link_lin_vel_b[:, :2]
    target = target_velocity(obs["goal"])
    during_motion = active & (step < end_steps)
    gait_active = during_motion & gait_phase(obs["goal"])[0]
    after_motion = active & ~during_motion
    velocity_errors += torch.linalg.vector_norm(actual - target[:, :2], dim=1) * during_motion
    velocity_frames += during_motion
    if eval_twist:
      elapsed = obs["goal"][:, ELAPSED]
      switch = command[:, VEL_SWITCH_TIME]
      moving = (elapsed >= 1.0) & (elapsed < switch)
      reversed_motion = (elapsed >= switch + 1.0) & (elapsed < command[:, DURATION] - .50)
      sampling = (active & during_motion)[:, None] & torch.stack((moving, reversed_motion), dim=1)
      twist = torch.cat((actual, robot.root_link_ang_vel_b[:, 2:3]), dim=1)
      twist_error += (twist - target).abs()[:, None, :] * sampling[:, :, None]
      twist_frames += sampling
    stop_speeds += torch.linalg.vector_norm(actual, dim=1) * after_motion
    stop_frames += after_motion

    obs, _, dones, extras = env.step(actor(runner.actor_input(obs)))
    _, pitch, yaw = euler_xyz_from_quat(robot.root_link_quat_w)
    yaw_delta = wrap_to_pi(yaw - previous_yaw)
    previous_yaw = yaw
    yaw_rate = yaw_delta / physics.step_dt
    yaw_rate_errors += (yaw_rate - target[:, 2]).abs() * during_motion
    stop_yaw_rates += yaw_rate.abs() * after_motion
    heading_change += yaw_delta * active
    peak_heading_error = torch.maximum(peak_heading_error, wrap_to_pi(yaw - start_heading).abs() * active)
    displacement = obs["full_state"][:, :2] - initial_xy
    peak_planar_drift = torch.maximum(peak_planar_drift, displacement.norm(dim=1) * active)
    dx, dy = displacement.unbind(dim=1)
    local_displacement = torch.stack((start_cos * dx + start_sin * dy, -start_sin * dx + start_cos * dy), dim=1)
    cross_track = local_displacement.gather(1, (1 - axis.clamp_max(1))).squeeze(1).abs()
    peak_cross_track = torch.maximum(peak_cross_track, cross_track * active)
    contacts = feet_sensor.data.found[:, contact_order] > 0
    support = contacts & during_motion[:, None]
    support_samples += support.sum(dim=1)
    feet = robot.geom_pos_w[:, task.foot_ids]
    foot_height = feet[..., 2] - physics.scene.env_origins[:, 2:3] - task.foot_radii
    # Require visible clearance and opposite-foot support to exclude contact chatter.
    airborne = (~contacts) & (foot_height >= 0.01)
    first_pair = airborne[:, [0, 3]].all(dim=1) & contacts[:, [1, 2]].all(dim=1)
    second_pair = airborne[:, [1, 2]].all(dim=1) & contacts[:, [0, 3]].all(dim=1)
    right_front_clearance = torch.maximum(right_front_clearance, foot_height[:, 1] * gait_active)
    right_front_liftoff |= airborne[:, 1] & gait_active
    right_front_pair_swing |= second_pair & gait_active
    valid_pair = gait_active & (first_pair | second_pair)
    current_pair = second_pair.long()
    diagonal_switches += valid_pair & (last_airborne_pair >= 0) & (current_pair != last_airborne_pair)
    last_airborne_pair = torch.where(valid_pair, current_pair, last_airborne_pair)
    feet_velocity = robot.geom_lin_vel_w[:, task.foot_ids, :2]
    support_slip += (feet_velocity.norm(dim=-1) * support).sum(dim=1)
    heading_inverse = quat_conjugate(robot.root_link_quat_w)[:, None].expand(-1, len(FOOT_GEOMS), -1)
    feet_local = quat_apply_yaw(
      heading_inverse.contiguous(), feet - robot.root_link_pos_w[:, None],
    )
    crossing_depth = (-side * feet_local[..., 1]).clamp_min(0.0) * support
    crossed_support_samples += (crossing_depth > 0.0).sum(dim=1)
    max_crossing_depth = torch.maximum(max_crossing_depth, crossing_depth.amax(dim=1))
    # Use all physics substeps and read the terminal state before a manual reset.
    nonfoot_hit = (nonfoot_sensor.data.force_history.norm(dim=-1) > 10.0).any(dim=(1, 2))
    nonfoot_contacts |= active & nonfoot_hit
    fell |= active & physics.termination_manager.terminated
    at_end = active & extras["time_outs"] & ~fell
    if gripper_width_m is not None:
      final_jaw_width = torch.where(at_end, task.gripper_width(), final_jaw_width)
    if has_gripper:
      target_p, target_q = gripper_reference(obs["goal"])
      ee_p, ee_q = task.gripper_pose()
      error = (ee_p - target_p).norm(dim=1)
      angle = 2.0 * (ee_q * target_q).sum(dim=1).abs().clamp_max(1.0).acos()
      running = active & gripper
      position_error_sum += error * running
      angle_error_sum += angle * running
      gripper_frames += running
      four_foot_support_frames += running & contacts.all(dim=1)
      three_foot_support_frames += running & (contacts.sum(dim=1) >= 3)
      step_delta = (feet[..., :2] - previous_feet).norm(dim=-1)
      second, phase = gripper_segment(obs["goal"])
      sliding = step_delta * (running[:, None] & contacts & previous_contact)
      support_slide += sliding * (~sequence | second)[:, None]
      first_slide += sliding * (sequence & ~second)[:, None]
      gripper_adjustments += (running[:, None] & contacts & lifted_feet).sum(dim=1)
      lifted_feet = (lifted_feet | airborne) & ~contacts & running[:, None]
      previous_feet = feet[..., :2].clone()
      previous_contact = contacts
      ee_speed = robot.body_link_vel_w[:, task.ee_id, :3].norm(dim=1)
      gripper_stop = running & after_motion
      gripper_stop_speed_sum += ee_speed * gripper_stop
      body_height = obs["full_state"][:, 2]
      stop_body_height_error += (body_height - target_height).abs() * gripper_stop
      stop_body_pitch_error += wrap_to_pi(pitch - target_pitch).abs() * gripper_stop
      stop_body_pitch += wrap_to_pi(pitch) * gripper_stop
      min_normal_force = feet_sensor.data.force[:, contact_order, 2].abs().amin(dim=1)
      loaded = contacts.all(dim=1) & (min_normal_force >= EE_MIN_SUPPORT_FORCE_N)
      stop_four_loaded_frames += gripper_stop & loaded
      stop_position_sum += error * gripper_stop
      stop_angle_sum += angle * gripper_stop
      holding_first = running & sequence & ~second & (phase >= 1.0)
      first_hold += holding_first
      first_position_sum += error * holding_first
      first_angle_sum += angle * holding_first
      first_loaded_sum += holding_first & loaded
      first_height_sum += (body_height - first_height).abs() * holding_first
      first_pitch_sum += wrap_to_pi(pitch - first_pitch).abs() * holding_first
      min_stop_force = torch.where(gripper_stop, torch.minimum(min_stop_force, min_normal_force), min_stop_force)
      foot_drift = (feet[..., :2] - initial_feet).norm(dim=-1).amax(dim=1)
      peak_foot_drift = torch.maximum(peak_foot_drift, foot_drift * running)
      peak_gripper_yaw_drift = torch.maximum(peak_gripper_yaw_drift, heading_change.abs() * running)
      gripper_end = at_end & gripper
      final_gripper_error = torch.where(gripper_end, error, final_gripper_error)
      travel_fraction = gripper_travel_fraction(ee_start, ee_end, ee_p)
      final_travel_fraction = torch.where(gripper_end, travel_fraction, final_travel_fraction)
      final_gripper_angle = torch.where(gripper_end, angle, final_gripper_angle)
      final_body_drop = torch.where(gripper_end, initial_height - obs["full_state"][:, 2], final_body_drop)
    active &= ~dones.bool()
    planar_progress = local_displacement.gather(1, axis.clamp_max(1)).squeeze(1)
    progress = torch.where(turning, heading_change, planar_progress)
    travelled = torch.where(at_end, progress, travelled)
    final_cross_track = torch.where(at_end, cross_track, final_cross_track)
    completed |= at_end
    if not active.any():
      break
    reset_ids = dones.nonzero(as_tuple=True)[0]
    if reset_ids.numel() and step + 1 < evaluation_steps:
      physics.reset(env_ids=reset_ids)
      obs = env.get_observations()

  angle_or_distance_error = (travelled - expected).abs()
  final_position_error = torch.hypot(angle_or_distance_error, final_cross_track)
  settled = (
    (stop_frames > 0)
    & (stop_speeds <= STOP_LINEAR_LIMIT_M_S * stop_frames)
    & (stop_yaw_rates <= STOP_YAW_LIMIT_RAD_S * stop_frames)
  )

  def summarize(mask: torch.Tensor, direction: str) -> dict:
    episodes = int(mask.sum().item())
    measured = mask & completed
    finished_stably = measured & ~fell & settled
    alternated = diagonal_switches >= 2
    velocity_count = int(velocity_frames[mask].sum().item())
    stop_count = int(stop_frames[mask].sum().item())
    support_count = int(support_samples[mask].sum().item())
    falls = int((mask & fell).sum().item())
    entry = {
      "episodes": episodes,
      "falls": falls,
      "fall_rate": falls / episodes,
      "completed_episode": int(measured.sum().item()),
      "planar_velocity_error_m_s": velocity_errors[mask].sum().item() / velocity_count if velocity_count else None,
      "foot_ground_contact_fraction": (
        support_count / (len(FOOT_GEOMS) * velocity_count) if velocity_count else None
      ),
      "episodes_with_alternating_diagonal_swings": int((mask & alternated).sum().item()),
      "support_foot_slip_speed_m_s": (
        support_slip[mask].sum().item() / support_count if support_count else None
      ),
      "crossed_support_foot_fraction": (
        crossed_support_samples[mask].sum().item() / support_count if support_count else None
      ),
      "max_support_crossing_depth_m": max_crossing_depth[mask].max().item() if support_count else None,
      "episodes_with_nonfoot_ground_contact": int((mask & nonfoot_contacts).sum().item()),
      "post_stop_planar_speed_m_s": stop_speeds[mask].sum().item() / stop_count if stop_count else None,
    }
    if direction == "stand":
      success = finished_stably & (peak_planar_drift <= DISTANCE_TOLERANCE_M)
      success &= heading_change.abs() <= TURN_TOLERANCE_RAD
      entry.update(
        stand_success=int(success.sum().item()),
        peak_planar_drift_m=peak_planar_drift[mask].max().item(),
        peak_final_heading_error_deg=degrees(heading_change[mask].abs().max().item()),
      )
    elif direction.startswith("turn_"):
      reached = measured & (angle_or_distance_error <= TURN_TOLERANCE_RAD) & (travelled * expected > 0)
      stable_turn = finished_stably & reached & (peak_planar_drift <= TURN_DRIFT_LIMIT_M)
      entry.update(
        commanded_signed_rotation_deg=torch.rad2deg(expected[mask].mean()).item(),
        actual_signed_rotation_deg=(
          torch.rad2deg(travelled[measured].mean()).item() if measured.any() else None
        ),
        yaw_rate_error_rad_s=yaw_rate_errors[mask].sum().item() / velocity_count if velocity_count else None,
        peak_planar_drift_m=peak_planar_drift[mask].max().item(),
        post_stop_yaw_rate_rad_s=stop_yaw_rates[mask].sum().item() / stop_count if stop_count else None,
        correct_turn_direction=int((measured & (travelled * expected > 0)).sum().item()),
        mean_final_angle_error_deg=degrees(angle_or_distance_error[measured].mean().item()) if measured.any() else None,
        within_angle_tolerance=int(reached.sum().item()),
        turn_in_place_success=int(stable_turn.sum().item()),
        turn_in_place_success_rate=stable_turn.sum().item() / episodes,
      )
    else:
      reached = measured & (final_position_error <= DISTANCE_TOLERANCE_M) & (travelled * expected > 0)
      heading_error = wrap_to_pi(heading_change).abs()
      heading_ok = measured & (heading_error <= TRANSLATION_HEADING_TOLERANCE_RAD)
      stable_distance = finished_stably & reached & heading_ok
      entry.update(
        commanded_signed_displacement_m=expected[mask].mean().item(),
        actual_signed_displacement_m=travelled[measured].mean().item() if measured.any() else None,
        mean_final_distance_error_m=angle_or_distance_error[measured].mean().item() if measured.any() else None,
        mean_final_position_error_m=final_position_error[measured].mean().item() if measured.any() else None,
        peak_cross_track_error_m=peak_cross_track[mask].max().item(),
        mean_final_heading_error_deg=degrees(heading_error[measured].mean().item()) if measured.any() else None,
        peak_heading_error_deg=degrees(peak_heading_error[mask].max().item()),
        within_heading_tolerance=int(heading_ok.sum().item()),
        within_distance_tolerance=int(reached.sum().item()),
        distance_success=int(stable_distance.sum().item()),
        distance_success_rate=stable_distance.sum().item() / episodes,
        distance_with_alternating_swings=int((stable_distance & alternated).sum().item()),
      )
    if direction == "backward":
      entry.update(
        episodes_with_right_front_liftoff=int((mask & right_front_liftoff).sum().item()),
        episodes_with_right_front_left_rear_swing=int((mask & right_front_pair_swing).sum().item()),
        mean_peak_right_front_clearance_m=right_front_clearance[mask].mean().item(),
      )
    return entry

  if eval_twist:
    error = twist_error / twist_frames.clamp_min(1)[:, :, None]
    passes = completed & ~fell & settled & (twist_frames > 0).all(dim=1)
    passes &= (error[..., :2].amax(dim=(1, 2)) <= .06) & (error[..., 2].amax(dim=1) <= .15)
    by_command = {}
    for index, (name, _) in enumerate(TWIST_EVAL_CASES):
      ids = torch.arange(env.num_envs, device=command.device) % len(TWIST_EVAL_CASES) == index
      measured = ids & (twist_frames > 0).all(dim=1)
      by_command[name] = {
        "episodes": int(ids.sum().item()),
        "success": int((passes & ids).sum().item()),
        "mean_axis_error_initial": error[measured, 0].mean(dim=0).tolist() if measured.any() else None,
        "mean_axis_error_reversed": error[measured, 1].mean(dim=0).tolist() if measured.any() else None,
      }
    result = {"locomotion_twist": {"episodes": env.num_envs, "success": int(passes.sum().item()),
                                    "falls": int(fell.sum().item()), "by_command": by_command}}
    if task.cfg.eval_wrist_load_kg is not None:
      result["wrist_load_kg"] = task.cfg.eval_wrist_load_kg
    return result

  results = {}
  if task.cfg.eval_wrist_load_kg is not None:
    results["wrist_load_kg"] = task.cfg.eval_wrist_load_kg
  if gripper_width_m is not None:
    width_error = (final_jaw_width[completed] - gripper_width_m).abs()
    results["jaw_width"] = {
      "target_m": gripper_width_m,
      "completed": int(completed.sum().item()),
      "mean_measured_m": final_jaw_width[completed].mean().item() if width_error.numel() else None,
      "within_2mm": int((width_error <= GRIPPER_WIDTH_TOLERANCE_M).sum().item()),
    }
  standing = (expected == 0) & ~gripper
  if standing.any():
    results["stand"] = summarize(standing, "stand")
  for i, direction in enumerate(DIRECTIONS):
    mask = (expected != 0) & (axis.squeeze(1) == i // 2) & (speed * (1 - 2 * (i % 2)) > 0)
    if not mask.any():
      continue
    entry = summarize(mask, direction)
    by_speed = "by_speed_rad_s" if i // 2 == 2 else "by_speed_m_s"
    entry[by_speed] = {
      f"{level:.2f}": summarize(mask & (speed.abs() == level), direction)
      for level in LOCOMOTION_EVAL_SPEEDS[i // 2]
    }
    is_turn = i // 2 == 2
    by_target = "by_target_deg" if is_turn else "by_target_m"
    entry[by_target] = {
      (f"{degrees(level):.0f}" if is_turn else f"{level:.8g}"): summarize(
        mask & (expected.abs() == level), direction,
      )
      for level in expected[mask].abs().unique(sorted=True).tolist()
    }
    results[direction] = entry
  if has_gripper:
    frames = gripper_frames.clamp_min(1.0)
    mean_error = position_error_sum / frames
    mean_angle = angle_error_sum / frames
    support_fraction = four_foot_support_frames / frames
    minimal_support_fraction = three_foot_support_frames / frames
    peak_support_slide = torch.maximum(support_slide, first_slide).amax(dim=1)
    reaches = completed & (final_gripper_error <= EE_FINAL_ERROR_M) & (final_gripper_angle <= EE_FINAL_ANGLE_RAD)
    follows_direction = completed & ((ee_path_length < .02) | (final_travel_fraction >= EE_MIN_TRAVEL_FRACTION))
    stop_four_loaded_fraction = stop_four_loaded_frames / stop_frames.clamp_min(1)
    height_error = stop_body_height_error / stop_frames.clamp_min(1)
    pitch_error = stop_body_pitch_error / stop_frames.clamp_min(1)
    posture_ok = (height_error <= EE_BODY_HEIGHT_TOLERANCE_M) & (pitch_error <= EE_BODY_PITCH_TOLERANCE_RAD)
    stable = ~fell & settled & ~nonfoot_contacts & (peak_planar_drift <= EE_PEAK_BASE_DRIFT_M + 0.03 * extended)
    stable &= peak_gripper_yaw_drift <= EE_BASE_HEADING_LIMIT_RAD
    stable &= (peak_foot_drift <= EE_PEAK_FOOT_DRIFT_M + 0.02 * extended) & (minimal_support_fraction >= 0.90)
    stable &= peak_support_slide <= EE_MAX_SUPPORT_SLIDE_M
    stable &= gripper_stop_speed_sum <= EE_STOP_SPEED_M_S * stop_frames
    stable &= stop_four_loaded_fraction >= .90
    success = reaches & follows_direction & stable & (mean_error <= EE_MEAN_ERROR_M)
    lowered = completed & (final_body_drop >= .04)
    success &= ~posture_required | posture_ok
    first_frames = first_hold.clamp_min(1)
    first_position = first_position_sum / first_frames
    first_angle = first_angle_sum / first_frames
    first_loaded = (first_hold > 0) & (first_loaded_sum >= .90 * first_frames)
    first_posture = (first_height_sum <= EE_BODY_HEIGHT_TOLERANCE_M * first_frames)
    first_posture &= first_pitch_sum <= EE_BODY_PITCH_TOLERANCE_RAD * first_frames
    first_ok = first_loaded & (first_position <= EE_FINAL_ERROR_M) & (first_angle <= EE_FINAL_ANGLE_RAD)
    first_ok &= ~posture_required | first_posture
    success &= ~sequence | first_ok
    hold_position = stop_position_sum / stop_frames.clamp_min(1)
    hold_angle = stop_angle_sum / stop_frames.clamp_min(1)
    precision_ok = (hold_position <= EE_PRECISE_POSITION_M) & (hold_angle <= EE_PRECISE_ANGLE_RAD)
    precision_ok &= ~sequence | ((first_position <= EE_PRECISE_POSITION_M) & (first_angle <= EE_PRECISE_ANGLE_RAD))
    if workspace_poses is not None:
      size = len(workspace_poses)
      pose_ok = completed & (hold_position <= .03) & (hold_angle <= EE_PRECISE_ANGLE_RAD)
      metrics = {
        "completed": completed, "falls": fell, "nonfoot_ground_contact": nonfoot_contacts,
        "position_m": hold_position, "angle_deg": torch.rad2deg(hold_angle),
        "pose_within_3cm_5deg": pose_ok,
        "stable_within_3cm_5deg": pose_ok & success,
        "stable_within_1cm_5deg": precision_ok & success,
      }
      return {name: value[:size].cpu() for name, value in metrics.items()}

    def summarize_gripper(mask: torch.Tensor) -> dict:
      measured = mask & completed
      first_measured = mask & (first_hold > 0)
      entry = {
        "episodes": int(mask.sum().item()),
        "completed_episode": int(measured.sum().item()),
        "falls": int((mask & fell).sum().item()),
        "episodes_with_nonfoot_ground_contact": int((mask & nonfoot_contacts).sum().item()),
        "gripper_success": int((mask & success).sum().item()),
        "gripper_success_at_1cm_5deg": int((mask & success & precision_ok).sum().item()),
        "p95_hold_position_error_m": hold_position[measured].quantile(.95).item() if measured.any() else None,
        "p95_hold_angle_error_deg": degrees(hold_angle[measured].quantile(.95).item()) if measured.any() else None,
        "within_final_pose_tolerance": int((mask & reaches).sum().item()),
        "episodes_reaching_70pct_of_directed_travel": int((mask & follows_direction).sum().item()),
        "episodes_lowering_at_least_4cm": int((mask & lowered).sum().item()),
        "mean_tracking_error_m": mean_error[mask].mean().item(),
        "mean_tracking_angle_deg": degrees(mean_angle[mask].mean().item()),
        "mean_final_error_m": final_gripper_error[measured].mean().item() if measured.any() else None,
        "mean_final_travel_fraction": final_travel_fraction[measured].mean().item() if measured.any() else None,
        "mean_final_angle_deg": degrees(final_gripper_angle[measured].mean().item()) if measured.any() else None,
        "mean_final_body_drop_m": final_body_drop[measured].mean().item() if measured.any() else None,
        "mean_hold_body_pitch_deg": (
          degrees((stop_body_pitch[measured] / stop_frames[measured].clamp_min(1)).mean().item())
          if measured.any() else None
        ),
        "mean_hold_body_height_error_m": height_error[measured].mean().item() if measured.any() and target_pose is None else None,
        "mean_hold_body_pitch_error_deg": (
          degrees(pitch_error[measured].mean().item()) if measured.any() and target_pose is None else None
        ),
        "hold_four_loaded_foot_fraction": stop_four_loaded_fraction[mask].mean().item(),
        "minimum_hold_foot_normal_force_n": min_stop_force[mask & (stop_frames > 0)].min().item() if (mask & (stop_frames > 0)).any() else None,
        "peak_base_drift_m": peak_planar_drift[mask].max().item(),
        "peak_base_heading_drift_deg": degrees(peak_gripper_yaw_drift[mask].max().item()),
        "peak_foot_drift_m": peak_foot_drift[mask].max().item(),
        "max_accumulated_support_slide_m": peak_support_slide[mask].max().item(),
        "episodes_with_lift_and_touchdown": int((mask & (gripper_adjustments > 0)).sum().item()),
        "three_or_more_foot_contact_fraction": minimal_support_fraction[mask].mean().item(),
        "four_foot_contact_fraction": support_fraction[mask].mean().item(),
        "mean_post_stop_gripper_speed_m_s": (
          (gripper_stop_speed_sum[measured] / stop_frames[measured].clamp_min(1.0)).mean().item()
          if measured.any() else None
        ),
      }
      if first_measured.any():
        entry["first_pose_held"] = int((mask & first_ok).sum().item())
        entry["first_pose_mean_hold_position_error_m"] = first_position[first_measured].mean().item()
        entry["first_pose_mean_hold_angle_error_deg"] = degrees(first_angle[first_measured].mean().item())
      return entry

    groups = (("gripper_target_pose", gripper),) if target_pose is not None else (
      ("gripper_reach", gripper & ~low_reach),
      ("gripper_stance", gripper & low_reach & ~floor_reach),
      ("gripper_floor", gripper & floor_reach),
    )
    for label, mask in groups:
      if not mask.any():
        continue
      entry = summarize_gripper(mask)
      if target_pose is None:
        entry["by_direction"] = {
          track.name: summarize_gripper(mask & (track_ids == index))
          for index, track in enumerate(GRIPPER_EVAL_TARGETS)
          if (mask & (track_ids == index)).any()
        }
      else:
        entry["target_pose"] = command[gripper, EE_END][0].tolist()
      results[label] = entry
  return results


def summarize_workspace(poses: torch.Tensor, orientation_deg: torch.Tensor, values: dict[str, torch.Tensor]) -> dict:
  xyz = poses[:, :3]
  plane_height = xyz[:, 2]
  lo, hi = xyz.new_tensor(WORKSPACE_TRAIN_BOUNDS)
  inside = ((xyz >= lo) & (xyz <= hi)).all(dim=1)
  inside_orientation = (orientation_deg.abs() <= xyz.new_tensor(WORKSPACE_TRAIN_RPY_DEG)).all(dim=1)
  floor = plane_height <= WORKSPACE_FLOOR_Z_M
  tool_axis_z = 1. - 2. * (poses[:, 4].square() + poses[:, 5].square())
  steep = tool_axis_z <= -.8660254

  def group(mask: torch.Tensor) -> dict:
    count = int(mask.sum())
    completed = mask & values["completed"]
    return {
      "targets": count,
      "completed": int(completed.sum()),
      "falls": int((mask & values["falls"]).sum()),
      "nonfoot_ground_contacts": int((mask & values["nonfoot_ground_contact"]).sum()),
      "pose_within_3cm_5deg": int((mask & values["pose_within_3cm_5deg"]).sum()),
      "stable_within_3cm_5deg": int((mask & values["stable_within_3cm_5deg"]).sum()),
      "stable_within_1cm_5deg": int((mask & values["stable_within_1cm_5deg"]).sum()),
      "p95_hold_position_error_m": float(values["position_m"][completed].quantile(.95)) if completed.any() else None,
      "p95_hold_angle_error_deg": float(values["angle_deg"][completed].quantile(.95)) if completed.any() else None,
    }

  return {
    "overall": group(torch.ones_like(inside)),
    "sample_bounds_xyz_m": [xyz.amin(dim=0).tolist(), xyz.amax(dim=0).tolist()],
    "sample_bounds_rpy_deg": [orientation_deg.amin(dim=0).tolist(), orientation_deg.amax(dim=0).tolist()],
    "by_group": {
      "inside_training_position_bounds": group(inside),
      "outside_training_position_bounds": group(~inside),
      "outside_training_orientation_bounds": group(~inside_orientation),
      "floor_tool_within_30deg_of_vertical": group(floor & steep),
      "floor_tool_more_than_30deg_from_vertical": group(floor & ~steep),
      "forward_edge": group(xyz[:, 0] > .62),
      "side": group(xyz[:, 1].abs() > .23),
      "high": group(plane_height > .80),
    },
  }


@torch.inference_mode()
def evaluate_workspace(runner: Go2Runner, checkpoint: Path, count: int, seed: int) -> dict:
  """Test independently drawn, geometrically screened targets in fixed-size batches."""
  actor = runner.policy_learner.actor
  actor.load_state_dict(torch.load(checkpoint, map_location=runner.device, weights_only=True))
  sampler = PlantedPoseSampler(runner.env.unwrapped.sim.mj_model, ARM_JOINTS)
  rng = np.random.default_rng(seed)
  targets = []
  results = []
  batch_size = runner.env.num_envs
  for index, start in enumerate(range(0, count, batch_size), start=1):
    size = min(batch_size, count - start)
    poses = torch.from_numpy(sampler.workspace(rng, size, evaluation=True))
    targets.append(poses)
    results.append(evaluate(runner, None, workspace_poses=poses.to(runner.device)))
    if index == 1 or index % 10 == 0 or start + size == count:
      print(f"Workspace evaluation: {start + size}/{count} targets", file=sys.stderr, flush=True)
  values = {name: torch.cat([part[name] for part in results]) for name in results[0]}
  poses = torch.cat(targets)
  orientation = torch.from_numpy(sampler.orientation_degrees(poses.numpy()))
  return {"gripper_workspace": summarize_workspace(poses, orientation, values)}


@torch.inference_mode()
def evaluate_robustness(runner: Go2Runner, checkpoint: Path) -> dict:
  actor = runner.policy_learner.actor
  actor.load_state_dict(torch.load(checkpoint, map_location=runner.device, weights_only=True))
  actor.eval()
  carry_control = actor_supports_carry(actor)
  runner.action_term.carry_control_enabled = carry_control
  env, task = runner.env, runner.command_term
  physics, robot = env.unwrapped, task.robot.data
  obs, _ = env.reset()
  dt = physics.step_dt
  ids = torch.arange(env.num_envs, device=runner.device)
  twist, mass, push = robust_case_indices(ids)
  nominal = robot.root_link_pos_w.new_tensor([velocity for _, velocity in ROBUST_TWISTS])[twist]
  direction = nominal[:, :2] / nominal[:, :2].norm(dim=1, keepdim=True).clamp_min(1e-6)
  push_sign = robot.root_link_pos_w.new_tensor(ROBUST_PUSH_SIGNS)[push]
  carrying = mass > 0
  stand = twist == 0
  initial_feet = robot.geom_pos_w[:, task.foot_ids, :2].clone()
  initial_base = robot.root_link_pos_w[:, :2].clone()
  planar_square = torch.zeros_like(push_sign)
  yaw_square = torch.zeros_like(planar_square)
  planar_distance = torch.zeros_like(planar_square)
  commanded_distance = torch.zeros_like(planar_square)
  yaw_distance = torch.zeros_like(planar_square)
  commanded_yaw = torch.zeros_like(planar_square)
  peak_foot_shift = torch.zeros_like(planar_square)
  peak_body_shift = torch.zeros_like(planar_square)
  contact_slip = torch.zeros_like(peak_foot_shift[:, None].expand(-1, len(FOOT_GEOMS)))
  samples = torch.zeros_like(ids)
  all_feet = torch.zeros_like(ids)
  grip_frames = torch.zeros_like(ids)
  min_height = torch.full_like(planar_square, torch.inf)
  recovered_at = torch.full_like(planar_square, torch.inf)
  recovery_hold = torch.zeros_like(ids)
  failed = torch.zeros_like(stand)
  dropped = torch.zeros_like(stand)
  live = torch.ones_like(stand)
  push_step = round(ROBUST_PUSH_TIME_S / dt)
  for step in range(ceil((ROBUST_DURATION_S + SETTLE_TIME_S) / dt) + 1):
    if step == push_step:
      kicked = ids[live & (push_sign != 0)]
      velocity = robot.root_link_vel_w[kicked].clone()
      velocity[:, 0] += push_sign[kicked] * ROBUST_PUSH_DELTA_M_S * .6
      velocity[:, 1] += push_sign[kicked] * ROBUST_PUSH_DELTA_M_S * .8
      task.robot.write_root_link_velocity_to_sim(velocity, env_ids=kicked)
      physics.sim.forward()
      obs = env.get_observations()
    obs, _, dones, extras = env.step(actor(runner.actor_input(obs)))
    target = target_velocity(obs["goal"])
    planar_error = (robot.root_link_lin_vel_b[:, :2] - target[:, :2]).norm(dim=1)
    yaw_error = (robot.root_link_ang_vel_b[:, 2] - target[:, 2]).abs()
    measuring = live & (step * dt >= .80)
    contact = loaded_feet(physics).bool()
    feet = robot.geom_pos_w[:, task.foot_ids, :2]
    foot_shift = (feet - initial_feet).norm(dim=-1).amax(dim=-1)
    body_shift = (robot.root_link_pos_w[:, :2] - initial_base).norm(dim=-1)
    bilateral, bottom = task.payload_status()
    samples += measuring
    all_feet += measuring & contact.all(dim=-1)
    grip_frames += measuring & bilateral
    min_height = torch.where(measuring & carrying, torch.minimum(min_height, bottom), min_height)
    planar_square += torch.where(measuring, planar_error.square(), 0.)
    yaw_square += torch.where(measuring, yaw_error.square(), 0.)
    planar_distance += dt * measuring * (robot.root_link_lin_vel_b[:, :2] * direction).sum(dim=1)
    commanded_distance += dt * measuring * (target[:, :2] * direction).sum(dim=1)
    yaw_distance += dt * measuring * robot.root_link_ang_vel_b[:, 2] * nominal[:, 2].sign()
    commanded_yaw += dt * measuring * target[:, 2] * nominal[:, 2].sign()
    peak_foot_shift = torch.where(measuring, torch.maximum(peak_foot_shift, foot_shift), peak_foot_shift)
    peak_body_shift = torch.where(measuring, torch.maximum(peak_body_shift, body_shift), peak_body_shift)
    velocity = robot.geom_lin_vel_w[:, task.foot_ids, :2].norm(dim=-1)
    contact_slip += dt * velocity * (measuring[:, None] & contact)
    if step >= push_step:
      recovered = (measuring & (planar_error < .08) & (yaw_error < .18)
                   & (~stand | contact.all(dim=-1)) & (~carrying | bilateral))
      recovery_hold = torch.where(recovered, recovery_hold + 1, 0)
      first = (recovery_hold >= round(.24 / dt)) & recovered_at.isinf() & (push_sign != 0)
      recovered_at[first] = (step - push_step + 1) * dt
    failed |= live & dones.bool() & ~extras["time_outs"]
    dropped |= live & task.payload_failed
    live &= ~dones.bool()
    if not live.any():
      break
    reset = dones.nonzero(as_tuple=True)[0]
    if reset.numel():
      physics.reset(env_ids=reset)
      obs = env.get_observations()

  steps = samples.clamp_min(1)
  planar_rmse = (planar_square / steps).sqrt()
  yaw_rmse = (yaw_square / steps).sqrt()
  support_ratio, grip_ratio = all_feet / steps, grip_frames / steps
  foot_limit = torch.where(push_sign != 0., .11, .04)
  success = (
    ~failed & (samples > 0) & (planar_rmse <= .12) & (yaw_rmse <= .22)
    & ((commanded_distance < .05) | (planar_distance >= .70 * commanded_distance))
    & ((commanded_yaw < .05) | (yaw_distance >= .70 * commanded_yaw))
    & (~stand | ((peak_foot_shift <= foot_limit) & (support_ratio >= .90)))
    & (~carrying | ((grip_ratio >= .95) & (min_height >= PAYLOAD_MIN_CLEARANCE_M)))
    & ((push_sign == 0.) | (recovered_at <= 1.5))
  )
  rows = []
  for i in range(env.num_envs):
    rows.append({
      "command": ROBUST_TWISTS[int(twist[i])][0], "payload_mass_kg": ROBUST_MASS_KG[int(mass[i])],
      "push_delta_m_s": float(push_sign[i]) * ROBUST_PUSH_DELTA_M_S,
      "pass": bool(success[i]), "terminated": bool(failed[i]), "dropped": bool(dropped[i]),
      "planar_rmse_m_s": float(planar_rmse[i]), "yaw_rmse_rad_s": float(yaw_rmse[i]),
      "travel_along_command_m": float(planar_distance[i]), "commanded_travel_m": float(commanded_distance[i]),
      "turn_along_command_rad": float(yaw_distance[i]), "commanded_turn_rad": float(commanded_yaw[i]),
      "max_base_displacement_m": float(peak_body_shift[i]), "max_foot_displacement_m": float(peak_foot_shift[i]),
      "max_support_foot_slip_m": float(contact_slip[i].amax()), "four_foot_support_fraction": float(support_ratio[i]),
      "bilateral_contact_fraction": float(grip_ratio[i]) if carrying[i] else None,
      "min_payload_clearance_m": float(min_height[i]) if min_height[i].isfinite() else None,
      "recovery_time_s": float(recovered_at[i]) if recovered_at[i].isfinite() else None,
    })
  groups = {}
  for name, mask in (("stand", stand), ("carry_motion", carrying & ~stand), ("empty_motion", ~carrying & ~stand),
                     ("pushed", push_sign != 0.)):
    groups[name] = {"cases": int(mask.sum()), "passed": int((success & mask).sum()), "drops": int((dropped & mask).sum())}
  return {"suite": "robustness", "actor": str(checkpoint), "carry_control": carry_control,
          "groups": groups, "cases": rows}


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--urdf", required=True, type=Path)
  parser.add_argument("--num-envs", type=int, default=256)
  parser.add_argument("--stage", choices=("locomotion", "whole-body"),
                      help="Training stage. Defaults to locomotion unless an initialization actor is supplied.")
  parser.add_argument("--steps", type=int,
                      help="Collection steps, default 40001 for locomotion, 400001 for whole-body, or 20001 for load fine-tuning")
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--device")
  init = parser.add_mutually_exclusive_group()
  init.add_argument("--init-actor", type=Path, help="Warm start training from a fixed-arm actor checkpoint")
  init.add_argument("--init-wbc-actor", type=Path, help="Fine-tune load adaptation from an already trained whole-body actor")
  parser.add_argument("--eval-suite", choices=("all", "locomotion", "locomotion_twist", "gripper",
                                              "gripper_sequence", "gripper_workspace", "robustness"), default="all")
  parser.add_argument("--eval-targets", type=int, help="Number of random targets in the gripper_workspace suite")
  parser.add_argument("--eval-wrist-load-kg", type=float,
                      help="Additional wrist mass during a deterministic locomotion or pose evaluation")
  parser.add_argument(
    "--eval-distances-m", type=float, nargs="+", default=EVAL_DISTANCES_M,
    help="Positive translation goals for evaluation in meters. Default includes continuous 6 and 10 m runs.",
  )
  parser.add_argument(
    "--target-pose", type=float, nargs=7, metavar=("X", "Y", "Z", "QW", "QX", "QY", "QZ"),
    help="Evaluate one gripper target in the fixed task frame (metres, wxyz).",
  )
  parser.add_argument(
    "--gripper-width-m", type=float,
    help=f"Jaw opening from nominal closed position in metres, up to {GRIPPER_TRAVEL_M:g}. Requires --target-pose.",
  )
  mode = parser.add_mutually_exclusive_group()
  mode.add_argument("--check-physics", action="store_true", help="Check the floating asset")
  mode.add_argument("--smoke", action="store_true", help="Small test of the training path")
  mode.add_argument("--evaluate", type=Path, metavar="ACTOR_PT")
  args = parser.parse_args()
  init_actor = args.init_actor or args.init_wbc_actor
  stage = args.stage or ("whole-body" if init_actor else "locomotion")
  whole_body = stage == "whole-body"
  load_finetune = args.init_wbc_actor is not None
  evaluating = args.evaluate is not None or args.check_physics
  if args.stage is not None and evaluating:
    parser.error("--stage applies to training only")
  if not evaluating and whole_body != (init_actor is not None):
    parser.error("locomotion starts from random weights; whole-body requires --init-actor or --init-wbc-actor")
  if args.steps is None:
    if args.init_wbc_actor:
      args.steps = WBC_FINETUNE_STEPS
    else:
      args.steps = WARM_START_STEPS if whole_body else FROM_SCRATCH_STEPS
  if args.num_envs < 1 or args.steps < 2:
    parser.error("need at least one environment and two training steps")
  if any(not isfinite(distance) or distance <= 0 for distance in args.eval_distances_m):
    parser.error("evaluation distances must be finite and positive")
  distances = tuple(sorted(set(args.eval_distances_m)))
  workspace = args.eval_suite == "gripper_workspace"
  if args.eval_suite == "robustness" and (not args.evaluate or args.target_pose is not None):
    parser.error("robustness requires --evaluate and uses its own commands")
  if args.eval_wrist_load_kg is not None and (
    not args.evaluate or args.eval_suite in ("robustness", "gripper_workspace")
    or not isfinite(args.eval_wrist_load_kg) or not 0. <= args.eval_wrist_load_kg <= WRIST_LOAD_MAX_KG
  ):
    parser.error(f"--eval-wrist-load-kg requires a fixed-command --evaluate suite and a load in [0, {WRIST_LOAD_MAX_KG}] kg")
  if args.eval_targets is not None and (not workspace or args.eval_targets < 1):
    parser.error("--eval-targets needs a positive count and --eval-suite gripper_workspace")
  if workspace and (not args.evaluate or args.target_pose is not None):
    parser.error("gripper_workspace requires --evaluate and samples its own targets")
  if args.gripper_width_m is not None and (
    args.target_pose is None or not 0.0 <= args.gripper_width_m <= GRIPPER_TRAVEL_M
  ):
    parser.error(f"--gripper-width-m requires --target-pose and a width in [0, {GRIPPER_TRAVEL_M}]")
  if args.target_pose is not None:
    if not args.evaluate:
      parser.error("--target-pose requires --evaluate")
    if not all(map(isfinite, args.target_pose)) or not any(args.target_pose[3:]):
      parser.error("--target-pose needs finite position and nonzero quaternion")
    args.eval_suite = "gripper"
  cases = 1 if workspace or args.target_pose is not None else evaluation_case_count(distances, args.eval_suite)
  if args.evaluate and args.num_envs < cases:
    parser.error(f"evaluation needs at least {cases} environments to cover every case")
  if (args.init_actor or args.init_wbc_actor) and (args.evaluate or args.check_physics):
    parser.error("Actor initialization applies to training")

  device = setup_device(args.device)
  if torch.device(device).type == "cuda" and not torch.cuda.is_available():
    parser.error("CUDA was requested but it is unavailable in this session")
  evaluation = args.evaluate is not None
  env_cfg = make_env_cfg(args.urdf.expanduser().resolve(strict=True), evaluation, distances,
                         "gripper" if workspace else args.eval_suite,
                         whole_body=whole_body and not evaluating,
                         load_finetune=load_finetune,
                         eval_wrist_load_kg=args.eval_wrist_load_kg)
  env_cfg.auto_reset = not evaluation
  env_cfg.seed = args.seed + int(evaluation)
  num_envs = min(args.num_envs, 16) if args.smoke else args.num_envs
  target_count = args.eval_targets or 512
  if workspace:
    num_envs = min(num_envs, target_count)
  env = create_env(env_cfg, num_envs, device)
  if args.check_physics:
    try:
      print(json.dumps(check_physics(env), indent=2))
    finally:
      env.close()
    return

  steps = min(args.steps, 17) if args.smoke else args.steps
  task_id = "Go2ARX5-FixedArm-Locomotion"
  run_name = "wrist-load-finetune" if load_finetune else stage
  cfg = SuperMimicRunnerCfg(
    wandb_project="supermimic-go2-arx5",
    run_name=f"{run_name}-smoke" if args.smoke else run_name,
    max_iterations=steps, save_interval=steps - 1,
  )
  if args.init_wbc_actor:
    cfg.policy.lr = WBC_FINETUNE_LR
  if args.smoke:
    cfg.buffer_size = 64
    cfg.wm.num_batches, cfg.wm.batch_size = 1, 32
    cfg.policy.batch_size = 16
    cfg.log_interval = 4

  try:
    runner = Go2Runner(env, cfg, task_id, device=device)
    if args.evaluate:
      if workspace:
        metrics = evaluate_workspace(runner, args.evaluate, target_count, args.seed)
      elif args.eval_suite == "robustness":
        metrics = evaluate_robustness(runner, args.evaluate)
      else:
        metrics = evaluate(runner, args.evaluate, args.target_pose, gripper_width_m=args.gripper_width_m)
      print(json.dumps(metrics, indent=2))
      env.close()
    else:
      if args.init_actor:
        initialize_from_locomotion(runner, args.init_actor)
      if args.init_wbc_actor:
        runner.policy_learner.actor.load_state_dict(
          torch.load(args.init_wbc_actor, map_location=device, weights_only=True)
        )
      if args.init_actor or args.init_wbc_actor:
        actor = runner.policy_learner.actor
        if actor_supports_carry(actor):
          remove_legacy_carry_input(actor)
        runner.action_term.carry_control_enabled = False
      if args.init_wbc_actor:
        runner.prepare_load_finetune(args.init_wbc_actor)
      runner.run()
  except BaseException:
    env.close()
    raise


if __name__ == "__main__":
  main()
