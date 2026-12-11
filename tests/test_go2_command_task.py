"""Regression checks for the shared Go2+ARX5 task."""

from math import pi, radians, tau
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from rsl_rl.modules import EmpiricalNormalization

from supermimic.go2_arx5 import runner
from supermimic.go2_arx5.asset import FEET
from supermimic.go2_arx5.carry import (
  CARRY_ARM_ACTION_LIMIT,
  ROBUST_CASES,
  carry_stability_cost,
  robust_case_indices,
)
from supermimic.go2_arx5.curriculum import training_curriculum
from supermimic.go2_arx5.reach import (
  GRIPPER_EVAL_TARGETS,
  GRIPPER_TARGET_SEEDS,
  workspace_sampling_weights,
)
from supermimic.go2_arx5.task import (
  BASE_START,
  CROSS_TRACK,
  DURATION,
  EE_BODY_TARGET,
  EE_END,
  EE_EXTENDED,
  EE_FIRST_DURATION,
  EE_HOLD,
  EE_HOLD_WIDTH,
  EE_NEAR_GROUND,
  EE_NEXT,
  EE_NEXT_BODY,
  EE_POSTURE,
  EE_PRECISION_POSITION_GATE_M,
  EE_PRECISION_POSITION_M,
  EE_PRECISION_ROTATION_GATE_RAD,
  EE_PRECISION_ROTATION_RAD,
  EE_START,
  ELAPSED,
  EVAL_DISTANCES_M,
  FEET_CONTACT,
  FOOT_START,
  GOAL_OBS_SIZE,
  HEADING,
  LOCOMOTION_SPEED_RANGES,
  LOW_REACH,
  NEXT_VEL,
  PROGRESS,
  RAMP_DURATION,
  START_HEADING,
  TARGET,
  TASK,
  TURN_OFFSET,
  USE_CARRY,
  USE_GRIPPER,
  USE_POSE_GOAL,
  USE_VEL,
  VEL,
  VEL_SWITCH_TIME,
  Go2Command,
  action_rate_cost,
  actor_supports_carry,
  advance,
  constrain_joint_actions,
  contact_probability,
  evaluation_cases,
  failure_margin,
  gait_phase,
  goal_features,
  gripper_base_drift,
  gripper_body_reference,
  gripper_posture_cost,
  gripper_reference,
  gripper_support_cost,
  gripper_tracking,
  hold_arm_action,
  joint_limit_cost,
  locomotion_commands,
  locomotion_slip_cost,
  locomotion_tracking_scores,
  posture_score,
  slip_cost,
  stand_stability_cost,
  swing_clearance_cost,
  swing_targets,
  target_velocity,
  turn_drift_cost,
  update_motion,
)
from supermimic.go2_arx5.train import (
  gripper_travel_fraction,
  remove_legacy_carry_input,
  summarize_workspace,
)
from supermimic.representations import NUM_GOAL_FRAMES


def goals(count: int, *, evaluation: bool = True) -> torch.Tensor:
  params = locomotion_commands(torch.arange(count), evaluation=evaluation)
  return torch.cat((params, torch.zeros(count, 1)), dim=1)


def test_eval_commands_cover_two_speeds_per_direction() -> None:
  count = len(evaluation_cases(EVAL_DISTANCES_M))
  command = goals(2 * count)
  torch.testing.assert_close(command[:count], command[count:])
  torch.testing.assert_close(command[:12, VEL], torch.tensor([
    [0.20, 0.00, 0.0], [-0.20, 0.00, 0.0], [0.00, 0.16, 0.0], [0.00, -0.16, 0.0],
    [0.0, 0.0, 0.35], [0.0, 0.0, -0.35],
    [0.32, 0.00, 0.0], [-0.32, 0.00, 0.0], [0.00, 0.25, 0.0], [0.00, -0.25, 0.0],
    [0.0, 0.0, 0.60], [0.0, 0.0, -0.60],
  ]))
  assert torch.count_nonzero(target_velocity(command)) == 0
  velocity = target_velocity(advance(command, 0.52))
  assert (velocity.abs() <= command[:, VEL].abs()).all()
  assert (velocity.sum(dim=1).sign() == command[:, TARGET].sign()).all()
  for axis in range(3):
    axis_commands = command[:count][command[:count, axis].ne(0)]
    expected = set(EVAL_DISTANCES_M) if axis < 2 else {radians(15), radians(45), pi / 2, radians(135), pi}
    actual = axis_commands[:, TARGET].abs().unique()
    torch.testing.assert_close(actual[actual != 0], torch.tensor(sorted(expected)))
  assert command[count - 1, TARGET] == 0
  torch.testing.assert_close(target_velocity(advance(command, command[:, DURATION, None] + .02)), velocity * 0)
  custom = (1.25, 12.0)
  commands = locomotion_commands(torch.arange(len(evaluation_cases(custom))), evaluation=True, distances_m=custom)
  torch.testing.assert_close(commands[commands[:, 2] == 0, TARGET].abs().unique(), torch.tensor([0.0, *custom]))


def test_train_commands_sample_bounded_twists_with_starts_and_stops() -> None:
  torch.manual_seed(42)
  command = goals(4096, evaluation=False)
  velocity = command[:, VEL]
  axis_of_motion = velocity.abs().argmax(dim=1)
  assert torch.count_nonzero(command[:, USE_POSE_GOAL]) == 0
  assert torch.count_nonzero(command[:, TARGET]) == 0
  assert (velocity.norm(dim=1) == 0).any()
  for axis, (low, high) in enumerate(LOCOMOTION_SPEED_RANGES):
    primary = velocity[(axis_of_motion == axis) & (velocity[:, axis] != 0)]
    v = primary[:, axis]
    assert (v > 0).any() and (v < 0).any()
    assert v.abs().min() >= low
    assert v.abs().max() <= high
    if axis < 2:
      assert (primary[:, 1 - axis].abs() <= 0.20 * v.abs()).all()
      assert (primary[:, 1 - axis] != 0).any()
    else:
      assert torch.count_nonzero(primary[:, :2]) == 0
  assert (command[:, DURATION] >= 0.55).all() and (command[:, DURATION] <= 20.0).all()
  assert (command[:, DURATION] > 8.0).any() and (command[:, DURATION] < 2.0).any()
  plateau = command[:, DURATION] >= 2 * command[:, RAMP_DURATION]
  torch.testing.assert_close(target_velocity(advance(command[plateau], 0.5)), velocity[plateau])
  torch.testing.assert_close(target_velocity(advance(command, command[:, DURATION, None] - 0.25)), velocity / 2)


def test_stages_keep_locomotion_separate_and_ramp_wrist_load_in_whole_body() -> None:
  for progress in (0., .5, 1.):
    locomotion = training_curriculum(progress, whole_body=False)
    assert locomotion.workspace == locomotion.gripper_fraction == locomotion.wrist_load_fraction == locomotion.wrist_load_kg == 0.
  reaching = training_curriculum(.25, whole_body=True)
  assert 0. < reaching.locomotion == reaching.workspace < 1.
  assert reaching.gripper_fraction == .30
  assert reaching.wrist_load_fraction == reaching.wrist_load_kg == 0.
  transporting = training_curriculum(.50, whole_body=True)
  assert transporting.gripper_fraction == .30
  assert 0. < transporting.wrist_load_fraction < .18 and 0. < transporting.wrist_load_kg < .20
  final = training_curriculum(1., whole_body=True)
  assert final.wrist_load_fraction == .18 and final.wrist_load_kg == .20


def test_load_finetune_keeps_both_tasks_and_empty_episodes_from_start() -> None:
  early = training_curriculum(0., whole_body=True, load_finetune=True)
  final = training_curriculum(1., whole_body=True, load_finetune=True)
  assert early.locomotion == early.workspace == final.locomotion == final.workspace == 1.
  assert early.gripper_fraction == final.gripper_fraction == .30
  assert early.wrist_load_fraction == final.wrist_load_fraction == .50
  assert early.wrist_load_min_kg == final.wrist_load_min_kg == .02
  assert early.wrist_load_kg == .08 and final.wrist_load_kg == .20


def test_load_head_anchors_empty_actions_and_preserves_checkpoint_layout() -> None:
  norm = torch.nn.LayerNorm(6)
  with torch.no_grad():
    norm.weight.copy_(torch.linspace(.7, 2., 6))
    norm.bias.copy_(torch.linspace(-.2, .5, 6))
  features = torch.nn.functional.gelu(norm(torch.randn(32, 6))).detach()
  head = runner.LoadFineTuneHead(6, 3)
  head.set_reference(norm)
  old = head(features).detach()
  assert set(head.state_dict()) == {"weight", "bias"}

  with torch.no_grad():
    head.weight.add_(2.)
    head.bias.sub_(.4)
  head.project_update()
  head.unloaded = torch.arange(len(features)) % 2 == 0
  delta = head(features) - old
  assert delta.abs().max() <= runner.LOAD_ACTION_DEVIATION + 1e-6
  assert (head.retention_loss[head.unloaded] > 0.).all()
  assert (head.retention_loss[~head.unloaded] == 0.).all()


def test_removing_legacy_carry_feature_preserves_zero_flag_output() -> None:
  normalizer = EmpiricalNormalization(4)
  normalizer.update(torch.tensor([[0., 1., 1., 0.], [1., 0., 0., 0.], [1., 1., 1., 0.]]))
  encoder = torch.nn.Linear(4, 3)
  actor = SimpleNamespace(goal_normalizers={TASK: normalizer}, encoders={TASK: [encoder]})
  command = torch.tensor([[.5, .4, 0., 0.]])
  before = encoder(normalizer(command))
  assert actor_supports_carry(actor)

  remove_legacy_carry_input(actor)

  assert not actor_supports_carry(actor)
  torch.testing.assert_close(encoder(normalizer(command)), before)
  command[:, -2] = 1.
  torch.testing.assert_close(encoder(normalizer(command)), before)


def test_curriculum_samples_and_smoothly_switches_combined_twists() -> None:
  torch.manual_seed(42)
  params = locomotion_commands(torch.arange(3000), evaluation=False, curriculum=1.0)
  command = torch.cat((params, torch.zeros(3000, 1)), dim=1)
  switch = command[:, VEL_SWITCH_TIME] > 0
  assert switch.sum() > 400
  assert (command[:, DURATION] >= 60.0).any()
  assert (command[switch, VEL].ne(0).sum(dim=1) == 3).any()
  commands = command[switch][:16]
  s = commands[:, VEL_SWITCH_TIME, None]
  torch.testing.assert_close(target_velocity(advance(commands, s)), commands[:, VEL])
  torch.testing.assert_close(target_velocity(advance(commands, s + .30)),
                             (commands[:, VEL] + commands[:, NEXT_VEL]) / 2)
  torch.testing.assert_close(target_velocity(advance(commands, s + .60)), commands[:, NEXT_VEL])


def test_turn_center_feedback_and_reward_ignore_ordinary_translation() -> None:
  command = advance(goals(6), 1.0)
  command[:, TURN_OFFSET] = torch.tensor([.08, 0.])
  velocity = target_velocity(command[4:])
  assert (velocity[:, 0] < 0.0).all()
  assert (velocity[:, 0].abs() <= .12).all()
  root = command[:, BASE_START].clone()
  root[:, 0] += .08
  cost = turn_drift_cost(command, root)
  assert (cost[4:] > 0.0).all()
  assert not cost[:4].any()


def test_pure_turn_activates_gait_and_reaches_angular_goal_without_translation() -> None:
  command = goals(6)[4:]
  assert not gait_phase(command)[0].any()
  command = advance(command, 1.3)
  assert gait_phase(command)[0].all()
  angles = command[:, VEL]
  linear = torch.zeros_like(angles)
  planar, tracking = locomotion_tracking_scores(command, linear, angles)
  torch.testing.assert_close(planar, torch.ones(2))
  torch.testing.assert_close(tracking, torch.ones(2))
  _, stopped = locomotion_tracking_scores(command, linear, linear)
  assert (stopped < tracking).all()
  command[:, PROGRESS] = command[:, TARGET]
  assert not gait_phase(command)[0].any()


def test_actor_goal_layout_contains_velocity_and_no_goal_distance() -> None:
  command = advance(goals(8), 1.0)
  pending = torch.full((8, 18), 0.4)
  previous = torch.full((8, 18), -0.2)
  features = goal_features(command, 0.02, pending, previous)
  assert features.shape == (8, GOAL_OBS_SIZE + 36)
  torch.testing.assert_close(features[:, :2], torch.tensor([[1.0, 0.0]]).expand(8, -1))
  preview = features[:, 2 : 2 + NUM_GOAL_FRAMES * 12].reshape(8, NUM_GOAL_FRAMES, 12)
  torch.testing.assert_close(preview[:, 0, :3], target_velocity(command))
  assert torch.count_nonzero(preview[:, :, 3:]) == 0
  torch.testing.assert_close(features[:, -38:-20], pending)
  torch.testing.assert_close(features[:, -20:-2], previous)
  assert torch.count_nonzero(features[:, -2:]) == 0
  long_goals = advance(goals(1).repeat(2, 1), 1.0)
  long_goals[:, TARGET] = torch.tensor([6.0, 10.0])
  long_goals[:, DURATION] = torch.tensor([40.0, 65.0])
  observations = goal_features(long_goals, 0.02, pending[:2], previous[:2])
  torch.testing.assert_close(observations[0], observations[1])


def mixed_goals() -> torch.Tensor:
  command = goals(2)
  command[1, USE_GRIPPER] = 1.0
  command[1, USE_VEL] = 0.0
  command[1, VEL] = 0.0
  command[1, DURATION] = 2.0
  command[1, EE_START] = torch.tensor([0.4, 0.0, 0.72, 1.0, 0.0, 0.0, 0.0])
  command[1, EE_END] = torch.tensor([0.6, 0.0, 0.42, 1.0, 0.0, 0.0, 0.0])
  command[1, BASE_START] = torch.tensor([0.0, 0.0, 0.33])
  return advance(command, 1.0)


def test_shared_actor_receives_task_frame_gripper_targets_without_disrupting_velocity_rows() -> None:
  command = mixed_goals()
  actions = torch.zeros(2, 18)
  root = torch.tensor([[0.0, 0.0, 0.33, 1.0, 0.0, 0.0, 0.0]]).expand(2, -1).clone()
  start = goal_features(command, 0.02, actions, actions, root)
  torch.testing.assert_close(start[:, :2], torch.eye(2))
  torch.testing.assert_close(start[0:1], goal_features(command[:1], 0.02, actions[:1], actions[:1]))
  torch.testing.assert_close(start[1, 5:8], torch.tensor([0.5, 0.0, 0.24]))
  root[1, 2] -= 0.05
  lowered = goal_features(command, 0.02, actions, actions, root)
  torch.testing.assert_close(lowered[1, 5:8], torch.tensor([0.5, 0.0, 0.29]))


def test_mixed_rewards_allow_lowering_and_reward_cartesian_tracking() -> None:
  command = mixed_goals()
  position, rotation = gripper_reference(command)
  correct = gripper_tracking(command, position, rotation)
  torch.testing.assert_close(correct, torch.tensor([0.0, 1.0]))
  perturbed = position + torch.tensor([0.1, 0.0, 0.0])
  assert gripper_tracking(command, perturbed, rotation)[1] < correct[1]
  root = torch.tensor([[0.0, 0.0, 0.23], [0.0, 0.0, 0.23]])
  identity = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(2, -1)
  torch.testing.assert_close(gripper_base_drift(command, root, identity), torch.zeros(2))
  root[:, 0] += 0.08
  assert gripper_base_drift(command, root, identity)[1] > 0
  assert (failure_margin(torch.full((2,), 0.21), torch.ones(2), command[:, USE_GRIPPER] > 0) > 0).tolist() == [True, False]


def test_gripper_calibration_seeds_include_both_pitch_directions_and_low_targets() -> None:
  for targets in (GRIPPER_TARGET_SEEDS, GRIPPER_EVAL_TARGETS):
    stance = [target for target in targets if target.group == "stance"]
    assert any(target.pitch_rad > 0.0 for target in stance)
    assert any(target.pitch_rad < 0.0 for target in stance)
    assert min(target.body_height_m for target in stance) < .28
    assert {target.name for target in targets if target.group == "floor"} == {
      "floor_forward", "floor_left", "floor_right",
    }


def test_single_pose_reference_interpolates_and_holds_shortest_rotation() -> None:
  command = mixed_goals()[1:].clone()
  half_angle = pi / 4.0
  target = torch.tensor([-.70710678, 0., -.70710678, 0.])
  command[:, EE_END][:, 3:] = target
  position, rotation = gripper_reference(command)
  torch.testing.assert_close(position[0], (command[0, EE_START][:3] + command[0, EE_END][:3]) / 2)
  torch.testing.assert_close(rotation[0], torch.tensor([
    torch.cos(torch.tensor(half_angle / 2)), 0., torch.sin(torch.tensor(half_angle / 2)), 0.,
  ]))
  for seconds in (2.0, 9.0):
    position, rotation = gripper_reference(advance(command, seconds - 1.0))
    torch.testing.assert_close(position[0], command[0, EE_END][:3])
    torch.testing.assert_close(rotation[0], -target)


def test_gripper_sequence_holds_the_first_pose_then_returns_with_posture() -> None:
  command = advance(mixed_goals()[1:], -1.0)
  command[:, DURATION] = 4.5
  command[:, EE_FIRST_DURATION] = 2.
  command[:, EE_NEXT] = command[:, EE_START]
  command[:, EE_BODY_TARGET] = torch.tensor([.25, .10])
  command[:, EE_NEXT_BODY] = torch.tensor([.33, 0.])
  mid = advance(command, 2.25)
  torch.testing.assert_close(gripper_reference(mid)[0], command[:, EE_END][:, :3])
  torch.testing.assert_close(gripper_body_reference(mid), command[:, EE_BODY_TARGET])
  second = advance(command, 3.5)
  torch.testing.assert_close(gripper_reference(second)[0], (command[:, EE_START][:, :3] + command[:, EE_END][:, :3]) / 2)
  final = advance(command, 5.0)
  torch.testing.assert_close(gripper_reference(final)[0], command[:, EE_START][:, :3])
  torch.testing.assert_close(gripper_body_reference(final), command[:, EE_NEXT_BODY])


def test_precision_scales_keep_approach_shaping_and_increase_terminal_resolution() -> None:
  command = advance(mixed_goals()[1:].repeat(2, 1), -0.5)
  command[:, EE_HOLD_WIDTH] = torch.tensor([[.10, .52, .10, .52], [.012, .09, .012, .09]])
  positions, rotations = gripper_reference(command)
  offset = torch.tensor([.03, 0., 0.])
  scores = gripper_tracking(command, positions + offset, rotations)
  torch.testing.assert_close(scores[0], scores[1])
  late = advance(command, 2.0)
  positions, rotations = gripper_reference(late)
  scores = gripper_tracking(late, positions + offset, rotations)
  assert 0.2 < scores[1] < scores[0]


def test_precision_curriculum_promotes_independent_measured_errors() -> None:
  command = advance(mixed_goals()[1:].repeat(256, 1), 2.0)
  command[128:, EE_NEAR_GROUND] = 1.0
  command[:, EE_HOLD_WIDTH] = torch.tensor([.10, .52, .10, .52])
  position, rotation = gripper_reference(command)
  position[128:, 0] += .08
  rotation[:128] = torch.tensor([.9396926, .3420201, 0., 0.])
  force = torch.full((len(command), 4, 3), 12.0)
  term = SimpleNamespace(
    gripper_pose=lambda: (position, rotation),
    foot_contact_order=list(range(4)),
    foot_ids=list(range(4)),
    foot_anchor=lambda ids: command[ids, FOOT_START],
    robot=SimpleNamespace(data=SimpleNamespace(geom_lin_vel_w=torch.zeros(len(command), 4, 3))),
    precision_levels=torch.zeros(2, 2, dtype=torch.long),
    precision_widths=torch.tensor((EE_PRECISION_POSITION_M, EE_PRECISION_ROTATION_RAD)),
    precision_gates=torch.tensor((EE_PRECISION_POSITION_GATE_M, EE_PRECISION_ROTATION_GATE_RAD)),
  )
  learner = SimpleNamespace(
    command_term=term, collection_iterations=256,
    _precision_samples=torch.zeros(2, 2), _precision_hits=torch.zeros(2, 2),
    _precision_slide=torch.zeros(len(command), 4),
    env=SimpleNamespace(unwrapped=SimpleNamespace(step_dt=.02, scene={
      FEET_CONTACT: SimpleNamespace(data=SimpleNamespace(force=force)),
    })),
  )
  runner.Go2Runner._record_precision(learner, command)
  torch.testing.assert_close(term.precision_levels, torch.tensor([[1, 0], [0, 1]]))
  learner.collection_iterations = 512
  runner.Go2Runner._record_precision(learner, command)
  torch.testing.assert_close(term.precision_levels, torch.tensor([[1, 0], [0, 1]]))


def test_external_pose_retargets_one_environment_and_refreshes_observations() -> None:
  term = Go2Command.__new__(Go2Command)
  command = mixed_goals()
  term._params = command[:, :-1].clone()
  term._pending = torch.zeros(2, dtype=torch.bool)
  term._start_step = torch.zeros(2, dtype=torch.long)
  term._evaluation = False
  initial = command[:, EE_START].clone()
  initial[0, 3] = 1.0
  term.gripper_pose = lambda: (initial[:, :3], initial[:, 3:])
  root = torch.tensor([[0., 0., .33, 1., 0., 0., 0.]]).repeat(2, 1)
  term._previous_pose = root.clone()
  term.foot_ids = torch.arange(4)
  term.robot = SimpleNamespace(data=SimpleNamespace(
    root_link_pos_w=root[:, :3], root_link_quat_w=root[:, 3:],
    root_link_pose_w=root, geom_pos_w=torch.zeros(2, 4, 3),
  ))
  observations = {"goal": command.clone()}
  term._env = SimpleNamespace(
    num_envs=2, step_dt=.02, episode_length_buf=torch.tensor([120, 150]),
    scene=SimpleNamespace(env_origins=torch.zeros(2, 3)),
    observation_manager=SimpleNamespace(compute=lambda: observations),
  )
  ids = torch.tensor([1])
  previous = term.command[0].clone()
  with pytest.raises(ValueError, match="quaternion"):
    term.set_gripper_pose([.5, 0., .6, 0., 0., 0., 0.], ids)
  term.set_gripper_pose([.5, 0., .6, 2., 0., 0., 0.], ids)
  updated = observations["goal"]
  torch.testing.assert_close(updated[0], previous)
  torch.testing.assert_close(updated[1, EE_START], initial[1])
  torch.testing.assert_close(updated[1, EE_END], torch.tensor([.5, 0., .6, 1., 0., 0., 0.]))
  assert updated[1, EE_HOLD] == 1
  assert updated[1, -1] == 0
  term._env.episode_length_buf[1] += 300
  assert not term.timed_out()[1]
  torch.testing.assert_close(gripper_reference(term.command)[0][1], updated[1, EE_END][:3])


def test_gripper_posture_rewards_both_pitch_directions_and_lowering() -> None:
  command = advance(mixed_goals()[1:].repeat(2, 1), 2.0)
  command[:, EE_POSTURE] = 1.0
  command[:, EE_BODY_TARGET] = torch.tensor([[.25, .11], [.28, -.11]])
  desired_height, pitch = command[:, EE_BODY_TARGET].unbind(dim=1)
  gravity = torch.stack((pitch.sin(), torch.zeros_like(pitch), -pitch.cos()), dim=1)
  torch.testing.assert_close(gripper_posture_cost(command, desired_height, gravity), torch.zeros(2))
  height_off = gripper_posture_cost(command, desired_height + .05, gravity)
  pitch_off = gripper_posture_cost(command, desired_height, gravity.flip(0))
  assert (height_off > 0).all() and (pitch_off > 0).all()


def test_gripper_foot_cost_discounts_only_an_early_adjustment_and_penalizes_slip() -> None:
  command = advance(mixed_goals()[1:], -0.8)
  command[:, EE_EXTENDED] = 1
  feet = command[:, FOOT_START].reshape(1, 4, 2).clone()
  feet[:, 0, 0] += .03
  velocity = torch.zeros(1, 4, 3)
  contact = torch.ones(1, 4)
  torch.testing.assert_close(gripper_support_cost(command, feet, velocity, contact), torch.zeros(1))
  velocity[:, 0, 0] = .08
  velocity[:, 1, 0] = .08
  assert gripper_support_cost(command, feet, velocity, contact).item() > 0
  contact[:, 0] = 0
  early_cost = gripper_support_cost(command, feet, velocity, contact).item()
  assert early_cost < gripper_support_cost(advance(command, 2.0), feet, velocity, contact).item()
  command[:, LOW_REACH] = 1.0
  assert early_cost < gripper_support_cost(command, feet, velocity, contact).item()


def test_gripper_travel_is_measured_along_the_commanded_direction() -> None:
  start = torch.tensor([[0.4, 0.0, 0.6]]).expand(4, -1)
  target = start + torch.tensor([[0.0, 0.0, -0.06]])
  actual = start + torch.tensor([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, 0.0, 0.03], [0.0, 0.0, -0.045]])
  torch.testing.assert_close(gripper_travel_fraction(start, target, actual), torch.tensor([0.0, 0.0, -0.5, 0.75]))


def test_workspace_weights_include_orientation_for_the_same_position() -> None:
  poses = np.tile([.45, .05, .48, 1., 0., 0., 0.], (4, 1))
  angles = np.array([[2., 2., 2.], [2., 4., 8.], [2., 10., 2.], [85., 2., 2.]])
  weights = workspace_sampling_weights(poses, angles)
  assert (weights[:3] == weights[0]).all()
  assert weights[3] > weights[0]


def test_workspace_report_splits_outer_positions_and_orientations() -> None:
  poses = torch.tensor([
    [.40, .00, .70, 1., 0., 0., 0.],
    [.78, .10, .22, 0., 1., 0., 0.],
    [.40, .00, .22, 1., 0., 0., 0.],
  ])
  orientation = torch.tensor([[0., 0., 0.], [90., 0., 0.], [125., 0., 0.]])
  passed = torch.tensor([True, False, False])
  values = {
    "completed": torch.tensor([True, True, False]),
    "falls": torch.tensor([False, False, True]),
    "nonfoot_ground_contact": torch.zeros(3, dtype=torch.bool),
    "pose_within_3cm_5deg": passed,
    "stable_within_3cm_5deg": passed,
    "stable_within_1cm_5deg": passed,
    "position_m": torch.tensor([.005, .10, 0.]),
    "angle_deg": torch.tensor([2., 18., 0.]),
  }
  report = summarize_workspace(poses, orientation, values)
  assert report["overall"]["targets"] == 3
  assert report["overall"]["completed"] == 2
  assert report["by_group"]["outside_training_position_bounds"]["targets"] == 1
  assert report["by_group"]["outside_training_orientation_bounds"]["falls"] == 1
  assert report["by_group"]["floor_tool_within_30deg_of_vertical"]["targets"] == 1
  assert report["by_group"]["floor_tool_more_than_30deg_from_vertical"]["targets"] == 1


def test_joint_action_mask_unlocks_only_gripper_episodes() -> None:
  actions = torch.full((2, 3), 0.4, requires_grad=True)
  arm = torch.tensor([False, True, True])
  limits = torch.tensor([[-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0]])
  bounded = constrain_joint_actions(actions, arm, limits, torch.tensor([False, True]))
  torch.testing.assert_close(bounded, torch.tensor([[0.4, 0.0, 0.0], [0.4, 0.4, 0.4]]))
  gradient, = torch.autograd.grad(bounded.sum(), actions)
  torch.testing.assert_close(gradient, torch.tensor([[1.0, 0.0, 0.0], [1.0, 1.0, 1.0]]))


def test_distance_feedback_uses_signed_remaining_distance_and_reset_frame() -> None:
  command = advance(goals(2), 0.52)
  command[:, TARGET] = torch.tensor([3.0, -5.0])
  command[:, PROGRESS] = torch.tensor([2.95, -5.12])
  command[:, HEADING] = pi / 2
  velocity = target_velocity(command)
  torch.testing.assert_close(velocity[:, 1], torch.tensor([-0.125, -0.20]), atol=1e-6, rtol=0)
  command[:, PROGRESS] = command[:, TARGET]
  at_position = target_velocity(command)
  assert not at_position[:, :2].any()
  assert (at_position[:, 2] < 0).all()
  command[:, HEADING] = command[:, START_HEADING]
  assert torch.count_nonzero(target_velocity(command)) == 0


def test_hold_heading_wraps_and_preserves_explicit_yaw_commands() -> None:
  command = advance(goals(6), 1.0)
  command[:, START_HEADING] = pi - .04
  command[:, HEADING] = -pi + .04
  pose_twist = target_velocity(command)
  assert (pose_twist[:4, 2] < 0.0).all()
  assert pose_twist[4, 2] > 0.0 and pose_twist[5, 2] < 0.0

  command[:, USE_POSE_GOAL] = 0.0
  command[0, VEL_SWITCH_TIME] = 3.0
  command[0, NEXT_VEL] = torch.tensor([.1, 0., .4])
  command[1, HEADING] = command[1, START_HEADING] + .005
  timed_twist = target_velocity(command)
  assert not timed_twist[:2, 2].any()
  assert (timed_twist[2:4, 2] < 0.0).all()
  torch.testing.assert_close(timed_twist[4:, 2], command[4:, 2])


def test_pose_feedback_corrects_cross_track_error_in_start_frame() -> None:
  command = advance(goals(1), 1.0)
  command[:, TARGET] = 10.0
  command[:, START_HEADING] = pi / 2
  previous = torch.tensor([[0., 0., 0., 2**-0.5, 0., 0., 2**-0.5]])
  pose = previous.clone()
  pose[:, :2] = torch.tensor([[-0.30, 4.0]])
  command = update_motion(command, previous, pose)
  torch.testing.assert_close(command[:, PROGRESS], torch.tensor([4.0]))
  torch.testing.assert_close(command[:, CROSS_TRACK], torch.tensor([0.30]))
  velocity = target_velocity(command)
  assert velocity[0, 0] > 0 and velocity[0, 1] < 0
  torch.testing.assert_close(velocity.norm(dim=1), torch.tensor([0.20]))


def test_signed_turn_progress_crosses_half_turn_without_flipping_direction() -> None:
  command = advance(goals(6)[4:], 0.52)
  command[:, TARGET] = torch.tensor([pi, -pi])
  command[:, PROGRESS] = torch.tensor([radians(175), radians(-175)])
  previous, after = torch.zeros(2, 7), torch.zeros(2, 7)
  half_yaw = torch.tensor([radians(175), radians(-175)]) / 2
  previous[:, 3], previous[:, 6] = half_yaw.cos(), half_yaw.sin()
  half_yaw = torch.tensor([radians(-179), radians(179)]) / 2
  after[:, 3], after[:, 6] = half_yaw.cos(), half_yaw.sin()
  command = update_motion(command, previous, after)
  torch.testing.assert_close(command[:, PROGRESS], torch.tensor([radians(181), radians(-181)]))
  assert torch.count_nonzero(target_velocity(command)) == 0


def test_velocity_scores_penalize_bounce_without_mixing_linear_and_angular() -> None:
  command = advance(goals(4), 1.3)
  linear = target_velocity(command).requires_grad_()
  angular = torch.zeros_like(linear).requires_grad_()
  planar, yaw = locomotion_tracking_scores(command, linear, angular)
  torch.testing.assert_close(planar, torch.ones(4))
  torch.testing.assert_close(yaw, torch.ones(4))

  linear = linear + torch.tensor([[0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1], [0, 0, 0]])
  angular = angular + torch.tensor([[0, 0, 0], [0, 0, 0], [0, 0, 0.2], [0.2, 0, 0]])
  planar, yaw = locomotion_tracking_scores(command, linear, angular)
  torch.testing.assert_close(planar[0], planar[1])
  assert planar[2] < planar[0] < 1.0
  assert yaw[2] < yaw[3] < 1.0
  assert torch.autograd.grad(planar.sum(), angular, allow_unused=True) == (None,)


def test_held_arm_uses_default_targets_and_has_no_actor_gradient() -> None:
  actions = torch.ones(2, 18, requires_grad=True)
  arm_mask = torch.tensor([False] * 12 + [True] * 6)
  applied = hold_arm_action(actions, arm_mask)
  torch.testing.assert_close(applied[:, :12], torch.ones(2, 12))
  torch.testing.assert_close(applied[:, 12:], torch.zeros(2, 6))
  (gradient,) = torch.autograd.grad(applied.sum(), actions)
  torch.testing.assert_close(gradient, applied)


def test_collection_perturbation_coordinates_only_the_swinging_legs(monkeypatch) -> None:
  monkeypatch.setattr(runner, "COLLECTION_ACTION_NOISE_STD", 0.0)
  monkeypatch.setattr(runner, "PHASE_EXPLORATION_PROBABILITY", 1.0)
  names = [
    f"{name.removesuffix('_foot')}_{joint}_joint"
    for name in FEET for joint in ("hip", "thigh", "calf")
  ] + [f"joint{i}" for i in range(1, 7)]
  actions = torch.zeros(2, 18)
  action_term = SimpleNamespace(
    target_names=names, raw_action=actions, arm_mask=torch.arange(18) >= 12,
  )
  exploration = runner.PhaseExploration(action_term, torch.full((18,), 0.25), torch.zeros(4, 2, 18), torch.zeros(4, 2))
  pose = torch.zeros(2, 7)
  pose[:, 3] = 1.0
  command = goals(2)
  torch.testing.assert_close(exploration.perturb(actions, command, pose), actions)
  command = advance(command, 0.768)
  peaks = exploration.perturb(actions, command, pose)[:, :12].reshape(2, 4, 3) * 0.25
  assert torch.count_nonzero(peaks[:, [0, 3]]) == 0
  assert torch.count_nonzero(peaks[..., 0]) == 0
  torch.testing.assert_close(peaks[:, 1], peaks[:, 2])
  assert (peaks[:, 1, 2] <= -0.45).all() and (peaks[:, 1, 2] >= -0.55).all()
  torch.testing.assert_close(peaks[:, 1, 1], -0.55 * peaks[:, 1, 2])
  last = exploration.amplitude.clone()
  exploration.perturb(actions, advance(command, 0.04), pose)
  torch.testing.assert_close(exploration.amplitude, last)
  next_swing = exploration.perturb(actions, advance(command, 0.30), pose)
  assert torch.count_nonzero(next_swing[:, -6:]) == 0
  assert torch.count_nonzero(next_swing[:, 3:9]) == 0
  torch.testing.assert_close(exploration.perturb(actions, advance(command, 5.0), pose), actions)


def test_collection_perturbation_follows_both_signed_command_axes(monkeypatch) -> None:
  monkeypatch.setattr(runner, "COLLECTION_ACTION_NOISE_STD", 0.0)
  monkeypatch.setattr(runner, "PHASE_EXPLORATION_PROBABILITY", 1.0)
  names = [
    f"{name.removesuffix('_foot')}_{joint}_joint"
    for name in FEET for joint in ("hip", "thigh", "calf")
  ] + [f"joint{i}" for i in range(1, 7)]
  actions = torch.zeros(4, 18)
  term = SimpleNamespace(target_names=names, raw_action=actions, arm_mask=torch.arange(18) >= 12)
  directions = torch.zeros(4, 2, 18)
  directions[0, 0, 0] = directions[1, 1, 3] = 1.0
  exploration = runner.PhaseExploration(term, torch.full((18,), 0.25), directions, torch.zeros(4, 2))
  pose = torch.zeros(4, 7)
  pose[:, 3] = 1.0
  command = goals(4)
  torch.testing.assert_close(exploration.perturb(actions, command, pose), actions)
  perturbed = exploration.perturb(actions, advance(command, 0.60), pose)
  assert perturbed[0, 0] > 0 and perturbed[1, 0] < 0
  assert perturbed[2, 3] < 0 and perturbed[3, 3] > 0
  assert torch.count_nonzero(perturbed[2:, 0]) == 0
  assert torch.count_nonzero(perturbed[:2, 3]) == 0
  assert torch.count_nonzero(perturbed[:, -6:]) == 0


def test_turning_exploration_follows_tangent_with_opposite_signs() -> None:
  feet = torch.tensor([[0.20, 0.12], [0.20, -0.12], [-0.20, 0.12], [-0.20, -0.12]])
  velocities = torch.tensor([[0.0, 0.0, 0.5], [0.0, 0.0, -0.5], [0.2, -0.1, 0.0]])
  motion = runner.planar_foot_velocity(velocities, feet)
  torch.testing.assert_close(motion[0], torch.tensor([
    [-0.06, 0.10], [0.06, 0.10], [-0.06, -0.10], [0.06, -0.10],
  ]))
  torch.testing.assert_close(motion[1], -motion[0])
  torch.testing.assert_close(motion[2], velocities[2, :2].expand(4, -1))


def test_command_limits_hold_the_arm_and_clip_each_leg_column() -> None:
  actions = torch.tensor([[-5.0, 7.0, 0.4, 0.9]], requires_grad=True)
  arm_mask = torch.tensor([False, False, False, True])
  limits = torch.tensor([[-2.0, 3.0], [-4.0, 2.0], [-1.0, 1.0], [-0.5, 0.5]])
  bounded = constrain_joint_actions(actions, arm_mask, limits)
  torch.testing.assert_close(bounded, torch.tensor([[-2.0, 2.0, 0.4, 0.0]]))
  (gradient,) = torch.autograd.grad(bounded.sum(), actions)
  torch.testing.assert_close(gradient, torch.tensor([[0.0, 0.0, 1.0, 0.0]]))


def test_go2_posture_rewards_hips_more_tightly_and_relaxes_while_walking() -> None:
  neutral = torch.zeros(3)
  standing = torch.tensor([0.05, 0.1, 0.15])
  walking = torch.tensor([0.15, 0.35, 0.50])
  pos = torch.diag(torch.full((3,), 0.15))
  moving = posture_score(torch.ones(3, dtype=torch.bool), pos, neutral, standing, walking)
  stopped = posture_score(torch.zeros(3, dtype=torch.bool), pos, neutral, standing, walking)
  assert (moving > stopped).all()
  assert moving[0] < moving[1] < moving[2] < 1.0
  limits = torch.tensor([[-0.7, 0.7], [-0.25, 1.75], [-2.6, -0.9]])
  q = torch.tensor([[0.0, 0.0, -1.5], [1.0, -0.75, -1.5]])
  torch.testing.assert_close(joint_limit_cost(q, limits), torch.tensor([0.0, 0.8]))


def test_stationary_swing_feet_get_lift_gradients() -> None:
  command = advance(goals(3), torch.tensor([[0.768], [1.068], [6.0]]))
  walking, phase = gait_phase(command)
  assert walking.tolist() == [True, True, False]
  target, weights = swing_targets(phase)
  expected = torch.tensor([[0, 0.04, 0.04, 0], [0.04, 0, 0, 0.04]])
  torch.testing.assert_close(target[:2], expected, atol=1e-6, rtol=0.0)
  assert (weights[:2][expected > 0] > 0.99).all()
  height = torch.zeros_like(target, requires_grad=True)
  cost = walking * swing_clearance_cost(phase, height)
  assert (0.09 < 30.0 * cost[:2]).all() and (30.0 * cost[:2] <= 0.096).all()
  assert cost[2] == 0.0
  torch.testing.assert_close(swing_clearance_cost(phase, target), torch.zeros(3))
  grad, = torch.autograd.grad(cost.sum(), height)
  assert (grad[:2][expected > 0] < 0.0).all()
  assert torch.count_nonzero(grad[:2][expected == 0]) == 0
  assert torch.count_nonzero(grad[2]) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph capture")
def test_swing_clearance_replays_in_cuda_graph() -> None:
  phase = torch.zeros(2, device="cuda")
  foot_height = torch.full((2, 4), 0.01, device=phase.device)
  stream = torch.cuda.Stream(device=phase.device)
  stream.wait_stream(torch.cuda.current_stream())
  with torch.cuda.stream(stream):
    swing_clearance_cost(phase, foot_height)
  torch.cuda.current_stream().wait_stream(stream)

  graph = torch.cuda.CUDAGraph()
  with torch.cuda.graph(graph, stream=stream):
    cost = swing_clearance_cost(phase, foot_height)

  for phase_shift in (0.125 * tau, 0.20 * tau):
    phase.add_(phase_shift)
    graph.replay()
    torch.testing.assert_close(cost.cpu(), swing_clearance_cost(phase.cpu(), foot_height.cpu()))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph capture")
def test_mixed_goal_and_gripper_reward_replay_in_cuda_graph() -> None:
  command = mixed_goals().cuda()
  command[0, USE_CARRY] = 1.0
  command[:, EE_POSTURE] = command[:, USE_GRIPPER]
  command[1, EE_FIRST_DURATION] = 2.0
  command[1, DURATION] = 4.5
  command[1, EE_NEXT] = command[1, EE_START]
  command[1, EE_HOLD_WIDTH] = command.new_tensor([.055, .35, .03, .23])
  actions = torch.zeros(2, 18, device=command.device)
  root = command.new_tensor([[0.0, 0.0, 0.33, 1.0, 0.0, 0.0, 0.0]]).repeat(2, 1)
  gravity = command.new_tensor([[0., 0., -1.]]).expand(2, 3)
  velocity = torch.zeros(2, 4, 3, device=command.device)
  contact = torch.ones(2, 4, device=command.device)
  tcp_twist = torch.zeros(2, 6, device=command.device)
  previous_tcp = torch.zeros_like(tcp_twist[:, :3])

  def compute():
    pos, quat = gripper_reference(command)
    return (
      goal_features(command, 0.02, actions, actions, root),
      gripper_tracking(command, pos, quat),
      gripper_base_drift(command, root[:, :3], root[:, 3:]),
      gripper_posture_cost(command, root[:, 2], gravity),
      gripper_support_cost(command, command[:, FOOT_START].reshape(2, 4, 2), velocity, contact),
      locomotion_slip_cost(command, velocity, contact),
      stand_stability_cost(command, command[:, FOOT_START].reshape(2, 4, 2), contact),
      carry_stability_cost(root[:, :3], tcp_twist, previous_tcp, .02),
    )

  stream = torch.cuda.Stream(device=command.device)
  stream.wait_stream(torch.cuda.current_stream())
  with torch.cuda.stream(stream):
    compute()
  torch.cuda.current_stream().wait_stream(stream)
  graph = torch.cuda.CUDAGraph()
  with torch.cuda.graph(graph, stream=stream):
    captured = compute()
  root[:, 2] -= 0.05
  command[:, ELAPSED] += 2.5
  velocity[:, 0, 0] += .05
  tcp_twist[:, 2] += .14
  graph.replay()
  torch.testing.assert_close(captured, compute())


def test_slip_cost_uses_ground_proximity_and_horizontal_speed() -> None:
  height = torch.tensor([[-0.002, 0.1, 0.1, -0.002], [0.1, -0.002, -0.002, 0.1]])
  contacts = contact_probability(height)
  velocity = torch.zeros(2, 4, 3)
  velocity[:, :, 2] = 1.0
  torch.testing.assert_close(slip_cost(velocity, contacts), torch.zeros(2))
  velocity[:, 0, 0] = 0.5
  assert slip_cost(velocity, contacts)[0] > slip_cost(velocity, contacts)[1]


def test_walking_slip_and_standing_displacement_apply_to_their_respective_commands() -> None:
  command = goals(3, evaluation=False)
  command[:, VEL] = 0.
  command[1, VEL] = torch.tensor([.2, 0., 0.])
  command[:, USE_VEL] = torch.tensor([1., 1., 0.])
  command[:, DURATION] = 4.
  command[:, ELAPSED] = 1.
  command[:, FOOT_START] = 0.
  contact = torch.ones(3, 4)
  velocity = torch.zeros(3, 4, 3)
  velocity[:, 0, 0] = .08
  velocity[:, 1, 2] = .6
  slide = locomotion_slip_cost(command, velocity, contact)
  torch.testing.assert_close(slide, torch.tensor([0., .08**2, 0.]))
  contact[:, 0] = 0.
  torch.testing.assert_close(locomotion_slip_cost(command, velocity, contact), torch.zeros(3))
  xy = torch.full((3, 4, 2), .04)
  displacement = stand_stability_cost(command, xy, contact)
  assert displacement[0] > 0.
  torch.testing.assert_close(displacement[1:], torch.zeros(2))


def test_carry_uses_reserved_feature_and_bounded_arm_adjustments() -> None:
  command = goals(3, evaluation=False)
  command[:, USE_CARRY] = torch.tensor([0., 1., 0.])
  command[:, USE_GRIPPER] = torch.tensor([0., 0., 1.])
  command[:, VEL] = torch.tensor([.22, 0., 0.])
  command[:, DURATION] = 4.
  command[:, RAMP_DURATION] = .50
  command[:, ELAPSED] = .35
  actions = torch.zeros(3, 18)
  features = goal_features(command, .02, actions, actions)
  assert features.shape[-1] == GOAL_OBS_SIZE + 36
  torch.testing.assert_close(features[:, -2], command[:, USE_CARRY])
  assert target_velocity(command)[1, 0] == 0. < target_velocity(command)[0, 0]
  arm = torch.arange(18) >= 12
  limits = torch.tensor([[-2., 2.]]).expand(18, -1)
  bounded = constrain_joint_actions(torch.ones_like(actions) * 3., arm, limits,
                                    command[:, USE_GRIPPER].bool(), command[:, USE_CARRY].bool())
  torch.testing.assert_close(bounded[:, arm][:, 0], torch.tensor([0., CARRY_ARM_ACTION_LIMIT, 2.]))


def test_carry_proxy_penalizes_shaking_with_finite_rollout_gradients() -> None:
  pose = torch.tensor([[.4, 0., .6], [.4, 0., .14]], requires_grad=True)
  twist = torch.tensor([[0., 0., 0., 0., 0., .4], [0., 0., .25, 1., 0., .4]], requires_grad=True)
  cost = carry_stability_cost(pose, twist, torch.zeros(2, 3), .02)
  assert cost[1] > cost[0]
  cost.sum().backward()
  assert torch.isfinite(pose.grad).all() and torch.isfinite(twist.grad).all()


def test_robust_evaluation_covers_every_load_and_push_direction() -> None:
  twist, mass, push = robust_case_indices(torch.arange(ROBUST_CASES))
  assert len(set(zip(twist.tolist(), mass.tolist(), push.tolist(), strict=True))) == ROBUST_CASES


def test_action_rate_uses_first_difference_of_normalized_commands() -> None:
  current = torch.tensor([[0.4, -0.2], [0.4, -0.2]])
  previous = torch.tensor([[0.2, -0.1], [0.4, -0.2]])
  torch.testing.assert_close(action_rate_cost(current, previous), torch.tensor([0.05, 0.0]))


def test_failure_margin_flags_low_height_or_tilt() -> None:
  margin = failure_margin(torch.tensor([0.3, 0.12, 0.3]), torch.tensor([1.0, 1.0, 0.3]))
  assert (margin > 0).tolist() == [False, True, True]
