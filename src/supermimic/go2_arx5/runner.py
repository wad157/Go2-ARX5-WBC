"""Go2 task adapters for the upstream replay buffer, dynamics and actor-critic."""

from math import sqrt, tau
from os import getenv
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import torch
import wandb
from mjlab.utils.forward_kinematics import ForwardKinematics
from mjlab.utils.lab_api.math import (
  euler_xyz_from_quat,
  quat_apply,
  quat_apply_yaw,
  quat_conjugate,
  wrap_to_pi,
)
from tensordict import TensorDict
from torch import nn
from torch.nn import functional as F

from supermimic.envs.world_model_env import WorldModelEnv
from supermimic.go2_arx5.asset import FEET, FOOT_GEOMS, JAW_SLIDES
from supermimic.go2_arx5.carry import (
  CARRY_SEATING_S,
  PAYLOAD,
  PAYLOAD_MAX_MASS_KG,
  WRIST_LOAD_MAX_KG,
  carry_stability_cost,
)
from supermimic.go2_arx5.curriculum import training_curriculum
from supermimic.go2_arx5.reach import WORKSPACE_REFRESH_STEPS
from supermimic.go2_arx5.task import (
  EE_HOLD_WIDTH,
  EE_NEAR_GROUND,
  EE_NEXT_GROUND,
  EE_POSTURE,
  ELAPSED,
  FEET_CONTACT,
  FOOT_START,
  GOAL_OBS_SIZE,
  GOAL_SIZE,
  SWING_CLEARANCE_M,
  TASK,
  TROT_DIAGONALS,
  TROT_PERIOD,
  TROT_STANCE_FRACTION,
  USE_CARRY,
  USE_GRIPPER,
  USE_VEL,
  VEL,
  Go2Command,
  Go2PositionAction,
  action_rate_cost,
  advance,
  constrain_joint_actions,
  contact_probability,
  failure_margin,
  gait_contact_cost,
  gait_phase,
  goal_features,
  gripper_base_drift,
  gripper_body_reference,
  gripper_error,
  gripper_posture_cost,
  gripper_progress,
  gripper_segment,
  gripper_support_cost,
  gripper_tracking,
  joint_limit_cost,
  locomotion_slip_cost,
  locomotion_tracking_scores,
  orientation_cost,
  posture_score,
  stand_stability_cost,
  swing_clearance_cost,
  swing_targets,
  target_velocity,
  turn_drift_cost,
  update_heading,
)
from supermimic.learners.learner_utils import build_optimizers
from supermimic.learners.policy_learner import (
  ActorCriticPolicyLearner,
  ActorCriticPolicyLearnerCfg,
)
from supermimic.learners.wm_learner import WorldModelLearner
from supermimic.models import Dynamics, MultiEncoderAE, build_mlp
from supermimic.replay_buffer import FieldSpec, ReplayBuffer
from supermimic.representations import GenCoordRepresentation, create_representation
from supermimic.runners.supermimic_runner import SuperMimicRunner, WorldModel
from supermimic.sim_context import (
  FootFrictionSpec,
  SimContext,
  SimContextSpec,
)
from supermimic.tasks.task_spec import TaskSpec, build_actor_obs_td
from supermimic.utils.gencoord_helpers import decompose_rep_state, rep_state_offsets
from supermimic.utils.helpers import extract_action_scale_offset

COLLECTION_ACTION_NOISE_STD = 0.1
PHASE_EXPLORATION_PROBABILITY = 0.25
CALF_EXPLORATION_RAD = (0.45, 0.55)
THIGH_TO_CALF_LIFT_RATIO = 0.55
MAX_PLANAR_EXPLORATION_M = 0.115
TURN_FORWARD_COMPENSATION_M_S = 0.35
TURN_CENTERING_GAIN = 3.5
TURN_CENTERING_LIMIT_M_S = 0.30
ARM_EXPLORATION_ACTION = 1.2
STANCE_EXPLORATION_PROBABILITY = 0.55
WORLD_MODEL_WARMUP_STEPS = 4096
COLD_START_WARMUP_STEPS = 512
LOAD_ACTION_DEVIATION = .10
LOAD_EMPTY_ACTION_WEIGHT = 4.0
LOAD_EXPLORATION_SCALE = .20


def _reference_extractor(*_args) -> torch.Tensor:
  raise RuntimeError("Go2+ARX5 gets its goals from the command task")


def _skip_model_artifact(_files: list[str]) -> None:
  """Use the checkpoints on disk while W&B records metrics locally."""


def _planar_exploration_directions(
  model: mujoco.MjModel, action_names: list[str], scale: torch.Tensor, offset: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  """Return planted-foot action bases for translation, lower height and pitch."""
  data = mujoco.MjData(model)
  joint_ids = [model.joint(f"robot/{name}").id for name in action_names]
  data.qpos[model.jnt_qposadr[joint_ids]] = offset.reshape(-1).cpu().numpy()
  mujoco.mj_forward(model, data)
  jac = np.zeros((3, model.nv))
  angular_jac = np.zeros_like(jac)
  basis = np.zeros((len(FEET), 3, len(action_names)), dtype=np.float32)
  foot_offsets = np.zeros((len(FEET), 3), dtype=np.float32)
  base_id = model.body("robot/base").id
  base_rotation = data.xmat[base_id].reshape(3, 3)
  action_scale = scale.reshape(-1).cpu().numpy()
  for i, (foot, geom) in enumerate(zip(FEET, FOOT_GEOMS, strict=True)):
    prefix = foot.removesuffix("_foot")
    cols = [action_names.index(f"{prefix}_{part}_joint") for part in ("hip", "thigh", "calf")]
    dofs = model.jnt_dofadr[[joint_ids[j] for j in cols]]
    geom_id = model.geom(f"robot/{geom}").id
    mujoco.mj_jacGeom(model, data, jac, angular_jac, geom_id)
    joint_delta = np.linalg.solve(jac[:, dofs], base_rotation)
    basis[i, :, cols] = joint_delta / action_scale[cols, None]
    foot_offsets[i] = (data.geom_xpos[geom_id] - data.xpos[base_id]) @ base_rotation
  x, _, z = foot_offsets.T
  pitch_direction = -z @ basis[:, 0] + x @ basis[:, 2]
  basis = torch.as_tensor(basis, device=scale.device)
  return (basis[:, :2], torch.as_tensor(foot_offsets[:, :2], device=scale.device),
          basis[:, 2].sum(dim=0), torch.as_tensor(pitch_direction, device=scale.device))


def planar_foot_velocity(velocity: torch.Tensor, feet_xy: torch.Tensor) -> torch.Tensor:
  """Compute the effect of the commanded base twist at each foot."""
  x, y = feet_xy.unbind(dim=1)
  yaw_tangent = torch.stack((-y, x), dim=1)
  return velocity[:, None, :2] + velocity[:, None, 2:3] * yaw_tangent


class PhaseExploration:
  """Sample a coordinated leg perturbation once per diagonal swing."""

  def __init__(
    self, actions: Go2PositionAction, scale: torch.Tensor, planar_directions: torch.Tensor,
    feet_xy: torch.Tensor, crouch_direction: torch.Tensor | None = None, pitch_direction: torch.Tensor | None = None,
  ):
    device = actions.raw_action.device
    num_envs, num_actions = actions.raw_action.shape
    self.arm_mask = actions.arm_mask
    self.diagonals = torch.tensor(TROT_DIAGONALS, device=device)
    self.pair_phase_offset = actions.raw_action.new_tensor((0.0, 0.5))
    self.enabled = torch.zeros(num_envs, dtype=torch.bool, device=device)
    self.planar_gain = torch.zeros(num_envs, device=device)
    self.planar_directions = planar_directions
    self.feet_xy = feet_xy
    self.crouch_direction = actions.raw_action.new_zeros(num_actions) if crouch_direction is None else crouch_direction
    self.pitch_direction = actions.raw_action.new_zeros(num_actions) if pitch_direction is None else pitch_direction
    self.stance_gain = actions.raw_action.new_zeros(num_envs)
    self.arm_offset = torch.zeros_like(actions.raw_action)
    self.episode_origin = actions.raw_action.new_zeros(num_envs, 3)
    self.swing_id = torch.full((num_envs, 2), -2.0, device=device)
    self.amplitude = torch.zeros_like(self.swing_id)
    self.lift_directions = actions.raw_action.new_zeros(len(FEET), num_actions)
    for foot, name in enumerate(FEET):
      leg = name.removesuffix("_foot")
      thigh = actions.target_names.index(f"{leg}_thigh_joint")
      calf = actions.target_names.index(f"{leg}_calf_joint")
      self.lift_directions[foot, thigh] = THIGH_TO_CALF_LIFT_RATIO
      self.lift_directions[foot, calf] = -1.0
    self.lift_directions /= scale

  def perturb(self, actions: torch.Tensor, command: torch.Tensor, root_pose: torch.Tensor) -> torch.Tensor:
    reset = command[:, ELAPSED] == 0
    enabled = torch.rand_like(command[:, ELAPSED]) < PHASE_EXPLORATION_PROBABILITY
    self.enabled = torch.where(reset, enabled, self.enabled)
    self.episode_origin = torch.where(reset[:, None], root_pose[:, :3], self.episode_origin)
    # The loaded robot drifts backward with lift alone. Use a stronger forward
    # perturbation at low speed, easing it at high speed to limit tipping.
    draw = torch.rand_like(self.planar_gain)
    requested = command[:, VEL]
    vx = requested[:, 0]
    turning_in_place = (requested[:, 2] != 0.0) & (requested[:, :2] == 0.0).all(dim=1)
    speed_blend = ((vx - 0.20) / (0.32 - 0.20)).clamp(0.0, 1.0)
    forward = torch.lerp(2.15 + 0.20 * draw, 1.35 + 0.25 * draw, speed_blend)
    walking_forward = vx > requested[:, 1].abs()
    translation_gain = torch.where(walking_forward, forward, 0.95 + 0.32 * draw)
    gain = torch.where(turning_in_place, 1.9 + 0.30 * draw, translation_gain)
    self.planar_gain = torch.where(reset, gain, self.planar_gain)
    walking, phase = gait_phase(command)
    cycle = phase[:, None] / tau + self.pair_phase_offset
    swing_id = (cycle - TROT_STANCE_FRACTION).floor()
    resample = reset[:, None] | (swing_id != self.swing_id)
    low, high = CALF_EXPLORATION_RAD
    amplitude = low + (high - low) * torch.rand_like(self.amplitude)
    self.amplitude = torch.where(resample, amplitude, self.amplitude)
    self.swing_id = swing_id

    height, _ = swing_targets(phase)
    active = self.enabled & walking
    lift = active[:, None] * (height / SWING_CLEARANCE_M)
    coordinated = (lift * self.amplitude[:, self.diagonals]) @ self.lift_directions
    foot_cycle = cycle[:, self.diagonals].remainder(1.0)
    stance = TROT_STANCE_FRACTION
    swing = ((foot_cycle - stance) / (1.0 - stance)).clamp(0.0, 1.0)
    # Grounded feet move back in the body frame. Swing feet return forward,
    # matching the stance velocity at toe-off and touchdown.
    shift_time = TROT_PERIOD * torch.where(
      foot_cycle < stance, 0.5 * stance - foot_cycle,
      -0.5 * stance + 3.0 * swing.square() - 2.0 * swing**3 - (1.0 - stance) * swing,
    )
    velocity = target_velocity(command)
    foot_velocity = self.planar_gain[:, None, None] * planar_foot_velocity(velocity, self.feet_xy)
    # Lift-only exploration drifts backward on the loaded asset. Center the
    # turning exploration around the initial position using measured sim pose.
    drift = quat_apply_yaw(quat_conjugate(root_pose[:, 3:7]), root_pose[:, :3] - self.episode_origin)
    centering = (-TURN_CENTERING_GAIN * drift[:, :2]).clamp(
      -TURN_CENTERING_LIMIT_M_S, TURN_CENTERING_LIMIT_M_S,
    )
    yaw_ramp = velocity[:, 2].abs() / requested[:, 2].abs().clamp_min(1.0e-6)
    centering[:, 0] += TURN_FORWARD_COMPENSATION_M_S * yaw_ramp
    foot_velocity += (turning_in_place[:, None] * centering)[:, None, :]
    xy = active[:, None, None] * shift_time[:, :, None] * foot_velocity
    planar = torch.einsum(
      "efk,fka->ea", xy.clamp(-MAX_PLANAR_EXPLORATION_M, MAX_PLANAR_EXPLORATION_M),
      self.planar_directions,
    )
    manipulators = command[:, USE_GRIPPER] > 0
    explore_stance = torch.rand_like(draw) < STANCE_EXPLORATION_PROBABILITY
    stance_gain = (.4 + .3 * torch.rand_like(draw)) * explore_stance
    self.stance_gain = torch.where(reset, stance_gain, self.stance_gain)
    target_height, target_pitch = gripper_body_reference(command).unbind(dim=1)
    _, pitch, _ = euler_xyz_from_quat(root_pose[:, 3:7])
    down = (root_pose[:, 2] - target_height).clamp(-.05, .05)
    turn = (target_pitch - wrap_to_pi(pitch)).clamp(-.12, .12)
    offset = down[:, None] * self.crouch_direction + turn[:, None] * self.pitch_direction
    stance = (self.stance_gain * command[:, EE_POSTURE] * manipulators)[:, None] * offset
    arm_offset = ARM_EXPLORATION_ACTION * (2.0 * torch.rand_like(actions) - 1.0)
    self.arm_offset = torch.where(reset[:, None], arm_offset * self.arm_mask, self.arm_offset)
    arms = (gripper_progress(command) * manipulators)[:, None] * self.arm_offset
    carry = command[:, USE_CARRY] > 0
    held = self.arm_mask & ~(manipulators | carry)[:, None]
    noise = torch.randn_like(actions).masked_fill(held, 0.0)
    gain = torch.where(carry, .45, 1.)[:, None]
    return actions + gain * (COLLECTION_ACTION_NOISE_STD * noise + coordinated + planar) + stance + arms


class PayloadMassSpec(SimContextSpec):
  """Tell the dynamics and critic the load inertia for the current episode."""

  name, dim = "payload_mass", 1

  def bind(self, env):
    entity = env.scene.entities.get(PAYLOAD)
    self.body = None if entity is None else int(entity.indexing.body_ids[0])
    return [(0., WRIST_LOAD_MAX_KG if self.body is None else PAYLOAD_MAX_MASS_KG)]

  def read(self, env):
    term = env.command_manager.get_term(TASK)
    if self.body is None:
      return term.wrist_load[:, None]
    return env.sim.model.body_mass[:, self.body:self.body + 1] * term.carry_episode[:, None]


class LoadFineTuneHead(nn.Linear):
  """A linear action head with a training-only reference and an update bound."""

  unloaded: torch.Tensor | None = None
  retention_loss: torch.Tensor | None = None

  def __init__(self, in_features: int, out_features: int):
    super().__init__(in_features, out_features)
    self.register_buffer("reference_weight", torch.empty_like(self.weight), persistent=False)
    self.register_buffer("reference_bias", torch.empty_like(self.bias), persistent=False)
    self.register_buffer("feature_norm_bound", torch.zeros(()), persistent=False)

  @torch.no_grad()
  def set_reference(self, last_norm: nn.LayerNorm) -> None:
    self.reference_weight.copy_(self.weight)
    self.reference_bias.copy_(self.bias)
    # LayerNorm's normalized vector has L2 norm at most sqrt(width), and
    # the following GELU cannot increase the norm.
    self.feature_norm_bound.copy_(
      sqrt(self.in_features) * last_norm.weight.abs().amax() + last_norm.bias.norm(),
    )

  def forward(self, features: torch.Tensor) -> torch.Tensor:
    if self.unloaded is not None:
      change = F.linear(
        features.detach(), self.weight - self.reference_weight, self.bias - self.reference_bias,
      )
      self.retention_loss = LOAD_EMPTY_ACTION_WEIGHT * change.square().mean(dim=-1) * self.unloaded
    return super().forward(features)

  @torch.no_grad()
  def project_update(self) -> None:
    weight_change = self.weight - self.reference_weight
    bias_change = self.bias - self.reference_bias
    max_change = weight_change.norm(dim=1) * self.feature_norm_bound + bias_change.abs()
    scale = (LOAD_ACTION_DEVIATION / max_change.clamp_min(1e-9)).clamp_max(1.)
    self.weight.copy_(self.reference_weight + scale[:, None] * weight_change)
    self.bias.copy_(self.reference_bias + scale * bias_change)


class Go2LoadActor(MultiEncoderAE):
  def auxiliary_loss(self) -> torch.Tensor:
    head = self.decoder[-1]
    if head.retention_loss is not None:
      return head.retention_loss
    return super().auxiliary_loss()

  def auxiliary_stats(self) -> dict[str, torch.Tensor]:
    loss = self.decoder[-1].retention_loss
    return {"empty_action_loss": loss.detach().mean()} if loss is not None else {}


class Go2PolicyLearner(ActorCriticPolicyLearner):
  warmup = False
  update_count = 0
  load_head: LoadFineTuneHead | None = None

  def _train_batch(self, start: TensorDict) -> dict[str, torch.Tensor]:
    head = self.load_head
    if head is None:
      return super()._train_batch(start)
    head.unloaded = ~self.wm_env.loaded_episodes(start["sim_ctx"])
    try:
      metrics = super()._train_batch(start)
      head.project_update()
      return metrics
    finally:
      head.unloaded = head.retention_loss = None

  def _bootstrap(self, obs, survival, term_prob):
    value = super()._bootstrap(obs, survival, term_prob)
    if self.load_head is not None:
      value = torch.where(self.wm_env.loaded_episodes(self.wm_env.sim_ctx), value, value.detach())
    return value

  def update(self, starts):
    if self.warmup:
      return {"Policy/actor_updates": 0}
    if self.update_count == 0:
      print(f"[INFO] Starting first actor–critic update (batch={self.cfg.batch_size}, horizon={self.cfg.horizon}).",
            flush=True)
    metrics = super().update(starts)
    self.update_count += 1
    if self.update_count == 1:
      print("[INFO] First actor–critic update completed.", flush=True)
    return {**metrics, "Policy/actor_updates": self.update_count}


class Go2WorldModelEnv(WorldModelEnv):
  """Task-specific reward, termination and command state over upstream dynamics."""

  def __init__(
    self,
    dynamics: Dynamics,
    representation: GenCoordRepresentation,
    termination_softness: float,
    foot_geometry: tuple[torch.Tensor, torch.Tensor],
    arm_mask: torch.Tensor,
    action_limits: torch.Tensor,
    command_term: Go2Command,
    reward_weights: dict[str, float],
    sim_context: SimContext,
  ):
    self.dynamics = dynamics
    self.representation = representation
    self.history_length = 1
    self.reward_weights = reward_weights
    self.max_step_reward = sum(max(0.0, weight) for weight in reward_weights.values()) * representation.dt
    if termination_softness <= 0.0:
      raise ValueError("termination_softness needs to be positive")
    self.termination_softness = termination_softness
    self.foot_geometry = foot_geometry
    self.arm_mask = arm_mask
    self.action_limits = action_limits
    self.leg_ids = (~arm_mask).nonzero(as_tuple=True)[0]
    self.arm_ids = arm_mask.nonzero(as_tuple=True)[0]
    self.standing_std = command_term.standing_std
    self.walking_std = command_term.walking_std
    data = command_term.robot.data
    self.default_joint_pos = data.default_joint_pos[0, command_term.leg_ids]
    self.soft_joint_limits = data.soft_joint_pos_limits[0, command_term.leg_ids]
    self.arm_joint_limits = data.soft_joint_pos_limits[0, command_term.arm_ids]
    self.with_payload = "carry_stability" in self.reward_weights
    self.load_columns = sim_context.find(PayloadMassSpec.name) if command_term.cfg.load_finetune else None
    self.sim_context = sim_context

  def loaded_episodes(self, context: torch.Tensor) -> torch.Tensor:
    columns = self.load_columns
    assert columns is not None
    load = self.sim_context.denormalize(context, columns)
    return load.squeeze(-1) > 1e-6

  def reset(self, batch: TensorDict) -> TensorDict:
    full = batch["state"]
    self.aux_state = self.representation.extract_aux_state(full).detach()
    self.rep_state = self.representation.represent(full).detach()
    self.joint_state = self.representation.joint_state(self.rep_state)
    self.last_actions = batch["prev_action"].detach()
    self.previous_applied = batch["prev_applied"].detach()
    self.sim_ctx = batch["sim_ctx"]
    self.command = batch["command"]
    if self.with_payload:
      _, _, lin, ang, q, qd = decompose_rep_state(self.rep_state)
      root_p, root_q = self.aux_state[:, :3], self.aux_state[:, 3:7]
      _, _, velocity, _ = self.representation.fk(
        root_p, root_q, q, quat_apply(root_q, lin), quat_apply(root_q, ang), qd,
      )
      self.previous_tcp_velocity = velocity[:, -1]
    self._update_observations()
    return self.get_observations()

  def _update_observations(self) -> None:
    self._wm_goal_obs = goal_features(
      self.command, self.representation.dt, self.last_actions, self.previous_applied, self.aux_state[:, :7],
    )
    self._task_goal_obs = {TASK: self._wm_goal_obs}
    self._latest_sensor = self._synth_sensor()

  def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor]:
    gripper_active = self.command[:, USE_GRIPPER] > 0
    carrying = self.command[:, USE_CARRY] > 0
    actions = constrain_joint_actions(actions, self.arm_mask, self.action_limits, gripper_active, carrying)
    applied_actions = self.last_actions
    self.aux_state, self.rep_state = self.dynamics(
      self.rep_state, applied_actions, self.aux_state, self.sim_ctx,
    )
    self.joint_state = self.representation.joint_state(self.rep_state)
    dt = self.representation.dt
    height, gravity, lin, ang, q, qd = decompose_rep_state(self.rep_state)
    root_pos, root_quat = self.aux_state[:, :3], self.aux_state[:, 3:7]
    self.command = update_heading(advance(self.command, dt), root_quat)
    pos, quat, lin_w, ang_w = self.representation.fk(
      root_pos, root_quat, q, quat_apply(root_quat, lin), quat_apply(root_quat, ang), qd,
    )
    gripper_p, gripper_q = pos[:, -1], quat[:, -1]
    gripper_v = lin_w[:, -1]
    gripper_twist = torch.cat((gripper_v, ang_w[:, -1]), dim=-1)
    pos, quat = pos[:, :-1], quat[:, :-1]
    lin_w, ang_w = lin_w[:, :-1], ang_w[:, :-1]
    planar, yaw = locomotion_tracking_scores(self.command, lin, ang)
    walking, phase = gait_phase(self.command)
    offsets, radii = self.foot_geometry
    offset_w = quat_apply(quat, offsets.expand_as(pos))
    foot_position = pos + offset_w
    foot_height = foot_position[..., 2] - radii
    foot_velocity = lin_w + torch.linalg.cross(ang_w, offset_w)
    contact = contact_probability(foot_height)
    support_contact = ((.018 - foot_height) / .014).clamp(0.0, 1.0)
    legs = q[:, self.leg_ids]
    scores = {
      "track_planar_velocity": planar,
      "track_yaw_rate": yaw,
      "body_orientation": (~gripper_active) * orientation_cost(gravity),
      "turn_drift": turn_drift_cost(self.command, root_pos),
      "joint_posture": (~gripper_active) * posture_score(
        walking, legs, self.default_joint_pos, self.standing_std, self.walking_std,
      ),
      "joint_pos_limits": joint_limit_cost(legs, self.soft_joint_limits)
        + (gripper_active | carrying) * joint_limit_cost(q[:, self.arm_ids], self.arm_joint_limits),
      "swing_clearance": walking * swing_clearance_cost(phase, foot_height),
      "gait_contact": walking * gait_contact_cost(phase, contact),
      "foot_slip": locomotion_slip_cost(self.command, foot_velocity, contact),
      "stand_stability": stand_stability_cost(self.command, foot_position[..., :2], support_contact),
      "action_rate": action_rate_cost(actions, applied_actions),
      "track_gripper": gripper_tracking(self.command, gripper_p, gripper_q),
      "gripper_base_drift": gripper_base_drift(self.command, root_pos, root_quat),
      "gripper_support": gripper_support_cost(self.command, foot_position[..., :2], foot_velocity, support_contact),
      "gripper_posture": gripper_posture_cost(self.command, root_pos[:, 2], gravity),
    }
    if self.with_payload:
      smoothness = carry_stability_cost(gripper_p, gripper_twist, self.previous_tcp_velocity, dt)
      steady = carrying & (self.command[:, ELAPSED] > CARRY_SEATING_S)
      scores["carry_stability"] = steady * smoothness
      self.previous_tcp_velocity = gripper_v
    reward = sum(self.reward_weights[name] * value for name, value in scores.items())
    term_prob = torch.sigmoid(
      failure_margin(height.squeeze(-1), -gravity[:, 2], gripper_active) / self.termination_softness,
    )
    if self.load_columns is not None:
      loaded = self.loaded_episodes(self.sim_ctx)
      # The critic still sees real returns for both groups. Only loaded
      # trajectories can change the actor via the task return.
      reward = torch.where(loaded, reward, reward.detach())
      term_prob = torch.where(loaded, term_prob, term_prob.detach())
    self.previous_applied = applied_actions
    self.last_actions = actions
    self._update_observations()
    return self.get_observations(), dt * reward, term_prob


class Go2Runner(SuperMimicRunner):
  """Use the official run loop with a motion-free physics collection adapter."""

  def run(self) -> None:
    if self.policy_warmup_steps:
      print(f"[INFO] World-model warmup: {self.policy_warmup_steps} collection steps before actor updates.",
            flush=True)
    # The upstream callback queries remote artifact versions, even in offline mode.
    # Suppress that callback for this task so saves never wait for a network retry.
    with patch("supermimic.runners.supermimic_runner.log_model_artifact", new=_skip_model_artifact):
      super().run()
    print("[INFO] Training complete. Local checkpoints saved.", flush=True)

  def _init_common(self) -> None:
    env = self.env.unwrapped
    robot = env.scene["robot"]
    obs, _ = self.env.reset()
    if self.cfg.actor_obs != "rep_state" or self.cfg.history_length != 1:
      raise ValueError("The pilot uses the upstream single-frame rep_state mode")
    action_dim = self.env.num_actions
    action_term = env.action_manager.get_term("joints")
    assert isinstance(action_term, Go2PositionAction)
    policy_names = [name for name in robot.joint_names if name not in JAW_SLIDES]
    if action_dim != 18 or list(action_term.target_names) != policy_names:
      raise ValueError("The 18 action columns must follow the simulated hinge order")
    policy_ids = action_term.target_ids
    self.action_term = action_term
    self.command_term = env.command_manager.get_term(TASK)
    warmup = WORLD_MODEL_WARMUP_STEPS if self.command_term.cfg.whole_body else COLD_START_WARMUP_STEPS
    self.policy_warmup_steps = warmup if self.cfg.max_iterations > warmup else 0
    self.collection_iterations = 0
    self._precision_samples = torch.zeros(2, 2, device=self.device)
    self._precision_hits = torch.zeros(2, 2, device=self.device)
    self._precision_slide = torch.zeros(self.env.num_envs, len(FOOT_GEOMS), device=self.device)
    self.reward_weights = {name: term.weight for name, term in env.cfg.rewards.items()}
    model = env.sim.mj_model
    geom_ids = [model.geom(f"robot/{name}").id for name in FOOT_GEOMS]
    self.foot_geometry = (
      torch.tensor(model.geom_pos[geom_ids], device=env.device, dtype=torch.float32),
      torch.tensor(model.geom_size[geom_ids, 0], device=env.device, dtype=torch.float32),
    )
    rep = create_representation(
      "gencoord", obs["full_state"].shape[-1], action_dim, env.step_dt,
      env.cfg.decimation, robot.data.default_joint_pos[0, policy_ids], "rep_state",
    ).to(self.device)
    assert isinstance(rep, GenCoordRepresentation)
    rep.fk = ForwardKinematics(
      env.sim.mj_model, robot.indexing.body_ids, robot.indexing.joint_q_adr[policy_ids],
      torch.tensor([robot.body_names.index(name) for name in (*FEET, "end_effector")], device=env.device),
      device=self.device,
    )
    self._representation = rep
    command_cfg = self.command_term.cfg
    if self.command_term.payload is not None or command_cfg.whole_body or command_cfg.eval_wrist_load_kg is not None:
      specs: list[SimContextSpec] = [FootFrictionSpec(), PayloadMassSpec()]
      self._sim_context = SimContext(specs, [r for spec in specs for r in spec.bind(env)]).to(self.device)
    else:
      self._sim_context = SimContext.from_env(env)
    scale, offset = extract_action_scale_offset(self.env)
    planar_directions, feet_xy, crouch_direction, pitch_direction = _planar_exploration_directions(
      model, policy_names, scale, offset,
    )
    self.exploration = PhaseExploration(action_term, scale, planar_directions, feet_xy, crouch_direction, pitch_direction)
    self._dynamics = Dynamics(
      rep, action_dim, self._sim_context.output_dim, scale, offset,
      hidden_dims=self.cfg.dynamics_hidden_dims,
    ).to(self.device)
    self._num_actions = action_dim
    self._num_goals = GOAL_OBS_SIZE + 2 * action_dim
    self._wm = WorldModel(rep, self._dynamics, self._sim_context, self._num_goals, action_dim)
    self.action_manager = env.action_manager
    self.replay_buffer = ReplayBuffer(
      schema={
        "state": FieldSpec(rep.full_state_dim),
        "action": FieldSpec(action_dim),
        "prev_action": FieldSpec(action_dim),
        "prev_applied": FieldSpec(action_dim),
        "command": FieldSpec(GOAL_SIZE),
        "terminated": FieldSpec(dtype=torch.bool),
        "truncated": FieldSpec(dtype=torch.bool),
        "sim_ctx": FieldSpec(self._sim_context.output_dim),
      },
      buffer_size=self.cfg.buffer_size, num_envs=self.env.num_envs, device=self.device,
    )
    self.world_model_learner = WorldModelLearner(
      self._dynamics, rep, self.cfg.wm, device=self.device,
    )
    self._pending_norm_updates = []
    self._sim_history = None

  def _init_policy(self) -> None:
    self._representation: GenCoordRepresentation
    load_finetune = self.command_term.cfg.load_finetune
    actor_type = Go2LoadActor if load_finetune else MultiEncoderAE
    actor = actor_type(
      obs_dim=self._representation.rep_state_dim,
      action_dim=self._num_actions,
      task_specs=[TaskSpec(TASK, self._num_goals, _reference_extractor)],
      slot_mix={TASK: 1.0},
      latent_dim=self.cfg.latent_dim,
      hidden_dims=self.cfg.actor_hidden_dims,
      latent_bc_weight=0.0,
      history_length=1,
    ).to(self.device)
    if load_finetune:
      output = actor.decoder[-1]
      actor.decoder[-1] = LoadFineTuneHead(output.in_features, output.out_features).to(self.device)
    critic = build_mlp(
      self._representation.rep_state_dim + self._num_goals + self._sim_context.output_dim,
      self.cfg.critic_hidden_dims, output_dim=1,
    ).to(self.device)
    world = Go2WorldModelEnv(
      self._dynamics, self._representation, self.cfg.termination_softness,
      foot_geometry=self.foot_geometry, arm_mask=self.action_term.arm_mask,
      action_limits=self.action_term.action_limits,
      command_term=self.command_term,
      reward_weights=self.reward_weights,
      sim_context=self._sim_context,
    )
    if torch.device(self.device).type == "cuda":
      world.reset = torch.compile(world.reset)
      world.step = torch.compile(world.step)
    self.wm_env = world
    policy_cfg = self.cfg.policy
    if not isinstance(policy_cfg, ActorCriticPolicyLearnerCfg):
      raise TypeError("The Go2 trial uses the official actor-critic learner")
    self.policy_learner = Go2PolicyLearner(
      actor, critic, world, policy_cfg, device=self.device,
    )
    self._normalization_floors = ()
    if not self.command_term.cfg.whole_body:
      self._normalization_floors = self._cold_start_floors(actor)

  def prepare_load_finetune(self, checkpoint: Path) -> None:
    learner = self.policy_learner
    actor = learner.actor
    head = actor.decoder[-1]
    actor.requires_grad_(False)
    head.requires_grad_(True)
    head.set_reference(actor.decoder[-3])
    learner.load_head = head
    learner.actor_params = list(head.parameters())
    learner.actor_optimizers = build_optimizers(
      [head], learner.cfg.lr, betas=(.9, learner.cfg.beta2), device=self.device,
    )

    # Older checkpoints omitted the wrist context. Start its new input column
    # at zero so the old predictions are preserved until data teaches it.
    world_path, critic_path = (checkpoint.with_name(name) for name in ("world_model.pt", "critic.pt"))
    if world_path.is_file() and critic_path.is_file():
      world = torch.load(world_path, map_location=self.device, weights_only=True)
      critic = torch.load(critic_path, map_location=self.device, weights_only=True)
      for module, state, key in (
        (self._dynamics, world["dynamics"], "mlp.0.weight"),
        (learner.critic, critic, "0.weight"),
      ):
        old = state[key]
        if old.shape[1] + 1 == module.state_dict()[key].shape[1]:
          state[key] = F.pad(old, (0, 1))
        module.load_state_dict(state)
      print("[INFO] Loaded the source dynamics and critic for load fine-tuning.", flush=True)
    else:
      print("[INFO] Source dynamics or critic missing. Using the world-model warmup.", flush=True)

  def _update_actor_normalization(self, actor_inputs: tuple[TensorDict, ...]) -> None:
    if not self.command_term.cfg.load_finetune:
      super()._update_actor_normalization(actor_inputs)

  def _cold_start_floors(self, actor: MultiEncoderAE) -> tuple:
    # Long stretches of inactive arm features give near-zero empirical
    # variance. Bound the scaling when those channels start receiving data.
    goal = actor.goal_normalizers[TASK]
    goal_floor = torch.zeros_like(goal._std)
    goal_floor[:, :2] = .25
    preview = goal_floor[:, 2:GOAL_OBS_SIZE - 4].view(-1, 12)
    preview[:, 3:6] = .12
    preview[:, 6:] = .25
    arm = self.action_term.arm_mask
    n = arm.numel()
    start = GOAL_OBS_SIZE - 2
    goal_floor[:, start:start + n] = .20 * arm
    goal_floor[:, start + n:start + 2 * n] = .20 * arm
    goal_floor[:, -2] = .25
    state_floor = torch.zeros_like(actor.obs_normalizer._std)
    position, velocity = rep_state_offsets(n)
    state_floor[:, position:position + n] = .08 * arm
    state_floor[:, velocity:velocity + n] = .25 * arm
    return (
      (goal, goal_floor), (actor.obs_normalizer, state_floor),
      (self._dynamics.state_normalizer, state_floor), (self._dynamics.action_normalizer, .08 * arm),
    )

  @torch.no_grad()
  def _flush_normalization(self) -> None:
    super()._flush_normalization()
    for normalizer, floor in self._normalization_floors:
      torch.maximum(normalizer._std, floor, out=normalizer._std)

  def actor_input(self, obs: TensorDict) -> TensorDict:
    state = obs["full_state"]
    rep = self._representation.represent(state)
    features = goal_features(
      obs["goal"], self._representation.dt, self.action_term.raw_action, self.action_term.applied_action, state[:, :7],
    )
    if not self.action_term.carry_control_enabled:
      features[:, -2] = 0.0
    return build_actor_obs_td({TASK: features}, rep.unsqueeze(1))

  def _record_precision(self, command: torch.Tensor) -> None:
    term = self.command_term
    second, progress = gripper_segment(command)
    holding = (command[:, USE_GRIPPER] > 0) & (progress >= 1.0)
    floor = torch.where(second, command[:, EE_NEXT_GROUND], command[:, EE_NEAR_GROUND]) > 0
    groups = torch.stack((holding & ~floor, holding & floor), dim=1)
    position_sq, rotation_sq = gripper_error(command, *term.gripper_pose())
    errors = torch.stack((position_sq, rotation_sq), dim=1)
    gates = term.precision_gates.gather(1, term.precision_levels.T).T
    scales = term.precision_widths.gather(1, term.precision_levels.T).T
    command_widths = command[:, EE_HOLD_WIDTH].reshape(-1, 2, 2)
    eligible = groups[:, :, None] & (command_widths == scales)
    feet = self.env.unwrapped.scene[FEET_CONTACT].data.force[:, term.foot_contact_order, 2]
    loaded = feet.abs() >= 5.0
    active = command[:, USE_GRIPPER] > 0
    self._precision_slide.masked_fill_((~active | (command[:, ELAPSED] <= 0.))[:, None], 0.)
    speed = term.robot.data.geom_lin_vel_w[:, term.foot_ids, :2].norm(dim=-1)
    self._precision_slide += speed * loaded * active[:, None] * self.env.unwrapped.step_dt
    foot_drift = (term.foot_anchor(torch.arange(len(command), device=command.device)) - command[:, FOOT_START])
    foot_drift = foot_drift.reshape(len(command), -1, 2).norm(dim=-1).amax(dim=1)
    supported = loaded.all(dim=1) & (foot_drift <= .06) & (self._precision_slide.amax(dim=1) <= .04)
    close = errors[:, None, :] <= gates[None].square()
    self._precision_samples += eligible.sum(dim=0)
    self._precision_hits += (eligible & close & supported[:, None, None]).sum(dim=0)
    if self.collection_iterations % 256 == 0:
      enough = self._precision_samples >= 128
      passing = self._precision_hits >= .75 * self._precision_samples
      promoted = enough & passing & (term.precision_levels < term.precision_gates.shape[1] - 1)
      term.precision_levels.add_(promoted)
      if promoted.any().item():
        width = term.precision_widths.gather(1, term.precision_levels.T).T.tolist()
        print(f"[INFO] Gripper hold precision (position m, rotation rad): regular {width[0]}, floor {width[1]}")
      self._precision_samples.zero_()
      self._precision_hits.zero_()

  def step(self) -> int:
    progress = self.collection_iterations / max(1, self.cfg.max_iterations - 1)
    cfg = self.command_term.cfg
    training = training_curriculum(progress, whole_body=cfg.whole_body, load_finetune=cfg.load_finetune)
    self.command_term.training = training
    self.policy_learner.warmup = self.collection_iterations < self.policy_warmup_steps
    if training.workspace > 0.0 and self.collection_iterations % WORKSPACE_REFRESH_STEPS == 0:
      self.command_term.refresh_workspace()
    self.collection_iterations += 1
    with torch.inference_mode():
      obs = self.env.get_observations()
      if not cfg.load_finetune and progress >= .15 and training.gripper_fraction > 0.:
        self._record_precision(obs["goal"])
      actor_obs = self.actor_input(obs)
      actions = self.policy_learner.actor(actor_obs)
      explored = self.exploration.perturb(actions, obs["goal"], obs["full_state"][:, :7])
      actions = actions.lerp(explored, LOAD_EXPLORATION_SCALE) if cfg.load_finetune else explored
      # With the one-step delay, this queue entry is the action applied in this transition.
      previous_actions = self.action_term.raw_action.clone()
      wrist_load = self.command_term.wrist_load.clone() if self.command_term.cfg.whole_body else None
      fields = {
        "state": obs["full_state"].clone(),
        "command": obs["goal"].clone(),
        "action": previous_actions,
        "prev_action": previous_actions,
        "prev_applied": self.action_term.applied_action.clone(),
        "sim_ctx": self._sim_context.read(self.env.unwrapped),
      }
      _, rewards, dones, extras = self.env.step(actions)
      done = dones.bool()
      truncated = extras["time_outs"]
      terminated = done & ~truncated
      self.replay_buffer.insert(TensorDict(
        {**fields, "terminated": terminated, "truncated": truncated},
        batch_size=[self.env.num_envs],
      ))
      log = extras["log"]
      log["Reward/mean_per_sim_second"] = rewards.mean() / self.env.unwrapped.step_dt
      log["Episodes/completions_per_step"] = truncated.float().sum()
      log["Episodes/failures_per_step"] = terminated.float().sum()
      if wrist_load is not None:
        loaded = wrist_load > 0.
        log["Carry/active_fraction"] = (loaded & (fields["command"][:, USE_VEL] > 0.)).float().mean()
        log["Gripper/active_fraction"] = fields["command"][:, USE_GRIPPER].mean()
        log["Carry/mean_wrist_load_kg"] = wrist_load.mean()
        if cfg.load_finetune:
          log["Load/active_fraction"] = loaded.float().mean()
          log["Load/active_gripper_fraction"] = (loaded & (fields["command"][:, USE_GRIPPER] > 0.)).float().mean()
      self._pending_norm_updates.append((fields["state"], fields["action"], actor_obs.detach()))
      # All actual resets end the episode statistics. Replay still treats
      # command completion and physical failure separately.
      self.logger.process_env_step(rewards, done, extras)

    self._flush_normalization()
    return self.env.num_envs

  def _init_wandb(self, log_dir: Path) -> None:
    wandb.init(
      project=self.cfg.wandb_project, name=self.cfg.run_name, dir=str(log_dir),
      mode="disabled" if getenv("WANDB_MODE") == "disabled" else "offline",
    )
    torch.save(self.policy_learner.actor.state_dict(), log_dir / "actor_initial.pt")
