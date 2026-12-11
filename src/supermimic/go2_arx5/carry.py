"""Physical payload and differentiable transport costs for the Go2 task."""

import mujoco
import torch
from mjlab.entity import EntityCfg

PAYLOAD = "payload"
JAW_CONTACT = "jaw_payload"
PAYLOAD_MASS_KG = .080
PAYLOAD_MAX_MASS_KG = .28
WRIST_LOAD_MAX_KG = .20
PAYLOAD_RADIUS_M = .021
PAYLOAD_HALF_HEIGHT_M = .085
PAYLOAD_TCP_OFFSET_M = -.038
PAYLOAD_TILT_RAD = (.52, 1.57)
PAYLOAD_MIN_CLEARANCE_M = .065
CARRY_SEATING_S = .45
CARRY_ARM_ACTION_LIMIT = .48  # 0.12 rad at the existing 0.25 rad/action scale
CARRY_ARM_ACTION_GAIN = .35
# Each load is tested with both signs of the same off-axis disturbance.
ROBUST_TWISTS = (
  ("stand", (0., 0., 0.)),
  ("forward", (.23, 0., 0.)),
  ("backward", (-.20, 0., 0.)),
  ("left", (0., .19, 0.)),
  ("right", (0., -.19, 0.)),
  ("turn_left", (0., 0., .55)),
  ("turn_right", (0., 0., -.55)),
  ("arc", (.20, 0., .34)),
)
ROBUST_MASS_KG = (0., .08, .18, .28)
ROBUST_PUSH_SIGNS = (0., -1., 1.)
ROBUST_DURATION_S = 9.
ROBUST_PUSH_TIME_S = 3.0
ROBUST_PUSH_DELTA_M_S = .30
ROBUST_CASES = len(ROBUST_TWISTS) * len(ROBUST_MASS_KG) * len(ROBUST_PUSH_SIGNS)


def payload_entity() -> EntityCfg:
  def make_spec():
    return mujoco.MjSpec.from_string(f"""
      <mujoco><worldbody><body name="cylinder">
        <freejoint name="free"/>
        <geom name="object_collision" type="cylinder"
              size="{PAYLOAD_RADIUS_M} {PAYLOAD_HALF_HEIGHT_M}" mass="{PAYLOAD_MASS_KG}"
              rgba=".045 .78 .56 1" contype="1" conaffinity="1" condim="4"
              friction=".95 .008 .0004" solref=".012 1"/>
      </body></worldbody></mujoco>
    """)

  return EntityCfg(spec_fn=make_spec, init_state=EntityCfg.InitialStateCfg(pos=(0., 100., .086)))


def robust_case_indices(ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  mass = ids % len(ROBUST_MASS_KG)
  twist = (ids // len(ROBUST_MASS_KG)) % len(ROBUST_TWISTS)
  push = (ids // (len(ROBUST_MASS_KG) * len(ROBUST_TWISTS))) % len(ROBUST_PUSH_SIGNS)
  return twist, mass, push


def cylinder_bottom(centre_z: torch.Tensor, axis_z: torch.Tensor) -> torch.Tensor:
  axis_z = axis_z.abs().clamp_max(1.0)
  # Keep a finite derivative for an exactly vertical cylinder.
  radial = (1.0 - axis_z.square()).clamp_min(1e-8).sqrt()
  return centre_z - PAYLOAD_HALF_HEIGHT_M * axis_z - PAYLOAD_RADIUS_M * radial


def carry_stability_cost(
  tcp: torch.Tensor, twist: torch.Tensor,
  previous_linear: torch.Tensor, dt: float,
) -> torch.Tensor:
  """Discourage a low or rapidly moving wrist while walking with a load."""
  low = ((.21 - tcp[..., 2]).clamp_min(0.) / .07).square()
  vertical = ((twist[..., 2].abs() - .035).clamp_min(0.) / .20).square()
  tilt_rate = ((twist[..., 3:5].norm(dim=-1) - .20).clamp_min(0.) / 1.2).square()
  acceleration = (twist[..., :3] - previous_linear).norm(dim=-1) / dt
  bump = ((acceleration - 2.5).clamp_min(0.) / 5.).square()
  return low.clamp_max(4.) + .35 * vertical.clamp_max(4.) + .20 * tilt_rate.clamp_max(4.) + .15 * bump.clamp_max(4.)
