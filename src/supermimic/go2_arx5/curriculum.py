"""Command sampling schedules for the same Go2 whole-body training task."""

from dataclasses import dataclass

from supermimic.go2_arx5.carry import WRIST_LOAD_MAX_KG


@dataclass(frozen=True)
class TrainingCurriculum:
  locomotion: float
  workspace: float
  gripper_fraction: float
  wrist_load_fraction: float
  wrist_load_kg: float
  wrist_load_min_kg: float = 0.


def _ramp(progress: float, start: float, finish: float) -> float:
  return min(1., max(0., (progress - start) / (finish - start)))


def training_curriculum(
  progress: float, *, whole_body: bool, load_finetune: bool = False,
) -> TrainingCurriculum:
  """Set probabilities for new episodes. Existing commands run to completion."""
  if load_finetune:
    # Keep empty episodes for action retention and vary the mass on loaded ones.
    max_load = .08 + (WRIST_LOAD_MAX_KG - .08) * _ramp(progress, 0., .40)
    return TrainingCurriculum(1., 1., .30, .50, max_load, wrist_load_min_kg=.02)
  motion = _ramp(progress, .15, .50)
  if not whole_body:
    return TrainingCurriculum(motion, 0., 0., 0., 0.)

  load = _ramp(progress, .30, .65)
  return TrainingCurriculum(
    locomotion=motion,
    workspace=motion,
    gripper_fraction=.30,
    wrist_load_fraction=.18 * load,
    wrist_load_kg=WRIST_LOAD_MAX_KG * load,
  )
