"""MuJoCo vehicle, wrist and head RGB-D, and the existing SuperMimic actor."""

from dataclasses import dataclass
import io
from math import ceil, radians, tan
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.entity import EntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from PIL import Image
from scipy.spatial.transform import Rotation

from supermimic.go2_arx5.reach import GRIPPER_EVAL_TARGETS
from supermimic.go2_arx5.runner import Go2Runner
from supermimic.go2_arx5.task import (
    DURATION, EE_HOLD, FEET_CONTACT, GOAL_SIZE, HEADING, RAMP_DURATION, START_HEADING,
    USE_CARRY, USE_VEL, VEL, actor_supports_carry, make_env_cfg,
)
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg
from supermimic.scripts.train_utils import create_env

RADIUS, HALF_HEIGHT = .035, .085
JAW_CONTACT = "jaw_object"
SIZE = 720
URDF = Path(__file__).resolve().parents[1] / 'assets/robot/go2_arx5_wbc.urdf'


@dataclass
class Capture:
    image_id: str
    role: str
    step: int
    rgb: np.ndarray
    depth: np.ndarray
    optical_to_world: np.ndarray
    position: np.ndarray
    focal: float
    path: Path

    def project(self, u: int, v: int) -> np.ndarray:
        d = self.depth[v, u]
        uv = np.column_stack(((np.asarray(u) - (SIZE - 1) / 2) * d / self.focal,
                              -(np.asarray(v) - (SIZE - 1) / 2) * d / self.focal, -d))
        return (uv @ self.optical_to_world.T + self.position).squeeze()


def prop_spec():
    return mujoco.MjSpec.from_string(f'''<mujoco><worldbody><body name="item">
      <freejoint name="free"/><geom name="object_collision" type="cylinder"
        size="{RADIUS} {HALF_HEIGHT}" mass=".080" rgba=".045 .78 .56 1"
        contype="1" conaffinity="1" condim="4" friction=".95 .008 .0004" solref=".012 1"/>
    </body></worldbody></mujoco>''')


def signed_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Scene:
    def __init__(self, actor, output, *, seed=43, record=True, initialize=True):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        cfg = make_env_cfg(URDF, evaluation=True, eval_suite='gripper', visual=True)
        cfg.seed, cfg.auto_reset = seed, False
        cfg.scene.entities['prop'] = EntityCfg(
            init_state=EntityCfg.InitialStateCfg(pos=(1.105, .042, .086)), spec_fn=prop_spec,
        )
        cfg.scene.sensors += (ContactSensorCfg(
            name=JAW_CONTACT, primary=ContactMatch(mode='geom', entity='robot',
            pattern=('link6_collision_2', 'link6_collision_3')),
            secondary=ContactMatch(mode='geom', entity='prop', pattern='object_collision'),
            fields=('found', 'force'), reduce='netforce',
        ),)
        self.env = create_env(cfg, 1, 'cpu')
        self.runner = Go2Runner(self.env, SuperMimicRunnerCfg(buffer_size=8), 'RoboHarness-Go2', device='cpu')
        self.actor = self.runner.policy_learner.actor
        self.actor.load_state_dict(torch.load(actor, map_location='cpu', weights_only=True))
        self.actor.eval()
        self.carry_controller = actor_supports_carry(self.actor)
        self.obs, _ = self.env.reset()
        self.phys, self.task = self.env.unwrapped, self.runner.command_term
        self.prop = self.phys.scene['prop']
        self.contacts = self.phys.scene[JAW_CONTACT]
        self.feet = self.phys.scene[FEET_CONTACT]
        state = self.prop.data.default_root_state.clone()
        state[:, :3] += self.phys.scene.env_origins
        self.prop.write_root_state_to_sim(state)
        self.phys.sim.forward()
        self.model = self.phys.sim.mj_model
        self.data = mujoco.MjData(self.model)
        self.model.vis.global_.offwidth = SIZE
        self.model.vis.global_.offheight = SIZE
        self.model.vis.headlight.ambient[:] = .49
        self.model.vis.headlight.diffuse[:] = .65
        self.renderer = None
        self.live_renderer = None
        self.live_camera = None
        self.live_frames = {'scene': b'', 'head': b'', 'wrist': b''}
        self.history = []
        self.record = record
        self.step = 0
        self.dt = self.phys.step_dt
        self.phase = 'initial'
        self.failed = False
        self._base = torch.zeros((1, GOAL_SIZE - 1))
        self._base[:, DURATION] = 120
        self._base[:, RAMP_DURATION] = .001
        self._base[:, EE_HOLD] = self._base[:, USE_VEL] = 1
        self._base_epoch = -1
        if initialize:
            self._set_twist(0, 0, 0)
            self.advance(0.25)

    def _render_state(self):
        self.data.qpos[:] = self.phys.sim.data.qpos[0].numpy()
        mujoco.mj_forward(self.model, self.data)

    def capture(self, role, image_id):
        self._render_state()
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=SIZE, width=SIZE)
        name = f'robot/{role}_rgbd'
        camera = self.model.camera(name)
        self.renderer.update_scene(self.data, camera=name)
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        rgb = self.renderer.render().copy()
        self.renderer.enable_depth_rendering()
        try:
            depth = self.renderer.render().copy()
        finally:
            self.renderer.disable_depth_rendering()
        path = self.output / f'{image_id}-{role}.png'
        Image.fromarray(rgb).save(path)
        np.save(self.output / f'{image_id}-{role}.depth.npy', depth)
        if role in self.live_frames:
            buffer = io.BytesIO()
            Image.fromarray(rgb).save(buffer, format='JPEG', quality=70)
            self.live_frames[role] = buffer.getvalue()
        return Capture(image_id, role, self.step, rgb, depth,
                       self.data.cam_xmat[camera.id].reshape(3, 3).copy(),
                       self.data.cam_xpos[camera.id].copy(), SIZE / (2 * tan(radians(float(camera.fovy[0])) / 2)), path)

    @property
    def base_pose(self):
        data = self.task.robot.data
        p = data.root_link_pos_w[0].numpy().copy()
        q = data.root_link_quat_w[0].numpy()
        return p, Rotation.from_quat(np.roll(q, -1)).as_euler('xyz')[2]

    @property
    def wrist_pose(self):
        p, q = self.task.gripper_pose()
        return np.r_[p[0].numpy(), q[0].numpy()]

    def _set_twist(self, x, y, omega):
        yaw = self.base_pose[1]
        self._base[:, VEL] = self._base.new_tensor([x, y, omega])
        self._base[:, START_HEADING] = self._base[:, HEADING] = yaw
        self._base[:, USE_CARRY] = self.carry_controller and getattr(self, 'watch_payload', False)
        self.task._params.copy_(self._base)
        self.task._start_step.fill_(self._base_epoch)
        self.task._previous_pose.copy_(self.task.robot.data.root_link_pose_w)
        self.task._pending.fill_(False)

    @torch.inference_mode()
    def tick(self):
        if self.failed:
            raise RuntimeError('The simulation episode has terminated.')
        self.obs = self.env.get_observations()
        self.obs, _, done, _ = self.env.step(self.actor(self.runner.actor_input(self.obs)))
        self.step += 1
        if self.step % 5 == 0:
            self._live_snapshot()
        if self.record and self.step % 4 == 0:
            self.history.append((self.phys.sim.data.qpos[0].numpy().copy(), self.phase, self.clearance))
        if done.any():
            self.failed = True
            terms = self.phys.termination_manager
            faults = [name for name in terms.active_terms if terms.get_term(name).any()]
            raise RuntimeError('Physics terminated: ' + ', '.join(faults))

    def _live_snapshot(self):
        if self.live_renderer is None:
            self.live_renderer = mujoco.Renderer(self.model, height=320, width=480)
            camera = mujoco.MjvCamera()
            camera.lookat[:] = [.62, 0, .40]
            camera.distance, camera.azimuth, camera.elevation = 1.9, 136, -23
            self.live_camera = camera
        self._render_state()
        self.live_renderer.update_scene(self.data, camera=self.live_camera)
        self.live_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        rgb = self.live_renderer.render().copy()
        buffer = io.BytesIO()
        Image.fromarray(rgb).save(buffer, format='JPEG', quality=70)
        self.live_frames['scene'] = buffer.getvalue()

    def advance(self, seconds):
        for _ in range(ceil(seconds / self.dt)):
            self.tick()

    def _start_drive(self):
        self._base_epoch = int(self.phys.episode_length_buf[0]) - 1

    @property
    def base_stopped(self):
        data = self.task.robot.data
        return bool(data.root_link_lin_vel_w[0, :2].norm() < .065 and abs(data.root_link_ang_vel_w[0, 2]) < .11)

    def drive(self, forward, left, spin):
        self.phase = 'carry' if getattr(self, 'watch_payload', False) else 'approach'
        self._start_drive()
        start, yaw0 = self.base_pose
        rotation = np.array([[np.cos(yaw0), -np.sin(yaw0)], [np.sin(yaw0), np.cos(yaw0)]])
        target = start[:2] + rotation @ [forward, left]
        measured_spin = 0.
        final_xy = 0.
        for travel in (True, False):
            settled = 0
            seconds = min(120., max(2.3, 2.0 + (np.hypot(forward, left) / .15 if travel else abs(spin) / 22)))
            previous_yaw = self.base_pose[1]
            for i in range(ceil(seconds / self.dt)):
                current, yaw = self.base_pose
                world_delta = target - current[:2]
                final_xy = np.linalg.norm(world_delta)
                if travel:
                    angular_delta = signed_angle(yaw0 - yaw)
                else:
                    measured_spin += signed_angle(yaw - previous_yaw)
                    previous_yaw = yaw
                    angular_delta = radians(spin) - measured_spin
                vxy = np.zeros(2)
                if travel and final_xy > .024:
                    local = Rotation.from_euler('z', -yaw).apply([*world_delta, 0])[:2]
                    vxy = (2.5 * local).clip([-.24, -.18], [.24, .18]) * min(1., (i + 1) * self.dt / .4)
                omega = np.clip(2.1 * angular_delta, -.48, .48) if abs(angular_delta) > radians(1.5) else 0.
                self._set_twist(*vxy, omega)
                self.tick()
                good = (final_xy <= .042 if travel else abs(angular_delta) <= radians(3.)) and self.base_stopped
                settled = settled + 1 if good else 0
                if settled >= ceil(.32 / self.dt):
                    break
            else:
                self._set_twist(0, 0, 0)
                self.advance(.32)
                return {'ok': False, 'error': 'Base target did not settle', 'xy_error_m': float(final_xy)}
            if travel and abs(spin) < .01:
                break
        self._set_twist(0, 0, 0)
        self.advance(.25)
        final, yaw = self.base_pose
        if abs(spin) < .01:
            measured_spin = signed_angle(yaw - yaw0)
        else:
            measured_spin += signed_angle(yaw - previous_yaw)
        return {'ok': True, 'actual_displacement_m': (rotation.T @ (final[:2] - start[:2])).tolist(),
                'actual_spin_deg': float(np.degrees(measured_spin)), 'base_xyz_m': final.tolist()}

    def set_width(self, width):
        self.task.set_gripper_width(width)

    @property
    def width(self):
        return float(self.task.gripper_width()[0])

    @property
    def bilateral(self):
        return bool(((self.contacts.data.found[0] > 0) & (self.contacts.data.force[0].norm(dim=-1) > .2)).all())

    @property
    def clearance(self):
        p = self.prop.data.root_link_pos_w[0]
        q = self.prop.data.root_link_quat_w[0].numpy()
        z = abs(Rotation.from_quat(np.roll(q, -1)).as_matrix()[2, 2])
        return float(p[2] - HALF_HEIGHT * z - RADIUS * np.sqrt(max(0., 1 - z * z)))

    @property
    def loaded_feet(self):
        return int(((self.feet.data.found[0] > 0) & (self.feet.data.force[0, :, 2].abs() > 5)).sum())

    def command_pose(self, pose):
        self.task.set_gripper_pose(pose.tolist())
        return float(self.task.command[0, DURATION])

    @property
    def wrist_speed(self):
        return float(self.task.robot.data.body_link_vel_w[0, self.task.ee_id, :3].norm())

    def reach_pose(self, pose, phase, tolerance=.013, hold=.24):
        self.phase = phase
        duration = self.command_pose(pose)
        settled = 0
        for k in range(ceil((duration + 1.6) / self.dt)):
            self.tick()
            actual = self.wrist_pose
            position = np.linalg.norm(actual[:3] - pose[:3])
            angle = 2 * np.degrees(np.arccos(np.clip(abs(actual[3:] @ pose[3:]), 0, 1)))
            okay = (k * self.dt >= .8 and position < tolerance and angle < 5
                    and self.wrist_speed < .05 and self.loaded_feet == 4)
            settled = settled + 1 if okay else 0
            if settled >= ceil(hold / self.dt):
                break
        return {'ok': settled >= ceil(hold / self.dt), 'position_error_m': float(position),
                'orientation_error_deg': float(angle), 'loaded_feet': self.loaded_feet}

    def low_pose(self, xy):
        base, yaw = self.base_pose
        local = Rotation.from_euler('z', -yaw).apply([*(xy - base[:2]), 0.])
        choices = [i for i, ref in enumerate(GRIPPER_EVAL_TARGETS) if ref.group == 'floor']
        poses = self.task._poses[choices, 0].numpy()
        distances = np.linalg.norm(poses[:, :2] - local[:2], axis=1)
        chosen = int(distances.argmin())
        if distances[chosen] > .13:
            raise ValueError('Point is outside the calibrated floor reach. Move to a closer reach point.')
        p = poses[chosen, :7].copy()
        r = Rotation.from_euler('z', yaw) * Rotation.from_quat(np.roll(p[3:], -1))
        axis = r.as_matrix()[:, 2]
        p[:2] = xy + .027 * axis[:2]
        p[3:] = np.roll(r.as_quat(), 1)
        pre = p.copy()
        pre[:3] -= .105 * axis
        return p, pre, GRIPPER_EVAL_TARGETS[choices[chosen]].name

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
        if self.live_renderer is not None:
            self.live_renderer.close()
        self.env.close()
