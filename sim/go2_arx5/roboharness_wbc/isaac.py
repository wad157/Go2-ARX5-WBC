"""Run the existing Go2 SuperMimic controller against Isaac Sim observations."""

import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import mujoco
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from tensordict import TensorDict
import torch

from supermimic.go2_arx5.asset import CAMERAS, FEET, JAW_BODIES, JAW_SLIDES
from supermimic.go2_arx5.robot import ARM_JOINTS
from supermimic.go2_arx5.task import (
    BASE_START, DURATION, EE_BODY_TARGET, EE_END, EE_EXTENDED, EE_HOLD, EE_SETTLE_TIME, EE_START,
    EE_START_PITCH, EE_TRACK_ID, FOOT_START, GRIPPER_MAX_SPEED_M_S, HEADING, SETTLE_TIME_S,
    START_HEADING, USE_CARRY, USE_GRIPPER, VEL, constrain_joint_actions, failure_margin, gripper_duration,
    update_motion,
)

from .scene import Capture, SIZE, Scene, URDF


ROOM = URDF.parents[1] / "transport_room.usda"


class Worker:
    def __init__(self, python, output, *, gpu, gui):
        self.log_path = output / "isaac.log"
        self.channel, child = socket.socketpair()
        self.channel.settimeout(180)
        self.stream = self.channel.makefile("rw", encoding="utf-8")
        self.process = None
        try:
            env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "LD_PRELOAD", "EGL_PLATFORM", "MUJOCO_GL")}
            command = [str(python), "-m", f"{__package__}.isaac_worker", "--fd", str(child.fileno()),
                       "--output", str(output), "--gpu", str(gpu)]
            if gui:
                command.append("--gui")
            cwd = Path(__file__).resolve().parents[3]
            with self.log_path.open("w") as log:
                self.process = subprocess.Popen(command, cwd=cwd, env=env, pass_fds=(child.fileno(),),
                                                stdout=log, stderr=subprocess.STDOUT)
        except Exception:
            self.close()
            raise
        finally:
            child.close()

    def request(self, **payload):
        try:
            self.stream.write(json.dumps(payload, allow_nan=False) + "\n")
            self.stream.flush()
            line = self.stream.readline()
        except OSError as exc:
            raise RuntimeError(f"Isaac worker communication failed. See {self.log_path}.") from exc
        if not line:
            raise RuntimeError(f"Isaac worker exited without a response. See {self.log_path}.")
        result = json.loads(line)
        if "error" in result:
            raise RuntimeError(f"{result['error']} See {self.log_path}.")
        return result

    def close(self):
        if self.process is not None and self.process.poll() is None:
            try:
                self.stream.write('{"op": "close"}\n')
                self.stream.flush()
            except OSError:
                pass
            try:
                self.process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        try:
            self.stream.close()
        finally:
            self.channel.close()


class IsaacScene(Scene):
    transport = True

    def __init__(self, actor, output, *, python, gpu, gui=False, record=True, live=False):
        # MuJoCo constructs the existing policy, observation representation, and
        # calibrated pose bank. PhysX is the only engine stepped for this run.
        super().__init__(actor, output, record=False, initialize=False)
        self.joint_term = self.runner.action_term
        self._observed = None
        self._wrist_speed = 0.
        self._jaw_target = self._jaw_position = 0.
        self._goal_step = 0
        self._previous_base = None
        self.watch_payload = False
        self._bad_payload_steps = 0
        self._carry_clearance = float("inf")
        self._movie = None
        self.worker = None
        self.save_movie = record
        self.overview = record or live
        self._neutral_qpos = self.task.robot.data.default_joint_pos[0, self.joint_term.target_ids].numpy().copy()
        try:
            self.worker = Worker(python, self.output, gpu=gpu, gui=gui)
            self._observed = self.worker.request(**self._setup())["state"]
            self._set_twist(0., 0., 0.)
            self.advance(.40)
            self._record_overview()
        except Exception:
            self.close()
            raise

    def _setup(self):
        term = self.joint_term
        controllers = {name: actuator.cfg for actuator in self.task.robot.actuators for name in actuator.target_names}
        ordered = [controllers[name] for name in (*term.target_names, JAW_SLIDES[0])]
        base = self.task.robot.data.root_link_pose_w[0].numpy().copy()
        joints = self.task.robot.data.joint_pos[0, term.target_ids].tolist()
        return {"physics_dt": float(self.model.opt.timestep), "decimation": self.phys.cfg.decimation,
                "room": str(ROOM), "urdf": str(URDF), "joints": list(term.target_names), "initial_joints": joints,
                "base": base.tolist(), "feet": list(FEET), "jaws": list(JAW_BODIES),
                "kp": [cfg.stiffness for cfg in ordered], "kd": [cfg.damping for cfg in ordered],
                "effort": [cfg.effort_limit for cfg in ordered], "size": SIZE,
                "fov": {role: CAMERAS[f"{role}_camera_optical_frame"][-1] for role in ("head", "wrist")}}

    @property
    def base_pose(self):
        base = self._observed["base"]
        yaw = Rotation.from_quat([*base[4:], base[3]]).as_euler("xyz")[2]
        return np.asarray(base[:3]), yaw

    @property
    def base_stopped(self):
        velocity = self._observed["base_velocity"]
        return np.linalg.norm(velocity[:2]) < .065 and abs(velocity[5]) < .11

    @property
    def wrist_pose(self):
        return np.array(self._observed["tcp"])

    @property
    def wrist_speed(self):
        return self._wrist_speed

    @property
    def loaded_feet(self):
        return int(np.count_nonzero(np.abs(self._observed["foot_forces"]) > 5.))

    @property
    def bilateral(self):
        return min(self._observed["jaw_forces"]) > .2

    @property
    def width(self):
        return self._observed["width"]

    @property
    def clearance(self):
        return self._observed["bottom"]

    @property
    def placement_settled(self):
        return self._observed["placed"]

    def set_width(self, width):
        self._jaw_target = width / 2

    def _start_drive(self):
        self._goal_step = self.step - 1

    def _set_twist(self, x, y, omega):
        self._base[:, VEL] = self._base.new_tensor([x, y, omega])
        self._base[:, START_HEADING] = self._base[:, HEADING] = self.base_pose[1]
        self._base[:, USE_CARRY] = self.carry_controller and self.watch_payload
        self._params = self._base.clone()
        self._previous_base = torch.tensor([self._observed["base"]], dtype=torch.float32)
        if self.step == self._goal_step:
            self._goal_step -= 1

    def command_pose(self, pose):
        base, yaw = self.base_pose
        quaternion = self._observed["base"][3:]
        pitch = Rotation.from_quat([*quaternion[1:], quaternion[0]]).as_euler("xyz")[1]
        goal = torch.zeros_like(self._base)
        goal[:, USE_GRIPPER] = goal[:, EE_HOLD] = 1.
        goal[:, EE_START] = torch.as_tensor(self.wrist_pose)
        goal[:, EE_END] = torch.as_tensor(pose)
        goal[:, DURATION] = gripper_duration(goal[:, EE_START], goal[:, EE_END])
        goal[:, BASE_START] = torch.as_tensor(base)
        goal[:, EE_START_PITCH] = pitch
        goal[:, START_HEADING] = goal[:, HEADING] = yaw
        goal[:, FOOT_START] = torch.as_tensor(np.asarray(self._observed["feet"])[:, :2].ravel())
        goal[:, EE_BODY_TARGET] = goal.new_tensor([base[2], pitch])
        goal[:, EE_EXTENDED] = float(np.linalg.norm(pose[:3] - self.wrist_pose[:3]) > .15)
        goal[:, EE_TRACK_ID] = -1.
        goal[:, EE_SETTLE_TIME] = SETTLE_TIME_S
        self._params = goal
        self._goal_step = self.step
        self._previous_base = torch.tensor([self._observed["base"]], dtype=goal.dtype)
        return float(goal[0, DURATION])

    def _observation(self):
        state = self._observed
        tensor = torch.tensor([[*state["base"], *state["joints"], *state["base_velocity"],
                                *state["joint_velocities"]]], dtype=torch.float32)
        goal = torch.cat((self._params, self._params.new_tensor([[(self.step - self._goal_step) * self.dt]])), dim=-1)
        goal = update_motion(goal, self._previous_base, tensor[:, :7])
        return TensorDict({"full_state": tensor, "goal": goal}, batch_size=(1,))

    @torch.inference_mode()
    def tick(self):
        if self.failed:
            raise RuntimeError("The Isaac simulation episode has terminated.")
        obs = self._observation()
        term = self.joint_term
        active = obs["goal"][:, USE_GRIPPER] > 0
        actions = self.actor(self.runner.actor_input(obs))
        clipped = constrain_joint_actions(actions, term.arm_mask, term.action_limits, active,
                                          obs["goal"][:, USE_CARRY] > 0)
        term.applied_action.copy_(term.raw_action)
        targets = term.applied_action * term.scale + term.offset
        term.raw_action.copy_(clipped)
        max_jaw_step = GRIPPER_MAX_SPEED_M_S * self.dt / 2
        self._jaw_position += float(np.clip(self._jaw_target - self._jaw_position, -max_jaw_step, max_jaw_step))
        previous_wrist = self.wrist_pose
        try:
            self._observed = self.worker.request(op="step", targets=targets[0].tolist(), jaw=self._jaw_position)
        except RuntimeError:
            self.failed = True
            raise
        self.step += 1
        base = obs["full_state"][:, :7]
        self._params = update_motion(self._params, self._previous_base, base)
        self._previous_base = base
        self._wrist_speed = np.linalg.norm(self.wrist_pose[:3] - previous_wrist[:3]) / self.dt
        q = self._observed["base"][3:]
        upright = Rotation.from_quat([*q[1:], q[0]]).as_matrix()[2, 2]
        if failure_margin(torch.tensor([self.base_pose[0][2]]), torch.tensor([upright]), active.float()).item() > 0:
            self.failed = True
            raise RuntimeError("Isaac PhysX detected a fall.")
        if self.watch_payload:
            self._carry_clearance = min(self._carry_clearance, self.clearance)
            self._bad_payload_steps = 0 if self.bilateral and self.clearance >= .065 else self._bad_payload_steps + 1
            if self._bad_payload_steps >= round(.12 / self.dt):
                self._set_twist(0., 0., 0.)
                raise RuntimeError("The payload slipped or lost walking clearance. Base command stopped.")
        if self.overview and self.step % 8 == 0:
            self._record_overview()

    def drive(self, forward, left, spin):
        self._bad_payload_steps = 0
        self._carry_clearance = float("inf")
        result = super().drive(forward, left, spin)
        if self.watch_payload:
            result["minimum_payload_clearance_m"] = self._carry_clearance
            result["ok"] = result["ok"] and self.bilateral and self.clearance >= .065
        return result

    def retract(self):
        # Compute the trained walking arm's TCP on the measured standing base.
        base, yaw = self.base_pose
        data = mujoco.MjData(self.model)
        data.qpos[:3] = [*base[:2], .322]
        data.qpos[3:7] = np.roll(Rotation.from_euler("z", yaw).as_quat(), 1)
        for name, angle in zip(self.joint_term.target_names, self._neutral_qpos, strict=True):
            data.qpos[self.model.joint(f"robot/{name}").qposadr[0]] = angle
        mujoco.mj_kinematics(self.model, data)
        tcp = data.body("robot/end_effector")
        result = self.reach_pose(np.r_[tcp.xpos, tcp.xquat], "retract", tolerance=.028)
        error = max(abs(value - target) for name, value, target in
                    zip(self.joint_term.target_names, self._observed["joints"], self._neutral_qpos, strict=True)
                    if name in ARM_JOINTS)
        return {**result, "ok": bool(result["ok"] and error < .25), "walking_arm_error_rad": float(error)}

    def _camera_frame(self, role):
        filename = f".isaac_{role}.npz"
        self.worker.request(op="capture", role=role, filename=filename)
        path = self.output / filename
        with np.load(path) as arrays:
            values = dict(arrays)
        path.unlink()
        return values

    def capture(self, role, image_id):
        frame = self._camera_frame(role)
        rgb, depth = frame["rgb"], frame["depth"]
        path = self.output / f"{image_id}-{role}.png"
        Image.fromarray(rgb).save(path)
        np.save(self.output / f"{image_id}-{role}.depth.npy", depth)
        self._live_image(role, rgb)
        return Capture(image_id, role, self.step, rgb, depth, frame["optical_to_world"], frame["position"],
                       float(frame["focal"]), path)

    def _live_image(self, role, rgb):
        buffer = io.BytesIO()
        Image.fromarray(rgb).save(buffer, format="JPEG", quality=78)
        self.live_frames[role] = buffer.getvalue()

    def _record_overview(self):
        if not self.overview:
            return
        rgb = self._camera_frame("scene")["rgb"]
        self._live_image("scene", rgb)
        if self.save_movie:
            if self._movie is None:
                height, width = rgb.shape[:2]
                self._movie = subprocess.Popen(
                    ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
                     "-video_size", f"{width}x{height}", "-framerate", str(1. / (8 * self.dt)), "-i", "-", "-an",
                     "-threads", "2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                     str(self.output / "transport.mp4")],
                    stdin=subprocess.PIPE,
                )
            self._movie.stdin.write(rgb.tobytes())

    def close(self):
        try:
            if self._movie is not None:
                self._movie.stdin.close()
                if self._movie.wait() != 0:
                    print("Could not encode the Isaac overview video.", file=sys.stderr)
        finally:
            try:
                if self.worker is not None:
                    self.worker.close()
            finally:
                super().close()
