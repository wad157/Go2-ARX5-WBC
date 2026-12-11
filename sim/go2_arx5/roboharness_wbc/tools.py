"""Single-arm implementation of the RoboHarness V2 RGB-D and motion tools."""

from dataclasses import dataclass
import json
from math import degrees

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .scene import RADIUS, SIZE, signed_angle

PIXEL = {'type': 'integer', 'minimum': 0, 'maximum': SIZE - 1}
CLICK = {'image_id': {'type': 'string'}, 'u': PIXEL, 'v': PIXEL}
NUMBER = {'type': 'number'}
ARM = {'type': 'string', 'enum': ['right']}
PLAN_ARM = {'type': 'string', 'enum': ['any', 'right']}


def schema(properties=None, required=()):
    return {'type': 'object', 'properties': properties or {}, 'required': list(required),
            'additionalProperties': False}


SPECS = [
    ('capture_head_camera', 'Capture the current 720x720 head RGB-D and image_id. Use original image pixels.',
     schema()),
    ('capture_wrist_camera', 'Capture the single ARX5 wrist RGB-D. The wrist image is for observation.',
     schema()),
    ('adjust_chassis', 'Move forward or left in metres, then spin in degrees (+CCW). Recapture after moving.',
     schema({'forward': NUMBER, 'translation': NUMBER, 'spin': NUMBER})),
    ('spin_to_facing_point', 'Face a point selected from the latest head image, with no translation.',
     schema(CLICK, CLICK)),
    ('move_to_reach_point', 'Use a fresh head pixel on the object and drive to its arm reach range.',
     schema({**CLICK, 'reach': NUMBER}, CLICK)),
    ('set_arm_to_grasp_position', 'Prepare the empty single wrist and open the gripper. Receives no pixel.',
     schema({'arm': ARM, 'gripper': {'type': 'string', 'enum': ['open']}})),
    ('plan_grasp_point_filter_rgbd_lite', 'Plan a floor grasp from the latest head RGB-D click. Returns plan_id.',
     schema({**CLICK, 'plan_arm': PLAN_ARM, 'seed': {'type': 'integer'}}, CLICK)),
    ('exec_plan_pose', 'Execute the pregrasp and final grasp waypoint of a current plan.',
     schema({'plan_id': {'type': 'string'}, 'arm': ARM, 'back_m': NUMBER}, ('plan_id',))),
    ('close_gripper', 'Close after the grasp pose is reached. Reports bilateral object contact.',
     schema({'arm': ARM})),
    ('open_gripper', 'Open the right gripper.',
     schema({'arm': ARM})),
    ('adjust_right_eef_pose_in_head_frame', 'Offset the right end effector in metres (x forward, y left, z up). '
     'A lift with the object held reports ground clearance and stable bilateral contact.',
     schema({'x': NUMBER, 'y': NUMBER, 'z': NUMBER})),
    ('track_object_distance',
     'Verify named points on a head image and re-locate the green target in the latest head view. '
     'Returns floor-up height and the current pixel; use it after arm/body motion before planning.',
     schema({
         'image_id': {'type': 'string'},
         'points': {
             'type': 'array',
             'items': {
                 'type': 'object',
                 'properties': {'name': {'type': 'string'}, 'u': PIXEL, 'v': PIXEL},
                 'required': ['name', 'u', 'v'],
                 'additionalProperties': False,
             },
         },
     }, ('image_id', 'points'))),
]
TRANSPORT_SPECS = [
    ('plan_place_pose', 'Plan a deposit from an inside-floor pixel of the open tray in the latest head image. '
     'Returns a plan_id for exec_plan_pose. The gripper remains closed until open_gripper is called.',
     schema(CLICK, CLICK)),
    ('reset_body', 'Return to the travel posture while maintaining the current gripper command. '
     'With a raised payload this retracts the arm for walking.',
     schema({'keep_ori_arm': {'type': 'string', 'enum': ['none']}})),
]
TRANSPORT_REPLACEMENTS = {
    'set_arm_to_grasp_position': (
        'Return the arm to its preparation or transport position. Use gripper=keep with a held object; '
        'gripper=open prepares an empty arm.', schema({
            'arm': ARM, 'gripper': {'type': 'string', 'enum': ['open', 'keep']},
        }),
    ),
    'exec_plan_pose': (
        'Execute the approach and final pose of a current grasp or placement plan.',
        schema({'plan_id': {'type': 'string'}, 'arm': ARM, 'back_m': NUMBER}, ('plan_id',)),
    ),
}


@dataclass
class Plan:
    plan_id: str
    step: int
    pose: np.ndarray
    pregrasp: np.ndarray
    executed: bool = False
    placing: bool = False


GREEN_MIN_AREA = 18
GREEN_MAX_FRAC = .08
GREEN_CHROMA = 22


def _green_pixel(capture, u, v):
    rgb = capture.rgb.astype(np.int16)
    r, g, b = rgb[v, u]
    return bool(g - r > 40 and g - b > 20 and g > 90)


def _green_components(capture):
    """Connected green target blobs in the current 720x720 head RGB-D."""
    rgb = capture.rgb.astype(np.int16)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mask = (g - r > 40) & (g - b > 20) & (g > 90)
    labels, count = ndimage.label(mask)
    components = []
    for label in range(1, count + 1):
        ys, xs = np.where(labels == label)
        if not GREEN_MIN_AREA <= xs.size <= GREEN_MAX_FRAC * SIZE ** 2:
            continue
        depth = np.median(capture.depth[ys, xs])
        if not np.isfinite(depth) or not .06 < depth < 3.:
            continue
        components.append((float(xs.mean()), float(ys.mean()), float(depth), int(xs.size)))
    return components


def _snap_green(capture, u, v, max_distance=240):
    """Appearance tracker fallback: nearest green target blob to a click."""
    components = _green_components(capture)
    if not components:
        return None
    near = min(components, key=lambda item: (item[0] - u) ** 2 + (item[1] - v) ** 2)
    if np.hypot(near[0] - u, near[1] - v) > max_distance:
        return None
    return round(near[0]), round(near[1]), near[2]


def estimate_cylinder(capture, u, v):
    depth = float(capture.depth[v, u])
    if not np.isfinite(depth) or not .06 < depth < 3.:
        raise ValueError('Pixel has no usable depth')
    rgb = capture.rgb.astype(np.float32)
    color = rgb[v, u]
    chroma = color.max() - color.min()
    if chroma < 22:
        raise ValueError('Click on the solid colored object rather than the floor.')
    dist = np.linalg.norm(rgb - color, axis=2)
    labels, _ = ndimage.label((dist < 61) & (abs(capture.depth - depth) < .16))
    label = labels[v, u]
    ys, xs = np.where(labels == label)
    if label == 0 or not 18 <= xs.size <= .08 * SIZE**2:
        raise ValueError('The clicked region is not a compact visible object.')
    stride = max(1, len(xs) // 2500)
    points = capture.project(xs[::stride], ys[::stride])
    if np.ptp(points[:, 2]) < .026:
        raise ValueError('Click on the cylinder side so that the depth reveals its vertical surface.')
    clip = (points[:, 2] > np.quantile(points[:, 2], .14)) & (points[:, 2] < np.quantile(points[:, 2], .84))
    sample = points[clip, :2]
    point = capture.project(u, v)
    median = np.median(sample, axis=0)
    direction = median - capture.position[:2]
    centre = median + RADIUS * direction / np.linalg.norm(direction)
    fit = least_squares(lambda p: np.linalg.norm(sample - p, axis=1) - RADIUS, centre,
                        loss='soft_l1', f_scale=.003, max_nfev=35)
    if np.linalg.norm(fit.x - centre) > .035 or np.median(abs(fit.fun)) > .009:
        raise ValueError('Depth samples do not fit the demo cylinder.')
    return fit.x, {'pixel_xyz_m': point.tolist(), 'object_xy_m': fit.x.tolist(),
                   'depth_samples': len(sample), 'surface_residual_m': float(np.median(abs(fit.fun)))}


class ToolSession:
    def __init__(self, scene):
        self.scene = scene
        self.transport = getattr(scene, 'transport', False)
        self.specs = SPECS
        if self.transport:
            self.specs = [(name, *TRANSPORT_REPLACEMENTS.get(name, (description, fields)))
                          for name, description, fields in SPECS] + TRANSPORT_SPECS
        self.schemas = {name: fields for name, _, fields in self.specs}
        self.latest_head = None
        self.captures = {}
        self.count = 0
        self.plan = None
        self.result_log = []
        self.picked = False
        self.retracted = False
        self.stowed = False
        self.retained = False
        self.placed = False
        self.final_observation = False
        self.start_xy = scene.base_pose[0][:2].copy() if self.transport else None
        self.stow_xy = None
        self.carry_distance = 0.
        self.pickup_travel = 0.
        self.initial_head = False
        self.min_carry_clearance = None

    @property
    def success(self):
        if not self.transport:
            return self.picked
        return bool(self.initial_head and self.picked and self.pickup_travel >= 1.
                    and self.retracted and self.retained and self.carry_distance >= 1.
                    and self.min_carry_clearance is not None and self.min_carry_clearance >= .065
                    and self.placed and self.final_observation and self.scene.placement_settled
                    and not self.scene.failed)

    @property
    def metrics(self):
        return {'initial_head_observation': self.initial_head, 'approach_displacement_m': self.pickup_travel,
                'verified_lift': self.picked, 'retracted_with_payload': self.retracted,
                'carry_displacement_m': self.carry_distance, 'maintained_payload': self.retained,
                'min_carry_clearance_m': self.min_carry_clearance,
                'released_and_settled_in_tray': self.placed, 'final_head_observation': self.final_observation}

    def call(self, name, args):
        try:
            fields = self.schemas[name]
            missing = set(fields['required']) - args.keys()
            unknown = args.keys() - fields['properties'].keys()
            if missing or unknown:
                raise ValueError(f'Invalid schema fields: missing {sorted(missing)}, extra {sorted(unknown)}')
            if self.picked and not self.transport and name not in ('capture_head_camera', 'capture_wrist_camera'):
                raise ValueError('The pickup has completed. Cameras remain available for confirmation.')
            result, capture = getattr(self, name)(**args)
        except (KeyError, ValueError, TypeError, RuntimeError) as exc:
            result, capture = {'ok': False, 'error': str(exc)}, None
        self.result_log.append({'step': self.scene.step, 'tool': name, 'arguments': args, 'result': result})
        (self.scene.output / 'tool_calls.json').write_text(json.dumps(self.result_log, indent=2) + '\n')
        return result, capture

    def _capture(self, role):
        self.count += 1
        capture = self.scene.capture(role, f'image_{self.count:04d}')
        self.captures[capture.image_id] = capture
        if role == 'head':
            self.latest_head = capture
            if self.transport:
                self.initial_head |= bool(
                    not self.picked and np.linalg.norm(self.scene.base_pose[0][:2] - self.start_xy) < .35
                    and any(distance > 1.25 for _, _, distance, _ in _green_components(capture))
                )
                self.final_observation |= bool(
                    self.placed and self.scene.placement_settled and _green_components(capture)
                )
        metadata = {'image_id': capture.image_id, 'role': role, 'step': capture.step,
                    'camera_position_m': capture.position.tolist(),
                    'optical_to_world': capture.optical_to_world.tolist(), 'fx': capture.focal,
                    'fy': capture.focal, 'cx': (SIZE - 1) / 2, 'cy': (SIZE - 1) / 2}
        capture.path.with_suffix('.json').write_text(json.dumps(metadata, indent=2) + '\n')
        return {'ok': True, **metadata, 'width': SIZE, 'height': SIZE, 'rgb': capture.path.name}, capture

    def capture_head_camera(self):
        return self._capture('head')

    def capture_wrist_camera(self):
        return self._capture('wrist')

    def _clicked_head(self, image_id, u, v):
        c = self.latest_head
        if c is None or c.image_id != image_id or c.step != self.scene.step:
            raise ValueError('Capture a fresh clickable head image after the last motion.')
        if type(u) is not int or type(v) is not int or not (0 <= u < SIZE and 0 <= v < SIZE):
            raise ValueError('Use integer pixels in the original 720 by 720 image.')
        return c

    def _tray_point(self, capture, u, v):
        xyz = capture.project(u, v)
        red, green, blue = capture.rgb[v, u].astype(float)
        if not np.isfinite(xyz).all() or not -.006 <= xyz[2] <= .034 or blue < max(red, green) + 24:
            raise ValueError('Select a visible point on the blue floor inside the tray.')
        return xyz

    def _navigation_pixel(self, image_id, u, v):
        c = self._clicked_head(image_id, u, v)
        if self.transport and self.scene.bilateral:
            xyz = self._tray_point(c, u, v)
            return xyz[:2], {'pixel_xyz_m': xyz.tolist()}
        return estimate_cylinder(c, u, v)

    def track_object_distance(self, image_id, points):
        """Official-style point check with appearance re-grounding.

        The official V1 ground skill calls this after a click and rejects a
        point whose floor-up z is below 1 cm.  The Go2 backend additionally
        re-grounds the click on the green target in the latest head view, so
        an arm/body pose change after the click does not turn the target into
        "floor" merely because the old pixel moved.
        """
        if self.latest_head is None:
            raise ValueError('Capture a head image before tracking.')
        if image_id not in self.captures:
            raise ValueError('Track the latest or a captured head image_id.')
        if not isinstance(points, list) or not points:
            raise ValueError('points must be a non-empty list.')
        latest = self.latest_head
        capture = self.captures[image_id]
        result = {}
        for point in points:
            if not isinstance(point, dict) or {'name', 'u', 'v'} - point.keys():
                raise ValueError('Each point needs name, u and v.')
            name = str(point['name'])
            u, v = point['u'], point['v']
            if type(u) is not int or type(v) is not int or not 0 <= u < SIZE or not 0 <= v < SIZE:
                raise ValueError('Tracked points must be integer 720x720 pixels.')
            xyz = capture.project(u, v)
            if not np.isfinite(xyz).all():
                raise ValueError('Tracked pixel has no usable depth.')
            base, yaw = self.scene.base_pose
            local = Rotation.from_euler('z', -yaw).apply([*(xyz[:2] - base[:2]), 0.])
            z_floor_up = float(xyz[2])
            result[name] = {
                'xyz_in_robot_base_coord_m': [float(local[0]), float(local[1]), z_floor_up],
                'floor_up_m': z_floor_up,
                'distance_m': float(np.linalg.norm(xyz[:2] - base[:2])),
                'pixel_uv': {'u': round(u * 1000 / 719), 'v': round(v * 1000 / 719)},
                'tracked': capture.image_id == latest.image_id,
                'initial_pixel_on_object': _green_pixel(capture, u, v),
                'image_id': capture.image_id,
            }
        return ({'ok': True, 'image_id': latest.image_id, 'tracked_object_distances': result,
                 'frame_note': 'strict: clicked point only; no object snap'}, None)

    def adjust_chassis(self, forward=0., translation=0., spin=0.):
        if not np.isfinite([forward, translation, spin]).all() or abs(spin) > 180:
            raise ValueError('Supply finite distances and a spin between -180 and 180 degrees.')
        carrying = self.scene.bilateral
        if carrying and not (self.transport and self.retained and self.stowed):
            raise ValueError('Return the held object to the transport posture before driving.')
        self.plan = None
        if self.transport:
            self.scene.watch_payload = carrying
        try:
            result = self.scene.drive(forward, translation, spin)
        finally:
            if self.transport:
                self.scene.watch_payload = False
                if carrying and not self.scene.bilateral:
                    self.retained = False
                    self.stowed = False
        if carrying and self.retained:
            self.carry_distance = float(np.linalg.norm(self.scene.base_pose[0][:2] - self.stow_xy))
            clearance = result['minimum_payload_clearance_m']
            self.min_carry_clearance = clearance if self.min_carry_clearance is None else min(
                clearance, self.min_carry_clearance,
            )
        observation, capture = self.capture_head_camera()
        return {**result, 'capture': observation}, capture

    def spin_to_facing_point(self, image_id, u, v):
        xy, _ = self._navigation_pixel(image_id, u, v)
        base, yaw = self.scene.base_pose
        theta = np.arctan2(*(xy - base[:2])[::-1])
        return self.adjust_chassis(spin=degrees(signed_angle(theta - yaw)))

    def move_to_reach_point(self, image_id, u, v, reach=0.):
        xy, point = self._navigation_pixel(image_id, u, v)
        if reach == 0:
            reach = .55 if self.transport and self.scene.bilateral else .51
        if not np.isfinite(reach) or not .43 <= reach <= .60:
            raise ValueError('Reach standoff for this Go2 floor task is 0.43–0.60 m.')
        base, yaw = self.scene.base_pose
        delta = xy - base[:2]
        distance = np.linalg.norm(delta)
        step = delta * max(0., distance - reach) / max(.001, distance)
        local = Rotation.from_euler('z', -yaw).apply([*step, 0])
        result, capture = self.adjust_chassis(forward=float(local[0]), translation=float(local[1]))
        return {**result, 'point': point, 'range_before_m': float(distance),
                'range_after_m': float(np.linalg.norm(xy - self.scene.base_pose[0][:2]))}, capture

    def set_arm_to_grasp_position(self, gripper='open', arm='right'):
        if self.transport and gripper == 'keep' and arm == 'right':
            return self.reset_body()
        if self.scene.bilateral or gripper != 'open' or arm != 'right':
            raise ValueError('Preparation requires an empty wrist and gripper=open.')
        self.plan = None
        self.scene.phase = 'prepare'
        self.scene.command_pose(self.scene.wrist_pose)
        self.scene.set_width(.074)
        self.scene.advance(1.12)
        posture = self.scene.retract() if self.transport else {'ok': True}
        result, capture = self.capture_head_camera()
        return {**result, 'ok': posture['ok'], 'posture': posture, 'jaw_opening_m': self.scene.width}, capture

    def reset_body(self, keep_ori_arm='none'):
        if not self.transport or keep_ori_arm != 'none':
            raise ValueError('This Go2 returns to its own calibrated travel posture.')
        held = self.scene.bilateral
        self.plan = None
        if held:
            self.scene.watch_payload = True
        try:
            posture = self.scene.retract()
        finally:
            self.scene.watch_payload = False
        if held:
            self.retained = self.scene.bilateral
            self.stowed = posture['ok'] and self.retained
            if self.stowed:
                if self.stow_xy is None:
                    self.stow_xy = self.scene.base_pose[0][:2].copy()
                self.retracted = True
        result, capture = self.capture_head_camera()
        return {**result, 'ok': posture['ok'], 'posture': posture,
                'bilateral_contact': self.scene.bilateral, 'retracted_for_travel': self.stowed}, capture

    def plan_grasp_point_filter_rgbd_lite(self, image_id, u, v, plan_arm='any', seed=42):
        if plan_arm not in ('any', 'right'):
            raise ValueError('This robot has one arm, exposed as right.')
        xy, point = estimate_cylinder(self._clicked_head(image_id, u, v), u, v)
        if self.scene.width < .060:
            raise ValueError('Prepare and open the arm, then plan from its returned head view.')
        pose, pregrasp, reference = self.scene.low_pose(xy)
        self.plan = Plan(f'plan_{self.count:04d}', self.scene.step, pose, pregrasp)
        return {'ok': True, 'plan_id': self.plan.plan_id, 'point': point, 'pose_xyz_wxyz': pose.tolist(),
                'pregrasp_xyz_wxyz': pregrasp.tolist(), 'calibrated_reference': reference, 'recommended_arm': 'right', 'seed': seed}, None

    def plan_place_pose(self, image_id, u, v):
        if not self.retained or not self.scene.bilateral:
            raise ValueError('Placement requires a held object.')
        xyz = self._tray_point(self._clicked_head(image_id, u, v), u, v)
        pose, _, reference = self.scene.low_pose(xyz[:2])
        pose[2] += xyz[2] + .032
        pre = pose.copy()
        pre[2] += .12
        self.plan = Plan(f'place_{self.count:04d}', self.scene.step, pose, pre, placing=True)
        return {'ok': True, 'plan_id': self.plan.plan_id, 'point_xyz_m': xyz.tolist(),
                'pose_xyz_wxyz': pose.tolist(), 'calibrated_reference': reference, 'recommended_arm': 'right'}, None

    def exec_plan_pose(self, plan_id, arm='right', back_m=None):
        if arm != 'right':
            raise ValueError('This robot has one arm, exposed as right.')
        plan = self.plan
        if plan is None or plan.plan_id != plan_id or plan.step != self.scene.step:
            raise ValueError('The plan no longer matches the current robot state.')
        if plan.placing:
            self.stowed = False
        pregrasp = plan.pregrasp
        if back_m is not None and not plan.placing:
            if not np.isfinite(back_m) or not .03 <= back_m <= .30:
                raise ValueError('Pregrasp offset must be in 0.03–0.30 m.')
            pregrasp = plan.pose + (plan.pregrasp - plan.pose) * (back_m / .105)
            pregrasp[3:] = plan.pose[3:]
        pre = self.scene.reach_pose(pregrasp, 'above_tray' if plan.placing else 'pregrasp', tolerance=.020)
        final_phase = 'place' if plan.placing else 'descend'
        final_tolerance = .013 if plan.placing else .016
        final = self.scene.reach_pose(plan.pose, final_phase, tolerance=final_tolerance) if pre['ok'] else {'ok': False}
        plan.executed = final['ok'] and (not plan.placing or self.scene.bilateral)
        result, capture = self.capture_wrist_camera()
        return {'ok': plan.executed, 'plan_id': plan.plan_id, 'pregrasp': pre, 'grasp_pose': final,
                'capture': result}, capture

    def close_gripper(self, arm='right'):
        if arm != 'right':
            raise ValueError('This robot has one arm, exposed as right.')
        if self.plan is None or not self.plan.executed or self.plan.placing:
            raise ValueError('Execute a verified grasp pose before closing.')
        self.scene.phase = 'close'
        self.scene.set_width(0.)
        self.scene.advance(.96)
        result, capture = self.capture_wrist_camera()
        return {'ok': self.scene.bilateral, 'bilateral_contact': self.scene.bilateral,
                'jaw_opening_m': self.scene.width, 'capture': result}, capture

    def open_gripper(self, arm='right'):
        if arm != 'right':
            raise ValueError('This robot has one arm, exposed as right.')
        placing = self.transport and self.plan is not None and self.plan.placing and self.plan.executed
        if self.transport and self.scene.bilateral and self.retracted and self.retained and not placing:
            raise ValueError('Reach a verified placement pose before releasing the carried object.')
        if placing and not self.scene.bilateral:
            raise ValueError('The object lost contact before release.')
        pre = self.plan.pregrasp if placing else None
        self.plan = None
        self.scene.phase = 'open'
        self.scene.set_width(.074)
        self.scene.advance(1.12)
        if placing:
            retreat = self.scene.reach_pose(pre, 'retreat', tolerance=.026)
            stable = []
            for _ in range(round(.6 / self.scene.dt)):
                self.scene.tick()
                stable.append(self.scene.placement_settled)
            self.placed = bool(retreat['ok'] and stable and all(stable))
            result, capture = self.capture_head_camera()
            return {**result, 'ok': self.placed, 'placed_in_tray': self.placed, 'retreat': retreat}, capture
        if self.transport and not self.placed:
            self.retained = self.retracted = self.stowed = False
            self.stow_xy = self.min_carry_clearance = None
            self.carry_distance = 0.
        result, capture = self.capture_wrist_camera()
        return {**result, 'jaw_opening_m': self.scene.width}, capture

    def adjust_right_eef_pose_in_head_frame(self, x=0., y=0., z=0.):
        if not np.isfinite([x, y, z]).all():
            raise ValueError('Offsets must be finite.')
        held = self.scene.bilateral
        pose = self.scene.wrist_pose
        heading = self.scene.base_pose[1]
        if self.transport and self.plan is not None and self.plan.placing:
            self.plan = None
        if self.transport and held:
            self.stowed = False
        pose[:3] += Rotation.from_euler('z', heading).apply([x, y, z])
        moved = self.scene.reach_pose(pose, 'lift' if held and z > 0 else 'reach', tolerance=.023)
        window = []
        if held and z > 0:
            self.scene.phase = 'hold'
            for _ in range(round(1. / self.scene.dt)):
                self.scene.tick()
                window.append((self.scene.clearance, self.scene.bilateral, self.scene.loaded_feet))
            self.picked = moved['ok'] and all(h >= .10 and both and feet == 4 for h, both, feet in window)
            if self.transport and self.picked:
                self.pickup_travel = float(np.linalg.norm(self.scene.base_pose[0][:2] - self.start_xy))
        result, capture = self.capture_wrist_camera()
        return {'ok': moved['ok'] if not window else self.picked, 'eef_pose': moved,
                'object_bottom_clearance_m': self.scene.clearance,
                'min_hold_clearance_m': min((h for h, _, _ in window), default=0.),
                'bilateral_hold_s': 1. if self.picked else 0., 'capture': result}, capture
