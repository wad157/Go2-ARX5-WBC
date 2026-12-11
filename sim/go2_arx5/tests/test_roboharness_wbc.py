import json
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from sim.go2_arx5.roboharness_wbc.agent import model_call_count, model_env
from sim.go2_arx5.roboharness_wbc.isaac_worker import prepare_robot
from sim.go2_arx5.roboharness_wbc.scene import Capture, SIZE, URDF
from sim.go2_arx5.roboharness_wbc.tools import ToolSession
from sim.go2_arx5.roboharness_wbc.v1 import Interface
from supermimic.go2_arx5.asset import physics_xml


def test_whole_urdf_carries_rig_and_cameras():
    tree = ET.parse(URDF)
    assert len(tree.findall("./joint[@type='revolute']")) == 18
    assert len(tree.findall("./joint[@type='prismatic']")) == 2
    mimic = tree.find("./joint[@name='jaw_right_slide']/mimic")
    assert mimic.attrib['joint'] == 'jaw_left_slide'
    head = tree.find("./joint[@name='head_camera_optical_frame_joint']/parent")
    wrist = tree.find("./joint[@name='wrist_camera_optical_frame_joint']/parent")
    assert (head.attrib['link'], wrist.attrib['link']) == ('base', 'link6')
    full = mujoco.MjModel.from_xml_string(physics_xml(URDF))
    legacy = mujoco.MjModel.from_xml_string(physics_xml(URDF.with_name('go2_arx5.urdf')))
    assert full.njnt == legacy.njnt == 21 and full.neq == legacy.neq == 1
    np.testing.assert_allclose(full.body_mass, legacy.body_mass)
    np.testing.assert_allclose(full.cam_pos, legacy.cam_pos)
    np.testing.assert_allclose(full.cam_quat[0], legacy.cam_quat[0], atol=1e-10)
    wrist_rpy = np.fromstring(tree.find("./joint[@name='wrist_camera_optical_frame_joint']/origin").get("rpy"), sep=" ")
    expected = Rotation.from_euler("xyz", wrist_rpy).as_matrix() @ np.diag([1., -1., -1.])
    np.testing.assert_allclose(Rotation.from_quat(np.roll(full.cam_quat[1], -1)).as_matrix(), expected, atol=1e-10)


def test_isaac_import_keeps_joints_and_robot_calibration(tmp_path):
    staged = tmp_path / "go2_arx5.urdf"
    frames = prepare_robot(URDF, staged)
    root = ET.parse(staged).getroot()
    assert len(root.findall("./joint[@type='revolute']")) == 18
    assert len(root.findall("./joint[@type='prismatic']")) == 2
    assert all(Path(mesh.get("filename")).is_file() for mesh in root.iter("mesh"))
    model = mujoco.MjModel.from_xml_string(physics_xml(URDF))
    for role, parent in (("head", "base"), ("wrist", "link6")):
        mount, position, optical = frames[f"{role}_camera_optical_frame"]
        camera = model.camera(f"{role}_rgbd")
        assert mount == parent
        np.testing.assert_allclose(camera.pos, position)
        np.testing.assert_allclose(Rotation.from_quat(np.roll(camera.quat, -1)).as_matrix(),
                                   optical.as_matrix() @ np.diag([1., -1., -1.]), atol=1e-10)


def test_transport_verification_requires_motion_and_release(tmp_path):
    scene = SimpleNamespace(output=tmp_path, transport=True, failed=False, step=9, dt=.02,
                            base_pose=(np.zeros(3), 0.), bilateral=True, placement_settled=False)
    interface = Interface(scene, 'transport')
    tools = interface.tools
    assert {'plan_place_pose', 'reset_body'} <= interface.names.keys()
    result, _ = tools.call('adjust_chassis', {'forward': 1.2})
    assert not result['ok']
    tools.initial_head = tools.picked = tools.retracted = tools.retained = True
    tools.pickup_travel = 1.6
    tools.carry_distance = 1.2
    tools.min_carry_clearance = .11
    assert not interface.state()['task_success']
    tools.placed = tools.final_observation = True
    assert not interface.state()['task_success']
    scene.placement_settled = True
    assert interface.state()['task_success']
    tools.carry_distance = .01
    assert not interface.state()['task_success']


def test_placement_plan_uses_fresh_depth_pixel(tmp_path):
    scene = SimpleNamespace(output=tmp_path, transport=True, step=4,
                            base_pose=(np.zeros(3), 0.), bilateral=True)
    pose = np.array([.52, 0., .11, 1., 0., 0., 0.])
    planned_at = []

    def low_pose(xy):
        planned_at.append(xy)
        return pose.copy(), pose.copy(), 'floor_front'

    scene.low_pose = low_pose
    session = ToolSession(scene)
    session.retained = True
    rgb = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
    rgb[360, 360] = [15, 50, 205]
    depth = np.full((SIZE, SIZE), .5)
    session.latest_head = Capture('tray', 'head', 4, rgb, depth, np.eye(3), np.array([.5, 0., .518]),
                                  600., tmp_path / 'head.png')
    result, _ = session.call('plan_place_pose', {'image_id': 'tray', 'u': 360, 'v': 360})
    assert result['ok']
    assert session.plan.placing
    np.testing.assert_allclose(planned_at[0], session.latest_head.project(360, 360)[:2])
    np.testing.assert_allclose(session.plan.pose[2], .16)
    scene.step += 1
    result, _ = session.call('plan_place_pose', {'image_id': 'tray', 'u': 360, 'v': 360})
    assert not result['ok']


def test_v1_wire_coordinates_preserve_model_selected_pixels(tmp_path):
    interface = Interface(SimpleNamespace(output=Path(tmp_path)), 'test-session')
    seen = []
    interface.tools.call = lambda name, args: (seen.append((name, args)) or {'ok': True}, None)
    path = '/api/v2/move_to_reach_point'
    score = interface.post(path, {'session_id': 'test-session', 'image_id': 'i1', 'u': 473, 'v': 712})
    assert score['ok']
    assert seen == [('move_to_reach_point', {'image_id': 'i1', 'u': 340, 'v': 512})]
    assert not interface.post(path, {'session_id': 'old', 'u': 473, 'v': 712})['ok']


def test_zero_shot_trace_counts_only_named_qwen_tool_calls(tmp_path):
    out = tmp_path / 'claude_stream.jsonl'
    rows = [
        {'type': 'assistant', 'message': {'model': 'qwen3.8-flash', 'content': [{'type': 'text'}]}},
        {'type': 'assistant', 'message': {'model': 'other', 'content': [{'type': 'tool_use'}]}},
        {'type': 'assistant', 'message': {'model': 'qwen3.8-flash', 'content': [{'type': 'tool_use'}]}},
    ]
    out.write_text('\n'.join(map(json.dumps, rows)))
    assert model_call_count(out) == 1
    env = model_env({'ROBOHARNESS_MODEL_URL': 'https://model.invalid/v1/messages/'})
    assert env['EMBODIED_ANTHROPIC_BASE_URL'] == 'https://model.invalid'
    assert env['QWEN_MODEL'] == 'qwen3.8-flash'
