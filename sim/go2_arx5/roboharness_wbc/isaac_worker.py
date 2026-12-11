"""Isaac Sim 5.1 physics and RGB-D server for the existing SuperMimic actor."""

import argparse
import json
from math import radians, tan
from pathlib import Path
import socket
import traceback
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


def _mount(joint):
    origin = joint.find("origin").attrib
    return np.fromstring(origin["xyz"], sep=" "), Rotation.from_euler(
        "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" "),
    )


def prepare_robot(source, destination):
    """Resolve meshes and keep the massless camera and TCP frames as USD frames."""
    root = ET.parse(source).getroot()
    frames = {}
    for joint in root.findall("joint"):
        child = joint.find("child").get("link")
        if child in ("head_camera_optical_frame", "wrist_camera_optical_frame", "end_effector"):
            frames[child] = (joint.find("parent").get("link"), *_mount(joint))
        elif not child.endswith("_foot_target"):
            continue
        root.remove(root.find(f"link[@name='{child}']"))
        root.remove(joint)
    for mesh in root.iter("mesh"):
        mesh.set("filename", str((source.parent / mesh.get("filename")).resolve(strict=True)))
    ET.ElementTree(root).write(destination, encoding="utf-8", xml_declaration=True)
    if len(frames) != 3:
        raise ValueError("Expected head and wrist optical frames and the ARX5 TCP in the combined URDF.")
    return frames


def _wxyz(rotation):
    return np.roll(rotation.as_quat(), 1)


def _rotation(quaternion):
    return Rotation.from_quat(np.roll(quaternion, -1))


class World:
    ITEMS = "/Room/Item"
    FLOOR = "/Room/Floor"

    def __init__(self, cfg, output):
        import omni.kit.commands
        import omni.usd
        from isaacsim.core.api import SimulationContext
        from isaacsim.core.prims import Articulation, RigidPrim
        from isaacsim.sensors.camera import Camera
        from pxr import PhysxSchema, UsdGeom, UsdPhysics, UsdShade

        self.output = output
        stage = omni.usd.get_context().get_stage()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        stage.GetRootLayer().subLayerPaths.append(cfg["room"])
        path = output / "import" / "go2_arx5.urdf"
        path.parent.mkdir()
        frames = prepare_robot(Path(cfg["urdf"]), path)
        ok, config = omni.kit.commands.execute("URDFCreateImportConfig")
        if not ok:
            raise RuntimeError("Isaac Sim URDF importer is unavailable.")
        config.fix_base = False
        config.merge_fixed_joints = False
        config.self_collision = False
        config.create_physics_scene = False
        config.import_inertia_tensor = True
        config.parse_mimic = True
        ok, robot_path = omni.kit.commands.execute(
            "URDFParseAndImportFile", urdf_path=str(path), import_config=config,
            dest_path="", get_articulation_root=False,
        )
        if not ok or not robot_path:
            raise RuntimeError("Could not import the floating Go2+ARX5 articulation.")
        root = stage.GetPrimAtPath(robot_path)
        # The URDF importer authors acceleration drives. The SuperMimic actor
        # was trained with torque PD gains, so switch every imported drive to
        # force before applying the MuJoCo gains below.
        for prim in stage.Traverse():
            if not prim.GetPath().HasPrefix(root.GetPath()):
                continue
            for axis in ("angular", "linear"):
                drive = UsdPhysics.DriveAPI.Get(prim, axis)
                if drive is None:
                    continue
                type_attr = drive.GetTypeAttr()
                if not type_attr:
                    type_attr = drive.CreateTypeAttr()
                type_attr.Set("force")
        prims = {p.GetName(): p for p in stage.Traverse() if p.GetPath().HasPrefix(root.GetPath())
                 and p.HasAPI(UsdPhysics.RigidBodyAPI)}
        required = {"base", "link6", *cfg["feet"], *cfg["jaws"]}
        if missing := required - prims.keys():
            raise RuntimeError(f"Imported USD is missing the rigid links {sorted(missing)}.")
        material = UsdShade.Material.Get(stage, "/Room/Contact")
        # The Fin Ray fingers and the green cylinder need a better grip than
        # the room/floor material provides. Keep the feet and floor unchanged.
        grasp = UsdShade.Material.Define(stage, "/Room/GraspContact")
        grasp_api = UsdPhysics.MaterialAPI.Apply(grasp.GetPrim())
        grasp_api.CreateStaticFrictionAttr(1.8)
        grasp_api.CreateDynamicFrictionAttr(1.4)
        grasp_api.CreateRestitutionAttr(0.)

        def bind_colliders(path, bound):
            for prim in stage.Traverse():
                if prim.GetPath().HasPrefix(path) and prim.HasAPI(UsdPhysics.CollisionAPI):
                    UsdShade.MaterialBindingAPI.Apply(prim).Bind(bound, materialPurpose="physics")
                    PhysxSchema.PhysxCollisionAPI.Apply(prim).CreateContactOffsetAttr(.002)

        bind_colliders(root.GetPath(), material)
        # The URDF importer puts the actual collision meshes in a sibling
        # /colliders scope and references them from the link instances. Binding
        # only under the robot root leaves the fingers on the default material.
        for name in prims:
            collider_path = f"/colliders/{name}"
            if stage.GetPrimAtPath(collider_path):
                bind_colliders(collider_path, grasp if name in cfg["jaws"] else material)
        item_prim = stage.GetPrimAtPath(self.ITEMS)
        UsdShade.MaterialBindingAPI.Apply(item_prim).Bind(grasp, materialPurpose="physics")

        self.physics_dt = cfg["physics_dt"]
        self.decimation = cfg["decimation"]
        self.sim = SimulationContext(physics_dt=self.physics_dt, rendering_dt=self.physics_dt * self.decimation,
                                     physics_prim_path="/Physics", backend="numpy", device="cpu", stage=stage)
        self.robot = Articulation(robot_path, reset_xform_properties=False)
        self.base = RigidPrim(str(prims["base"].GetPath()), reset_xform_properties=False)
        self.wrist = RigidPrim(str(prims["link6"].GetPath()), reset_xform_properties=False)
        self.tcp = frames["end_effector"][1:]
        self.item = RigidPrim(self.ITEMS, reset_xform_properties=False)
        self.feet = [
            RigidPrim(str(prims[name].GetPath()), name=name, reset_xform_properties=False,
                      track_contact_forces=True, contact_filter_prim_paths_expr=[self.FLOOR], max_contact_count=16)
            for name in cfg["feet"]
        ]
        self.jaws = [
            RigidPrim(str(prims[name].GetPath()), name=name, reset_xform_properties=False,
                      track_contact_forces=True, contact_filter_prim_paths_expr=[self.ITEMS], max_contact_count=24)
            for name in cfg["jaws"]
        ]
        floor = stage.GetPrimAtPath("/Room/TrayFloor")
        self.tray_centre = np.array(floor.GetAttribute("xformOp:translate").Get())
        self.tray_size = np.array(floor.GetAttribute("xformOp:scale").Get())
        rim = stage.GetPrimAtPath("/Room/TrayEast").GetAttribute("xformOp:scale").Get()
        self.tray_inner = self.tray_size[:2] / 2 - rim[0]
        self.tray_top = self.tray_centre[2] + self.tray_size[2] / 2
        item = UsdGeom.Cylinder.Get(stage, self.ITEMS)
        self.item_radius = float(item.GetRadiusAttr().Get())
        self.item_half_height = float(item.GetHeightAttr().Get()) / 2

        self.cameras = {}
        for role in ("head", "wrist"):
            parent, xyz, optical = frames[f"{role}_camera_optical_frame"]
            usd_camera = optical * Rotation.from_euler("x", np.pi)
            camera = Camera(f"{prims[parent].GetPath()}/{role}_rgbd", translation=xyz,
                            resolution=(cfg["size"], cfg["size"]))
            camera.set_local_pose(translation=xyz, orientation=_wxyz(usd_camera), camera_axes="usd")
            camera.set_horizontal_aperture(20)
            camera.set_focal_length(10 / tan(radians(cfg["fov"][role]) / 2))
            camera.set_clipping_range(.035, 15)
            self.cameras[role] = camera
        overview = Camera("/Overview", position=np.array([2.05, -2.62, 2.58]), resolution=(960, 540))
        overview.set_horizontal_aperture(26)
        overview.set_focal_length(15)
        direction = np.array([.1, 2.45, -2.2])
        z = -direction / np.linalg.norm(direction)
        x = np.cross([0, 0, 1], z)
        x /= np.linalg.norm(x)
        overview.set_world_pose(orientation=_wxyz(Rotation.from_matrix(
            np.column_stack((x, np.cross(z, x), z)))), camera_axes="usd")
        self.cameras["scene"] = overview

        self.sim.play()
        for view in (self.robot, self.base, self.wrist, self.item, *self.feet, *self.jaws, *self.cameras.values()):
            view.initialize()
        for role in ("head", "wrist"):
            self.cameras[role].add_distance_to_image_plane_to_frame()
        names = cfg["joints"]
        self.indices = np.asarray([self.robot.get_dof_index(name) for name in names])
        self.jaw_indices = np.asarray([self.robot.get_dof_index(f"{name}_slide") for name in cfg["jaws"]])
        self.drive_indices = np.r_[self.indices, self.jaw_indices[0]]
        if set(self.robot.dof_names) != set(names) | {f"{name}_slide" for name in cfg["jaws"]}:
            raise RuntimeError(f"Unexpected articulation DOF names {self.robot.dof_names}.")
        shape = (1, len(self.drive_indices))
        self.robot.set_gains(np.array(cfg["kp"]).reshape(shape), np.array(cfg["kd"]).reshape(shape),
                             joint_indices=self.drive_indices)
        self.robot.set_max_efforts(np.array(cfg["effort"]).reshape(shape), joint_indices=self.drive_indices)
        self.robot.set_solver_position_iteration_counts(np.array([16]))
        self.robot.set_solver_velocity_iteration_counts(np.array([4]))
        self.robot.set_world_poses(np.array([cfg["base"][:3]]), np.array([cfg["base"][3:]]))
        self.base.set_world_poses(np.array([cfg["base"][:3]]), np.array([cfg["base"][3:]]))
        # Articulation.set_velocities only clears articulated DOFs. The imported
        # free root keeps the importer's velocity unless the base is reset too.
        self.robot.set_velocities(np.zeros((1, 6)))
        self.base.set_velocities(np.zeros((1, 6)))
        self.robot.set_joint_positions(np.array([cfg["initial_joints"]]), joint_indices=self.indices)
        self.robot.set_joint_positions(np.zeros((1, 2)), joint_indices=self.jaw_indices)
        self.robot.set_joint_velocities(np.zeros((1, len(self.robot.dof_names))))
        self.robot.set_joint_position_targets(np.array([[*cfg["initial_joints"], 0.]]),
                                               joint_indices=self.drive_indices)
        self.sim.render()
        if not stage.GetRootLayer().Export(str(output / "transport_scene.usda")):
            raise RuntimeError("Could not save the composed transport scene.")

    def observe(self):
        dt = self.physics_dt
        base, quaternion = self.base.get_world_poses()
        wrist, wrist_q = self.wrist.get_world_poses()
        wrist_rotation = _rotation(wrist_q[0])
        tcp = np.r_[wrist[0] + wrist_rotation.apply(self.tcp[0]), _wxyz(wrist_rotation * self.tcp[1])]
        foot_p = [foot.get_world_poses()[0][0] for foot in self.feet]
        foot_f = [float(np.asarray(foot.get_contact_force_matrix(dt=dt)).reshape(-1, 3)[0, 2]) for foot in self.feet]
        jaw_f = [float(np.linalg.norm(jaw.get_contact_force_matrix(dt=dt))) for jaw in self.jaws]
        item, item_q = self.item.get_world_poses()
        axis = np.abs(_rotation(item_q[0]).as_matrix()[:, 2])
        extents = self.item_half_height * axis + self.item_radius * np.sqrt(np.maximum(0, 1 - axis**2))
        bottom = float(item[0, 2] - extents[2])
        velocity = self.item.get_velocities()[0]
        inside = np.all(np.abs(item[0, :2] - self.tray_centre[:2]) + extents[:2] <= self.tray_inner - .006)
        released = max(jaw_f) < .15
        settled = (abs(bottom - self.tray_top) <= .012 and np.linalg.norm(velocity[:3]) < .03
                   and np.linalg.norm(velocity[3:]) < .20)
        base_v = self.base.get_velocities()[0].copy()
        com, _ = self.base.get_coms()
        base_v[:3] -= np.cross(base_v[3:], _rotation(quaternion[0]).apply(np.asarray(com).reshape(3)))
        return {
            "base": np.r_[base[0], quaternion[0]].tolist(), "base_velocity": base_v.tolist(),
            "tcp": tcp.tolist(), "feet": np.asarray(foot_p).tolist(), "foot_forces": foot_f,
            "jaw_forces": jaw_f, "bottom": bottom,
            "joints": self.robot.get_joint_positions(joint_indices=self.indices)[0].tolist(),
            "joint_velocities": self.robot.get_joint_velocities(joint_indices=self.indices)[0].tolist(),
            "width": float(self.robot.get_joint_positions(joint_indices=self.jaw_indices).sum()),
            "placed": bool(inside and released and settled),
        }

    def step(self, targets, jaw):
        self.robot.set_joint_position_targets(np.array([[*targets, jaw]]), joint_indices=self.drive_indices)
        for _ in range(self.decimation):
            self.sim.step(render=False)
        return self.observe()

    def capture(self, role, filename):
        camera = self.cameras[role]
        for _ in range(8):
            self.sim.render()
            frame = camera.get_current_frame()
            rgba = camera.get_rgba()
            depth = frame.get("distance_to_image_plane")
            if rgba is not None and rgba.size and (role == "scene" or (
                    depth is not None and np.isfinite(np.asarray(depth)).sum() > 0)):
                break
        else:
            raise RuntimeError(f"Isaac Sim did not render a usable {role} frame.")
        rgb = np.asarray(rgba)[..., :3]
        if rgb.dtype != np.uint8:
            rgb = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
        if role == "scene":
            np.savez(self.output / filename, rgb=rgb)
        else:
            position, quaternion = camera.get_world_pose(camera_axes="usd")
            focal = camera.get_intrinsics_matrix()[0, 0]
            np.savez(self.output / filename, rgb=rgb, depth=np.asarray(depth).squeeze(),
                     position=position, optical_to_world=_rotation(quaternion).as_matrix(), focal=focal)
        return {}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fd", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--gui", action="store_true")
    args = parser.parse_args()
    with socket.socket(fileno=args.fd) as channel, channel.makefile("rw", encoding="utf-8") as stream:
        app = None
        try:
            cfg = json.loads(stream.readline())
            from isaacsim import SimulationApp
            app = SimulationApp({"headless": not args.gui, "active_gpu": args.gpu,
                                 "multi_gpu": False, "create_new_stage": True})
            world = World(cfg, args.output)
            stream.write(json.dumps({"state": world.observe()}) + "\n")
            stream.flush()
            for line in stream:
                request = json.loads(line)
                operation = request.pop("op")
                if operation == "close":
                    break
                reply = world.step(**request) if operation == "step" else world.capture(**request)
                stream.write(json.dumps(reply, allow_nan=False) + "\n")
                stream.flush()
        except Exception as exc:
            traceback.print_exc()
            try:
                stream.write(json.dumps({"error": str(exc)}) + "\n")
                stream.flush()
            except OSError:
                pass
            raise
        finally:
            if app is not None:
                app.close()


if __name__ == "__main__":
    main()
