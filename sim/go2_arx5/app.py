#!/usr/bin/env python3
"""Load the Go2+ARX5 asset in Isaac Sim 5.1, apply a pose, and render a PNG."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from gpu_guard import GpuError, activate, select_gpu  # noqa: E402

ROBOT_USD = ROOT / "generated/go2_arx5_robot.usd"
SCENE_CONFIG = ROOT / "configs/scene.json"
POSES_CONFIG = ROOT / "configs/poses.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True, help="physical nvidia-smi GPU index")
    parser.add_argument("--gui", action="store_true", help="open the Isaac Sim window instead of exiting")
    parser.add_argument("--pose", default="neutral_stand", choices=sorted(json.loads(POSES_CONFIG.read_text())))
    parser.add_argument("--camera", default="iso", choices=sorted(json.loads(SCENE_CONFIG.read_text())["cameras"]))
    parser.add_argument("--screenshot", type=Path, help="write a PNG to this path")
    parser.add_argument("--report", type=Path, help="write a JSON report to this path")
    parser.add_argument("--save-usd", type=Path, help="save the composed scene as USD")
    parser.add_argument("--debug-markers", action="store_true", help="add colored cubes for camera debugging")
    parser.add_argument("--allow-busy-gpu", action="store_true")
    parser.add_argument("--min-free-mib", type=int, default=10_240)
    return parser.parse_args()


def camera_transform(eye, target, up=(0.0, 0.0, 1.0)):
    """4x4 camera-to-world matrix; the camera looks down its local -Z axis."""
    import numpy as np
    from pxr import Gf

    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    up_vector = np.cross(right, forward)
    # Gf.Matrix4d takes its 16 arguments column-major: columns right, up, -forward, eye.
    return Gf.Matrix4d(
        right[0], right[1], right[2], 0.0,
        up_vector[0], up_vector[1], up_vector[2], 0.0,
        -forward[0], -forward[1], -forward[2], 0.0,
        eye[0], eye[1], eye[2], 1.0,
    )


def add_material(stage, path: str, color, roughness: float = 0.85, metallic: float = 0.0):
    from pxr import Gf, Sdf, UsdShade

    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def add_debug_marker(stage, path: str, position, color, size: float = 0.06) -> None:
    from pxr import Gf, UsdGeom, UsdShade

    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xform = UsdGeom.Xformable(cube.GetPrim())
    xform.AddTranslateOp().Set(Gf.Vec3d(*position))
    xform.AddScaleOp().Set(Gf.Vec3f(size, size, size))
    material = add_material(stage, f"{path}Mat", color)
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material)


def build_scene(
    stage,
    scene_config: dict,
    base_z: float,
    debug_markers: bool = False,
) -> None:
    from pxr import Gf, UsdGeom, UsdLux, UsdPhysics, UsdShade

    ground_cfg = scene_config["ground"]
    size = float(ground_cfg["size"])
    thickness = float(ground_cfg["thickness"])
    ground = UsdGeom.Cube.Define(stage, "/World/Ground")
    ground.CreateSizeAttr(1.0)
    ground_xform = UsdGeom.Xformable(ground.GetPrim())
    ground_xform.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -thickness / 2.0))
    ground_xform.AddScaleOp().Set(Gf.Vec3f(size, size, thickness))
    UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
    ground_material = add_material(stage, "/World/Looks/Ground", ground_cfg["color"])
    UsdShade.MaterialBindingAPI.Apply(ground.GetPrim()).Bind(ground_material)

    lights = scene_config["lights"]
    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/Dome")
    dome.CreateIntensityAttr(float(lights["dome_intensity"]))
    distant = UsdLux.DistantLight.Define(stage, "/World/Lights/Distant")
    distant.CreateIntensityAttr(float(lights["distant_intensity"]))
    distant.CreateAngleAttr(float(lights["distant_angle"]))
    distant_xform = UsdGeom.Xformable(distant.GetPrim())
    distant_xform.AddRotateXYZOp().Set(Gf.Vec3f(-45.0, 0.0, 45.0))

    robot_prim_path = scene_config["robot"]["prim_path"]
    from isaacsim.core.utils.stage import add_reference_to_stage

    add_reference_to_stage(usd_path=str(ROBOT_USD), prim_path=robot_prim_path)
    robot_prim = stage.GetPrimAtPath(robot_prim_path)
    if not robot_prim.IsValid():
        raise RuntimeError(f"failed to reference robot at {robot_prim_path}")
    robot_xform = UsdGeom.Xformable(robot_prim)
    translate_op = None
    for op in robot_xform.GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
            translate_op = op
            break
    if translate_op is None:
        translate_op = robot_xform.AddTranslateOp()
    translate_op.Set(Gf.Vec3d(0.0, 0.0, base_z))

    if debug_markers:
        add_debug_marker(stage, "/World/Debug/Target", (0.1, 0.0, 0.18), (1.0, 0.0, 0.0))
        add_debug_marker(stage, "/World/Debug/Center", (0.0, 0.0, 0.35), (0.0, 1.0, 0.0))


def main() -> int:
    args = parse_args()

    if os.environ.get("OMNI_KIT_ACCEPT_EULA") != "YES":
        print("ERROR: set OMNI_KIT_ACCEPT_EULA=YES before running Isaac Sim.", file=sys.stderr)
        return 2
    if not ROBOT_USD.is_file():
        print(f"ERROR: robot USD missing: {ROBOT_USD}", file=sys.stderr)
        print("Run scripts/convert_urdf.py first.", file=sys.stderr)
        return 2

    scene_config = json.loads(SCENE_CONFIG.read_text())
    poses = json.loads(POSES_CONFIG.read_text())
    if args.pose not in poses:
        print(f"ERROR: unknown pose {args.pose!r}; available: {sorted(poses)}", file=sys.stderr)
        return 2
    if args.camera not in scene_config["cameras"]:
        print(f"ERROR: unknown camera {args.camera!r}; available: {sorted(scene_config['cameras'])}", file=sys.stderr)
        return 2

    try:
        gpu = select_gpu(args.gpu, args.min_free_mib, args.allow_busy_gpu)
        activate(args.gpu)
    except GpuError as exc:
        print(f"ERROR: GPU preflight failed: {exc}", file=sys.stderr)
        return 2

    width, height = (int(value) for value in scene_config["resolution"])
    base_z = float(scene_config["robot"]["base_z"])
    pose = poses[args.pose]
    camera_cfg = scene_config["cameras"][args.camera]

    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": not args.gui,
            "multi_gpu": False,
            "active_gpu": 0,
            "physics_gpu": 0,
            "max_gpu_count": 1,
            "create_new_stage": True,
        }
    )

    try:
        import numpy as np
        import omni.usd
        from isaacsim.core.api import World
        from isaacsim.core.prims import SingleArticulation
        from isaacsim.core.utils import prims as prims_utils
        from isaacsim.sensors.camera import Camera
        from PIL import Image
        from pxr import Gf, Usd, UsdGeom

        stage = omni.usd.get_context().get_stage()
        world = World(stage_units_in_meters=1.0, physics_prim_path="/World/physicsScene")
        build_scene(stage, scene_config, base_z, args.debug_markers)
        app.update()

        robot_prim_path = scene_config["robot"]["prim_path"]
        articulation_root = prims_utils.get_articulation_root_api_prim_path(robot_prim_path)
        articulation = SingleArticulation(prim_path=articulation_root, name="go2_arx5")
        world.scene.add(articulation)
        world.reset()

        dof_names = list(articulation.dof_names)
        targets = np.array([float(pose.get(name, 0.0)) for name in dof_names], dtype=np.float32)
        articulation.set_joint_positions(targets)
        for _ in range(10):
            world.step(render=True)
        actual = np.asarray(articulation.get_joint_positions(), dtype=np.float32).reshape(-1)
        print(f"Articulation root: {articulation_root}")
        print(f"DOF ({len(dof_names)}): {dof_names}")

        bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        bbox = bbox_cache.ComputeWorldBound(stage.GetPrimAtPath(robot_prim_path)).ComputeAlignedRange()
        print(f"Robot world bounds: min={bbox.GetMin()} max={bbox.GetMax()}")

        eye = camera_cfg["eye"]
        target = camera_cfg["target"]
        camera_path = f"/World/Cameras/{args.camera}"
        camera = Camera(prim_path=camera_path, resolution=(width, height))
        camera_prim = stage.GetPrimAtPath(camera_path)
        UsdGeom.Camera(camera_prim).CreateFocalLengthAttr(float(camera_cfg["focal_length"]))
        UsdGeom.Camera(camera_prim).CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))
        camera.initialize()
        camera_matrix = camera_transform(eye, target)
        camera_xform = UsdGeom.Xformable(camera_prim)
        camera_xform.ClearXformOpOrder()
        camera_xform.AddTransformOp().Set(camera_matrix)
        try:
            print(f"Camera world pose: {camera.get_world_pose()}")
            camera_matrix = UsdGeom.Xformable(stage.GetPrimAtPath(camera_path)).ComputeLocalToWorldTransform(
                Usd.TimeCode.Default()
            )
            print(f"Camera translation: {camera_matrix.ExtractTranslation()}")
            print(f"Stage metersPerUnit: {UsdGeom.GetStageMetersPerUnit(stage)}")
            print(f"Render product: {getattr(camera, '_render_product_path', 'unknown')}")
            print(f"Camera forward: {camera_matrix.TransformDir(Gf.Vec3d(0.0, 0.0, -1.0))}")
            if args.debug_markers:
                target_matrix = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Debug/Target")).ComputeLocalToWorldTransform(
                    Usd.TimeCode.Default()
                )
                print(f"Debug target translation: {target_matrix.ExtractTranslation()}")
        except Exception as exc:
            print(f"Camera diagnostics unavailable: {exc}")

        image_stats = None
        image_path = args.screenshot
        if image_path is not None:
            image_path = image_path if image_path.is_absolute() else ROOT / image_path
            image_path.parent.mkdir(parents=True, exist_ok=True)
            rgb = None
            for attempt in range(3):
                for _ in range(5 if attempt == 0 else 15):
                    world.step(render=True)
                rgb = camera.get_rgb()
                if rgb is not None:
                    rgb = np.asarray(rgb, dtype=np.uint8)
                    if rgb.size and rgb.std() > 5.0:
                        break
                print(f"warning: camera frame {attempt + 1} was empty or flat; retrying")
            if rgb is None:
                print("ERROR: camera did not produce an RGB frame", file=sys.stderr)
                return 1
            Image.fromarray(rgb).save(image_path)
            image_stats = {
                "path": str(image_path),
                "shape": list(rgb.shape),
                "min": int(rgb.min()),
                "max": int(rgb.max()),
                "mean": float(rgb.mean()),
                "std": float(rgb.std()),
            }
            print(f"Wrote {image_path} (std={rgb.std():.2f})")

        if args.save_usd is not None:
            save_path = args.save_usd if args.save_usd.is_absolute() else ROOT / args.save_usd
            save_path.parent.mkdir(parents=True, exist_ok=True)
            omni.usd.get_context().save_as_stage(str(save_path))
            print(f"Saved scene: {save_path}")

        if args.report is not None:
            report_path = args.report if args.report.is_absolute() else ROOT / args.report
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report = {
                "gpu": gpu,
                "pose": args.pose,
                "camera": args.camera,
                "resolution": [width, height],
                "base_z": base_z,
                "articulation_root": articulation_root,
                "num_dof": int(articulation.num_dof),
                "dof_names": dof_names,
                "target_positions": dict(zip(dof_names, targets.tolist())),
                "actual_positions": dict(zip(dof_names, actual.tolist())),
                "image": image_stats,
            }
            report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"Wrote {report_path}")

        if args.gui:
            try:
                from omni.kit.viewport.utility import get_active_viewport

                viewport = get_active_viewport()
                if viewport is not None:
                    viewport.set_active_camera(camera_path)
            except Exception as exc:  # pragma: no cover - GUI-only best effort
                print(f"warning: could not set the viewport camera: {exc}")
            print("GUI running; close the window to exit.")
            while app.is_running():
                world.step(render=True)
        return 0
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
