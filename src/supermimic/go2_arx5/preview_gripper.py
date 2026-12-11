"""Render the Fin Ray fingers aligned with the URDF collision frames."""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from supermimic.go2_arx5.asset import _origin


def add_gripper_visuals(
  spec: mujoco.MjSpec, body: mujoco.MjsBody, urdf: Path, added_width_m: float = 0.0,
) -> None:
  """Add the wrist and both fingers as massless, non-colliding visual geoms."""
  link = ET.parse(urdf).find("link[@name='link6']")
  if link is None:
    raise ValueError("Expected the UMI Go2+ARX5 link6")
  for index, (visual, collision) in enumerate(zip(
    link.findall("visual"), link.findall("collision"), strict=True,
  )):
    shape, = visual.find("geometry")
    mesh_path = shape.get("filename", "")
    is_finger = Path(mesh_path).name == "one_piece_wide_grasp_finray_finger.obj"
    # The source finger visual frames point sideways. The collision frames
    # orient the same fingers along the wrist, near the URDF end-effector point.
    xyz, rotation = _origin(collision if is_finger else visual)
    position = np.fromstring(xyz, sep=" ")
    if is_finger:
      # The opposed racks slide along the jaw rail without changing orientation.
      position[1] += np.sign(position[1]) * added_width_m / 2.0
    quat = np.roll(Rotation.from_matrix(rotation).as_quat(), 1)
    name = f"arx5_gripper_visual_{index}"
    rgba = (0.93, 0.60, 0.22, 1.0) if is_finger else (0.32, 0.44, 0.54, 1.0)
    style = dict(name=name, pos=position, quat=quat, rgba=rgba, contype=0, conaffinity=0, mass=0.0)
    if shape.tag == "mesh":
      path = (urdf.parent / mesh_path).resolve(strict=True)
      scale = np.fromstring(shape.get("scale", "1 1 1"), sep=" ")
      spec.add_mesh(name=name, file=str(path), scale=scale)
      body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, **style)
    elif shape.tag == "box":
      size = np.fromstring(shape.attrib["size"], sep=" ") / 2
      body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=size, **style)


def render_panel(urdf: Path, added_width_m: float) -> Image.Image:
  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body(name="link6")
  add_gripper_visuals(spec, body, urdf, added_width_m)
  model = spec.compile()
  model.vis.headlight.ambient[:] = (0.55, 0.55, 0.55)
  model.vis.headlight.diffuse[:] = (0.70, 0.70, 0.70)
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  camera = mujoco.MjvCamera()
  camera.lookat[:] = (0.114, 0.0, 0.014)
  camera.distance = 0.44
  camera.azimuth = 103.0
  camera.elevation = -67.0
  with mujoco.Renderer(model, height=350, width=470) as renderer:
    renderer.update_scene(data, camera)
    return Image.fromarray(renderer.render())


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--urdf", required=True, type=Path)
  parser.add_argument("--output", required=True, type=Path)
  args = parser.parse_args()
  preview = Image.new("RGB", (940, 402), "#131c27")
  draw = ImageDraw.Draw(preview)
  for index, (width, title) in enumerate((
    (0.0, "URDF collision pose"),
    (0.06, "Parallel opening (display only)"),
  )):
    x = index * 470
    preview.paste(render_panel(args.urdf.resolve(), width), (x, 0))
    draw.text((x + 22, 369), title, fill="white", font_size=20)
  args.output.parent.mkdir(parents=True, exist_ok=True)
  preview.save(args.output)


if __name__ == "__main__":
  main()
