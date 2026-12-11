"""Convert the combined URDF to a floating, collision-only MJCF asset."""

import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

FEET = ("FL_foot", "FR_foot", "RL_foot", "RR_foot")
FOOT_GEOMS = tuple(f"{name}_collision" for name in FEET)
JAW_BODIES = ("jaw_left", "jaw_right")
JAW_SLIDES = tuple(f"{name}_slide" for name in JAW_BODIES)
GRIPPER_TRAVEL_M = 0.08
FINGER_MASS_KG = 0.02
FINGER_INERTIA = (1e-5, 1e-4, 1e-4)


def _numbers(values) -> str:
  return " ".join(f"{value:.12g}" for value in values)


def _origin(element: ET.Element) -> tuple[str, np.ndarray]:
  origin = element.find("origin")
  if origin is None:
    return "0 0 0", np.eye(3)
  euler = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
  return origin.get("xyz", "0 0 0"), Rotation.from_euler("xyz", euler).as_matrix()


def _pose(element: ET.Element) -> dict[str, str]:
  xyz, matrix = _origin(element)
  quat_xyzw = Rotation.from_matrix(matrix).as_quat()
  return {"pos": xyz, "quat": _numbers(np.roll(quat_xyzw, 1))}


def _point_inertia(position: np.ndarray) -> np.ndarray:
  return (position @ position) * np.eye(3) - np.outer(position, position)


CAMERAS = {
  # Unitree Go2 official front_camera position: base -> front_camera,
  # xyz 0.32715 -0.00003 0.04297 (Head_upper is at x 0.285).
  # RoboHarness needs a downward observation view for floor objects, so keep
  # the original downward optical attitude rather than the Go2 body rpy 0.
  "head_camera_optical_frame": ("head_rgbd", "base", ".32715 -.00003 .04297", (1., 0., -.49), 63.),
  # R1Pro-style eye-in-hand mount: on the gripper link, centered above the
  # finger base and looking down at the grasp. The UMI GoPro mount is side-
  # mounted with a 155 deg fisheye and does not center the gripper like this.
  "wrist_camera_optical_frame": ("wrist_rgbd", "link6", ".07 0 .10", (1., 0., -.44), 73.),
}
OPTICAL_TO_MJ = np.diag((1., -1., -1.))


def _joint(robot, name, kind, parent, child, xyz, rpy="0 0 0"):
  joint = ET.SubElement(robot, "joint", name=name, type=kind)
  ET.SubElement(joint, "parent", link=parent)
  ET.SubElement(joint, "child", link=child)
  ET.SubElement(joint, "origin", xyz=xyz, rpy=rpy)
  return joint


def _read_inertia(inertial):
  xyz, rotation = _origin(inertial)
  t = inertial.find("inertia").attrib
  xx, yy, zz, xy, xz, yz = (float(t[f"i{k}"]) for k in ("xx", "yy", "zz", "xy", "xz", "yz"))
  inertia = rotation @ np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]) @ rotation.T
  return np.fromstring(xyz, sep=" "), float(inertial.find("mass").attrib["value"]), inertia


def _write_inertia(link, center, mass, inertia):
  inertial = ET.SubElement(link, "inertial")
  ET.SubElement(inertial, "origin", xyz=_numbers(center), rpy="0 0 0")
  ET.SubElement(inertial, "mass", value=f"{mass:.12g}")
  entries = inertia[(0, 1, 2, 0, 0, 1), (0, 1, 2, 1, 2, 2)]
  ET.SubElement(inertial, "inertia",
                **{f"i{k}": f"{v:.12g}" for k, v in zip(("xx", "yy", "zz", "xy", "xz", "yz"), entries, strict=True)})


def assembled_urdf(source: Path) -> ET.Element:
  """Promote the original fixed fingers and camera mounts into the robot tree."""
  robot = ET.parse(source).getroot()
  if robot.find(f"joint[@name='{JAW_SLIDES[0]}']") is None:
    wrist = robot.find("link[@name='link6']")
    inertial = wrist.find("inertial")
    center, mass, inertia = _read_inertia(inertial)
    moment = mass * center
    inertia += mass * _point_inertia(center)
    wrist.remove(inertial)
    fingers = []
    for idx, collision in enumerate(wrist.findall("collision")):
      mesh = collision.find("geometry/mesh")
      if mesh is not None and Path(mesh.attrib["filename"]).name == "collider.obj":
        xyz = np.fromstring(_origin(collision)[0], sep=" ")
        fingers.append((idx, collision, xyz))
    if sorted(int(xyz[1] > 0) for _, _, xyz in fingers) != [0, 1]:
      raise ValueError("Expected the two Fin Ray finger colliders on link6")
    visuals = {int(np.fromstring(_origin(v)[0], sep=" ")[1] > 0): v for v in wrist.findall("visual")
               if v.find("geometry/mesh") is not None and
               Path(v.find("geometry/mesh").attrib["filename"]).name == "one_piece_wide_grasp_finray_finger.obj"}
    for idx, collision, xyz in sorted(fingers, key=lambda entry: entry[2][1]):
      side = int(xyz[1] > 0)
      name, slide = JAW_BODIES[side], JAW_SLIDES[side]
      finger = ET.SubElement(robot, "link", name=name)
      _write_inertia(finger, np.zeros(3), FINGER_MASS_KG, np.diag(FINGER_INERTIA))
      mass -= FINGER_MASS_KG
      moment -= FINGER_MASS_KG * xyz
      inertia -= np.diag(FINGER_INERTIA) + FINGER_MASS_KG * _point_inertia(xyz)
      collision.set("name", f"link6_collision_{idx}")
      collision.find("origin").set("xyz", "0 0 0")
      wrist.remove(collision)
      finger.append(collision)
      if side in visuals:
        visual = visuals[side]
        # The installed Fin Ray frame follows the original collision frame.
        origin = visual.find("origin")
        origin.set("xyz", "0 0 0")
        origin.set("rpy", collision.find("origin").attrib["rpy"])
        wrist.remove(visual)
        finger.append(visual)
      joint = _joint(robot, slide, "prismatic", "link6", name, _numbers(xyz))
      ET.SubElement(joint, "axis", xyz=f"0 {2 * side - 1} 0")
      ET.SubElement(joint, "limit", lower="0", upper=str(GRIPPER_TRAVEL_M / 2), effort="18", velocity=".04")
      if side:
        ET.SubElement(joint, "mimic", joint=JAW_SLIDES[0], multiplier="1", offset="0")
    center = moment / mass
    _write_inertia(wrist, center, mass, inertia - mass * _point_inertia(center))

  for link, (_, parent, xyz, direction, _) in CAMERAS.items():
    if robot.find(f"link[@name='{link}']") is not None:
      continue
    z = -np.asarray(direction)
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1], z)
    x /= np.linalg.norm(x)
    matrix = np.column_stack((x, np.cross(z, x), z)) @ OPTICAL_TO_MJ
    rpy = Rotation.from_matrix(matrix).as_euler("xyz")
    ET.SubElement(robot, "link", name=link)
    _joint(robot, f"{link}_joint", "fixed", parent, link, xyz, _numbers(rpy))
  return robot


def _visual_mesh_path(urdf: Path, relative: str) -> Path:
  """Resolve a visual mesh, mapping Go2 DAE assets to converted STL files."""
  path = (urdf.parent / relative).resolve()
  if path.suffix.lower() == ".dae":
    path = path.parent.parent / "dae_visual" / (path.stem + ".stl")
  if not path.is_file():
    raise FileNotFoundError(
      f"Visual mesh missing: {path}. Convert Go2 DAE assets to STL under "
      f"{path.parent} before rendering with visual=True."
    )
  return path


def physics_xml(urdf: Path, visual: bool = False) -> str:
  """Compile the collision geometry, joints and optical frames from the same URDF.

  ``visual=True`` also adds the URDF visual meshes as non-colliding render
  geoms (group 1). Collision geoms move to group 3 so the default renderer
  shows the full robot instead of the collision-only proxy. Training keeps
  the default collision-only model.
  """
  robot = assembled_urdf(urdf)
  links = {link.attrib["name"]: link for link in robot.findall("link")}
  edges: dict[str, list[ET.Element]] = defaultdict(list)
  for joint in robot.findall("joint"):
    edges[joint.find("parent").attrib["link"]].append(joint)
  model = ET.Element("mujoco", model="go2_arx5")
  ET.SubElement(model, "compiler", angle="radian", inertiafromgeom="false", fusestatic="false")
  assets = ET.SubElement(model, "asset")
  world = ET.SubElement(model, "worldbody")

  def add_link(parent: ET.Element, name: str, joint: ET.Element | None) -> None:
    if name in CAMERAS:
      camera_name, _, _, _, fovy = CAMERAS[name]
      xyz, optical = _origin(joint)
      quat = np.roll(Rotation.from_matrix(optical @ OPTICAL_TO_MJ).as_quat(), 1)
      ET.SubElement(parent, "camera", name=camera_name, pos=xyz, quat=_numbers(quat), fovy=str(fovy))
      return
    body = ET.SubElement(parent, "body", name=name, **(_pose(joint) if joint is not None else {}))
    link = links[name]
    if joint is None:
      ET.SubElement(body, "freejoint", name="root")
    elif joint.attrib["type"] in ("revolute", "prismatic"):
      limit = joint.find("limit")
      axis = joint.find("axis").attrib["xyz"]
      ET.SubElement(
        body, "joint", name=joint.attrib["name"], axis=axis,
        type="slide" if joint.attrib["type"] == "prismatic" else "hinge",
        range=f"{limit.attrib['lower']} {limit.attrib['upper']}",
      )
    elif joint.attrib["type"] != "fixed":
      raise ValueError(f"Unsupported URDF joint {joint.attrib['name']}")

    inertial = link.find("inertial")
    if inertial is not None and float(inertial.find("mass").attrib["value"]) > 0.0:
      center, mass, inertia = _read_inertia(inertial)
      ET.SubElement(
        body, "inertial", pos=_numbers(center), mass=f"{mass:.12g}",
        fullinertia=_numbers(inertia[(0, 1, 2, 0, 0, 1), (0, 1, 2, 1, 2, 2)]),
      )

    for idx, collision in enumerate(link.findall("collision")):
      shape, = collision.find("geometry")
      geom_name = f"{name}_collision" if idx == 0 else f"{name}_collision_{idx}"
      if name in JAW_BODIES:
        geom_name = collision.get("name", geom_name)
      args = _pose(collision)
      args.update(type=shape.tag, contype="0", conaffinity="1", condim="3")
      if visual:
        args["group"] = "3"
      if shape.tag == "box":
        args["size"] = _numbers(np.fromstring(shape.attrib["size"], sep=" ") / 2)
      elif shape.tag == "cylinder":
        args["size"] = _numbers((float(shape.attrib["radius"]), float(shape.attrib["length"]) / 2))
      elif shape.tag == "sphere":
        args["size"] = shape.attrib["radius"]
      elif shape.tag == "mesh":
        mesh = (urdf.parent / shape.attrib["filename"]).resolve(strict=True)
        ET.SubElement(
          assets, "mesh", name=geom_name, file=str(mesh),
          scale=shape.get("scale", "1 1 1"),
        )
        args["mesh"] = geom_name
      else:
        raise ValueError(f"Unsupported collision shape {shape.tag!r}")
      if name in FEET:
        args.update(friction="1.0 0.005 0.0001", priority="1")
      ET.SubElement(body, "geom", name=geom_name, **args)

    if visual:
      for idx, visual_el in enumerate(link.findall("visual")):
        shape, = visual_el.find("geometry")
        geom_name = f"{name}_visual_{idx}"
        args = _pose(visual_el)
        args.update(contype="0", conaffinity="0", group="1")
        color = visual_el.find("material/color")
        if color is not None and "rgba" in color.attrib:
          args["rgba"] = color.attrib["rgba"]
        if name in JAW_BODIES:
          args["rgba"] = ".95 .59 .16 1"
        if shape.tag == "box":
          args["type"] = "box"
          args["size"] = _numbers(np.fromstring(shape.attrib["size"], sep=" ") / 2)
        elif shape.tag == "cylinder":
          args["type"] = "cylinder"
          args["size"] = _numbers((float(shape.attrib["radius"]), float(shape.attrib["length"]) / 2))
        elif shape.tag == "sphere":
          args["type"] = "sphere"
          args["size"] = shape.attrib["radius"]
        elif shape.tag == "mesh":
          mesh = _visual_mesh_path(urdf, shape.attrib["filename"])
          asset_name = geom_name
          ET.SubElement(
            assets, "mesh", name=asset_name, file=str(mesh),
            scale=shape.get("scale", "1 1 1"),
          )
          args["type"] = "mesh"
          args["mesh"] = asset_name
        else:
          continue
        ET.SubElement(body, "geom", name=geom_name, **args)

    for child in edges[name]:
      add_link(body, child.find("child").attrib["link"], child)

  add_link(world, "base", None)
  equality = ET.SubElement(model, "equality")
  for joint in robot.findall("joint"):
    mimic = joint.find("mimic")
    if mimic is not None:
      multiplier, offset = mimic.get("multiplier", "1"), mimic.get("offset", "0")
      ET.SubElement(equality, "joint", joint1=joint.attrib["name"], joint2=mimic.attrib["joint"],
                    polycoef=f"{offset} {multiplier} 0 0 0", solref="0.008 1")
  return ET.tostring(model, encoding="unicode")
